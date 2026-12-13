"""General training script (replaces train_mlp.py for the real grid). fp32 only, on purpose:
the three laptops have different GPUs, and mixed precision would add a hidden difference.

Examples:
  python train.py --file data/ASCAD.h5 --desync 0 --model cnn --seed 0
  python train.py --file data/ASCAD.h5 --desync 0 --model cnn_improved --seed 0
  # ablations (give them a --tag so file names differ):
  python train.py --file data/ASCAD_desync50.h5 --desync 50 --model cnn_improved --augment off --pool global --tag _noaug
  python train.py --file data/ASCAD_desync50.h5 --desync 50 --model cnn_improved --augment on --pool flatten --tag _flatten

Defaults: MLP 200 epochs / batch 100; CNNs 75 epochs / batch 200; RMSprop lr 1e-5.
cnn = flatten, no augmentation. cnn_improved = global pooling + shift augmentation.
Best epoch is chosen on VALIDATION loss only. The attack set is used once, at the end."""
import argparse, json, time
import numpy as np
import torch, torch.nn as nn
from utils import load_ascad, standardize, save_run
from ge import ge_curve, traces_to_ge0
from models import make_model, random_shift

p = argparse.ArgumentParser()
p.add_argument("--file", required=True)
p.add_argument("--desync", type=int, required=True)
p.add_argument("--model", choices=["mlp", "cnn", "cnn_improved"], required=True)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--epochs", type=int, default=None)
p.add_argument("--batch", type=int, default=None)
p.add_argument("--lr", type=float, default=1e-5)
p.add_argument("--augment", choices=["auto", "on", "off"], default="auto")
p.add_argument("--pool", choices=["auto", "flatten", "global"], default="auto")
p.add_argument("--max_shift", type=int, default=50)
p.add_argument("--init", choices=["keras", "torch"], default="keras",
               help="keras = Glorot-uniform weights + zero bias (what the ASCAD paper's Keras models used)")
p.add_argument("--rms_alpha", type=float, default=0.9, help="Keras RMSprop rho (PyTorch default is 0.99)")
p.add_argument("--rms_eps", type=float, default=1e-7, help="Keras RMSprop epsilon (PyTorch default is 1e-8)")
p.add_argument("--select", choices=["ge", "loss"], default="ge",
               help="best-epoch rule, VALIDATION data only: ge = mean rank curve on validation traces, loss = val loss")
p.add_argument("--tag", default="")
p.add_argument("--save_ckpt", action="store_true", help="save best weights (needed for the demo only)")
p.add_argument("--out", default="runs")
a = p.parse_args()

if a.epochs is None:
    a.epochs = 200 if a.model == "mlp" else 75
if a.batch is None:
    a.batch = 100 if a.model == "mlp" else 200
if a.augment == "auto":
    a.augment = "on" if a.model == "cnn_improved" else "off"
if a.pool == "auto":
    a.pool = "global" if a.model == "cnn_improved" else "flatten"

torch.manual_seed(a.seed); np.random.seed(a.seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(a.seed)
dev = "cuda" if torch.cuda.is_available() else "cpu"
name = f"{a.model}_desync{a.desync}_seed{a.seed}{a.tag}"
print(f"== {name} | device {dev} | epochs {a.epochs} batch {a.batch} augment {a.augment} pool {a.pool}")

d = standardize(load_ascad(a.file))
T = lambda x, dt=torch.float32: torch.tensor(x, dtype=dt, device=dev)
Xtr, ytr = T(d["X_train"]), T(d["y_train"], torch.long)
Xva, yva = T(d["X_val"]), T(d["y_val"], torch.long)
Xat = T(d["X_att"])

model = make_model(a.model, a.pool)
if a.init == "keras":
    for m_ in model.modules():
        if isinstance(m_, (nn.Linear, nn.Conv1d)):
            nn.init.xavier_uniform_(m_.weight)      # = Keras glorot_uniform
            nn.init.zeros_(m_.bias)
model = model.to(dev)
print(f"parameters: {sum(q.numel() for q in model.parameters())/1e6:.1f} M | init {a.init} | "
      f"RMSprop alpha {a.rms_alpha} eps {a.rms_eps} | select {a.select}")
opt = torch.optim.RMSprop(model.parameters(), lr=a.lr, alpha=a.rms_alpha, eps=a.rms_eps)
lossf = nn.CrossEntropyLoss()


@torch.no_grad()
def logits_of(X, bs=500):                     # batched so a 4 GB GPU never runs out of memory
    model.eval()
    return torch.cat([model(X[i:i + bs]) for i in range(0, len(X), bs)])


best_score, best_val, best_ep, best_state, hist = 1e9, 1e9, -1, None, []
t0 = time.time()
N = len(Xtr)
for ep in range(a.epochs):
    model.train()
    perm = torch.randperm(N, device=dev)
    tl = torch.zeros((), device=dev)
    for i in range(0, N, a.batch):
        idx = perm[i:i + a.batch]
        xb = Xtr[idx]
        if a.augment == "on":
            xb = random_shift(xb, a.max_shift)
        opt.zero_grad(set_to_none=True)
        loss = lossf(model(xb), ytr[idx])
        loss.backward()
        opt.step()
        tl += loss.detach() * len(idx)
    lv = logits_of(Xva)
    vl = lossf(lv, yva).item()
    # validation guessing entropy: mean rank of the key over 1..5000 VALIDATION traces (never the attack set)
    vge = float(ge_curve(torch.log_softmax(lv, 1).cpu().numpy(), d["pt_val"], d["key_byte"],
                         n_perm=3, seed=0).mean())
    hist.append(dict(epoch=ep, train_loss=(tl / N).item(), val_loss=vl, val_ge=vge))
    score = vge if a.select == "ge" else vl
    if score < best_score:                     # model selection on VALIDATION only
        best_score, best_val, best_ep = score, vl, ep
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if ep % 5 == 0 or ep == a.epochs - 1:
        el = time.time() - t0
        print(f"epoch {ep:3d}  train {hist[-1]['train_loss']:.4f}  val {vl:.4f}  valGE {vge:6.1f}  "
              f"best@{best_ep}  elapsed {el/60:.1f} min  ETA {el/(ep+1)*(a.epochs-ep-1)/60:.1f} min", flush=True)
train_s = time.time() - t0

model.load_state_dict(best_state)
logp = torch.log_softmax(logits_of(Xat), 1).cpu().numpy()
ge = ge_curve(logp, d["pt_att"], d["key_byte"], n_perm=100, seed=0)
n0 = traces_to_ge0(ge)
print(f"selected epoch {best_ep} (by validation {a.select})")
print(f"GE @100 traces {ge[99]:.1f} | @1000 {ge[999]:.1f} | @10000 {ge[-1]:.1f} | traces to GE=0: {n0}")

save_run(a.out, name, logp, vars(a), train_s)
np.save(f"{a.out}/{name}_ge.npy", ge)
with open(f"{a.out}/{name}_history.json", "w") as fh:
    json.dump(hist, fh)
if a.save_ckpt:
    torch.save(best_state, f"{a.out}/{name}_best.pt")
print(f"saved {name}  (train time {train_s/60:.1f} min)")

"""Baseline MLP (Checkpoint 1). ASCAD-paper-style MLP: 6 hidden layers x 200 units, ReLU,
RMSprop lr 1e-5, batch 100.
    python train_mlp.py --file data/ASCAD.h5 --desync 0 --seed 0 --epochs 200
Saves attack log-probs + config + GE curve to runs/. Prints traces needed for GE = 0.
Expected on desync0: GE should fall toward 0 within roughly 1,000 attack traces.
If not: check byte index, labels (check_data.py), standardization, lr, epochs."""
import argparse, copy, time
import numpy as np
import torch, torch.nn as nn
from utils import load_ascad, standardize, save_run
from ge import ge_curve, traces_to_ge0

p = argparse.ArgumentParser()
p.add_argument("--file", required=True)
p.add_argument("--desync", type=int, required=True)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--epochs", type=int, default=200)
p.add_argument("--batch", type=int, default=100)
p.add_argument("--lr", type=float, default=1e-5)
p.add_argument("--out", default="runs")
a = p.parse_args()

torch.manual_seed(a.seed); np.random.seed(a.seed)
dev = "cuda" if torch.cuda.is_available() else "cpu"
d = standardize(load_ascad(a.file))
T = lambda x, dt=torch.float32: torch.tensor(x, dtype=dt, device=dev)
Xtr, ytr = T(d["X_train"]), T(d["y_train"], torch.long)
Xva, yva = T(d["X_val"]), T(d["y_val"], torch.long)
Xat = T(d["X_att"])

layers, c = [], 700
for _ in range(6):
    layers += [nn.Linear(c, 200), nn.ReLU()]; c = 200
model = nn.Sequential(*layers, nn.Linear(200, 256)).to(dev)
opt = torch.optim.RMSprop(model.parameters(), lr=a.lr)
lossf = nn.CrossEntropyLoss()

best_val, best_state = 1e9, None
t0 = time.time()
for ep in range(a.epochs):
    model.train()
    perm = torch.randperm(len(Xtr), device=dev)
    for i in range(0, len(Xtr), a.batch):
        idx = perm[i:i + a.batch]
        opt.zero_grad()
        lossf(model(Xtr[idx]), ytr[idx]).backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        vl = lossf(model(Xva), yva).item()
    if vl < best_val:                       # model selection on VALIDATION only
        best_val, best_state = vl, copy.deepcopy(model.state_dict())
    if ep % 10 == 0 or ep == a.epochs - 1:
        print(f"epoch {ep:3d}  val_loss {vl:.4f}  best {best_val:.4f}  ({time.time()-t0:.0f}s)")
train_s = time.time() - t0

model.load_state_dict(best_state); model.eval()
with torch.no_grad():
    logp = torch.log_softmax(model(Xat), 1).cpu().numpy()

ge = ge_curve(logp, d["pt_att"], d["key_byte"], n_perm=100, seed=0)
n0 = traces_to_ge0(ge)
print(f"\nGE after 100 traces: {ge[99]:.1f} | 1000 traces: {ge[999]:.1f} | 10000 traces: {ge[-1]:.1f}")
print(f"traces to GE=0: {n0}")

name = f"mlp_desync{a.desync}_seed{a.seed}"
save_run(a.out, name, logp, vars(a), train_s)
np.save(f"{a.out}/{name}_ge.npy", ge)

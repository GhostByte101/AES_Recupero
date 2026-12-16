"""Second-order CPA (Fatima).

Idea: the secret value is masked, so no single sample correlates with it. But the mask leaks at one time point
and the masked value leaks at another. Multiplying the two (after centering) gives a combined value that does
correlate with the Hamming weight of SBOX[plaintext XOR key guess]. We correlate it with that hypothesis for
all 256 key guesses and follow the rank of the TRUE key as attack traces accumulate (averaged over 100 random
trace orderings, like ge_curve). Rank 0 = key found.

Pair of samples (t_mask, t_masked_value):
  default   : the SNR peaks from snr_analysis.py (use the desync0 SNR file for every data file)
  --search  : for shifted files. Search a window around those peaks (peak - desync .. peak) on the TRAINING traces for the pair
              whose product correlates best with HW(S-box output) (the profiling phase knows the key), then attack with that pair.

Saves <out>/cpa2_desync<D>_seed0[_search]_ge.npy and _meta.json. (No _logp.npy: CPA gives scores, not probabilities.)

Usage (from the src folder):
  python cpa2.py --file ..\\data\\ASCAD.h5 --desync 0 --snr ..\\results\\snr_desync0.npz --out ..\\runs
  python cpa2.py --file ..\\data\\ASCAD_desync50.h5 --desync 50 --snr ..\\results\\snr_desync0.npz --out ..\\runs
  python cpa2.py --file ..\\data\\ASCAD_desync50.h5 --desync 50 --snr ..\\results\\snr_desync0.npz --out ..\\runs --search
(same for desync100)
"""
import argparse, json, os, platform, time
import numpy as np
from utils import load_ascad, standardize, SBOX, git_hash
from ge import traces_to_ge0

p = argparse.ArgumentParser()
p.add_argument("--file", required=True)
p.add_argument("--desync", type=int, required=True)
p.add_argument("--snr", required=True)
p.add_argument("--out", default="runs")
p.add_argument("--search", action="store_true")
p.add_argument("--stride", type=int, default=2, help="--search: test every stride-th sample of each window")
p.add_argument("--n_perm", type=int, default=100)
a = p.parse_args()

S = np.load(a.snr)
peak_mv, peak_mask = int(S["snr_masked_value"].argmax()), int(S["snr_mask"].argmax())
d = standardize(load_ascad(a.file))          # per-sample centering with TRAINING mean/std
Xtr, ytr, Xat, pt, key = d["X_train"], d["y_train"], d["X_att"], d["pt_att"], d["key_byte"]
HW = np.array([bin(i).count("1") for i in range(256)], dtype=np.float32)
T = Xtr.shape[1]


def corr_with(Z, h):
    Zc = Z - Z.mean(0)
    hc = h - h.mean()
    return (Zc.T @ hc) / (np.sqrt((Zc ** 2).sum(0) * (hc ** 2).sum()) + 1e-12)


hw_y = HW[ytr]                                # HW of the true S-box output on training traces (profiling knows the key)
if a.search:
    c1 = np.arange(max(0, peak_mask - a.desync), min(T, peak_mask + 1))[::a.stride]
    c2 = np.arange(max(0, peak_mv - a.desync), min(T, peak_mv + 1))[::a.stride]
    best = (0.0, peak_mask, peak_mv)
    for t1 in c1:
        r = corr_with(Xtr[:, [t1]] * Xtr[:, c2], hw_y)
        j = int(np.abs(r).argmax())
        if abs(r[j]) > abs(best[0]):
            best = (float(r[j]), int(t1), int(c2[j]))
    _, t1, t2 = best
    print(f"search over {len(c1)}x{len(c2)} pairs on training traces: best pair (mask @{t1}, masked value @{t2})")
else:
    t1, t2 = peak_mask, peak_mv
rho = float(corr_with((Xtr[:, t1] * Xtr[:, t2])[:, None], hw_y)[0])
sign = 1.0 if rho >= 0 else -1.0
print(f"file {a.file} | desync {a.desync} | pair (mask @{t1}, masked value @{t2}) | training correlation with HW(S-box out) = {rho:+.4f}")

t0 = time.time()
z = (Xat[:, t1] * Xat[:, t2]).astype(np.float64)
H = HW[SBOX[pt[:, None] ^ np.arange(256)[None, :]]].astype(np.float64)        # (N,256) hypotheses
N = len(z)
n = np.arange(1, N + 1)[:, None].astype(np.float64)
rng = np.random.default_rng(0)
ge = np.zeros(N)
for _ in range(a.n_perm):
    o = rng.permutation(N)
    zz, HH = z[o][:, None], H[o]
    Sx, Sxx = np.cumsum(zz, 0), np.cumsum(zz ** 2, 0)
    Sy, Syy, Sxy = np.cumsum(HH, 0), np.cumsum(HH ** 2, 0), np.cumsum(zz * HH, 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        c = (n * Sxy - Sx * Sy) / np.sqrt((n * Sxx - Sx ** 2) * (n * Syy - Sy ** 2))
    sc = np.nan_to_num(sign * c)
    rank = (sc > sc[:, [key]]).sum(1).astype(np.float64)
    rank[0] = 127.5                                                            # one trace: no information
    ge += rank
ge /= a.n_perm
n0 = traces_to_ge0(ge)
print(f"cpa2_desync{a.desync}{'_search' if a.search else ''}: GE @100 traces {ge[99]:.1f} | @1000 {ge[999]:.1f} | @10000 {ge[-1]:.1f} | traces to GE=0: {n0}")

name = f"cpa2_desync{a.desync}_seed0{'_search' if a.search else ''}"
os.makedirs(a.out, exist_ok=True)
np.save(os.path.join(a.out, f"{name}_ge.npy"), ge)
with open(os.path.join(a.out, f"{name}_meta.json"), "w") as fh:
    json.dump(dict(config=dict(model="cpa2", desync=a.desync, search=a.search, mask_sample=t1, masked_value_sample=t2,
                               train_corr=rho, sign=sign, snr_file=os.path.basename(a.snr), n_perm=a.n_perm),
                   seconds=time.time() - t0, git=git_hash(), machine=platform.node(),
                   timestamp=time.strftime("%Y-%m-%d %H:%M:%S")), fh, indent=2)
print(f"saved {name} in {a.out}")
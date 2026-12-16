"""SNR analysis for the classical attacks.

SNR(t) = variance over classes of the class-mean trace / average over classes of the class variance.
A high SNR at time sample t means the power at t depends on the chosen class value (= it leaks).

What it does (uses TRAINING traces only, never the attack set):
  1. SNR of the plain S-box output label (unmasked). Masking should make this flat (no peak).
  2. For every entry j of the 16-byte masks array: SNR of the mask masks[:, j] and SNR of the
     masked value label XOR masks[:, j]. The entry that applies to key byte 2 shows a clear peak
     in BOTH. The script picks it (you can force one with --mask_index).
  3. Prints the points of interest (highest-SNR samples) for the masked value and for the mask,
     saves them to <out>/snr_desync<D>.npz and saves a plot <out>/snr_desync<D>.png.

Usage (from the src folder):
  python snr_analysis.py --file ..\\data\\ASCAD.h5 --desync 0 --out ..\\results
  python snr_analysis.py --file ..\\data\\ASCAD_desync50.h5 --desync 50 --out ..\\results
  python snr_analysis.py --file ..\\data\\ASCAD_desync100.h5 --desync 100 --out ..\\results
"""
import argparse, os
import numpy as np
from utils import load_ascad

p = argparse.ArgumentParser()
p.add_argument("--file", required=True)
p.add_argument("--desync", type=int, required=True)
p.add_argument("--out", default="results")
p.add_argument("--n_poi", type=int, default=20, help="how many points of interest to keep")
p.add_argument("--min_dist", type=int, default=3, help="minimum gap (samples) between points of interest")
p.add_argument("--mask_index", type=int, default=None, help="force this entry of the masks array")
p.add_argument("--no_plot", action="store_true")
a = p.parse_args()


def snr(X, labels, n_classes=256, chunk=5000):
    """Per-sample SNR of traces X (N x T) grouped by integer labels in 0..n_classes-1."""
    N, T = X.shape
    sums = np.zeros((n_classes, T))
    sq = np.zeros((n_classes, T))
    cnt = np.bincount(labels, minlength=n_classes).astype(np.float64)
    for i in range(0, N, chunk):
        xb = X[i:i + chunk].astype(np.float64)
        lb = labels[i:i + chunk]
        oh = np.zeros((n_classes, len(lb)))
        oh[lb, np.arange(len(lb))] = 1.0
        sums += oh @ xb
        sq += oh @ (xb * xb)
    ok = cnt > 1
    mean_c = sums[ok] / cnt[ok, None]
    var_c = sq[ok] / cnt[ok, None] - mean_c ** 2
    return mean_c.var(axis=0) / (var_c.mean(axis=0) + 1e-12)


def pick_poi(s, n, min_dist):
    """Highest-SNR samples, at least min_dist apart."""
    chosen = []
    for t in np.argsort(s)[::-1]:
        if all(abs(int(t) - c) >= min_dist for c in chosen):
            chosen.append(int(t))
        if len(chosen) == n:
            break
    return chosen


d = load_ascad(a.file)
X, y, M = d["X_train"], d["y_train"], d["masks_train"].astype(np.int64)
print(f"file {a.file} | desync {a.desync} | training traces {X.shape} | masks array {M.shape} | key byte {d['key_byte']}")

s_y = snr(X, y)
print(f"\nSNR of the UNMASKED S-box output: peak {s_y.max():.4f} at sample {s_y.argmax()} "
      f"(masking should keep this low)")

print("\nScanning every entry j of the masks array (peak SNR value and sample):")
print(" j | mask peak  @sample | masked-value peak  @sample")
rows = []
for j in range(M.shape[1]):
    s_m = snr(X, M[:, j])
    s_v = snr(X, y ^ M[:, j])
    rows.append((j, s_m.max(), int(s_m.argmax()), s_v.max(), int(s_v.argmax())))
best = max(rows, key=lambda r: r[1] + r[3])[0] if a.mask_index is None else a.mask_index
for j, pm, tm, pv, tv in rows:
    print(f"{j:2d} | {pm:9.4f}  @{tm:4d}   | {pv:9.4f}  @{tv:4d}" + ("   <== chosen" if j == best else ""))
others = sorted(r[1] + r[3] for r in rows if r[0] != best)
r_best = rows[best]
print(f"\nChosen mask index: {best}"
      + ("" if a.mask_index is not None else
         f"  (its mask+masked-value peaks sum to {r_best[1] + r_best[3]:.3f}; "
         f"next best entry {others[-1]:.3f}. A clear gap means the choice is trustworthy)"))

s_mask = snr(X, M[:, best])
s_mv = snr(X, y ^ M[:, best])
poi_mv = pick_poi(s_mv, a.n_poi, a.min_dist)
poi_mask = pick_poi(s_mask, a.n_poi, a.min_dist)
print(f"\nPoints of interest, masked value (highest SNR first):\n  {poi_mv}")
print(f"Points of interest, mask:\n  {poi_mask}")

os.makedirs(a.out, exist_ok=True)
base = os.path.join(a.out, f"snr_desync{a.desync}")
np.savez(base + ".npz", snr_unmasked=s_y, snr_masked_value=s_mv, snr_mask=s_mask,
         mask_index=best, poi_masked_value=np.array(poi_mv), poi_mask=np.array(poi_mask))
print(f"\nsaved {base}.npz")

if not a.no_plot:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
    for axi, s, title in zip(ax, (s_y, s_mv, s_mask),
                             ("S-box output, UNMASKED (should stay flat)",
                              f"masked value (S-box output XOR masks[{best}])",
                              f"the mask masks[{best}]")):
        axi.plot(s, lw=0.8)
        axi.set_title(title, fontsize=9)
        axi.set_ylabel("SNR")
    ax[-1].set_xlabel("time sample")
    fig.suptitle(f"SNR, ASCAD desync{a.desync} (training traces)")
    fig.tight_layout()
    fig.savefig(base + ".png", dpi=130)
    print(f"saved {base}.png")
"""Classical template attacks (Fatima): plain template attack and extended (mask + masked value) template attack.

Both output a 10000 x 256 log-probability array over the S-box output classes for the attack traces,
saved with save_run (same format as the neural models) and scored with ge_curve.
Training uses the 45,000 TRAINING traces only (never the attack set). Needs the SNR file from snr_analysis.py.

PLAIN template attack: features = the K highest-SNR samples (from the masked-value and mask SNR curves),
  reduced with PCA (k = 10 and 50 by default), then one Gaussian per S-box output class (QDA).
  Expected to do badly on masked traces: that is a valid baseline result, not a bug.
EXTENDED template attack: two Gaussian templates with a pooled covariance, one for the masked value
  (S-box output XOR mask, at the masked-value points of interest) and one for the mask (at the mask
  points). For each S-box output class s:  P(trace | s) = sum over r of P(masked-value points | s XOR r) * P(mask points | r)
  with a uniform prior over r. Normalised to log-probabilities over the 256 classes.

Desync files: the SNR peaks disappear because every trace is shifted differently, so use the desync0 SNR file
for the peak positions. Two modes:
  default      : use the desync0 points of interest as they are (expected to fail on shifted traces)
  --window     : "widen the points of interest": use every sample from (peak - desync) to peak, and compress it with PCA.
                 (the desync files are the desync0 recordings shifted EARLIER by 0..desync-1 samples)

Usage (from the src folder):
  python template_attack.py --file ..\\data\\ASCAD.h5 --desync 0 --snr ..\\results\\snr_desync0.npz
  python template_attack.py --file ..\\data\\ASCAD_desync50.h5 --desync 50 --snr ..\\results\\snr_desync0.npz
  python template_attack.py --file ..\\data\\ASCAD_desync50.h5 --desync 50 --snr ..\\results\\snr_desync0.npz --window
(same for desync100)
"""
import argparse, os, time
import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.special import logsumexp
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from utils import load_ascad, standardize, save_run
from ge import ge_curve, traces_to_ge0

p = argparse.ArgumentParser()
p.add_argument("--file", required=True)
p.add_argument("--desync", type=int, required=True)
p.add_argument("--snr", required=True, help="npz saved by snr_analysis.py (use the desync0 one for every file)")
p.add_argument("--out", default="runs")
p.add_argument("--only", choices=["plain", "ext", "both"], default="both")
p.add_argument("--plain_k", type=int, nargs="+", default=[10, 50], help="PCA components for the plain template")
p.add_argument("--n_top", type=int, default=100, help="plain template: how many highest-SNR samples feed the PCA")
p.add_argument("--n_poi", type=int, default=10, help="extended template: points of interest per template")
p.add_argument("--ext_k", type=int, default=10, help="extended template, --window mode: PCA components per template")
p.add_argument("--reg", type=float, default=0.1, help="QDA regularisation (plain template)")
p.add_argument("--window", action="store_true", help="use shift windows instead of fixed points (for desync files)")
a = p.parse_args()

S = np.load(a.snr)
snr_mv, snr_mask, mask_idx = S["snr_masked_value"], S["snr_mask"], int(S["mask_index"])
poi_mv, poi_mask = S["poi_masked_value"][:a.n_poi], S["poi_mask"][:a.n_poi]
peak_mv, peak_mask = int(snr_mv.argmax()), int(snr_mask.argmax())
print(f"file {a.file} | desync {a.desync} | mask index {mask_idx} | SNR peaks: masked value @{peak_mv}, mask @{peak_mask}"
      f" | mode {'window' if a.window else 'fixed points'}")

d = standardize(load_ascad(a.file))
Xtr, ytr = d["X_train"], d["y_train"]
r_tr = d["masks_train"][:, mask_idx].astype(np.int64)
Xat = d["X_att"]
tag = "_win" if a.window else ""
T = Xtr.shape[1]


def window_cols(peak):
    return np.arange(max(0, peak - a.desync), min(T, peak + 1))


def finish(name, logp, cfg, secs):
    logp = np.maximum(logp.astype(np.float32), -1e4)          # keep GE sums finite
    ge = ge_curve(logp, d["pt_att"], d["key_byte"], n_perm=100, seed=0)
    n0 = traces_to_ge0(ge)
    print(f"{name}: GE @100 traces {ge[99]:.1f} | @1000 {ge[999]:.1f} | @10000 {ge[-1]:.1f} | traces to GE=0: {n0}")
    save_run(a.out, name, logp, cfg, secs)
    np.save(os.path.join(a.out, f"{name}_ge.npy"), ge)
    print(f"saved {name} in {a.out}")


# ---------------- plain template attack: top-SNR samples -> PCA -> QDA ----------------
if a.only in ("plain", "both"):
    score = np.maximum(snr_mv, snr_mask)
    cols = np.unique(np.concatenate([window_cols(peak_mv), window_cols(peak_mask)])) if a.window \
        else np.sort(np.argsort(score)[::-1][:a.n_top])
    for k in a.plain_k:
        t0 = time.time()
        k_ = min(k, len(cols))
        pca = PCA(k_, random_state=0).fit(Xtr[:, cols])
        qda = QuadraticDiscriminantAnalysis(reg_param=a.reg).fit(pca.transform(Xtr[:, cols]), ytr)
        lp = qda.predict_log_proba(pca.transform(Xat[:, cols]))
        full = np.full((len(lp), 256), -1e4)
        full[:, qda.classes_] = lp
        finish(f"template_desync{a.desync}_seed0_pca{k}{tag}", full,
               dict(model="template", desync=a.desync, pca=k, n_samples=int(len(cols)), reg=a.reg,
                    window=a.window, mask_index=mask_idx, snr_file=os.path.basename(a.snr)), time.time() - t0)


# ---------------- extended template attack ----------------
def gaussian_template(Ftr, labels):
    """Pooled-covariance Gaussian templates. Returns a function: features -> (N,256) log-likelihood (up to a constant)."""
    n = Ftr.shape[1]
    mu = np.zeros((256, n))
    for c in range(256):
        mu[c] = Ftr[labels == c].mean(0)
    res = Ftr - mu[labels]
    cov = res.T @ res / (len(Ftr) - 256) + 1e-6 * np.eye(n)
    L = cholesky(cov, lower=True)
    nu = solve_triangular(L, mu.T, lower=True).T                     # whitened class means (256, n)

    def loglik(F):
        z = solve_triangular(L, F.T, lower=True).T                    # whitened traces (N, n)
        d2 = (z ** 2).sum(1)[:, None] - 2 * z @ nu.T + (nu ** 2).sum(1)[None, :]
        return -0.5 * d2
    return loglik


if a.only in ("ext", "both"):
    t0 = time.time()
    if a.window:
        cv, cm = window_cols(peak_mv), window_cols(peak_mask)
        pv = PCA(min(a.ext_k, len(cv)), random_state=0).fit(Xtr[:, cv])
        pm = PCA(min(a.ext_k, len(cm)), random_state=0).fit(Xtr[:, cm])
        fv = lambda X: pv.transform(X[:, cv])
        fm = lambda X: pm.transform(X[:, cm])
    else:
        fv = lambda X: X[:, poi_mv]
        fm = lambda X: X[:, poi_mask]
    LLv = gaussian_template(fv(Xtr), ytr ^ r_tr)(fv(Xat))               # P(masked-value points | masked value m)
    LLm = gaussian_template(fm(Xtr), r_tr)(fm(Xat))                     # P(mask points | mask r)
    idx = np.arange(256)[:, None] ^ np.arange(256)[None, :]             # idx[s, r] = s XOR r
    out = np.zeros((len(Xat), 256))
    for i in range(0, len(Xat), 200):
        A = LLv[i:i + 200][:, idx] + LLm[i:i + 200][:, None, :]         # (chunk, s, r)
        out[i:i + 200] = logsumexp(A, axis=2)
    out -= logsumexp(out, axis=1, keepdims=True)                        # normalise over the 256 classes
    finish(f"template_ext_desync{a.desync}_seed0{tag}", out,
           dict(model="template_ext", desync=a.desync, n_poi=a.n_poi, window=a.window, ext_k=a.ext_k,
                mask_index=mask_idx, snr_file=os.path.basename(a.snr)), time.time() - t0)
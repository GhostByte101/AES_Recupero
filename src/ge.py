"""Guessing entropy (mean rank of the true key byte) vs number of attack traces.

logp : (N, 256) log-probabilities over the 256 S-box output classes, one row per attack trace
pt   : (N,) plaintext byte (byte 2)
Run `python ge.py` to execute the self-test (no data needed)."""
import numpy as np
from utils import SBOX


def key_scores(logp, pt):
    """(N,256) matrix: entry [i,k] = log-prob that trace i assigns to key guess k,
    i.e. logp[i, SBOX[pt[i] ^ k]]."""
    N = len(pt)
    idx = SBOX[pt[:, None].astype(np.uint8) ^ np.arange(256, dtype=np.uint8)[None, :]]
    return logp[np.arange(N)[:, None], idx].astype(np.float64)


def ge_curve(logp, pt, true_key, n_perm=100, seed=0):
    """Mean rank of true key after 1..N traces, averaged over n_perm random trace orderings.
    Rank 0 = key is the top candidate. Returns array of length N."""
    L = key_scores(logp, pt)
    rng = np.random.default_rng(seed)
    out = np.zeros(len(L))
    for _ in range(n_perm):
        S = np.cumsum(L[rng.permutation(len(L))], axis=0)
        out += (S > S[:, [true_key]]).sum(1)
    return out / n_perm


def traces_to_ge0(ge, tol=1e-9):
    """Smallest n such that GE stays 0 for every n' >= n. None if never reached."""
    nonzero = np.where(ge > tol)[0]
    if len(nonzero) == 0:
        return 1
    last = nonzero[-1]
    return int(last + 2) if last + 1 < len(ge) else None  # +1 for 0-index, +1 for next trace


def ranked_candidates(logp, pt, n=None, top=5):
    """For the demo: top-k key-byte candidates using the first n traces."""
    L = key_scores(logp[:n], pt[:n]).sum(0)
    order = np.argsort(-L)
    return order[:top], L[order[:top]]


if __name__ == "__main__":
    # Self-test on synthetic data: the true class gets a small log-prob boost.
    rng = np.random.default_rng(1)
    N, key = 3000, 0x4D
    pt = rng.integers(0, 256, N).astype(np.uint8)
    true_cls = SBOX[pt ^ key]

    # (a) no information -> GE should hover around 127.5
    # (the final rank of ONE random model is a single uniform draw, so average many models)
    finals = []
    for _ in range(60):
        lp = np.log(rng.dirichlet(np.ones(256), 300))
        finals.append(ge_curve(lp, pt[:300], key, n_perm=1)[-1])
    print(f"[random models] mean final GE = {np.mean(finals):.1f} (expect ~127)")
    assert 100 < np.mean(finals) < 155

    # (b) weak boost on true class -> GE must fall to 0
    logits = rng.normal(0, 1, (N, 256))
    logits[np.arange(N), true_cls] += 1.5
    logp = logits - np.log(np.exp(logits).sum(1, keepdims=True))
    ge = ge_curve(logp, pt, key, n_perm=20)
    n0 = traces_to_ge0(ge)
    print(f"[boosted model] GE after 1 trace = {ge[0]:.1f}, traces to GE=0: {n0}")
    assert ge[-1] == 0 and ge[0] > ge[-1]

    # (c) monotone-ish decrease and ranking helper
    top, _ = ranked_candidates(logp, pt, n=200)
    print(f"[ranking] top-5 candidates with 200 traces: {[hex(int(t)) for t in top]} (true {hex(key)})")
    assert top[0] == key
    print("GE self-test PASSED")

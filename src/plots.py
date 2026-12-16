"""Plots (Maheen). Run from the repo root after the runs finish:
  python src/plots.py                               # uses runs/ -> results/
  python src/plots.py --runs runs other_laptop/runs
Makes: ge_desync{0,50,100}.png (mean +/- std over seeds), seeds_desync*.png (every seed),
traces_to_ge0.png (recovered seeds only, labelled k/n)."""
import argparse, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from aggregate import load_runs, group_runs, label

p = argparse.ArgumentParser()
p.add_argument("--runs", nargs="+", default=["runs"])
p.add_argument("--out", default="results")
p.add_argument("--include_tuning", action="store_true")
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)

runs = load_runs(a.runs, a.include_tuning)
if not runs:
    sys.exit("no finished runs found")
groups = group_runs(runs)
labels = sorted({label(m, t) for (m, t, d) in groups})
cmap = plt.get_cmap("tab10")
color = {lb: cmap(i % 10) for i, lb in enumerate(labels)}

for d in sorted({d for (_, _, d) in groups}):
    fig1, ax1 = plt.subplots(figsize=(7, 4.5))
    fig2, ax2 = plt.subplots(figsize=(7, 4.5))
    for (m, t, dd), rs in groups.items():
        if dd != d:
            continue
        lb = label(m, t)
        n = min(len(r["ge"]) for r in rs)
        G = np.stack([r["ge"][:n] for r in rs])
        x = np.arange(1, n + 1)
        mean, std = G.mean(0), G.std(0)
        ax1.plot(x, mean, color=color[lb], label=f"{lb} (n={len(rs)})")
        ax1.fill_between(x, np.maximum(mean - std, 0), mean + std, color=color[lb], alpha=0.2)
        for i, g in enumerate(G):
            ax2.plot(x, g, color=color[lb], alpha=0.6, lw=0.9, label=lb if i == 0 else None)
    for ax, fig, fn, title in ((ax1, fig1, f"ge_desync{d}.png", f"Guessing entropy, desync{d} (mean ± std over seeds)"),
                               (ax2, fig2, f"seeds_desync{d}.png", f"Guessing entropy, desync{d} (each seed)")):
        ax.set_xscale("log"); ax.set_xlabel("number of attack traces"); ax.set_ylabel("mean rank of true key")
        ax.set_ylim(-3, 256); ax.axhline(0, color="k", lw=0.5); ax.set_title(title)
        ax.grid(alpha=0.3); ax.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(os.path.join(a.out, fn), dpi=150); plt.close(fig)

# traces-to-GE0 bar chart: recovered seeds only, annotated with recovered/total
keys = list(groups.keys())
fig, ax = plt.subplots(figsize=(max(7, 0.9 * len(keys) + 2), 4.5))
for i, (m, t, d) in enumerate(keys):
    rs = groups[(m, t, d)]
    rec = [r["n0"] for r in rs if r["n0"] is not None]
    h = np.mean(rec) if rec else 0
    e = np.std(rec) if len(rec) > 1 else 0
    ax.bar(i, h, yerr=e, color=color[label(m, t)], capsize=3,
           hatch="//" if not rec else None, edgecolor="k" if not rec else None)
    ax.text(i, h + e, f"{len(rec)}/{len(rs)}", ha="center", va="bottom", fontsize=9)
ax.set_xticks(range(len(keys)))
ax.set_xticklabels([f"{label(m, t)}\ndesync{d}" for (m, t, d) in keys], rotation=45, ha="right", fontsize=8)
ax.set_ylabel("traces to GE=0 (recovered seeds)"); ax.set_title("Traces needed to recover the key (k/n seeds recovered)")
ax.grid(axis="y", alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(a.out, "traces_to_ge0.png"), dpi=150); plt.close(fig)
print("saved plots to", a.out)

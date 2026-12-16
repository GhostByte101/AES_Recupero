"""Collects the classical-attack results (plain template, extended template, second-order CPA) into one table.
Reads every <name>_ge.npy for those attacks in the runs folder; writes results/classical_results.csv and prints a table.

Usage (from the src folder):
  python classical_table.py --runs ..\\runs --out ..\\results
"""
import argparse, csv, glob, os, re
import numpy as np
from ge import traces_to_ge0

p = argparse.ArgumentParser()
p.add_argument("--runs", default="runs")
p.add_argument("--out", default="results")
a = p.parse_args()

LABEL = {"template": "Plain template (PCA+QDA)", "template_ext": "Extended template", "cpa2": "Second-order CPA"}
rx = re.compile(r"^(template_ext|template|cpa2)_desync(\d+)_seed(\d+)(.*)_ge\.npy$")
rows = []
for f in sorted(glob.glob(os.path.join(a.runs, "*_ge.npy"))):
    m = rx.match(os.path.basename(f))
    if not m:
        continue
    kind, desync, seed, rest = m.group(1), int(m.group(2)), int(m.group(3)), m.group(4)
    ge = np.load(f)
    k = re.search(r"pca(\d+)", rest)
    how = "shift windows" if "win" in rest else ("window search" if "search" in rest else "fixed points")
    n0 = traces_to_ge0(ge)
    rows.append(dict(attack=LABEL[kind] + (f", {k.group(1)} components" if k else ""), desync=desync, mode=how,
                     ge_at_100=round(float(ge[99]), 1), ge_at_1000=round(float(ge[999]), 1),
                     ge_at_10000=round(float(ge[-1]), 1), traces_to_ge0=n0 if n0 is not None else "not recovered",
                     run=os.path.basename(f)[:-len("_ge.npy")]))
rows.sort(key=lambda r: (r["desync"], r["attack"], r["mode"]))
os.makedirs(a.out, exist_ok=True)
path = os.path.join(a.out, "classical_results.csv")
with open(path, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    w.writeheader(); w.writerows(rows)
print("| Desync | Attack | Mode | GE@100 | GE@1000 | GE@10000 | Traces to GE 0 |\n|---|---|---|---|---|---|---|")
for r in rows:
    print(f"| {r['desync']} | {r['attack']} | {r['mode']} | {r['ge_at_100']} | {r['ge_at_1000']} | {r['ge_at_10000']} | {r['traces_to_ge0']} |")
print(f"\nsaved {path}  ({len(rows)} runs)")
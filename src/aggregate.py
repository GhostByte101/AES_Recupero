"""Aggregate finished runs (Maheen).

Reads <name>_meta.json + <name>_ge.npy written by train.py, groups runs by (model, desync, tag),
and writes results/per_run.csv and results/summary.csv. Accepts several run folders, so you can
merge the runs/ folders copied from the three laptops.

Run from the repo root:
  python src/aggregate.py                                  # uses runs/ -> results/
  python src/aggregate.py --runs runs ../fatima/runs ../abdullah/runs
A run that never reaches GE=0 within the attack traces counts as NOT recovered."""
import argparse, csv, glob, json, os, re, sys
from collections import defaultdict
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ge import traces_to_ge0

IGNORE_CFG = {"seed", "file", "out", "data_dir", "save_ckpt"}   # may differ between laptops/runs


def run_seed(cfg, name):
    seed = cfg.get("seed")
    if seed is not None:
        return int(seed)
    match = re.search(r"(?:^|_)seed(\d+)(?:_|$)", name)
    return int(match.group(1)) if match else None


def run_tag(cfg):
    tag = cfg.get("tag", "") or ""
    model = cfg["model"]
    if model == "cpa2" and cfg.get("search"):
        tag += "_search"
    elif model == "template":
        if "pca" in cfg:
            tag += f"_pca{cfg['pca']}"
        if cfg.get("window"):
            tag += "_win"
    elif model == "template_ext" and cfg.get("window"):
        tag += "_win"
    return tag


def load_runs(run_dirs, include_tuning=False):
    runs, seen = [], {}
    for rd in run_dirs:
        for mp in sorted(glob.glob(os.path.join(rd, "*_meta.json"))):
            name = os.path.basename(mp)[: -len("_meta.json")]
            gp = os.path.join(rd, f"{name}_ge.npy")
            if not os.path.exists(gp):
                print(f"[skip] {name}: no _ge.npy"); continue
            meta = json.load(open(mp))
            cfg = meta["config"]
            seed = run_seed(cfg, name)
            if seed is not None and seed >= 100 and not include_tuning:
                continue                                   # seeds >= 100 are tuning runs
            if name in seen:
                print(f"[dup ] {name}: also in {seen[name]} -> keeping the first"); continue
            seen[name] = rd
            ge = np.load(gp)
            seconds = meta.get("train_seconds", meta.get("seconds"))
            runs.append(dict(name=name, cfg=cfg, meta=meta, ge=ge, dir=rd,
                             model=cfg["model"], desync=int(cfg["desync"]),
                             tag=run_tag(cfg), seed=seed,
                             runtime_min=None if seconds is None else float(seconds) / 60,
                             n0=traces_to_ge0(ge)))
    return runs


def group_runs(runs):
    g = defaultdict(list)
    for r in runs:
        g[(r["model"], r["tag"], r["desync"])].append(r)
    for k in g:
        g[k].sort(key=lambda r: (r["seed"] is None, r["seed"] if r["seed"] is not None else -1))
    return dict(sorted(g.items(), key=lambda kv: (kv[0][2], kv[0][0], kv[0][1])))


def label(model, tag):
    return f"{model}{tag}"


def check_consistency(groups):
    for (model, tag, d), rs in groups.items():
        gits = {r["meta"].get("git") for r in rs}
        if len(gits) > 1:
            print(f"[WARN] {label(model, tag)} desync{d}: runs from different git commits: {sorted(map(str, gits))}")
        cfgs = {json.dumps({k: v for k, v in r["cfg"].items() if k not in IGNORE_CFG}, sort_keys=True)
                for r in rs}
        if len(cfgs) > 1:
            print(f"[WARN] {label(model, tag)} desync{d}: settings differ between seeds (only the seed may differ)")


def fmt(x, nd=1):
    return "" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", default=["runs"])
    p.add_argument("--out", default="results")
    p.add_argument("--include_tuning", action="store_true", help="also include seeds >= 100")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)

    runs = load_runs(a.runs, a.include_tuning)
    if not runs:
        print("no finished runs found"); return
    groups = group_runs(runs)
    check_consistency(groups)

    with open(os.path.join(a.out, "per_run.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["name", "model", "tag", "desync", "seed", "epochs", "ge@100", "ge@1000", "ge@end",
                    "traces_to_ge0", "train_min", "git", "machine"])
        for r in runs:
            ge = r["ge"]
            w.writerow([r["name"], r["model"], r["tag"], r["desync"], r["seed"], r["cfg"].get("epochs"),
                        fmt(ge[99]), fmt(ge[999]) if len(ge) > 999 else "", fmt(ge[-1]),
                        "" if r["n0"] is None else r["n0"],
                        fmt(r["runtime_min"]), r["meta"].get("git"), r["meta"].get("machine")])

    rows = []
    for (model, tag, d), rs in groups.items():
        n = len(rs)
        rec = [r["n0"] for r in rs if r["n0"] is not None]
        ge100 = [r["ge"][99] for r in rs]
        ge1k = [r["ge"][999] for r in rs if len(r["ge"]) > 999]
        geN = [r["ge"][-1] for r in rs]
        mins = [r["runtime_min"] for r in rs if r["runtime_min"] is not None]
        rows.append(dict(model=label(model, tag), desync=d, runs=n, recovered=f"{len(rec)}/{n}",
                         t0_mean=np.mean(rec) if rec else None,
                         t0_std=np.std(rec) if len(rec) > 1 else None,
                         t0_median=np.median(rec) if rec else None,
                         ge100=(f"{np.mean(ge100):.1f} +/- {np.std(ge100):.1f}" if n > 1
                                else f"{ge100[0]:.1f} (single run)"),
                         ge1000=(f"{np.mean(ge1k):.1f} +/- {np.std(ge1k):.1f}" if len(ge1k) > 1
                                 else f"{ge1k[0]:.1f} (single run)" if ge1k else ""),
                         geend=(f"{np.mean(geN):.1f} +/- {np.std(geN):.1f}" if n > 1
                                else f"{geN[0]:.1f} (single run)"),
                         train_min=np.mean(mins) if mins else None))
    with open(os.path.join(a.out, "summary.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "desync", "runs", "recovered", "traces_to_ge0_mean(recovered only)", "std",
                    "median", "GE@100 mean+/-std", "GE@1000 mean+/-std", "GE@end mean+/-std", "train_min_mean"])
        for r in rows:
            w.writerow([r["model"], r["desync"], r["runs"], r["recovered"], fmt(r["t0_mean"], 0),
                        fmt(r["t0_std"], 0), fmt(r["t0_median"], 0), r["ge100"], r["ge1000"], r["geend"],
                        fmt(r["train_min"])])

    print(f"\n{len(runs)} runs in {len(groups)} groups -> {a.out}/per_run.csv, {a.out}/summary.csv\n")
    print(f"{'model':<26}{'desync':>7}{'runs':>6}{'recovered':>10}{'traces->GE0 (mean)':>20}{'GE@1000':>24}")
    for r in rows:
        if r["t0_mean"] is None:
            t0 = "-"
        elif r["t0_std"] is None:
            t0 = f"{r['t0_mean']:.0f} (single run)"
        else:
            t0 = f"{r['t0_mean']:.0f} +/- {r['t0_std']:.0f}"
        print(f"{r['model']:<26}{r['desync']:>7}{r['runs']:>6}{r['recovered']:>10}{t0:>20}{r['ge1000']:>24}")


if __name__ == "__main__":
    main()

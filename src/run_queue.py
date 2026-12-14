"""Job queue (Abdullah). Runs the grid ONE job at a time, seed-by-seed (seed 0 for every config first),
skips runs that already finished, and keeps going after a failure (logged to runs/failures.log).

Examples:
  python run_queue.py --desync 0 --dry_run                       # just list what would run
  python run_queue.py --desync 0 --seeds 0                       # desync0, seed 0 only (MLP, CNN, improved CNN)
  python run_queue.py --desync 0 --seeds 0 1 2 3 4               # full desync0 grid
  python run_queue.py --desync 50 --seeds 0 1 2 --ablations      # desync50 incl. ablations (seeds 0-2)
  python run_queue.py --desync 50 --seeds 0 1 --ablations_only --abl_seeds 2   # only the ablations
  python run_queue.py --desync 0 --only mlp --seeds 0 1 2 3 4    # only the MLP
Ablations are never run on desync0 (by design). Safe to stop with Ctrl+C and re-run: finished runs are skipped."""
import argparse, os, subprocess, sys, time

TRAIN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "train.py")   # works from any folder, e.g. src/

FILES = {0: "ASCAD.h5", 50: "ASCAD_desync50.h5", 100: "ASCAD_desync100.h5"}
MAIN = [("mlp", "", []), ("cnn", "", []), ("cnn_improved", "", [])]
# (the "no augmentation" ablation is simply the standard cnn, so it needs no extra runs)
ABLATIONS = [("cnn_improved", "_global", ["--pool", "global"]),        # augmentation +-10, global pooling
             ("cnn_improved", "_shift50", ["--max_shift", "50"])]       # augmentation +-50, flatten

p = argparse.ArgumentParser()
p.add_argument("--desync", type=int, nargs="+", required=True, choices=[0, 50, 100])
p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
p.add_argument("--only", nargs="+", choices=["mlp", "cnn", "cnn_improved"], default=None)
p.add_argument("--ablations", action="store_true", help="also run the ablations (never on desync0)")
p.add_argument("--ablations_only", action="store_true", help="run ONLY the ablations (never on desync0)")
p.add_argument("--abl_seeds", type=int, default=3, help="ablations use only the first N seeds given")
p.add_argument("--data_dir", default="data")
p.add_argument("--out", default="runs")
p.add_argument("--extra", nargs=argparse.REMAINDER, default=[],
               help="extra args passed to train.py, e.g. --extra --max_shift 25")
p.add_argument("--dry_run", action="store_true")
a = p.parse_args()

os.makedirs(a.out, exist_ok=True)
jobs = []
for si, seed in enumerate(a.seeds):                    # seed outermost -> partial runs still cover everything
    for d in a.desync:
        todo = [] if a.ablations_only else [j for j in MAIN if a.only is None or j[0] in a.only]
        if (a.ablations or a.ablations_only) and d != 0 and si < a.abl_seeds:
            todo += ABLATIONS
        for model, tag, extra in todo:
            jobs.append((model, d, seed, tag, extra))

done = failed = 0
t_all = time.time()
for n, (model, d, seed, tag, extra) in enumerate(jobs, 1):
    name = f"{model}_desync{d}_seed{seed}{tag}"
    if os.path.exists(os.path.join(a.out, f"{name}_meta.json")):
        print(f"[{n}/{len(jobs)}] SKIP (already done): {name}")
        continue
    cmd = [sys.executable, TRAIN, "--file", os.path.join(a.data_dir, FILES[d]), "--desync", str(d),
           "--model", model, "--seed", str(seed), "--tag", tag, "--out", a.out] + extra + a.extra
    print(f"[{n}/{len(jobs)}] RUN: {' '.join(cmd)}", flush=True)
    if a.dry_run:
        continue
    t0 = time.time()
    rc = subprocess.run(cmd).returncode
    if rc == 0:
        done += 1
        print(f"[{n}/{len(jobs)}] OK {name} in {(time.time()-t0)/60:.1f} min", flush=True)
    else:
        failed += 1
        with open(os.path.join(a.out, "failures.log"), "a") as fh:
            fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  rc={rc}  {name}\n")
        print(f"[{n}/{len(jobs)}] FAILED {name} (rc={rc}); logged, continuing", flush=True)

print(f"\nFinished: {done} ok, {failed} failed, total {(time.time()-t_all)/3600:.2f} h")

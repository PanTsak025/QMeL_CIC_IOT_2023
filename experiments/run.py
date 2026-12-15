"""
Run one experiment from a JSON config (experiments/configs/*.json).

A config lists tasks, qubit counts, training sizes, seeds (or an explicit "jobs" list), arms, classical comparators
and settings. Every
(task, qubits, size, seed) is one job; jobs run in parallel (--workers) and are RESUMABLE: a finished job is
recorded in metrics.csv and skipped on restart.

Outputs in results/<name>/:
    metrics.csv     one row per job x model (macro-F1, AUC, PR-AUC, operating points, seconds, ...)
    geometry.csv    one row per job x representation (purities, overlap, D_HS, trace distance, KTA, ...)
    lambda.json     the lambda chosen for A15 per (task, qubits, size) on validation with seed 0
    jobs/<id>.json  features used, timings, classes; params/<id>.npz trained encodings; scores/<id>.npz test scores
    settings.json   the full config and software versions

Usage (from the repository root):
    python experiments/run.py --config experiments/configs/pilot_timing.json --workers 1
    python experiments/run.py --config experiments/configs/E1.json --workers 8
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):   # one thread per worker
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import warnings  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402

import numpy as onp  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from qmelnids.arms import DEFAULTS, run_job, select_lambda  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)          # PennyLane / scikit-learn chatter in long runs
try:
    from sklearn.exceptions import ConvergenceWarning  # noqa: E402
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
except ImportError:
    pass


def job_id(task, q, n, seed):
    return f"{task}__q{q}__n{n}__s{seed}"


def _work(args):
    cfg, task, q, n, seed, lam = args
    prefix = os.path.join(cfg["task_dir"], task)
    t0 = time.time()
    try:
        res = run_job(prefix, q, n, seed, cfg["arms"], cfg.get("classical", []), cfg.get("settings", {}), lam)
        res["seconds_total"] = time.time() - t0
        return (task, q, n, seed), res, None
    except Exception:
        return (task, q, n, seed), None, traceback.format_exc()


def versions():
    import pennylane, sklearn
    return {"python": sys.version.split()[0], "numpy": onp.__version__, "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__, "pennylane": pennylane.__version__, "platform": platform.platform()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--results", default="results")
    ap.add_argument("--limit", type=int, default=0, help="run at most this many new jobs (0 = all)")
    a = ap.parse_args()
    cfg = json.load(open(a.config))
    out = os.path.join(a.results, cfg["name"])
    for d in ("jobs", "params", "scores"):
        os.makedirs(os.path.join(out, d), exist_ok=True)
    json.dump({"config": cfg, "defaults": DEFAULTS, "versions": versions()},
              open(os.path.join(out, "settings.json"), "w"), indent=2)
    settings = {**DEFAULTS, **cfg.get("settings", {})}

    mpath, gpath = os.path.join(out, "metrics.csv"), os.path.join(out, "geometry.csv")
    done = set(pd.read_csv(mpath)["job"]) if os.path.exists(mpath) else set()
    if "jobs" in cfg:     # explicit list of [task, qubits, n_train, seed] (e.g. the timing pilot)
        grid = [tuple(j) for j in cfg["jobs"]]
    else:
        grid = list(itertools.product(cfg["tasks"], cfg["qubits"], cfg["n_train"], cfg["seeds"]))
    todo = [g for g in grid if job_id(*g) not in done]
    n_done = len(grid) - len(todo)
    if a.limit:
        todo = todo[: a.limit]
    print(f"[{cfg['name']}] {len(grid)} jobs, {n_done} already done, {len(todo)} to run with {a.workers} worker(s)")

    # ---- lambda for A15: chosen once per (task, qubits, size) on seed 0 (PROTOCOL 6)
    lpath = os.path.join(out, "lambda.json")
    lambdas = json.load(open(lpath)) if os.path.exists(lpath) else {}
    fixed_lam = cfg.get("settings", {}).get("lambda")
    if "A15" in cfg["arms"] and fixed_lam is None:
        for task, q, n in sorted({(t, q, n) for t, q, n, _ in todo}):
            key = f"{task}__q{q}__n{n}"
            if key not in lambdas:
                t0 = time.time()
                lam, f1s = select_lambda(os.path.join(cfg["task_dir"], task), q, n, settings)
                lambdas[key] = {"lambda": lam, "val_macro_f1": {str(k): v for k, v in f1s.items()}}
                json.dump(lambdas, open(lpath, "w"), indent=2)
                print(f"  lambda {key}: {lam} (validation F1 {f1s}, {time.time() - t0:.0f}s)")

    def lam_for(task, q, n):
        if "A15" not in cfg["arms"]:
            return None
        return fixed_lam if fixed_lam is not None else lambdas[f"{task}__q{q}__n{n}"]["lambda"]

    jobs = [(cfg, t, q, n, s, lam_for(t, q, n)) for t, q, n, s in todo]
    t_start = time.time()

    def save(key, res, err):
        task, q, n, seed = key
        jid = job_id(*key)
        if err:
            with open(os.path.join(out, "errors.log"), "a") as fh:
                fh.write(f"=== {jid}\n{err}\n")
            print(f"  [error] {jid} (see errors.log)")
            return
        base = {"job": jid, "task": task, "qubits": q, "n_train": n, "seed": seed}
        onp.savez_compressed(os.path.join(out, "params", jid + ".npz"), **res["params"])
        onp.savez_compressed(os.path.join(out, "scores", jid + ".npz"), **res["scores"])
        json.dump({**res["meta"], "seconds_total": res["seconds_total"]},
                  open(os.path.join(out, "jobs", jid + ".json"), "w"), indent=2)
        g = pd.DataFrame([{**base, **r} for r in res["geometry"]])
        g.to_csv(gpath, mode="a", header=not os.path.exists(gpath), index=False)
        m = pd.DataFrame([{**base, **r} for r in res["rows"]])
        if os.path.exists(mpath):       # rows may add columns (e.g. multiclass recalls): rewrite in full
            m = pd.concat([pd.read_csv(mpath), m], ignore_index=True)
        m.to_csv(mpath, index=False)
        print(f"  done {jid} ({res['seconds_total']:.0f}s; elapsed {time.time() - t_start:.0f}s)")

    if a.workers <= 1:
        for j in jobs:
            save(*_work(j))
    else:
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            futs = [ex.submit(_work, j) for j in jobs]
            for f in as_completed(futs):
                save(*f.result())
    print(f"[{cfg['name']}] finished; results in {out}")


if __name__ == "__main__":
    main()

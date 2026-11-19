"""Run the two formal experiments with parallel data generation and CUDA folds."""

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CASES = {
    "ieee14": {
        "files": ("pglib_opf_case14_ieee__api.m",),
        "backgrounds": 40,
        "pairs": 0,
        "workers": 12,
        "batch_size": 256,
    },
    "ieee118": {
        "files": ("pglib_opf_case118_ieee.m", "pglib_opf_case118_ieee__api.m"),
        "backgrounds": 48,
        "pairs": 360,
        "workers": 48,
        "batch_size": 128,
    },
}


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def save_status(root, status):
    status["updated_at"] = utc_now()
    tmp = root / "status.tmp"
    tmp.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    tmp.replace(root / "status.json")


def start(log_path, script, args, env):
    command = [sys.executable, "-u", str(ROOT / script), *map(str, args)]
    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"\n[{utc_now()}] {shlex.join(command)}\n")
        log.flush()
        return subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--training-slots", type=int, default=3)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", PYTHONUNBUFFERED="1")
    status = {
        "orchestrator_pid": os.getpid(),
        "started_at": utc_now(),
        "state": "running",
        "cases": {},
    }
    jobs = {}
    for name, settings in CASES.items():
        case_dir = out / name
        case_dir.mkdir(exist_ok=True)
        dataset = case_dir / "data.npz"
        stages = {
            "data": None, "training": "queued",
            "folds": [{"state": "queued"} for _ in range(5)],
        }
        status["cases"][name] = stages
        if dataset.exists() and dataset.with_suffix(".audit.json").exists():
            stages["data"] = "completed"
            continue
        case_args = [
            item for case in settings["files"] for item in ("--case", ROOT / "cases" / case)
        ]
        job = start(case_dir / "generation.log", "data.py", [
            *case_args, "--out", dataset, "--backgrounds", settings["backgrounds"],
            "--pairs", settings["pairs"], "--variants", 2, "--demands", "10,30,60",
            "--seed", 13, "--workers", settings["workers"],
        ], env)
        jobs[name] = job
        stages["data"] = "running"
        stages["data_pid"] = job.pid
    save_status(out, status)

    training = {}
    while jobs or training or any(
        row["training"] == "queued" for row in status["cases"].values()
    ):
        for name, job in list(jobs.items()):
            if (code := job.poll()) is not None:
                row = status["cases"][name]
                row["data"] = "completed" if code == 0 else "failed"
                row["data_exit"] = code
                if code != 0:
                    row["training"] = "blocked"
                del jobs[name]
                save_status(out, status)
        for key, job in list(training.items()):
            name, fold = key
            if (code := job.poll()) is not None:
                row = status["cases"][name]
                row["folds"][fold].update(state="completed" if code == 0 else "failed", exit=code)
                del training[key]
                if all(item["state"] in {"completed", "failed"} for item in row["folds"]):
                    row["training"] = (
                        "completed" if all(item["state"] == "completed" for item in row["folds"])
                        else "failed"
                    )
                save_status(out, status)
        for name, row in status["cases"].items():
            if row["data"] != "completed":
                continue
            for fold, fold_status in enumerate(row["folds"]):
                if len(training) >= args.training_slots:
                    break
                if fold_status["state"] == "queued":
                    case_dir = out / name
                    job = start(case_dir / f"train_fold_{fold}.log", "models.py", [
                        "--data", case_dir / "data.npz", "--out", case_dir / "predictions",
                        "--device", args.device, "--folds", 5, "--fold", fold, "--epochs", 40,
                        "--batch-size", CASES[name]["batch_size"], "--threads", 4,
                        "--seed", 13, "--models", "mlp", "gine", "gps", "rewired_gps",
                    ], env)
                    row["training"] = "running"
                    fold_status.update(state="running", pid=job.pid)
                    training[name, fold] = job
                    save_status(out, status)
        if jobs or training:
            time.sleep(5)

    ready = [name for name, row in status["cases"].items() if row["training"] == "completed"]
    if ready:
        report_args = [
            item for name in ready
            for item in ("--case", name, out / name / "predictions", out / name / "data.audit.json")
        ]
        status["report"] = "running"
        save_status(out, status)
        code = start(out / "report.log", "evaluation/report.py", [*report_args, "--out", out / "report"], env).wait()
        status["report"] = "completed" if code == 0 else "failed"
        status["report_exit"] = code
    status["state"] = (
        "completed" if len(ready) == len(CASES) and status["report"] == "completed" else "failed"
    )
    save_status(out, status)
    return 0 if status["state"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())

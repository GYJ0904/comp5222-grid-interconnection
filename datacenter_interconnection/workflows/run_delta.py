"""Train and report the direct 118-bus transmission-path effect experiment."""

import argparse
import os
import time
from pathlib import Path

from run_main import save_status, start, utc_now


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--flow-reference", type=Path, help="Original path-model prediction directory for the flow experiment.")
    args = parser.parse_args()
    source = args.source.resolve()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    predictions = out / "predictions"
    reference = args.flow_reference.resolve() if args.flow_reference else None
    design = reference if reference is not None else source / "predictions"
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OMP_NUM_THREADS="1", PYTHONUNBUFFERED="1", MPLBACKEND="Agg")
    status = {
        "started_at": utc_now(),
        "state": "training",
        "original_dataset": str(source / "data.npz"),
        "reference_folds": str(design),
        "folds": [{} for _ in range(5)],
    }
    feature_args = []
    if reference is not None:
        features = out / "flow_features.npz"
        status["state"] = "computing_flow_features"
        save_status(out, status)
        if not (features.is_file() and features.with_suffix(".json").is_file()):
            job = start(out / "features.log", "flow_features.py", [
                "--data", source / "data.npz", "--out", features,
            ], env)
            status["feature_pid"] = job.pid
            save_status(out, status)
            status["feature_exit"] = job.wait()
            if status["feature_exit"]:
                status["state"] = "failed"
                save_status(out, status)
                return 1
        feature_args = ["--flow-features", features]

    status["state"] = "training"
    jobs = {}
    for fold in range(5):
        job = start(out / f"train_fold_{fold}.log", "models.py", [
            "--data", source / "data.npz", "--reference-folds", design, *feature_args,
            "--out", predictions, "--target", "path", "--device", "cuda:0",
            "--folds", 5, "--fold", fold, "--epochs", 40, "--batch-size", 128, "--threads", 4,
            "--seed", 13, "--models", "mlp", "gps", "rewired_gps",
        ], env)
        jobs[fold] = job
        status["folds"][fold].update(state="running", pid=job.pid)
    save_status(out, status)
    while jobs:
        for fold, job in list(jobs.items()):
            if (code := job.poll()) is not None:
                status["folds"][fold].update(state="completed" if code == 0 else "failed", exit=code)
                save_status(out, status)
                del jobs[fold]
        if jobs:
            time.sleep(5)
    if any(fold["exit"] for fold in status["folds"]):
        status["state"] = "failed"
        save_status(out, status)
        return 1

    status["state"] = "reporting"
    save_status(out, status)
    summary = out / "summary"
    report_args = ["--predictions", predictions, "--audit", source / "data.audit.json", "--out", summary]
    if reference is not None:
        jobs = {"report": start(out / "report.log", "evaluation/report_flow.py", [
            *report_args, "--reference", reference,
        ], env)}
    else:
        jobs = {
            "report": start(out / "report.log", "evaluation/report_delta.py", report_args, env),
            "plot": start(out / "plot.log", "evaluation/plot_delta.py", [
                "--data", source / "data.npz", "--predictions", predictions, "--out", summary,
            ], env),
        }
    for name, job in jobs.items():
        status[f"{name}_exit"] = job.wait()
    status["state"] = "completed" if all(status[f"{name}_exit"] == 0 for name in jobs) else "failed"
    save_status(out, status)
    return 0 if status["state"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())

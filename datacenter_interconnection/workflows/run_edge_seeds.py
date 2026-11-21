"""Run GraphGPS ablations across training seeds on the archived IEEE 118-bus folds."""

import argparse
import os
import time
from collections import deque
from pathlib import Path

from run_main import save_status, start, utc_now


SEEDS = (13, 42, 2026)
FOLDS = 5
DEFAULT_MODELS = ("gps", "rewired_gps", "no_new_edge_messages")
MODEL_KEYS = {
    "mlp": "mlp",
    "gine": "gine",
    "gps": "gps",
    "rewired_gps": "rewired_gps",
    "no_new_edge_messages": "no_new_edge_messages",
    "global_only": "global_only",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--flow-run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--graphgps-run", type=Path, help="Train GINE against a saved three-seed GraphGPS run.")
    parser.add_argument("--training-slots", type=int, default=6)
    parser.add_argument("--models", nargs="+", choices=MODEL_KEYS, default=None,
                        help="Model keys forwarded to models.py. Defaults keep the archived behavior.")
    parser.add_argument("--train-label-cap", type=float, default=None,
                        help="Exclude training and validation scenarios whose max |target| exceeds this value.")
    parser.add_argument("--loss", choices=("smoothl1", "l1"), default="smoothl1")
    parser.add_argument("--report", default=None,
                        help="Override the report script. Use 'none' to skip reporting for custom model sets.")
    args = parser.parse_args()
    if args.training_slots < 1:
        parser.error("--training-slots must be positive")
    if args.models is not None and not args.models:
        parser.error("--models requires at least one model key")
    if args.train_label_cap is not None and not (args.train_label_cap > 0):
        parser.error("--train-label-cap must be positive when set")
    source = args.source.resolve()
    flow_run = args.flow_run.resolve()
    features = flow_run / "flow_features.npz"
    reference = flow_run / "predictions"
    graphgps_run = args.graphgps_run.resolve() if args.graphgps_run else None
    models = args.models if args.models is not None else (("gine",) if graphgps_run else DEFAULT_MODELS)
    report_script = "evaluation/report_gine_attention.py" if graphgps_run else "evaluation/report_edge_seeds.py"
    label_args = [] if args.train_label_cap is None else ["--train-label-cap", args.train_label_cap]
    loss_args = [] if args.loss == "smoothl1" else ["--loss", args.loss]
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        (out / f"seed_{seed}").mkdir(exist_ok=True)

    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OMP_NUM_THREADS="1", PYTHONUNBUFFERED="1")
    status = {
        "started_at": utc_now(),
        "state": "training",
        "source": str(source / "data.npz"),
        "flow_features": str(features),
        "reference_folds": str(reference),
        "rewire_seed": 13,
        "models": list(models),
        "seeds": {str(seed): [{"state": "queued"} for _ in range(FOLDS)] for seed in SEEDS},
    }
    if graphgps_run:
        status["graphgps_reference"] = str(graphgps_run)
    if args.train_label_cap is not None:
        status["train_label_cap"] = args.train_label_cap
    if args.loss != "smoothl1":
        status["loss"] = args.loss
    pending = deque((seed, fold) for seed in SEEDS for fold in range(FOLDS))
    running = {}
    save_status(out, status)
    while pending or running:
        for (seed, fold), job in list(running.items()):
            if (exit_code := job.poll()) is not None:
                status["seeds"][str(seed)][fold].update(
                    state="completed" if exit_code == 0 else "failed", exit=exit_code,
                )
                del running[seed, fold]
                save_status(out, status)
        while pending and len(running) < args.training_slots:
            seed, fold = pending.popleft()
            seed_dir = out / f"seed_{seed}"
            job = start(seed_dir / f"train_fold_{fold}.log", "models.py", [
                "--data", source / "data.npz", "--flow-features", features,
                "--reference-folds", reference, "--out", seed_dir / "predictions",
                "--target", "path", "--device", "cuda:0", "--folds", FOLDS, "--fold", fold,
                "--epochs", 40, "--batch-size", 128, "--threads", 4, "--seed", seed,
                "--rewire-seed", 13, "--retain-new-line-inputs",
                *label_args, *loss_args, "--models", *models,
            ], env)
            running[seed, fold] = job
            status["seeds"][str(seed)][fold].update(state="running", pid=job.pid)
            save_status(out, status)
        if running:
            time.sleep(5)

    if any(row["exit"] for folds in status["seeds"].values() for row in folds):
        status["state"] = "failed"
        save_status(out, status)
        return 1

    status["state"] = "reporting"
    save_status(out, status)
    if args.report == "none":
        status["report"] = "skipped"
        status["state"] = "completed"
        save_status(out, status)
        return 0
    if args.report is not None:
        report_script = args.report
    job = start(out / "report.log", report_script, [
        "--runs", out, "--reference", graphgps_run or reference, "--audit", source / "data.audit.json",
        "--out", out / "summary",
    ], env)
    status["report_exit"] = job.wait()
    status["state"] = "completed" if status["report_exit"] == 0 else "failed"
    save_status(out, status)
    return status["report_exit"]


if __name__ == "__main__":
    raise SystemExit(main())

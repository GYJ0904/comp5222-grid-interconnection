"""Score the V2 interaction between estimated flow and new-line rewiring."""

import argparse
import json
import os
import runpy
from pathlib import Path

import numpy as np


ADDED = "rewired_gps_no_flow"
CONFIGURATIONS = {
    "gps": ("gps", "pred_graphgps", False),
    "rewired_gps": ("rewired_gps", "pred_corrupt_graphgps", False),
    "gps_no_flow": ("gps", "pred_graphgps", True),
    ADDED: ("rewired_gps", "pred_corrupt_graphgps", True),
}
SEEDS = (13, 42, 2026)
SCORING_KEYS = ("mae", "centered_mae")


def verify_training(roots, archive):
    for seed in SEEDS:
        for fold in range(5):
            part = f"seed_{seed}/fold_{fold}.json"
            reference = json.loads((roots["gps"] / part).read_text())
            ref_config = reference["training_config"]
            if any(ref_config[key] != value for key, value in archive["file_hashes"].items()):
                raise ValueError(f"Archived V2 source hash mismatch at {part}")
            for label, (model, _, mask) in CONFIGURATIONS.items():
                path = roots[label] / part
                metadata = json.loads(path.read_text())
                expected = {**ref_config, "models": [model], "mask_estimated_flow": mask}
                if metadata["training_config"] != expected:
                    raise ValueError(f"V2 training settings mismatch at {path}")
                if metadata["label_filter"] != archive["filter_by_fold"][str(fold)]:
                    raise ValueError(f"V2 training/validation label filter mismatch at {path}")
                if any(metadata[key] != reference[key] for key in ("training_target_std", "runtime", "rewire_seed")):
                    raise ValueError(f"V2 runtime, scale or rewiring seed mismatch at {path}")
                fit = metadata["models"][model]
                if fit["parameter_count"] != 131460 or fit["mixed_precision"] != "bfloat16":
                    raise ValueError(f"V2 model size or precision mismatch at {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Masked-flow rewiring training directory")
    parser.add_argument("base", type=Path, help="Original V2 training directory")
    parser.add_argument("data", type=Path, help="Dataset and frozen fold directory")
    parser.add_argument("--archive", type=Path, help="Archived V2 accuracy report")
    args = parser.parse_args()
    run, base, data = args.run, args.base, args.data
    archive = json.loads((args.archive or run / "v2-reference.json").read_text())
    roots = {label: (run if label == ADDED else base) / "predictions" / label for label in CONFIGURATIONS}
    verify_training(roots, archive)
    scoring = runpy.run_path(str(base / "build-comparison.py"))
    packet = scoring["collect"]([
        (label, roots[label], model, prediction, "")
        for label, (model, prediction, _) in CONFIGURATIONS.items()
    ], data / "folds")
    metadata = json.loads(packet["metadata"].item())
    if metadata["fold_digests"] != archive["test_fold_digests"]:
        raise ValueError("Test rows or labels differ from V2")

    high = packet["profile"] == 1
    cohorts = {
        "normal": packet["profile"] == 0,
        "high": high,
        "high_without_11": high & (packet["zero_error"][0] <= 500),
    }
    report = {
        "experiment": {
            "training_job": (run / "train-job.txt").read_text().strip(),
            "comparison_job": os.environ.get("SLURM_JOB_ID"),
            "baseline_training_job": archive["training_job"],
            "training_run": str(run),
            "archived_training_run": str(base),
            "training_config": json.loads((roots[ADDED] / "seed_13/fold_0.json").read_text())["training_config"],
            "bootstrap_endpoint_pairs": 360,
            "bootstrap_replicates": 10000,
            "bootstrap_seed": 1234,
        },
        "fold_digests": metadata["fold_digests"],
        "added_fits": metadata["models"][ADDED],
        "scores": {},
    }
    for cohort, mask in cohorts.items():
        pairs = packet["pair_id"][mask]
        archived = archive["scores"][cohort]
        if mask.sum() != archived["scenarios"] or np.unique(pairs).size != 360:
            raise ValueError(f"Unexpected test cohort {cohort}")
        errors = {label: packet[label][..., mask].astype(np.float64) for label in CONFIGURATIONS}
        metrics = {label: scoring["summarize"](values, pairs) for label, values in errors.items()}
        for label in ("gps", "gps_no_flow", "rewired_gps"):
            ref = archived["metrics"][label]
            for key, value in metrics[label].items():
                matches = (
                    all(np.isclose(item, ref[key][str(seed)], rtol=0, atol=1e-10) for seed, item in value.items())
                    if isinstance(value, dict) else np.isclose(value, ref[key], rtol=0, atol=1e-10)
                )
                if not matches:
                    raise ValueError(f"Archived baseline differs for {cohort}/{label}/{key}")
        candidate = metrics[ADDED]
        candidate["relative_improvement_vs_zero"] = (
            1 - candidate["endpoint_pair_mae"] / archived["metrics"]["zero"]["endpoint_pair_mae"]
        )
        has_flow = errors["rewired_gps"] - errors["gps"]
        masked = errors[ADDED] - errors["gps_no_flow"]
        effects = {
            "rewired_gps_minus_gps": has_flow,
            f"{ADDED}_minus_gps_no_flow": masked,
            "rewiring_penalty_no_flow_minus_with_flow": masked - has_flow,
        }
        comparisons = {
            label: {
                key: scoring["interval"](delta, pairs, 10000, 1234)
                for key, delta in zip(SCORING_KEYS, values.mean(axis=0))
            }
            for label, values in effects.items()
        }
        for key in SCORING_KEYS:
            stored = archived["paired_gaps"]["rewired_gps_minus_gps"][key]
            computed = comparisons["rewired_gps_minus_gps"][key]
            if not np.allclose(stored["ci95"], computed["ci95"], rtol=0, atol=1e-10):
                raise ValueError(f"Archived rewiring interval differs for {cohort}/{key}")
        report["scores"][cohort] = {"metrics": candidate, "comparisons": comparisons}

    output = run / "flow-rewiring.json"
    temp = output.with_suffix(".tmp")
    temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temp.replace(output)
    print("Validated 15 new fits, 45 archived fits and 75,550 paired test scenarios.")
    for cohort, score in report["scores"].items():
        effect = score["comparisons"]["rewiring_penalty_no_flow_minus_with_flow"]["mae"]
        print(f"{cohort}: MAE {score['metrics']['endpoint_pair_mae']:.6f}; interaction {effect}")


if __name__ == "__main__":
    main()

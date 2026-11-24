"""Verify and score the full v2 experiment on the frozen evaluation rows."""

import argparse
import hashlib
import json
import os
import runpy
from pathlib import Path

import numpy as np


CONFIGURATIONS = {
    "gps": ("gps", "pred_graphgps", 3, 64),
    "gps_no_flow": ("gps", "pred_graphgps", 3, 64),
    "mlp": ("mlp", "pred_flat_mlp", 3, 64),
    "rewired_gps": ("rewired_gps", "pred_corrupt_graphgps", 3, 64),
    "no_new_edge_messages": ("no_new_edge_messages", "pred_no_new_edge_messages", 3, 64),
    "gine3": ("gine", "pred_gine", 3, 64),
    "gine5": ("gine", "pred_gine", 5, 64),
    "gine8": ("gine", "pred_gine", 8, 64),
    "resgated": ("resgated", "pred_resgated", 3, 68),
    "resgated_mean": ("resgated_mean", "pred_resgated_mean", 3, 68),
    "gdt": ("gdt", "pred_gdt", 3, 64),
    "hom_mpnn": ("hom_mpnn", "pred_hom_mpnn", 5, 60),
}
NAMES = {
    "zero": "Zero change",
    "gps": "GraphGPS",
    "gps_no_flow": "GraphGPS, estimated flow masked",
    "mlp": "Flat MLP",
    "rewired_gps": "GraphGPS, fixed rewiring",
    "no_new_edge_messages": "GraphGPS, no new-line messages",
    "gine3": "GINE, 3 layers",
    "gine5": "GINE, 5 layers",
    "gine8": "GINE, 8 layers",
    "resgated": "Local ResGated",
    "resgated_mean": "ResGated + global mean",
    "gdt": "GDT",
    "hom_mpnn": "Hom-MPNN",
}
SEEDS = (13, 42, 2026)


def verify_protocol(run, data):
    with np.load(data / "data.npz", allow_pickle=False) as source:
        pair_ids = np.unique(np.sort(source["pair"], axis=1), axis=0, return_inverse=True)[1]
        targets = source["y"] - source["split"]
        valid = (source["dual_status"] == 0) & (source["split_status"] == 0)
        valid &= np.isfinite(targets).all(axis=1)
        valid_outliers = valid & (np.abs(targets) > 10000).any(axis=1)
    expected_hashes = None
    provenance = {}
    exclusions = {}
    for fold in range(5):
        frozen = json.loads((data / f"folds/fold_{fold}.json").read_text())
        train, val, test = (frozen[k] for k in ("training_groups", "validation_groups", "evaluation_groups"))
        assert (len(train), len(val), len(test)) == (245, 43, 72)
        assert len(set(train) | set(val) | set(test)) == 360
        train_rows = np.isin(pair_ids, train) & valid
        val_rows = np.isin(pair_ids, val) & valid
        expected = {
            "training_kept": int((train_rows & ~valid_outliers).sum()),
            "validation_kept": int((val_rows & ~valid_outliers).sum()),
            "training_excluded_ids": np.flatnonzero(train_rows & valid_outliers).tolist(),
            "validation_excluded_ids": np.flatnonzero(val_rows & valid_outliers).tolist(),
        }
        exclusions[fold] = expected
        for label, (model, _, depth, width) in CONFIGURATIONS.items():
            for seed in SEEDS:
                path = run / f"predictions/{label}/seed_{seed}/fold_{fold}.json"
                meta = json.loads(path.read_text())
                if meta["label_filter"] != expected:
                    raise ValueError(f"Label filtering differs at {path}")
                protocol = meta["training_config"]
                expected_protocol = {
                    "models": [model], "hidden": width, "layers": depth, "loss": "l1",
                    "train_label_cap": 10000.0, "mask_estimated_flow": label == "gps_no_flow",
                    "precision": "auto", "epochs": 40, "patience": 10, "batch_size": 128,
                    "learning_rate": 0.001, "seed": seed, "rewire_seed": 13, "folds": 5, "target": "path",
                    "retain_new_line_inputs": True,
                }
                if any(protocol[key] != value for key, value in expected_protocol.items()):
                    raise ValueError(f"Training configuration differs at {path}")
                runtime = meta["runtime"]
                if "4090 D" not in runtime["device_name"] or meta["models"][model]["mixed_precision"] != "bfloat16":
                    raise ValueError(f"Training device or precision differs at {path}")
                hashes = {k: v for k, v in protocol.items() if k.endswith("_sha256")}
                if expected_hashes is None:
                    expected_hashes = hashes
                if hashes != expected_hashes:
                    raise ValueError(f"Source files differ at {path}")
                trainer_hash = hashlib.sha256((run / "datacenter_interconnection/models.py").read_bytes()).hexdigest()
                if hashes["trainer_sha256"] != trainer_hash:
                    raise ValueError(f"Trainer hash differs at {path}")
                provenance.setdefault(label, {"runtime": runtime, "depth": depth, "width": width})
    return {"file_hashes": expected_hashes, "filter_by_fold": exclusions, "configurations": provenance}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--output-stem", default="v2-118-bus")
    args = parser.parse_args()
    run, data = args.run, args.data
    reporting = runpy.run_path(str(run / "build-comparison.py"))
    provenance = verify_protocol(run, data)
    packet = reporting["collect"]([
        (label, run / f"predictions/{label}", model, prediction, "")
        for label, (model, prediction, _, _) in CONFIGURATIONS.items()
    ], data / "folds")
    meta = json.loads(packet["metadata"].item())
    frozen = json.loads((run / "hpc4/v2-test-fold-digests.json").read_text())
    if meta["fold_digests"] != frozen:
        raise ValueError("Evaluation rows or labels differ from the frozen 75,550 scenarios")
    zero = packet["zero_error"]
    scores = {"zero": np.broadcast_to(zero, (len(SEEDS), *zero.shape))}
    scores.update({name: packet[name] for name in CONFIGURATIONS})
    comparisons = [(name, "gps") for name in scores if name != "gps"]
    comparisons.append(("resgated", "resgated_mean"))
    report = {
        "training_job": (run / "train-job.txt").read_text().strip(),
        "report_job": os.environ.get("SLURM_JOB_ID"),
        "base_commit": (run / "base-commit.txt").read_text().strip(),
        "seeds": list(SEEDS),
        "validation_and_training_cap": 10000,
        "loss": "l1",
        "test_fold_digests": meta["fold_digests"],
        **provenance,
        "models": meta["models"],
        "scores": {},
    }
    high = packet["profile"] == 1
    cohorts = (
        ("normal", packet["profile"] == 0, 51840),
        ("high", high, 23710),
        ("high_without_11", high & (zero[0] <= 500), 23699),
    )
    for profile, mask, expected_count in cohorts:
        pairs = packet["pair_id"][mask]
        if mask.sum() != expected_count or np.unique(pairs).size != 360:
            raise ValueError(f"Unexpected test cohort for {profile}")
        errors = {label: data[..., mask].astype(np.float64) for label, data in scores.items()}
        metrics = {key: reporting["summarize"](value, pairs) for key, value in errors.items()}
        zero_mae = metrics["zero"]["endpoint_pair_mae"]
        for result in metrics.values():
            result["relative_improvement_vs_zero"] = 1 - result["endpoint_pair_mae"] / zero_mae
        gaps = {}
        for ref, model in comparisons:
            delta = (errors[ref] - errors[model]).mean(axis=0)
            gaps[f"{ref}_minus_{model}"] = {
                metric: reporting["interval"](delta[axis], pairs, 10000, 1234)
                for axis, metric in enumerate(("mae", "centered_mae"))
            }
        report["scores"][profile] = {"scenarios": expected_count, "metrics": metrics, "paired_gaps": gaps}
    (run / f"{args.output_stem}.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    lines = [
        "# IEEE 118-bus model comparison under the v2 protocol",
        "",
        "Each configuration uses five endpoint-grouped folds and seeds 13, 42 and 2026.",
        "Training uses L1 loss. Each training and validation fold excludes rows with any absolute bus target "
        "above 10,000 USD/MWh. Evaluation covers all 75,550 paired-feasible scenarios.",
        "",
        "| Configuration | Parameters | Normal MAE | High-load MAE | High-load P95 |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, title in NAMES.items():
        num_params = {row["parameter_count"] for row in meta["models"].get(name, [])}
        parameters = num_params.pop() if num_params else 0
        if num_params:
            raise ValueError(f"Parameter count changes across runs for {name}")
        normal = report["scores"]["normal"]["metrics"][name]
        high = report["scores"]["high"]["metrics"][name]
        lines.append(
            f"| {title} | {parameters:,} | {normal['endpoint_pair_mae']:.3f} | "
            f"{high['endpoint_pair_mae']:.3f} | {high['p95_scenario_mae']:.3f} |"
        )
    lines.extend([
        "",
        "## High-load sensitivity to 11 extreme scenarios",
        "",
        "This secondary score uses the same trained models. It excludes the 11 scenarios whose mean "
        "absolute true price difference across buses exceeds 500 USD/MWh.",
        "",
        "| Configuration | Full high-load MAE | High-load MAE excluding 11 |",
        "|---|---:|---:|",
    ])
    for name, title in NAMES.items():
        full = report["scores"]["high"]["metrics"][name]["endpoint_pair_mae"]
        trimmed = report["scores"]["high_without_11"]["metrics"][name]["endpoint_pair_mae"]
        lines.append(f"| {title} | {full:.3f} | {trimmed:.3f} |")
    paired_headings = {
        "normal": "Normal load",
        "high": "High load",
        "high_without_11": "High load excluding 11 extreme scenarios",
    }
    for profile, result in report["scores"].items():
        lines.extend([
            "",
            f"## Paired differences for {paired_headings[profile]}",
            "",
            "| Reference | Candidate | MAE reduction | 95% interval |",
            "|---|---|---:|---:|",
        ])
        for ref, model in comparisons:
            outcome = result["paired_gaps"][f"{ref}_minus_{model}"]["mae"]
            lower, upper = outcome["ci95"]
            lines.append(
                f"| {NAMES[ref]} | {NAMES[model]} | {outcome['improvement']:+.3f} | [{lower:+.3f}, {upper:+.3f}] |"
            )
    lines.extend(["", "The paired bootstrap resamples endpoint pairs after averaging errors across seeds.", ""])
    (run / f"{args.output_stem}.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Validated 180 fits and identical test rows. Saved {args.output_stem}.md and {args.output_stem}.json.")


if __name__ == "__main__":
    main()

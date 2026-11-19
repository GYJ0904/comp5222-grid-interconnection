"""Summarize paired GraphGPS edge ablations across the original five folds."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from report import group_means, improvement_interval, row_errors, summarize_errors


TRAINING_SEEDS = (13, 42, 2026)
REWIRE_SEED = 13
ALIGNMENT_FIELDS = ("scenario_id", "pair_id", "pair", "profile", "y")
GROUP_FIELDS = ("training_groups", "validation_groups", "evaluation_groups")
MODELS = {
    "gps": "pred_graphgps",
    "rewired_gps": "pred_corrupt_graphgps",
    "no_new_edge_messages": "pred_no_new_edge_messages",
}
MODEL_NAMES = {
    "gps": "Correct wiring",
    "rewired_gps": "Fixed rewiring",
    "no_new_edge_messages": "No New-Edge Messages",
}
COMPARATORS = tuple(model for model in MODELS if model != "gps")
METRICS = ("mae", "centered_mae")


def read_predictions(runs, reference):
    rows = {field: [] for field in ("scenario_id", "pair_id", "profile")}
    errors = {
        seed: {model: {metric: [] for metric in METRICS} for model in MODELS}
        for seed in TRAINING_SEEDS
    }
    seen_pairs = set()
    for fold in range(5):
        stem = f"fold_{fold}"
        original = json.loads((reference / f"{stem}.json").read_text(encoding="utf-8"))
        with np.load(reference / f"{stem}.npz", allow_pickle=False) as record:
            reference_fold = {key: record[key] for key in ALIGNMENT_FIELDS}
        expected = reference_fold["y"].astype(np.float64)
        if expected.ndim != 2 or expected.shape[1] != 118 or not np.isfinite(expected).all():
            raise ValueError(f"Invalid IEEE 118-bus labels in {reference / f'{stem}.npz'}")
        pairs = set(np.unique(reference_fold["pair_id"]).tolist())
        if seen_pairs & pairs:
            raise ValueError(f"Held-out endpoint pairs occur in multiple folds ({stem})")
        seen_pairs.update(pairs)
        for field, blocks in rows.items():
            blocks.append(reference_fold[field])
        for seed, models in errors.items():
            directory = runs / f"seed_{seed}" / "predictions"
            spec = json.loads((directory / f"{stem}.json").read_text(encoding="utf-8"))
            if spec["training_seed"] != seed or spec["rewire_seed"] != REWIRE_SEED:
                raise ValueError(f"Unexpected training or rewiring seed in {directory / f'{stem}.json'}")
            if spec["retain_new_line_inputs"] is not True or spec["target"] != "path":
                raise ValueError(f"Incorrect ablation inputs or target in {directory / f'{stem}.json'}")
            for field in GROUP_FIELDS:
                if spec[field] != original[field]:
                    raise ValueError(f"{directory / stem} differs from the original split in {field}")
            with np.load(directory / f"{stem}.npz", allow_pickle=False) as record:
                for field, baseline in reference_fold.items():
                    if not np.array_equal(record[field], baseline):
                        raise ValueError(f"{directory / stem} differs from the original evaluation in {field}")
                for model, column in MODELS.items():
                    prediction = record[column]
                    if prediction.shape != expected.shape or not np.isfinite(prediction).all():
                        raise ValueError(f"Invalid predictions for {MODEL_NAMES[model]} in {directory / stem}")
                    for metric, values in row_errors(prediction - expected).items():
                        models[model][metric].append(values)
    records = {field: np.concatenate(blocks) for field, blocks in rows.items()}
    if np.unique(records["scenario_id"]).size != len(records["scenario_id"]):
        raise ValueError("Some held-out scenarios occur more than once")
    pooled = {
        seed: {
            model: {metric: np.concatenate(parts) for metric, parts in estimates.items()}
            for model, estimates in models.items()
        }
        for seed, models in errors.items()
    }
    return records, pooled


def summarize(errors, pair_ids, reps, bootstrap_seed):
    improvements = {}
    for control in COMPARATORS:
        improvements[control] = {}
        for metric in METRICS:
            difference = errors[control][metric] - errors["gps"][metric]
            gains = group_means(difference, pair_ids)
            result = improvement_interval(difference, pair_ids, reps, bootstrap_seed)
            result["improved_pairs"] = int((gains > 0).sum())
            result["tied_pairs"] = int((gains == 0).sum())
            improvements[control][metric] = result
    return {
        "metrics": {name: summarize_errors(values, pair_ids) for name, values in errors.items()},
        "improvements": improvements,
    }


def summarize_scope(errors, pair_ids, mask, reps, bootstrap_seed):
    pair_ids = pair_ids[mask]
    scoped = {
        seed: {
            model: {metric: estimates[metric][mask] for metric in METRICS}
            for model, estimates in models.items()
        }
        for seed, models in errors.items()
    }
    # Compute errors within each seed, then average the matched scenario errors
    # before resampling pairs. Each held-out pair contributes one bootstrap cluster.
    seed_mean = {
        model: {
            metric: np.mean([run[model][metric] for run in scoped.values()], axis=0)
            for metric in METRICS
        }
        for model in MODELS
    }
    return {
        "held_out_scenarios": int(len(pair_ids)),
        "held_out_endpoint_pairs": int(np.unique(pair_ids).size),
        "per_seed": {seed: summarize(run, pair_ids, reps, bootstrap_seed) for seed, run in scoped.items()},
        "mean_across_seeds": summarize(seed_mean, pair_ids, reps, bootstrap_seed),
    }


def primary_rows(scope):
    yield from scope["per_seed"].items()
    yield "Mean across seeds", scope["mean_across_seeds"]


def format_gain(comparison):
    low, high = comparison["ci95"]
    return f"{comparison['improvement']:+.3f} [{low:+.3f}, {high:+.3f}]"


def write_report(path, report):
    lines = [
        "# IEEE 118-bus edge message ablations",
        "",
        "The three GraphGPS variants use the original five held-out folds and the same flow features. "
        "All variants receive actual new-line parameters at their true endpoints. Fixed rewiring uses "
        f"seed {REWIRE_SEED} across all training seeds. No New-Edge Messages keeps original-line "
        "messages and global attention while omitting messages in both directions on the two new lines.",
        "",
        "MAE is in $/MWh. Pair-average MAE weights each endpoint pair equally. "
        "A positive gain means correct wiring has lower MAE than the control. "
        "The 95% intervals resample endpoint pairs. For the mean across seeds, the bootstrap "
        "resamples each pair's mean over the three seeds.",
        "",
    ]
    api = report["api_profile"]
    profile_titles = {name: ("High-load API profile" if name == api else "Typical profile") for name in report["by_profile"]}
    profile_order = (api, *(name for name in report["by_profile"] if name != api))
    for name in profile_order:
        scope = report["by_profile"][name]
        lines.extend([
            f"## {profile_titles[name]}",
            "",
            f"{scope['held_out_scenarios']:,} paired-feasible held-out scenarios across "
            f"{scope['held_out_endpoint_pairs']:,} endpoint pairs.",
            "",
            "| Training seed | Correct wiring MAE | Fixed rewiring MAE | No New-Edge Messages MAE | "
            "Gain vs. fixed rewiring [95% CI] | Gain vs. No New-Edge Messages [95% CI] |",
            "|---|---:|---:|---:|---:|---:|",
        ])
        for seed, row in primary_rows(scope):
            scores = [f"{row['metrics'][model]['mae']['endpoint_pair_mean']:.3f}" for model in MODELS]
            gains = [format_gain(row["improvements"][control]["mae"]) for control in COMPARATORS]
            lines.append(f"| {seed} | " + " | ".join(scores + gains) + " |")
        lines.extend([
            "",
            "| Training seed | Correct wiring scenario MAE | Fixed rewiring scenario MAE | "
            "No New-Edge Messages scenario MAE |",
            "|---|---:|---:|---:|",
        ])
        for seed, row in primary_rows(scope):
            scores = [f"{row['metrics'][model]['mae']['scenario_mean']:.3f}" for model in MODELS]
            lines.append(f"| {seed} | " + " | ".join(scores) + " |")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def write_api_csv(path, scope):
    fields = ["training_seed", "held_out_scenarios", "held_out_endpoint_pairs"]
    for model in MODELS:
        fields.extend((f"{model}_pair_mae", f"{model}_scenario_mae"))
    for control in COMPARATORS:
        fields.extend(f"gain_vs_{control}_{item}" for item in ("mean", "ci95_lower", "ci95_upper", "improved_pairs"))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        for seed, row in primary_rows(scope):
            values = [seed, scope["held_out_scenarios"], scope["held_out_endpoint_pairs"]]
            for model in MODELS:
                mae = row["metrics"][model]["mae"]
                values.extend((mae["endpoint_pair_mean"], mae["scenario_mean"]))
            for control in COMPARATORS:
                comparison = row["improvements"][control]["mae"]
                values.extend((comparison["improvement"], *comparison["ci95"], comparison["improved_pairs"]))
            writer.writerow(values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bootstrap-reps", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=13)
    args = parser.parse_args()
    if args.bootstrap_reps < 1:
        parser.error("--bootstrap-reps must be positive")

    audit = json.loads(args.audit.read_text(encoding="utf-8"))
    records, errors = read_predictions(args.runs, args.reference)
    profiles = audit["profiles"]
    profile = records["profile"]
    if len(profile) != audit["n_paired_feasible"] or not np.isin(profile, np.arange(len(profiles))).all():
        raise ValueError("Held-out coverage differs from the paired-feasible data audit")
    masks = {name: profile == index for index, name in enumerate(profiles)}
    for name, coverage in profiles.items():
        if masks[name].sum() != coverage["n_paired_feasible"]:
            raise ValueError(f"Held-out coverage differs from the data audit for {name}")
    api_names = [name for name in profiles if name.endswith("__api")]
    if len(api_names) != 1:
        raise ValueError("Expected one high-load API profile")
    api = api_names[0]
    report = {
        "target": "dual_connection_lmp_minus_split_load_lmp",
        "training_seeds": TRAINING_SEEDS,
        "rewire_seed": REWIRE_SEED,
        "dataset_audit": audit,
        "api_profile": api,
        "by_profile": {
            name: summarize_scope(errors, records["pair_id"], mask, args.bootstrap_reps, args.bootstrap_seed)
            for name, mask in masks.items()
        },
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    write_report(args.out / "report.md", report)
    api_result = report["by_profile"][api]
    write_api_csv(args.out / "api_seed_metrics.csv", api_result)
    for seed, row in primary_rows(api_result):
        scores = " ".join(f"{model}={row['metrics'][model]['mae']['endpoint_pair_mean']:.4f}" for model in MODELS)
        gains = " ".join(
            f"gain_vs_{control}={row['improvements'][control]['mae']['improvement']:+.4f}"
            for control in COMPARATORS
        )
        print(f"API {seed} {scores} {gains}", flush=True)


if __name__ == "__main__":
    main()

"""Summarize held-out predictions from the data-center interconnection experiment."""

import argparse
import json
from pathlib import Path

import numpy as np


MODELS = {
    "flat_mlp": "Flat MLP",
    "gine": "GINE",
    "graphgps": "GraphGPS",
    "corrupt_graphgps": "GraphGPS with incorrect edges",
}
COMPARISONS = (
    ("gine", "flat_mlp"),
    ("graphgps", "flat_mlp"),
    ("graphgps", "gine"),
    ("graphgps", "corrupt_graphgps"),
    ("gine", "split_load"),
    ("graphgps", "split_load"),
)


def read_folds(directory):
    records = []
    pair_ids = set()
    for fold in range(5):
        path = directory / f"fold_{fold}.npz"
        with np.load(path, allow_pickle=False) as source:
            record = {name: source[name] for name in source.files}
        current_ids = set(np.unique(record["pair_id"]).tolist())
        if pair_ids & current_ids:
            raise ValueError(f"Held-out endpoint pairs appear in multiple folds: {path}")
        pair_ids.update(current_ids)
        records.append(record)
    names = ("pair_id", "y", "split", *(f"pred_{name}" for name in MODELS))
    if all("profile" in record for record in records):
        names = (*names, "profile")
    pooled = {name: np.concatenate([record[name] for record in records]) for name in names}
    return records, pooled


def row_errors(values):
    return {
        "mae": np.mean(np.abs(values), axis=1),
        "centered_mae": np.mean(np.abs(values - values.mean(axis=1, keepdims=True)), axis=1),
    }


def group_means(values, labels):
    _, group = np.unique(labels, return_inverse=True)
    return np.bincount(group, weights=values) / np.bincount(group)


def mean_or_none(values):
    return float(np.mean(values)) if values.size else None


def summarize_errors(errors, pair_ids):
    return {
        name: {
            "scenario_mean": mean_or_none(values),
            "endpoint_pair_mean": mean_or_none(group_means(values, pair_ids)),
        }
        for name, values in errors.items()
    }


def improvement_interval(difference, pair_ids, reps, seed):
    grouped = group_means(difference, pair_ids)
    if grouped.size == 0:
        return {"endpoint_pairs": 0, "improvement": None, "ci95": None}
    interval = None
    if grouped.size > 1:
        rng = np.random.default_rng(seed)
        samples = []
        for start in range(0, reps, 128):
            draws = rng.integers(grouped.size, size=(min(128, reps - start), grouped.size))
            samples.append(grouped[draws].mean(axis=1))
        interval = np.quantile(np.concatenate(samples), (0.025, 0.975)).tolist()
    return {
        "endpoint_pairs": int(grouped.size),
        "improvement": float(grouped.mean()),
        "ci95": interval,
    }


def summarize(record, reps, seed, include_comparisons=True):
    prices = record["y"]
    split = record["split"]
    pair_ids = record["pair_id"]
    if prices.ndim != 2 or split.shape != prices.shape or pair_ids.shape != (len(prices),):
        raise ValueError("Unexpected shapes for held-out prices, Split-Load, or endpoint pair IDs")
    if not np.isfinite(prices).all():
        raise ValueError("Held-out dual-connection prices must all be finite")
    paired = np.isfinite(split).all(axis=1)
    paired_ids = pair_ids[paired]
    paired_errors = {"split_load": row_errors(split[paired] - prices[paired])}
    full_errors = {"zero_change": row_errors(-prices)}
    for name in MODELS:
        prediction = record[f"pred_{name}"]
        if prediction.shape != prices.shape or not np.isfinite(prediction).all():
            raise ValueError(f"Invalid predictions for {MODELS[name]}")
        full_errors[name] = row_errors(prediction - prices)
        paired_errors[name] = {metric: values[paired] for metric, values in full_errors[name].items()}
    summary = {
        "held_out_feasible_scenarios": len(prices),
        "held_out_feasible_endpoint_pairs": int(np.unique(pair_ids).size),
        "paired_feasible_scenarios": int(paired.sum()),
        "paired_feasible_endpoint_pairs": int(np.unique(paired_ids).size),
        "all_dual_feasible": {
            name: summarize_errors(errors, pair_ids) for name, errors in full_errors.items()
        },
        "dual_and_split_feasible": {
            name: summarize_errors(errors, paired_ids) for name, errors in paired_errors.items()
        },
    }
    if include_comparisons:
        summary["comparisons"] = []
        for candidate, reference in COMPARISONS:
            paired_only = reference == "split_load"
            errors = paired_errors if paired_only else full_errors
            ids = paired_ids if paired_only else pair_ids
            summary["comparisons"].append(
                {
                    "candidate": candidate,
                    "reference": reference,
                    "scope": "dual_and_split_feasible" if paired_only else "all_dual_feasible",
                    "metrics": {
                        name: improvement_interval(errors[reference][name] - values, ids, reps, seed)
                        for name, values in errors[candidate].items()
                    },
                }
            )
    return summary


def fmt(value):
    return "—" if value is None else f"{value:.4f}"


def metric_table(title, metrics, labels):
    lines = [
        f"#### {title}",
        "",
        "| Model | Scenario MAE | Pair-average MAE | Scenario centered MAE | Pair-average centered MAE |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, row in metrics.items():
        values = [
            row["mae"]["scenario_mean"],
            row["mae"]["endpoint_pair_mean"],
            row["centered_mae"]["scenario_mean"],
            row["centered_mae"]["endpoint_pair_mean"],
        ]
        lines.append(f"| {labels[name]} | " + " | ".join(fmt(value) for value in values) + " |")
    return [*lines, ""]


def comparison_table(comparisons, labels):
    lines = [
        "#### Paired differences in pair-average MAE",
        "",
        "| Candidate | Reference | Endpoint pairs | MAE improvement [95% CI] | Centered MAE improvement [95% CI] |",
        "|---|---|---:|---:|---:|",
    ]
    for contrast in comparisons:
        metrics = contrast["metrics"]
        values = []
        for name in ("mae", "centered_mae"):
            item = metrics[name]
            text = fmt(item["improvement"])
            if item["ci95"] is not None:
                low, high = item["ci95"]
                text += f" [{fmt(low)}, {fmt(high)}]"
            values.append(text)
        lines.append(
            f"| {labels[contrast['candidate']]} | {labels[contrast['reference']]} | "
            f"{metrics['mae']['endpoint_pairs']:,} | {values[0]} | {values[1]} |"
        )
    return [*lines, ""]


def write_markdown(path, cases):
    labels = {
        "zero_change": "Zero price change",
        "split_load": "Split-Load",
        **MODELS,
    }
    lines = [
        "# Data-center interconnection results",
        "",
        "All metrics are in $/MWh. Centering subtracts each scenario's average change across existing buses. "
        "Scenario means weight each feasible scenario equally. Pair means weight each endpoint pair equally. "
        "The bootstrap resamples endpoint pairs from held-out predictions. Positive improvements favor the candidate.",
        "",
        "The Split-Load comparison uses the subset with both counterfactuals feasible. On this subset the target "
        "path effect is the difference between the dual-connection and Split-Load labels. Subtracting exact "
        "Split-Load from both the predicted and observed dual change gives the same residual as dual-price "
        "prediction error on this subset. Zero path effect therefore has the same error as Split-Load. "
        "Exact Split-Load values are used here as a separate comparator and to define the evaluation target.",
        "",
    ]
    for name, case in cases.items():
        summary = case["summary"]
        lines.extend(
            [
                f"## {name}",
                "",
                f"Held-out dual-feasible scenarios **{summary['held_out_feasible_scenarios']:,}** "
                f"across **{summary['held_out_feasible_endpoint_pairs']:,}** endpoint pairs.",
                "",
                f"Scenarios with both counterfactuals feasible **{summary['paired_feasible_scenarios']:,}** "
                f"across **{summary['paired_feasible_endpoint_pairs']:,}** endpoint pairs.",
                "",
            ]
        )
        audit = case["dataset_audit"]
        lines.extend(feasibility_table(audit))
        if {"n_electrically_eligible_endpoint_pairs", "n_selected_endpoint_pairs"} <= audit.keys():
            lines.extend(
                [
                    f"The experiment sampled **{audit['n_selected_endpoint_pairs']:,}** of "
                    f"**{audit['n_electrically_eligible_endpoint_pairs']:,}** electrically eligible endpoint pairs.",
                    "",
                ]
            )
        lines.extend(metric_table("All dual-feasible scenarios", summary["all_dual_feasible"], labels))
        lines.extend(metric_table("Scenarios with both counterfactuals feasible", summary["dual_and_split_feasible"], labels))
        lines.extend(comparison_table(summary["comparisons"], labels))
        for profile, profile_metrics in case["by_profile"].items():
            lines.extend(
                metric_table(
                    f"{profile} ({profile_metrics['held_out_feasible_scenarios']:,} dual-feasible scenarios)",
                    profile_metrics["all_dual_feasible"],
                    labels,
                )
            )
    path.write_text("\n".join(lines), encoding="utf-8")


def feasibility_table(audit):
    counts = {
        "Attempted": audit.get("n_attempted"),
        "Dual feasible": audit.get("n_dual_feasible"),
        "Split-Load feasible": audit.get("n_split_feasible"),
        "Both feasible": audit.get("n_paired_feasible"),
    }
    if not isinstance(counts["Attempted"], int) or counts["Attempted"] == 0:
        return []
    lines = [
        "#### Feasibility across all simulated scenarios",
        "",
        "| Outcome | Count | Share |",
        "|---|---:|---:|",
    ]
    for name, count in counts.items():
        if isinstance(count, int):
            lines.append(f"| {name} | {count:,} | {count / counts['Attempted']:.1%} |")
    if len(audit.get("profiles", {})) > 1:
        lines.extend(["", "| Operating profile | Attempted | Dual feasible | Both feasible |", "|---|---:|---:|---:|"])
        for label, profile in audit["profiles"].items():
            size = profile.get("n_attempted")
            if not size:
                continue
            dual = profile["n_dual_feasible"]
            paired = profile["n_paired_feasible"]
            lines.append(f"| {label} | {size:,} | {dual:,} ({dual / size:.1%}) | {paired:,} ({paired / size:.1%}) |")
    return [*lines, ""]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case", nargs=3, action="append", required=True, metavar=("NAME", "PRED_DIR", "DATA_AUDIT")
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bootstrap-reps", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()
    if args.bootstrap_reps < 1:
        parser.error("--bootstrap-reps must be positive")

    cases = {}
    for name, directory, audit_path in args.case:
        prediction_dir = Path(directory)
        records, pooled = read_folds(prediction_dir)
        audit = json.loads(Path(audit_path).read_text(encoding="utf-8"))
        by_profile = {}
        if "profile" in pooled:
            profile_names = audit.get("profile_names", list(audit.get("profiles", {})))
            for profile in np.unique(pooled["profile"]):
                mask = pooled["profile"] == profile
                label = str(profile)
                if isinstance(profile, np.integer) and 0 <= profile < len(profile_names):
                    label = profile_names[int(profile)]
                by_profile[label] = summarize(
                    {key: values[mask] for key, values in pooled.items()},
                    args.bootstrap_reps,
                    args.seed,
                    include_comparisons=False,
                )
        folds = []
        for fold, record in enumerate(records):
            path = prediction_dir / f"fold_{fold}.json"
            result = summarize(record, args.bootstrap_reps, args.seed, include_comparisons=False)
            folds.append(
                {
                    "fold": fold,
                    "summary": result,
                    "training": json.loads(path.read_text(encoding="utf-8")) if path.exists() else None,
                }
            )
        summary = summarize(pooled, args.bootstrap_reps, args.seed)
        for key, summary_key in (
            ("n_dual_feasible", "held_out_feasible_scenarios"),
            ("n_paired_feasible", "paired_feasible_scenarios"),
        ):
            if key in audit and audit[key] != summary[summary_key]:
                raise ValueError(f"{name} held-out coverage differs from dataset audit for {key}")
        cases[name] = {
            "dataset_audit": audit,
            "summary": summary,
            "folds": folds,
            "by_profile": by_profile,
        }

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.json").write_text(json.dumps(cases, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    write_markdown(args.out / "report.md", cases)


if __name__ == "__main__":
    main()

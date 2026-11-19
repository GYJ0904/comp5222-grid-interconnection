"""Report out-of-fold estimates of the additional price effect of a new path."""

import argparse
import json
from pathlib import Path

import numpy as np

from report import comparison_table, improvement_interval, metric_table, row_errors, summarize_errors


MODEL_NAMES = {
    "zero_effect": "Zero path effect",
    "flat_mlp": "Flat MLP",
    "graphgps": "GraphGPS",
    "corrupt_graphgps": "GraphGPS with incorrect new edges",
}
PREDICTORS = ("flat_mlp", "graphgps", "corrupt_graphgps")
COMPARISONS = (
    ("flat_mlp", "zero_effect"),
    ("graphgps", "zero_effect"),
    ("graphgps", "flat_mlp"),
    ("graphgps", "corrupt_graphgps"),
)


def read_predictions(directory):
    fields = ("scenario_id", "pair_id", "profile", "y", *(f"pred_{name}" for name in PREDICTORS))
    records = []
    seen_pairs = set()
    for fold in range(5):
        path = directory / f"fold_{fold}.npz"
        with np.load(path, allow_pickle=False) as archive:
            record = {field: archive[field] for field in fields}
        pair_ids = set(np.unique(record["pair_id"]).tolist())
        if seen_pairs & pair_ids:
            raise ValueError(f"Held-out endpoint pairs appear in multiple folds ({path})")
        seen_pairs.update(pair_ids)
        records.append(record)

    pooled = {field: np.concatenate([record[field] for record in records]) for field in fields}
    if np.unique(pooled["scenario_id"]).size != len(pooled["scenario_id"]):
        raise ValueError("Some held-out scenarios occur more than once")
    return records, pooled


def summarize(record, reps, seed, *, compare=True):
    target = record["y"]
    pair_ids = record["pair_id"]
    if target.ndim != 2 or pair_ids.shape != (len(target),) or not np.isfinite(target).all():
        raise ValueError("Expected one finite path-effect vector and endpoint pair ID per scenario")

    errors = {"zero_effect": row_errors(-target)}
    for model in PREDICTORS:
        prediction = record[f"pred_{model}"]
        if prediction.shape != target.shape or not np.isfinite(prediction).all():
            raise ValueError(f"Invalid predictions for {MODEL_NAMES[model]}")
        errors[model] = row_errors(prediction - target)

    summary = {
        "held_out_scenarios": len(target),
        "held_out_endpoint_pairs": int(np.unique(pair_ids).size),
        "metrics": {name: summarize_errors(values, pair_ids) for name, values in errors.items()},
    }
    if compare:
        summary["comparisons"] = [
            {
                "candidate": candidate,
                "reference": reference,
                "metrics": {
                    metric: improvement_interval(
                        errors[reference][metric] - errors[candidate][metric], pair_ids, reps, seed
                    )
                    for metric in errors[candidate]
                },
            }
            for candidate, reference in COMPARISONS
        ]
    return summary


def display_summary(title, summary):
    return [
        f"## {title}",
        "",
        f"**{summary['held_out_scenarios']:,}** held-out scenarios across "
        f"**{summary['held_out_endpoint_pairs']:,}** endpoint pairs.",
        "",
        *metric_table("Prediction errors", summary["metrics"], MODEL_NAMES),
        *comparison_table(summary["comparisons"], MODEL_NAMES),
    ]


def write_report(out, report):
    overall = report["overall"]
    audit = report["dataset_audit"]
    attempted = audit["n_attempted"]
    feasible = overall["held_out_scenarios"]
    lines = [
        "# IEEE 118-bus additional path effects",
        "",
        "At each original bus, the prediction target is the nodal price under dual connection "
        "minus the nodal price under Split-Load. Both OPFs use the same background, total added "
        "load, and connection endpoints. A positive effect means the added transmission path "
        "raises the price relative to Split-Load. All values are in $/MWh.",
        "",
        f"Both OPFs were feasible in **{feasible:,} of {attempted:,}** attempted scenarios "
        f"(**{feasible / attempted:.1%}**). Each reported prediction comes from the fold that "
        "held out the entire endpoint pair.",
        "",
        "Pair-average metrics give equal weight to each endpoint pair. Centered MAE removes "
        "the mean effect across existing buses within each scenario before computing the error. "
        "Confidence intervals resample endpoint pairs and positive improvements favor the candidate.",
        "",
        *display_summary("All operating profiles", overall),
    ]
    for profile, summary in report["by_profile"].items():
        lines.extend(display_summary(profile, summary))
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--audit", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--bootstrap-reps", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()
    if args.bootstrap_reps < 1:
        parser.error("--bootstrap-reps must be positive")

    audit = json.loads(args.audit.read_text(encoding="utf-8"))
    records, pooled = read_predictions(args.predictions)
    if len(pooled["y"]) != audit["n_paired_feasible"]:
        raise ValueError("The held-out scenario count differs from the paired-feasible data audit")

    profiles = list(audit["profiles"])
    by_profile = {}
    for index, (name, coverage) in enumerate(audit["profiles"].items()):
        mask = pooled["profile"] == index
        if mask.sum() != coverage["n_paired_feasible"]:
            raise ValueError(f"Held-out coverage differs from the paired-feasible audit for {name}")
        by_profile[name] = summarize(
            {field: values[mask] for field, values in pooled.items()}, args.bootstrap_reps, args.seed
        )
    if not np.isin(pooled["profile"], np.arange(len(profiles))).all():
        raise ValueError("Unknown operating profile in the predictions")

    report = {
        "target": "dual_connection_lmp_minus_split_load_lmp",
        "dataset_audit": audit,
        "overall": summarize(pooled, args.bootstrap_reps, args.seed),
        "by_profile": by_profile,
        "folds": [
            {"fold": index, **summarize(record, args.bootstrap_reps, args.seed, compare=False)}
            for index, record in enumerate(records)
        ],
    }
    write_report(args.out, report)


if __name__ == "__main__":
    main()

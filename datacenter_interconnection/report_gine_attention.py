"""Report paired GINE and GraphGPS errors on the saved IEEE 118-bus folds."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from report import group_means, improvement_interval, row_errors, summarize_errors
from report_edge_seeds import ALIGNMENT_FIELDS, GROUP_FIELDS, TRAINING_SEEDS, format_gain, primary_rows


MODELS = {"gine": "pred_gine", "gps": "pred_graphgps"}


def check_run_inputs(runs, reference):
    paths = [runs / "status.json", reference / "status.json"]
    if all(path.is_file() for path in paths):
        current, archived = (json.loads(path.read_text(encoding="utf-8")) for path in paths)
        for field in ("source", "flow_features", "reference_folds"):
            if field in current and field in archived and current[field] != archived[field]:
                raise ValueError(f"GINE and archived GraphGPS use different {field}")


def fold_predictions(root, seed, fold, model):
    path = root / f"seed_{seed}" / "predictions" / f"fold_{fold}.npz"
    metadata = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    if metadata["training_seed"] != seed or metadata["fold"] != fold:
        raise ValueError(f"Unexpected seed or fold in {path}")
    if metadata["target"] != "path" or metadata["retain_new_line_inputs"] is not True:
        raise ValueError(f"Unexpected target or new-line input setting in {path}")
    with np.load(path, allow_pickle=False) as record:
        rows = {field: record[field] for field in ALIGNMENT_FIELDS}
        prediction = record[MODELS[model]]
    return metadata, rows, prediction


def read_predictions(runs, reference):
    rows = {"scenario_id": [], "pair_id": [], "profile": []}
    errors = {seed: {model: [] for model in MODELS} for seed in TRAINING_SEEDS}
    seen_pairs = set()
    for fold in range(5):
        archived_spec, archived_rows, _ = fold_predictions(reference, TRAINING_SEEDS[0], fold, "gps")
        labels = archived_rows["y"].astype(np.float64)
        if labels.ndim != 2 or labels.shape[1] != 118 or not np.isfinite(labels).all():
            raise ValueError(f"Invalid IEEE 118-bus labels in archived fold {fold}")
        pairs = set(np.unique(archived_rows["pair_id"]).tolist())
        if seen_pairs & pairs or not pairs <= set(archived_spec["evaluation_groups"]):
            raise ValueError(f"Unexpected held-out endpoint pairs in fold {fold}")
        seen_pairs.update(pairs)
        for field in rows:
            rows[field].append(archived_rows[field])
        for seed, predictions in errors.items():
            specs = {}
            for model, root in (("gine", runs), ("gps", reference)):
                spec, new_rows, prediction = fold_predictions(root, seed, fold, model)
                if any(spec[field] != archived_spec[field] for field in GROUP_FIELDS):
                    raise ValueError(f"{model} seed {seed} fold {fold} differs from the archived split")
                if any(not np.array_equal(new_rows[field], archived_rows[field]) for field in ALIGNMENT_FIELDS):
                    raise ValueError(f"{model} seed {seed} fold {fold} differs from the archived evaluation rows")
                if prediction.shape != labels.shape or not np.isfinite(prediction).all():
                    raise ValueError(f"Invalid {model} predictions for seed {seed} fold {fold}")
                predictions[model].append(row_errors(prediction - labels))
                specs[model] = spec["models"][model]
            for field in ("seed", "mixed_precision"):
                if all(field in spec for spec in specs.values()) and specs["gine"][field] != specs["gps"][field]:
                    raise ValueError(f"GINE and GraphGPS differ in {field} for seed {seed} fold {fold}")
    pooled_rows = {field: np.concatenate(parts) for field, parts in rows.items()}
    if np.unique(pooled_rows["scenario_id"]).size != len(pooled_rows["scenario_id"]):
        raise ValueError("A held-out scenario occurs more than once")
    pooled_errors = {
        seed: {
            model: {metric: np.concatenate([fold[metric] for fold in folds]) for metric in folds[0]}
            for model, folds in predictions.items()
        }
        for seed, predictions in errors.items()
    }
    return pooled_rows, pooled_errors


def summarize(errors, pairs, reps, bootstrap_seed):
    gains = {}
    for metric in errors["gine"]:
        difference = errors["gine"][metric] - errors["gps"][metric]
        result = improvement_interval(difference, pairs, reps, bootstrap_seed)
        result["improved_pairs"] = int((group_means(difference, pairs) > 0).sum())
        gains[metric] = result
    return {
        "metrics": {model: summarize_errors(values, pairs) for model, values in errors.items()},
        "gains": gains,
    }


def summarize_profile(errors, pair_ids, mask, reps, bootstrap_seed):
    pairs = pair_ids[mask]
    scoped = {
        seed: {model: {metric: values[mask] for metric, values in errors.items()}
               for model, errors in run.items()}
        for seed, run in errors.items()
    }
    seed_mean = {
        model: {metric: np.mean([run[model][metric] for run in scoped.values()], axis=0)
                for metric in scoped[TRAINING_SEEDS[0]][model]}
        for model in MODELS
    }
    return {
        "held_out_scenarios": int(mask.sum()),
        "held_out_endpoint_pairs": int(np.unique(pairs).size),
        "per_seed": {seed: summarize(run, pairs, reps, bootstrap_seed) for seed, run in scoped.items()},
        "mean_across_seeds": summarize(seed_mean, pairs, reps, bootstrap_seed),
    }


def write_report(out, report):
    lines = [
        "# IEEE 118-bus global attention ablation",
        "",
        "GINE and GraphGPS use the same five held-out folds, path-effect labels, flow features, "
        "correct wiring, and new-line parameters at their true endpoints. GINE keeps local "
        "message passing and disables global attention.",
        "",
        "MAE is in $/MWh. Endpoint pairs receive equal weight. The gain is GINE MAE minus "
        "GraphGPS MAE, so a positive value favors global attention. The 95% intervals resample "
        "endpoint pairs. The across-seed interval resamples pairs after averaging errors over seeds.",
        "",
    ]
    api = report["api_profile"]
    for name, scope in report["by_profile"].items():
        lines.extend([
            "## High-load API profile" if name == api else f"## {name}",
            "",
            f"{scope['held_out_scenarios']:,} paired-feasible held-out scenarios across "
            f"{scope['held_out_endpoint_pairs']:,} endpoint pairs.",
            "",
            "| Training seed | GINE MAE | GraphGPS MAE | Gain from global attention [95% CI] |",
            "|---|---:|---:|---:|",
        ])
        for seed, row in primary_rows(scope):
            gine, gps = (row["metrics"][model]["mae"]["endpoint_pair_mean"] for model in MODELS)
            lines.append(f"| {seed} | {gine:.3f} | {gps:.3f} | {format_gain(row['gains']['mae'])} |")
        lines.append("")
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    with (out / "api_seed_metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "training_seed", "gine_pair_mae", "graphgps_pair_mae", "attention_gain",
            "ci95_lower", "ci95_upper", "improved_pairs",
        ])
        for seed, row in primary_rows(report["by_profile"][api]):
            gine, gps = (row["metrics"][model]["mae"]["endpoint_pair_mean"] for model in MODELS)
            gain = row["gains"]["mae"]
            writer.writerow([seed, gine, gps, gain["improvement"], *gain["ci95"], gain["improved_pairs"]])
            print(f"API {seed} gine={gine:.4f} gps={gps:.4f} attention_gain={format_gain(gain)}", flush=True)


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
    check_run_inputs(args.runs, args.reference)
    rows, errors = read_predictions(args.runs, args.reference)
    profiles = audit["profiles"]
    profiles_in_rows = rows["profile"]
    if len(profiles_in_rows) != audit["n_paired_feasible"] or not np.isin(profiles_in_rows, np.arange(len(profiles))).all():
        raise ValueError("Held-out coverage differs from the paired-feasible audit")
    masks = {name: profiles_in_rows == index for index, name in enumerate(profiles)}
    for name, coverage in profiles.items():
        if masks[name].sum() != coverage["n_paired_feasible"]:
            raise ValueError(f"Held-out coverage differs from the paired-feasible audit for {name}")
    api_names = [name for name in profiles if name.endswith("__api")]
    if len(api_names) != 1:
        raise ValueError("Expected one high-load API profile")
    api = api_names[0]
    if np.unique(rows["pair_id"][masks[api]]).size != audit["n_selected_endpoint_pairs"]:
        raise ValueError("High-load retained endpoint-pair count differs from the data audit")
    report = {
        "target": "dual_connection_lmp_minus_split_load_lmp",
        "training_seeds": TRAINING_SEEDS,
        "dataset_audit": audit,
        "api_profile": api,
        "by_profile": {
            name: summarize_profile(errors, rows["pair_id"], masks[name], args.bootstrap_reps, args.bootstrap_seed)
            for name in (api, *(name for name in profiles if name != api))
        },
    }
    args.out.mkdir(parents=True, exist_ok=True)
    write_report(args.out, report)


if __name__ == "__main__":
    main()

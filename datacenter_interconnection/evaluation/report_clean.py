"""Compare clean-training runs (extreme labels excluded) with the archived runs.

The archived runs trained on scenarios whose path-effect labels include a few
extreme DC-OPF prices; the clean runs exclude those scenarios from training and
validation only. Every run is scored on identical evaluation rows.

For each operating profile, separately, the report gives pair-average and
scenario MAE for each run and model, the improvement over the zero predictor,
and paired bootstrap intervals over endpoint pairs. MAE is in $/MWh.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


SEEDS = (13, 42, 2026)
FOLDS = 5
COLUMNS = {
    "graphgps": "pred_graphgps",
    "gine": "pred_gine",
}


def load_run(root: Path, model: str):
    """Return one (labels, errors, pair_id, profile, fold) tuple per seed."""
    if not root.is_dir():
        raise ValueError(f"Missing run directory: {root}")
    runs = []
    for seed in SEEDS:
        parts = []
        for fold in range(FOLDS):
            path = root / f"seed_{seed}" / "predictions" / f"fold_{fold}.npz"
            with np.load(path, allow_pickle=False) as record:
                labels = record["y"].astype(np.float64)
                prediction = record[COLUMNS[model]].astype(np.float64)
                if prediction.shape != labels.shape or not np.isfinite(prediction).all():
                    raise ValueError(f"Invalid {model} predictions in {path}")
                if not np.isfinite(labels).all():
                    raise ValueError(f"Non-finite labels in {path}")
                parts.append((
                    labels,
                    np.abs(prediction - labels),
                    record["pair_id"],
                    record["profile"],
                    record["scenario_id"],
                    np.full(len(labels), fold),
                ))
        stacked = [np.concatenate(level) for level in zip(*parts)]
        runs.append(tuple(stacked))
    return runs


def check_alignment(reference, other, name):
    """Every run must score identical evaluation rows."""
    for ref, run in zip(reference, other):
        if not np.array_equal(ref[4], run[4]):
            raise ValueError(f"{name} evaluates different scenario rows")


def pair_average(error, pair_id):
    """Mean per-endpoint-pair row error, then averaged over pairs."""
    _, inverse = np.unique(pair_id, return_inverse=True)
    return np.bincount(inverse, weights=error.mean(1)) / np.bincount(inverse)


def scoped_metrics(runs, profile, cap=None):
    """Pair-average and scenario MAE, averaged over seeds, for one profile.

    With ``cap`` set, evaluation scenarios whose max |label| exceeds the cap
    are dropped from the metric (they were also dropped from clean training).
    """
    pair_values, scenario_values = [], []
    for labels, error, pair_id, prof, _scen, _fold in runs:
        mask = prof == profile
        if cap is not None:
            mask &= ~(np.max(np.abs(labels), axis=1) > cap)
        pair_values.append(pair_average(error[mask], pair_id[mask]).mean())
        scenario_values.append(error[mask].mean())
    return {
        "pair_average_mae": float(np.mean(pair_values)),
        "scenario_mae": float(np.mean(scenario_values)),
        "per_seed_pair_average_mae": [float(v) for v in pair_values],
    }


def zero_metrics(runs, profile, cap=None):
    """The zero predictor's metrics on the same evaluation rows."""
    labels, _error, pair_id, prof, _scen, _fold = runs[0]
    mask = prof == profile
    if cap is not None:
        mask &= ~(np.max(np.abs(labels), axis=1) > cap)
    absolute = np.abs(labels)
    return {
        "pair_average_mae": float(pair_average(absolute[mask], pair_id[mask]).mean()),
        "scenario_mae": float(absolute[mask].mean()),
    }


def per_fold_improvement(runs, profile, cap=None):
    """Improvement over the zero predictor, one row per fold, per seed."""
    table = {}
    for seed, (labels, error, pair_id, prof, _scen, fold) in zip(SEEDS, runs):
        for f in range(FOLDS):
            mask = (prof == profile) & (fold == f)
            if cap is not None:
                mask &= ~(np.max(np.abs(labels), axis=1) > cap)
            if not mask.any():
                continue
            model = pair_average(error[mask], pair_id[mask]).mean()
            zero = pair_average(np.abs(labels)[mask], pair_id[mask]).mean()
            table.setdefault(int(f), []).append(1.0 - model / zero)
    return {
        fold: {"improvement_over_zero": float(np.mean(values)), "seeds": len(values)}
        for fold, values in table.items()
    }


def bootstrap_gain(candidate, reference, profile, reps, seed, cap=None):
    """Paired improvement of the candidate over the reference, by endpoint pair.

    Per pair, the per-seed mean difference in pair-average MAE is resampled
    across pairs. A positive value favors the candidate.
    """
    _, cand_err, cand_pair, cand_prof, _cs, _cf = candidate[0]
    pair_sets = []
    for cand, ref in zip(candidate, reference):
        labels, cand_error, pair_id, prof, _s, _f = cand
        _, ref_error, _p2, _p3, _s2, _f2 = ref
        mask = prof == profile
        if cap is not None:
            mask &= ~(np.max(np.abs(labels), axis=1) > cap)
        pairs, inverse = np.unique(pair_id[mask], return_inverse=True)
        cand_pair_mean = np.bincount(inverse, weights=cand_error[mask].mean(1)) / np.bincount(inverse)
        ref_pair_mean = np.bincount(inverse, weights=ref_error[mask].mean(1)) / np.bincount(inverse)
        pair_sets.append((pairs, ref_pair_mean - cand_pair_mean))
    pairs = pair_sets[0][0]
    if not all(np.array_equal(pairs, other) for other, _ in pair_sets[1:]):
        raise ValueError("Endpoint pairs differ across seeds within a run comparison")
    values = np.mean([difference for _p, difference in pair_sets], axis=0)
    gain = float(values.mean())
    if pairs.size < 2 or reps < 2:
        return {"endpoint_pairs": int(pairs.size), "improvement": gain, "ci95": [gain, gain]}
    rng = np.random.default_rng(seed)
    samples = []
    for start in range(0, reps, 128):
        draws = rng.integers(pairs.size, size=(min(128, reps - start), pairs.size))
        samples.append(values[draws].mean(axis=1))
    low, high = np.quantile(np.concatenate(samples), (0.025, 0.975))
    return {"endpoint_pairs": int(pairs.size), "improvement": gain, "ci95": [float(low), float(high)]}


def fmt(value):
    return "—" if value is None else f"{value:.4f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archived-gps", type=Path, required=True,
                        help="Archived multi-seed GraphGPS run (results/edge_seeds).")
    parser.add_argument("--archived-gine", type=Path, required=True,
                        help="Archived multi-seed GINE run (results/gine_attention).")
    parser.add_argument("--clean", type=Path, required=True,
                        help="Clean GraphGPS+GINE run (results/clean_cap10k).")
    parser.add_argument("--clean-l1", type=Path,
                        help="Optional clean run trained with L1 loss.")
    parser.add_argument("--cap", type=float, default=10000.0,
                        help="Label cap used by the clean runs and for the exclusion metric.")
    parser.add_argument("--profiles", nargs="+", type=int, default=(0, 1),
                        help="Profile indices to report, in order.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bootstrap-reps", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=13)
    args = parser.parse_args()
    if not (args.cap > 0):
        parser.error("--cap must be positive")
    if args.bootstrap_reps < 2:
        parser.error("--bootstrap-reps must be at least two")

    runs = {
        "archived": {"graphgps": load_run(args.archived_gps, "graphgps"),
                     "gine": load_run(args.archived_gine, "gine")},
        "clean": {model: load_run(args.clean, model) for model in ("graphgps", "gine")},
    }
    if args.clean_l1 is not None:
        runs["clean_l1"] = {model: load_run(args.clean_l1, model) for model in ("graphgps", "gine")}

    reference = runs["archived"]["graphgps"]
    for run_name, models in runs.items():
        if run_name == "archived" and "gine" in models:
            # The archived GINE run lives in a different root; check it too.
            check_alignment(reference, models["gine"], f"{run_name} gine")
        for model, model_runs in models.items():
            check_alignment(reference, model_runs, f"{run_name} {model}")

    titles = {0: "Normal load", 1: "High load"}
    report = {"cap": args.cap, "profiles": {}, "runs": sorted(runs)}
    lines = [
        "# Clean-training comparison",
        "",
        f"Extreme labels (max |path effect| > {args.cap:g} $/MWh) are excluded from "
        "clean training and validation only. Every run is scored on identical "
        "evaluation rows. MAE is in $/MWh; pairs receive equal weight; seeds are averaged.",
        "",
    ]
    for profile in args.profiles:
        title = titles.get(profile, f"Profile {profile}")
        scope = {}
        for scope_name, cap in (("all_eval_rows", None), ("excluding_extreme_eval", args.cap)):
            entry = {"zero": zero_metrics(reference, profile, cap)}
            for run_name, models in runs.items():
                for model, model_runs in models.items():
                    entry[f"{run_name}_{model}"] = scoped_metrics(model_runs, profile, cap)
            scope[scope_name] = entry
        gains = {
            "clean_gps_vs_archived_gps": bootstrap_gain(
                runs["clean"]["graphgps"], runs["archived"]["graphgps"],
                profile, args.bootstrap_reps, args.bootstrap_seed),
            "clean_gps_vs_clean_gine": bootstrap_gain(
                runs["clean"]["graphgps"], runs["clean"]["gine"],
                profile, args.bootstrap_reps, args.bootstrap_seed),
        }
        if "clean_l1" in runs:
            gains["clean_l1_vs_clean"] = {
                model: bootstrap_gain(
                    runs["clean_l1"][model], runs["clean"][model],
                    profile, args.bootstrap_reps, args.bootstrap_seed)
                for model in ("graphgps", "gine")
            }
        folds = {
            f"{run_name}_{model}": per_fold_improvement(model_runs, profile)
            for run_name, models in runs.items() for model, model_runs in models.items()
        }
        report["profiles"][str(profile)] = {
            "title": title, "scopes": scope, "gains": gains, "per_fold": folds,
        }

        for scope_name, entry in scope.items():
            zero = entry["zero"]
            lines.extend([
                f"## {title} — {scope_name}",
                "",
                "| Run | Pair-average MAE | Scenario MAE | Improvement over zero |",
                "|---|---:|---:|---:|",
                f"| Zero | {fmt(zero['pair_average_mae'])} | {fmt(zero['scenario_mae'])} | — |",
            ])
            for key, values in entry.items():
                if key == "zero":
                    continue
                gain = 1.0 - values["pair_average_mae"] / zero["pair_average_mae"]
                lines.append(
                    f"| {key.replace('_', ' ')} | {fmt(values['pair_average_mae'])} "
                    f"| {fmt(values['scenario_mae'])} | {gain:+.1%} |"
                )
            lines.append("")
        lines.extend([
            f"### {title} — paired bootstrap over endpoint pairs",
            "",
            "| Comparison | Improvement [95% CI] | Endpoint pairs |",
            "|---|---:|---:|",
        ])
        for name, gain in gains.items():
            if "improvement" not in gain:
                for model, model_gain in gain.items():
                    low, high = model_gain["ci95"]
                    lines.append(f"| {name} ({model}) | {model_gain['improvement']:+.4f} "
                                 f"[{low:+.4f}, {high:+.4f}] | {model_gain['endpoint_pairs']} |")
            else:
                low, high = gain["ci95"]
                lines.append(f"| {name} | {gain['improvement']:+.4f} [{low:+.4f}, {high:+.4f}] "
                             f"| {gain['endpoint_pairs']} |")
        lines.extend([
            "",
            f"### {title} — per-fold improvement over zero (pair-average MAE)",
            "",
            "| Run | " + " | ".join(f"Fold {f}" for f in range(FOLDS)) + " |",
            "|---|" + "---:|" * FOLDS,
        ])
        fold_keys = [f"{run}_{model}" for run in runs for model in ("graphgps", "gine")]
        for key in fold_keys:
            if key not in folds:
                continue
            cells = [folds[key][f]["improvement_over_zero"] if f in folds[key] else None
                     for f in range(FOLDS)]
            lines.append(f"| {key.replace('_', ' ')} | " + " | ".join(
                "—" if c is None else f"{c:+.1%}" for c in cells) + " |")
        lines.append("")

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.md").write_text("\n".join(lines), encoding="utf-8")
    (args.out / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved {args.out / 'report.md'} and {args.out / 'report.json'}", flush=True)


if __name__ == "__main__":
    main()
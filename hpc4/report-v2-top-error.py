"""Score V2 signed price-change MAE on the true Top-5 and Top-10 buses."""

import argparse
import json
import os
import runpy
from pathlib import Path

import numpy as np


KS = (5, 10)
SEEDS = (13, 42, 2026)
TABLE_LABELS = {
    "zero": "Zero change (all nodes tied)",
    "gps": "GraphGPS",
    "gps_pe_se": "GraphGPS + endpoint PE + RWSE",
    "gps_pe_only": "GraphGPS + endpoint PE only",
    "gps_rwse_only": "GraphGPS + RWSE only",
    "mlp": "Flat MLP",
    "gine5": "GINE, 5 layers",
    "resgated_mean": "ResGated + global mean",
    "gdt": "GDT",
    "hom_mpnn": "Hom-MPNN",
}


def memberships(values):
    magnitude = np.abs(values)
    cuts = np.partition(magnitude, [magnitude.shape[1] - k for k in KS], axis=1)
    weights = []
    for k in KS:
        boundary = cuts[:, -k, None]
        above = magnitude > boundary
        tied = magnitude == boundary
        share = (k - above.sum(axis=1, keepdims=True)) / tied.sum(axis=1, keepdims=True)
        weights.append(above + tied * share)
    return weights


def verify_fit(meta, ref, archive, label, model, seed, fold):
    config = meta["training_config"]
    base = ref["training_config"]
    if (
        meta["target"] != "path" or meta["retain_new_line_inputs"] is not True
        or meta["training_seed"] != seed or meta["fold"] != fold
        or meta["label_filter"] != archive["filter_by_fold"][str(fold)]
        or any(meta[key] != ref[key] for key in (
            "training_groups", "validation_groups", "evaluation_groups"
        ))
        or any(config.get(key) != value for key, value in base.items() if key not in {
            "trainer_sha256", "models", "layers", "hidden", "mask_estimated_flow",
        })
        or config["models"] != [model]
        or meta["models"][model]["seed"] != seed + 9973 * fold
    ):
        raise ValueError(f"V2 fit metadata differs for {label}/{seed}/{fold}")
    if label in archive["models"]:
        fit = next(record for record in archive["models"][label]
                   if (record["training_seed"], record["fold"]) == (seed, fold))
        saved = {"training_seed": seed, "fold": fold, **meta["models"][model]}
        if fit != saved:
            raise ValueError(f"Archived fit differs for {label}/{seed}/{fold}")


def read_scores(specs, archive, digest, base):
    scores = {}
    profiles, pairs, amplitudes, scenario_ids, zero = [], [], [], [], []
    for fold in range(5):
        tag = f"fold_{fold}"
        first = base / "predictions/gps/seed_13" / tag
        with np.load(first.with_suffix(".npz"), allow_pickle=False) as data:
            if digest(data) != archive["test_fold_digests"][tag]:
                raise ValueError(f"V2 reference hashes differ at {first}")
            for key, column in (("profile", profiles), ("pair_id", pairs), ("scenario_id", scenario_ids)):
                column.append(data[key])
            truth = data["y"]
        amplitudes.append(np.abs(truth).mean(axis=1, dtype=np.float64))
        reference = memberships(truth)
        zero.append(np.stack([(weight * np.abs(truth)).sum(axis=1) / k
                              for k, weight in zip(KS, reference)]))
        for label, (root, model, key) in specs.items():
            fold_scores = []
            for seed in SEEDS:
                path = root / f"seed_{seed}" / tag
                meta = json.loads(path.with_suffix(".json").read_text())
                base_meta = json.loads(
                    (base / f"predictions/gps/seed_{seed}/{tag}.json").read_text()
                )
                verify_fit(meta, base_meta, archive, label, model, seed, fold)
                with np.load(path.with_suffix(".npz"), allow_pickle=False) as data:
                    if digest(data) != archive["test_fold_digests"][tag]:
                        raise ValueError(f"V2 row or label hashes differ at {path}")
                    predicted = data[key]
                if predicted.shape != truth.shape or not np.isfinite(predicted).all():
                    raise ValueError(f"Invalid prediction at {path}")
                error = np.abs(predicted.astype(np.float64) - truth)
                fold_scores.append(np.stack([
                    (weight * error).sum(axis=1) / k for k, weight in zip(KS, reference)
                ]))
            scores.setdefault(label, []).append(np.stack(fold_scores))
    by_model = {label: np.concatenate(folds, axis=-1) for label, folds in scores.items()}
    profiles, pairs, amplitudes, scenario_ids = map(
        np.concatenate, (profiles, pairs, amplitudes, scenario_ids)
    )
    if len(scenario_ids) != 75550 or len(np.unique(scenario_ids)) != 75550:
        raise ValueError("Expected 75,550 distinct held-out scenarios")
    by_model["zero"] = np.broadcast_to(
        np.concatenate(zero, axis=1), by_model["gps"].shape
    )
    return by_model, profiles, pairs, amplitudes


def summarize(by_model, profiles, pairs, amplitudes, group_means, interval):
    cohorts = {}
    for name, mask, count in (
        ("normal", profiles == 0, 51840),
        ("high", profiles == 1, 23710),
        ("high_without_11", (profiles == 1) & (amplitudes <= 500), 23699),
    ):
        groups = pairs[mask]
        if mask.sum() != count or np.unique(groups).size != 360:
            raise ValueError(f"Unexpected V2 cohort size for {name}")
        results = {}
        reference = by_model["gps"][..., mask]
        for label, values in by_model.items():
            selected = values[..., mask]
            metrics = {}
            for idx, k in enumerate(KS):
                per_seed = [float(group_means(row, groups).mean()) for row in selected[:, idx]]
                metrics[f"top_{k}"] = {
                    "mae": float(np.mean(per_seed)),
                    "median_scenario_mae": float(np.median(selected[:, idx].mean(axis=0))),
                    "per_seed": dict(zip(SEEDS, per_seed)),
                    "vs_graphgps": interval(
                        (reference[:, idx] - selected[:, idx]).mean(axis=0), groups, 10000, 1234
                    ),
                    "vs_flat_mlp": interval(
                        (by_model["mlp"][:, idx, mask] - selected[:, idx]).mean(axis=0), groups, 10000, 1234
                    ),
                }
            results[label] = metrics
        cohorts[name] = {"scenarios": count, "endpoint_pairs": 360, "models": results}
    return cohorts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, type=Path, help="Original V2 HPC4 run")
    parser.add_argument("--joint", required=True, type=Path, help="Joint PE and RWSE run")
    parser.add_argument("--archive", required=True, type=Path, help="Validated V2 report with available encoding variants")
    parser.add_argument("--controls", type=Path, help="Single-encoding V2 run")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    archive = json.loads(args.archive.read_text())
    settings = runpy.run_path(str(args.base / "hpc4/report-v2.py"))["CONFIGURATIONS"]
    evaluation = runpy.run_path(str(args.base / "datacenter_interconnection/evaluation/report.py"))
    digest = runpy.run_path(str(args.base / "hpc4/collect-baselines.py"))["fold_digest"]
    specs = {label: (args.base / "predictions" / label, model, key)
             for label, (model, key, _, _) in settings.items()}
    specs["gps_pe_se"] = (args.joint / "predictions/gps_pe_se", "gps", "pred_graphgps")
    sources = {label: archive["training_job"] for label in settings}
    sources["gps_pe_se"] = archive["encoding_experiment"]["training_job"]
    if args.controls is not None:
        for label in ("gps_pe_only", "gps_rwse_only"):
            sources[label] = archive["encoding_controls"]["training_job"]
            specs[label] = (args.controls / "predictions" / label, "gps", "pred_graphgps")
    specs = {label: spec for label, spec in specs.items() if label in TABLE_LABELS}
    sources = {label: sources[label] for label in specs}
    scores = summarize(
        *read_scores(specs, archive, digest, args.base),
        evaluation["group_means"], evaluation["improvement_interval"],
    )
    report = {
        "source_training_jobs": sources, "report_job": os.environ.get("SLURM_JOB_ID"),
        "fold_digests": archive["test_fold_digests"], "seeds": SEEDS, "scores": scores,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "v2-118-bus-top-error.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Scored {len(specs)} learned configurations and Zero on all 75,550 V2 scenarios.")


if __name__ == "__main__":
    main()

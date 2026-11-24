"""Score the frozen IEEE 118-bus V2 predictions for Top-5 and Top-10 overlap."""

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
    profiles, pairs, amplitudes, scenario_ids = [], [], [], []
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
                fold_scores.append(np.stack([
                    (actual * estimated).sum(axis=1)
                    for actual, estimated in zip(reference, memberships(predicted))
                ]))
            scores.setdefault(label, []).append(np.stack(fold_scores))
    by_model = {label: np.concatenate(folds, axis=-1) for label, folds in scores.items()}
    profiles, pairs, amplitudes, scenario_ids = map(
        np.concatenate, (profiles, pairs, amplitudes, scenario_ids)
    )
    if len(scenario_ids) != 75550 or len(np.unique(scenario_ids)) != 75550:
        raise ValueError("Expected 75,550 distinct held-out scenarios")
    by_model["zero"] = np.broadcast_to(
        (np.square(KS) / truth.shape[1])[None, :, None], by_model["gps"].shape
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
                    "mean_hits": float(np.mean(per_seed)),
                    "per_seed": dict(zip(SEEDS, per_seed)),
                    "vs_graphgps": interval(
                        (selected[:, idx] - reference[:, idx]).mean(axis=0), groups, 10000, 1234
                    ),
                }
            results[label] = metrics
        cohorts[name] = {"scenarios": count, "endpoint_pairs": 360, "models": results}
    return cohorts


def markdown(cohorts, sources):
    lines = [
        "# IEEE 118-bus V2 Top-5 and Top-10",
        "",
        "For each held-out scenario, rank the 118 original buses by absolute Dual minus Split-Load "
        "price difference. The scores below are the mean number of buses appearing in both the "
        "true and predicted Top-k lists. Higher is better. At each list's cutoff, exactly tied "
        "buses share the remaining slots equally. The reported overlap averages over independent "
        "uniform tie-breaking in the two lists. An all-zero model therefore gives the random "
        "shortlist expectation of k²/118.",
        "",
        "Scores average scenarios within each endpoint pair, give the 360 pairs equal weight, "
        "and average the scores from seeds 13, 42, and 2026. Predictions are scored separately "
        "for each seed. The detailed JSON contains 95% paired bootstrap intervals for differences "
        "in overlap relative to GraphGPS, resampling endpoint pairs.",
        "",
        "| Configuration | Normal Top-5 | Normal Top-10 | High-load Top-5 | High-load Top-10 |",
        "|---|---:|---:|---:|---:|",
    ]
    for label, title in TABLE_LABELS.items():
        if label in cohorts["high"]["models"]:
            values = [cohorts[name]["models"][label][f"top_{k}"]["mean_hits"]
                      for name in ("normal", "high") for k in KS]
            lines.append(f"| {title} | " + " | ".join(f"{v:.3f}" for v in values) + " |")
    lines += [
        "",
        "The full high-load set includes all 23,710 feasible scenarios. The detailed JSON also "
        "contains the sensitivity scores excluding the same 11 scenarios as the V2 MAE report.",
        "",
        "Training jobs " + ", ".join(sorted(set(sources.values()))) + ".",
    ]
    return "\n".join(lines) + "\n"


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
    scores = summarize(
        *read_scores(specs, archive, digest, args.base),
        evaluation["group_means"], evaluation["improvement_interval"],
    )
    report = {
        "source_training_jobs": sources, "report_job": os.environ.get("SLURM_JOB_ID"),
        "fold_digests": archive["test_fold_digests"], "seeds": SEEDS, "scores": scores,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "v2-118-bus-topk.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    (args.out / "v2-118-bus-topk.md").write_text(markdown(scores, sources))
    print(f"Scored {len(specs)} learned configurations and Zero on all 75,550 V2 scenarios.")


if __name__ == "__main__":
    main()

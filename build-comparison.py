"""Build the IEEE 118-bus comparison after aligning all models out of fold."""

import argparse
import json
import runpy
from pathlib import Path

import numpy as np


collect = runpy.run_path(str(Path(__file__).parent / "hpc4/collect-baselines.py"))["collect"]
evaluation = runpy.run_path(
    str(Path(__file__).parent / "datacenter_interconnection/evaluation/report.py")
)
group_means = evaluation["group_means"]
interval = evaluation["improvement_interval"]

NAMES = {
    "zero": "Zero change",
    "mlp": "Flat MLP",
    "gine3": "GINE, 3 layers",
    "gine5": "GINE, 5 layers",
    "gine8": "GINE, 8 layers",
    "resgated": "Local ResGated",
    "resgated_mean": "ResGated + global mean",
    "gdt": "GDT, task-adapted",
    "hom_mpnn": "Hom-MPNN, 5 layers (adapted)",
    "gps": "GraphGPS, 3 layers",
}
COMPARISONS = (
    ("mlp", "gps"),
    ("gine3", "gps"),
    ("gine5", "gps"),
    ("gine8", "gps"),
    ("hom_mpnn", "gps"),
    ("gine5", "hom_mpnn"),
    ("resgated", "resgated_mean"),
    ("resgated_mean", "gps"),
    ("gdt", "gps"),
    ("resgated_mean", "gdt"),
)
SEEDS = (13, 42, 2026)


def summarize(errors, pairs):
    mae, centered = errors.mean(axis=0, dtype=np.float64)
    return {
        "endpoint_pair_mae": float(group_means(mae, pairs).mean()),
        "endpoint_pair_centered_mae": float(group_means(centered, pairs).mean()),
        "scenario_mae": float(mae.mean()),
        "median_scenario_mae": float(np.median(mae)),
        "p95_scenario_mae": float(np.quantile(mae, 0.95)),
        "per_seed_endpoint_pair_mae": {
            seed: float(group_means(values, pairs).mean())
            for seed, values in zip(SEEDS, errors[:, 0])
        },
    }


def evaluate(packet, models):
    pairs = packet["pair_id"]
    profile = packet["profile"]
    zero_error = packet["zero_error"]
    by_model = {"zero": np.broadcast_to(zero_error, (3, *zero_error.shape))}
    by_model.update({name: packet[name] for name in models})
    high = profile == 1
    trimmed = high & (zero_error[0] <= 500)
    reports = {}
    for scope, mask in (("normal", profile == 0), ("high_load", high), ("high_without_11", trimmed)):
        selected_pairs = pairs[mask]
        if mask.sum() != {"normal": 51840, "high_load": 23710, "high_without_11": 23699}[scope]:
            raise ValueError(f"Unexpected evaluation cohort for {scope}")
        scores = {name: err[..., mask] for name, err in by_model.items()}
        comparisons = {}
        for ref, new in COMPARISONS:
            if ref in scores and new in scores:
                gap = scores[ref].astype(np.float64) - scores[new]
                comparisons[f"{ref}_minus_{new}"] = {
                    metric: interval(gap[:, k].mean(axis=0), selected_pairs, 10000, 1234)
                    for k, metric in enumerate(("mae", "centered_mae"))
                }
        reports[scope] = {
            "scenarios": int(mask.sum()),
            "endpoint_pairs": int(np.unique(pairs[mask]).size),
            "models": {name: summarize(err, selected_pairs) for name, err in scores.items()},
            "paired_improvements": comparisons,
        }
    return reports


def write_markdown(path, report):
    models = report["models"]
    scores = report["scores"]
    normal = scores["normal"]["models"]
    high = scores["high_load"]["models"]
    trimmed = scores["high_without_11"]["models"]
    lines = [
        "# IEEE 118-bus model comparison",
        "",
        "The target is the nodal price difference between Dual and Split-Load for the 118 original buses. "
        "Errors are in USD/MWh. The five held-out folds are grouped by endpoint pair. "
        "Learned models use three training seeds (13, 42 and 2026) and the same preconnection inputs.",
        "",
        "| Method | Parameters | Normal MAE | High-load MAE | High-load median | High-load P95 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key, label in NAMES.items():
        if key not in models:
            continue
        count = models[key]["parameters"]
        lines.append(
            f"| {label} | {count:,} | {normal[key]['endpoint_pair_mae']:.3f} | "
            f"{high[key]['endpoint_pair_mae']:.3f} | {high[key]['median_scenario_mae']:.3f} | "
            f"{high[key]['p95_scenario_mae']:.3f} |"
        )
    lines.extend([
        "",
        "The two MAE columns weight endpoint pairs equally. The median and P95 weight test scenarios "
        "equally and use each scenario's average error across seeds.",
        "",
        "## Paired high-load comparisons",
        "",
        "| Reference | Candidate | MAE reduction | 95% interval |",
        "|---|---|---:|---:|",
    ])
    for ref, new in COMPARISONS:
        if ref not in models or new not in models:
            continue
        cmp = scores["high_load"]["paired_improvements"][f"{ref}_minus_{new}"]["mae"]
        low, upper = cmp["ci95"]
        lines.append(f"| {NAMES[ref]} | {NAMES[new]} | {cmp['improvement']:+.3f} | [{low:+.3f}, {upper:+.3f}] |")
    lines.extend([
        "",
        "Positive values favor the candidate. The paired bootstrap resamples the 360 endpoint groups "
        "after averaging errors across seeds.",
        "",
        "## Sensitivity to the 11 largest high-load scenarios",
        "",
        "The primary comparison uses all 23,710 paired-feasible high-load scenarios. "
        "This sensitivity check excludes the 11 scenarios with a mean absolute true price difference "
        "above 500 USD/MWh. The threshold is an exploratory definition of the tail.",
        "",
        "| Method | High-load MAE on full set | High-load MAE with tail excluded |",
        "|---|---:|---:|",
    ])
    for key, label in NAMES.items():
        if key not in models:
            continue
        lines.append(
            f"| {label} | {high[key]['endpoint_pair_mae']:.3f} | "
            f"{trimmed[key]['endpoint_pair_mae']:.3f} |"
        )
    lines.extend([
        "",
        "## Training and model variants",
        "",
        "- Both ResGated models use three layers, identical width and parameter count. "
        "The pooled model broadcasts a graph mean following each local gated update.",
        "- GDT uses three node-token attention blocks with a learned bias from directed line "
        "descriptors and shortest-path distance on the edited graph. Parallel line bias terms are summed.",
        "- Hom-MPNN uses five local layers, a width of 60, and updates directed line embeddings "
        "before aggregating at buses. The existing encoders and regression head are shared with "
        "the grid experiment and all 118 original buses are scored.",
        "- The test scenarios and their price labels match exactly across runs.",
        f"- HPC4 training job IDs: {', '.join(map(str, report['hpc4_jobs']))}.",
        "",
        "## Earlier five-fold comparison with Flat MLP",
        "",
        "Both rows use preconnection flow features and one training run per fold. "
        "The results come from the earlier experiment configuration.",
        "",
        "| Method | Parameters | Normal MAE | High-load MAE |",
        "|---|---:|---:|---:|",
        "| Flow-informed Flat MLP | 440,310 | 1.420 | 21.733 |",
        "| Flow-informed GraphGPS | 131,460 | 0.994 | 21.035 |",
        "",
        "[Hom-MPNN, Rajaei et al.](https://arxiv.org/html/2510.20591v2#S3.SS3) · "
        "[ResGated power-flow benchmark](https://arxiv.org/html/2610.38985v1) · "
        "[GDT at NeurIPS 2025](https://papers.nips.cc/paper_files/paper/2025/hash/f79df6cbc6e5f708440004fad7ef64cc-Abstract-Conference.html)",
    ])
    if "mlp" in models:
        position = lines.index("## Earlier five-fold comparison with Flat MLP")
        lines[position:position] = [
            "The matched Flat MLP flattens the same node and line feature arrays. It uses the same "
            "training file, data, folds, seeds and training settings as the three-layer GraphGPS "
            "control. Flat MLP has 440,310 trainable parameters and GraphGPS has 131,460.",
            "",
        ]
    if "archived_three_layer_scores" in report:
        position = lines.index("## Earlier five-fold comparison with Flat MLP")
        lines[position:position] = [
            "The main table uses all HPC4 fits. The three-layer fits used the same training file, frozen folds, "
            "input files, PyTorch version, precision and GPU model as the five- and eight-layer fits.",
            "",
            "| Three-layer method | Archived teammate high-load MAE | Matched HPC4 high-load MAE |",
            "|---|---:|---:|",
            *[
                f"| {NAMES[name]} | {report['archived_three_layer_scores']['high_load']['models'][name]['endpoint_pair_mae']:.3f} | "
                f"{high[name]['endpoint_pair_mae']:.3f} |"
                for name in ("gine3", "gps")
            ],
            "",
        ]
    else:
        position = lines.index("## Earlier five-fold comparison with Flat MLP")
        lines[position:position] = [
            "GINE-3 and GraphGPS use the teammate's archived fits. The other learned models ran on HPC4.",
            "",
        ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--handoff", type=Path)
    source.add_argument("--team-packet", type=Path)
    parser.add_argument("--save-team-packet", type=Path)
    parser.add_argument("--packet", type=Path)
    parser.add_argument("--matched-three-layer", action="store_true",
                        help="Use HPC4 GINE-3 and GraphGPS from the comparison packet.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--hpc4-jobs", type=int, nargs="+", default=[])
    args = parser.parse_args()
    if args.team_packet is not None:
        with np.load(args.team_packet, allow_pickle=False) as archive:
            local = dict(archive)
    else:
        team = args.handoff / "results"
        team_specs = [
            ("gps", team / "edge_seeds", "gps", "pred_graphgps", "predictions"),
            ("gine3", team / "gine_attention", "gine", "pred_gine", "predictions"),
        ]
        local = collect(team_specs, team / "path_flow/predictions")
    if args.save_team_packet is not None:
        np.savez_compressed(args.save_team_packet, **local)
    meta = json.loads(local.pop("metadata").item())
    if args.packet is None:
        print(json.dumps(evaluate(local, meta["models"]), indent=2))
        return
    archived = None
    with np.load(args.packet, allow_pickle=False) as remote:
        remote_meta = json.loads(remote["metadata"].item())
        overlap = meta["models"].keys() & remote_meta["models"].keys()
        expected_overlap = {"gine3", "gps"} if args.matched_three_layer else set()
        if overlap != expected_overlap:
            raise ValueError(f"Unexpected model overlap between HPC4 and the teammate archive: {sorted(overlap)}")
        if meta["fold_digests"] != remote_meta["fold_digests"]:
            raise ValueError("HPC4 and teammate fold row or label bytes differ")
        for field in ("scenario_id", "pair_id", "profile", "zero_error"):
            if not np.array_equal(local[field], remote[field]):
                raise ValueError(f"HPC4 and teammate values differ for {field}")
        if args.matched_three_layer:
            for name in expected_overlap:
                if any(row["layers"] != 3 or row["mixed_precision"] != "bfloat16"
                       for row in remote_meta["models"][name]):
                    raise ValueError(f"Unexpected depth or precision for {name}")
            archived = evaluate(local, meta["models"])
        for name in remote_meta["models"]:
            local[name] = remote[name]
    records = {**meta["models"], **remote_meta["models"]}
    models = {"zero": {"parameters": 0}}
    for name, folds in records.items():
        parameter_counts = {row["parameter_count"] for row in folds}
        if len(folds) != 15 or len(parameter_counts) != 1:
            raise ValueError(f"{name} has incomplete runs or changing parameter counts")
        models[name] = {
            "parameters": parameter_counts.pop(),
            "median_seconds_per_epoch": float(np.median([
                row["duration_seconds"] / row["epochs_run"] for row in folds
            ])),
            "folds": folds,
        }
    report = {
        "hpc4_jobs": args.hpc4_jobs,
        "test_fold_digests": meta["fold_digests"],
        "models": models,
        "scores": evaluate(local, models.keys() - {"zero"}),
    }
    if archived is not None:
        report["archived_three_layer_scores"] = archived
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "118-bus-model-comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    write_markdown(args.out / "118-bus-model-comparison.md", report)


if __name__ == "__main__":
    main()

"""Compare GraphGPS with node-specific and shared global queries."""

import argparse
import json
import runpy
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--folds", type=Path, required=True)
    parser.add_argument("--reference-packet", type=Path, required=True)
    parser.add_argument("--reference-job", type=int, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    reporting = runpy.run_path(str(root / "build-comparison.py"))
    shared_key = "gps_shared_query"
    shared = reporting["collect"](
        [(shared_key, args.run / "predictions", shared_key, "pred_gps_shared_query", "")],
        args.folds,
    )
    shared_meta = json.loads(shared["metadata"].item())
    with np.load(args.reference_packet, allow_pickle=False) as data:
        reference_meta = json.loads(data["metadata"].item())
        reference = data["gps"]
        local = data["gine3"]
        if shared_meta["fold_digests"] != reference_meta["fold_digests"] or any(
            not np.array_equal(shared[field], data[field])
            for field in ("scenario_id", "pair_id", "profile", "zero_error")
        ):
            raise ValueError("Test folds, scenario identities or target values differ")
    metadata = {"gps": reference_meta["models"]["gps"], shared_key: shared_meta["models"][shared_key]}
    for name, folds in metadata.items():
        model_settings = {(r["layers"], r["parameter_count"], r["mixed_precision"]) for r in folds}
        if len(folds) != 15 or model_settings != {(3, 131460, "bfloat16")}:
            raise ValueError(f"{name} did not use the matched architecture size and precision")

    high = shared["profile"] == 1
    profiles = (
        ("Normal", ~high, 51840),
        ("High load", high, 23710),
        ("High load excluding 11 extreme scenarios", high & (shared["zero_error"][0] <= 500), 23699),
    )
    models = {
        "GINE, 3 layers": local,
        "GraphGPS, shared query": shared[shared_key],
        "GraphGPS, node-specific queries": reference,
    }
    scores = {}
    for profile, selected, count in profiles:
        pairs = shared["pair_id"][selected]
        if selected.sum() != count or np.unique(pairs).size != 360:
            raise ValueError(f"Unexpected cohort for {profile}")
        gap = shared[shared_key][..., selected].astype(np.float64) - reference[..., selected]
        scores[profile] = {
            "scenarios": count,
            "scores": {
                name: reporting["summarize"](values[..., selected], pairs)
                for name, values in models.items()
            },
            "shared_minus_node_specific": {
                metric: reporting["interval"](gap[:, axis].mean(axis=0), pairs, 10000, 1234)
                for axis, metric in enumerate(("mae", "centered_mae"))
            },
        }

    job = int((args.run / "job-id.txt").read_text().strip().split(";")[0])
    code = (args.run / "commit.txt").read_text().strip()
    report = {
        "shared_query_job": job,
        "node_specific_query_job": args.reference_job,
        "commit": code,
        "fold_digests": shared_meta["fold_digests"],
        "training": metadata,
        "profiles": scores,
    }
    (args.run / "shared-query-118.json").write_text(json.dumps(report, indent=2) + "\n")
    lines = [
        "# GraphGPS shared-query control on IEEE 118-bus",
        "",
        "The target is the Dual minus Split-Load nodal price difference in USD/MWh. "
        "Both GraphGPS models use three GINE layers, 131,460 parameters, the same preconnection inputs, "
        "the same frozen endpoint-pair folds, seeds 13, 42 and 2026, and the same HPC4 GPU model.",
        "",
        "The shared-query model takes the mean of the input node representations in each layer. "
        "It uses that mean as one query against the individual node keys and values and broadcasts "
        "the resulting attention output to every node. The local branch and per-node residual, "
        "normalization and prediction operations use the original architecture. GINE uses local propagation.",
        "",
        "## Test results",
        "",
        "| Cohort | Model | Endpoint-pair MAE | Scenario median MAE | Scenario P95 MAE |",
        "|---|---|---:|---:|---:|",
    ]
    for profile, result in scores.items():
        for model, score in result["scores"].items():
            lines.append(
                f"| {profile} | {model} | {score['endpoint_pair_mae']:.3f} | "
                f"{score['median_scenario_mae']:.3f} | {score['p95_scenario_mae']:.3f} |"
            )
    lines.extend([
        "",
        "MAE weights the 360 endpoint pairs equally. The median and P95 weight scenarios equally "
        "after averaging each scenario's error across seeds. The sensitivity cohort excludes 11 high-load "
        "scenarios whose true mean absolute price difference exceeds 500 USD/MWh.",
        "",
        "| Cohort | MAE reduction from node-specific queries | Paired 95% interval |",
        "|---|---:|---:|",
    ])
    for profile, result in scores.items():
        comparison = result["shared_minus_node_specific"]["mae"]
        lower, upper = comparison["ci95"]
        lines.append(
            f"| {profile} | {comparison['improvement']:+.3f} | [{lower:+.3f}, {upper:+.3f}] |"
        )
    lines.extend([
        "",
        "Positive values favor node-specific queries. The paired bootstrap resamples endpoint pairs.",
        "",
        f"Shared-query HPC4 job `{job}` used code commit `{code}`. "
        f"The node-specific and GINE runs came from matched HPC4 job `{args.reference_job}`.",
        "",
    ])
    (args.run / "shared-query-118.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()

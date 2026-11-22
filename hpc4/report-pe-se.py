"""Pair the v2 GraphGPS encoding run with archived baseline predictions."""

import argparse
import hashlib
import json
import os
import runpy
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent.parent
SEEDS = (13, 42, 2026)
LABEL = "gps_pe_se"
TITLE = "GraphGPS + endpoint PE + RWSE"
BASE_REPORT = ROOT / "docs/experiment-results/v2-118-bus"
PARAMETERS = 131780


def verify_training(baseline, encoded, report, trainer_hash, mask=None):
    for seed in SEEDS:
        for fold in range(5):
            subpath = f"seed_{seed}/fold_{fold}.json"
            old = json.loads((baseline / subpath).read_text())
            new = json.loads((encoded / subpath).read_text())
            old_config = old["training_config"].copy()
            new_config = new["training_config"].copy()
            base_hashes = {key: old_config[key] for key in report["file_hashes"]}
            if base_hashes != report["file_hashes"]:
                raise ValueError(f"Baseline differs from the archived v2 run at {subpath}")
            if old_config.pop("trainer_sha256") == trainer_hash:
                raise ValueError("The experiment must record its new trainer hash.")
            if new_config.pop("trainer_sha256") != trainer_hash:
                raise ValueError(f"Unexpected encoding trainer at {subpath}")
            if (
                new_config.pop("endpoint_pe_rwse", False) is not True
                or new_config.pop("mask_graph_encoding", None) != mask
                or new_config != old_config
            ):
                raise ValueError(f"Training configuration differs at {encoded / subpath}")
            for key in ("label_filter", "training_target_std", "runtime"):
                if new[key] != old[key]:
                    raise ValueError(f"Different {key} at {subpath}")
            if old["label_filter"] != report["filter_by_fold"][str(fold)]:
                raise ValueError(f"Different v2 label filter at {subpath}")
            model = new["models"]["gps"]
            if model["parameter_count"] != PARAMETERS or model["mixed_precision"] != "bfloat16":
                raise ValueError(f"Unexpected model size or precision at {subpath}")


def scored_cohorts(packet):
    high = packet["profile"] == 1
    return {
        "normal": packet["profile"] == 0,
        "high": high,
        "high_without_11": high & (packet["zero_error"][0] <= 500),
    }


def verify_scores(archived, metrics, context):
    for key, value in metrics.items():
        if isinstance(value, dict):
            matches = all(np.isclose(item, archived[key][str(seed)], atol=1e-10, rtol=0)
                          for seed, item in value.items())
        else:
            matches = np.isclose(value, archived[key], atol=1e-10, rtol=0)
        if not matches:
            raise ValueError(f"Archived scores differ for {context}/{key}")


def add_scores(report, packet, scoring):
    report["models"][LABEL] = json.loads(packet["metadata"].item())["models"][LABEL]
    for cohort, mask in scored_cohorts(packet).items():
        result = report["scores"][cohort]
        pairs = packet["pair_id"][mask]
        if mask.sum() != result["scenarios"] or np.unique(pairs).size != 360:
            raise ValueError(f"Unexpected evaluation cohort: {cohort}")
        baseline = packet["gps"][..., mask].astype(np.float64)
        candidate = packet[LABEL][..., mask].astype(np.float64)
        verify_scores(result["metrics"]["gps"], scoring["summarize"](baseline, pairs), cohort)
        metrics = scoring["summarize"](candidate, pairs)
        metrics["relative_improvement_vs_zero"] = (
            1 - metrics["endpoint_pair_mae"] / result["metrics"]["zero"]["endpoint_pair_mae"]
        )
        result["metrics"][LABEL] = metrics
        differences = (baseline - candidate).mean(axis=0)
        result["paired_gaps"][f"gps_minus_{LABEL}"] = {
            key: scoring["interval"](values, pairs, 10000, 1234)
            for key, values in zip(("mae", "centered_mae"), differences)
        }


def comparison_markdown(source, report):
    normal, high, trimmed = (
        report["scores"][cohort]["metrics"][LABEL]
        for cohort in ("normal", "high", "high_without_11")
    )
    main_row = (
        f"| {TITLE} | {PARAMETERS:,} | {normal['endpoint_pair_mae']:.3f} | "
        f"{high['endpoint_pair_mae']:.3f} | {high['p95_scenario_mae']:.3f} |"
    )
    trimmed_row = f"| {TITLE} | {high['endpoint_pair_mae']:.3f} | {trimmed['endpoint_pair_mae']:.3f} |"
    paired_rows = iter(report["scores"][cohort]["paired_gaps"][f"gps_minus_{LABEL}"]["mae"]
                       for cohort in ("normal", "high", "high_without_11"))
    lines = []
    for line in source.splitlines():
        if TITLE in line or line.startswith("The encoding follow-up "):
            continue
        lines.append(line)
        if line.startswith("| GraphGPS | 131,460 |"):
            lines.append(main_row)
        elif line.startswith("| GraphGPS |") and line.count("|") == 4:
            lines.append(trimmed_row)
        elif line.startswith("| Zero change | GraphGPS |"):
            row = next(paired_rows)
            a, b = row["ci95"]
            lines.append(f"| GraphGPS | {TITLE} | {row['improvement']:+.3f} | [{a:+.3f}, {b:+.3f}] |")
    if sum(TITLE in line for line in lines) != 5:
        raise ValueError("Expected a main row, a sensitivity row, and three paired rows")
    job = report["encoding_experiment"]["training_job"]
    lines.extend([
        "",
        f"The encoding follow-up (HPC4 job `{job}`) adds two preconnection endpoint hop distances "
        "and 2-, 4-, and 8-step random-walk return probabilities on the candidate Dual graph. "
        "It reuses the v2 protocol and pairs all held-out predictions with archived GraphGPS. "
        "The five additional input channels add 320 parameters. This is a joint PE and SE comparison.",
    ])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="HPC4 output folder for the encoding run")
    parser.add_argument("baseline_run", type=Path, help="Original HPC4 v2 training output folder")
    parser.add_argument("data", type=Path, help="Dataset and frozen fold folder")
    args = parser.parse_args()

    report = json.loads(BASE_REPORT.with_suffix(".json").read_text())
    baseline = args.baseline_run / "predictions/gps"
    encoded = args.run / "predictions" / LABEL
    trainer_hash = hashlib.sha256((ROOT / "datacenter_interconnection/models.py").read_bytes()).hexdigest()
    verify_training(baseline, encoded, report, trainer_hash)

    scoring = runpy.run_path(str(ROOT / "build-comparison.py"))
    packet = scoring["collect"]([
        ("gps", baseline, "gps", "pred_graphgps", ""),
        (LABEL, encoded, "gps", "pred_graphgps", ""),
    ], args.data / "folds")
    digests = json.loads(packet["metadata"].item())["fold_digests"]
    if digests != report["test_fold_digests"]:
        raise ValueError("Evaluation row or label hashes differ from v2")
    add_scores(report, packet, scoring)
    report["encoding_experiment"] = {
        "training_job": (args.run / "train-job.txt").read_text().strip(),
        "report_job": os.environ.get("SLURM_JOB_ID"),
        "training_commit": (args.run / "code-commit.txt").read_text().strip(),
        "trainer_sha256": trainer_hash,
        "rwse_steps": [2, 4, 8],
        "pe": "Shortest-path hops from the two real endpoints on the preconnection graph",
    }
    rendered = comparison_markdown(BASE_REPORT.with_suffix(".md").read_text(), report)
    out = args.run / "summary"
    out.mkdir(exist_ok=True)
    (out / "v2-118-bus.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    (out / "v2-118-bus.md").write_text(rendered)
    print("Validated both 15-fit protocols and all 75,550 held-out scenarios.")


if __name__ == "__main__":
    main()

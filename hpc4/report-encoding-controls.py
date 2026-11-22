"""Compare V2 GraphGPS with neither, one, or both explicit encodings."""

import argparse
import hashlib
import json
import runpy
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent.parent
CONTROLS = {
    "gps_pe_only": ("GraphGPS + endpoint PE only", "rwse"),
    "gps_rwse_only": ("GraphGPS + RWSE only", "endpoint-pe"),
}
PAIRS = (
    ("gps", "gps_pe_only"),
    ("gps", "gps_rwse_only"),
    ("gps_pe_only", "gps_pe_se"),
    ("gps_rwse_only", "gps_pe_se"),
)


def summarize_controls(report, packet, scoring, encoding):
    report["models"].update(json.loads(packet["metadata"].item())["models"])
    for cohort, mask in encoding["scored_cohorts"](packet).items():
        pairs = packet["pair_id"][mask]
        scores = report["scores"][cohort]
        if mask.sum() != scores["scenarios"] or np.unique(pairs).size != 360:
            raise ValueError(f"Unexpected evaluation cohort: {cohort}")
        errors = {
            label: packet[label][..., mask].astype(np.float64)
            for label in ("gps", "gps_pe_se", *CONTROLS)
        }
        for label, values in errors.items():
            metrics = scoring["summarize"](values, pairs)
            if label in CONTROLS:
                metrics["relative_improvement_vs_zero"] = (
                    1 - metrics["endpoint_pair_mae"] / scores["metrics"]["zero"]["endpoint_pair_mae"]
                )
                scores["metrics"][label] = metrics
            else:
                encoding["verify_scores"](scores["metrics"][label], metrics, f"{cohort}/{label}")
        for reference, candidate in PAIRS:
            difference = (errors[reference] - errors[candidate]).mean(axis=0)
            scores["paired_gaps"][f"{reference}_minus_{candidate}"] = {
                key: scoring["interval"](values, pairs, 10000, 1234)
                for key, values in zip(("mae", "centered_mae"), difference)
            }


def render(source, report, joint):
    names = {"gps": "GraphGPS", "gps_pe_se": joint}
    names.update({label: name for label, (name, _) in CONTROLS.items()})
    normal, high, trimmed = (
        report["scores"][cohort]["metrics"]
        for cohort in ("normal", "high", "high_without_11")
    )
    lines = []
    paired_cohorts = iter(("normal", "high", "high_without_11"))
    control_rows = 0
    for line in source.splitlines():
        if line.startswith(f"| {joint} | 131,780 |"):
            for label in CONTROLS:
                lines.append(
                    f"| {names[label]} | 131,780 | {normal[label]['endpoint_pair_mae']:.3f} | "
                    f"{high[label]['endpoint_pair_mae']:.3f} | {high[label]['p95_scenario_mae']:.3f} |"
                )
                control_rows += 1
        elif line.startswith(f"| {joint} |") and line.count("|") == 4:
            for label in CONTROLS:
                lines.append(
                    f"| {names[label]} | {high[label]['endpoint_pair_mae']:.3f} | "
                    f"{trimmed[label]['endpoint_pair_mae']:.3f} |"
                )
                control_rows += 1
        lines.append(line)
        if line.startswith(f"| GraphGPS | {joint} |"):
            gaps = report["scores"][next(paired_cohorts)]["paired_gaps"]
            for reference, candidate in PAIRS:
                entry = gaps[f"{reference}_minus_{candidate}"]["mae"]
                low, high_ci = entry["ci95"]
                lines.append(
                    f"| {names[reference]} | {names[candidate]} | {entry['improvement']:+.3f} | "
                    f"[{low:+.3f}, {high_ci:+.3f}] |"
                )
                control_rows += 1
    if control_rows != 16:
        raise ValueError("Expected 16 rows covering the encoding controls")
    lines.extend([
        "",
        "The single-encoding controls keep the same input width as the joint model and zero "
        "the other encoding's channels throughout training and evaluation. Both controls "
        "were retrained for every matched fold and seed.",
    ])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("baseline_run", type=Path)
    parser.add_argument("joint_run", type=Path)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    encoding = runpy.run_path(str(ROOT / "hpc4/report-pe-se.py"))
    scoring = runpy.run_path(str(ROOT / "build-comparison.py"))
    archive = encoding["BASE_REPORT"]
    report = json.loads(archive.with_suffix(".json").read_text())
    labels = {
        "gps": args.baseline_run / "predictions/gps",
        "gps_pe_se": args.joint_run / "predictions/gps_pe_se",
        **{label: args.run / "predictions" / label for label in CONTROLS},
    }
    trainer_hash = hashlib.sha256((ROOT / "datacenter_interconnection/models.py").read_bytes()).hexdigest()
    verify = encoding["verify_training"]
    verify(labels["gps"], labels["gps_pe_se"], report, report["encoding_experiment"]["trainer_sha256"])
    for label, (_, mask) in CONTROLS.items():
        verify(labels["gps"], labels[label], report, trainer_hash, mask)
    packet = scoring["collect"]([
        (label, path, "gps", "pred_graphgps", "") for label, path in labels.items()
    ], args.data / "folds")
    if json.loads(packet["metadata"].item())["fold_digests"] != report["test_fold_digests"]:
        raise ValueError("Evaluation rows or labels differ from V2")
    summarize_controls(report, packet, scoring, encoding)
    report["encoding_controls"] = {
        "training_job": (args.run / "train-job.txt").read_text().strip(),
        "training_commit": (args.run / "code-commit.txt").read_text().strip(),
        "trainer_sha256": trainer_hash,
        "masked_channels": {label: mask for label, (_, mask) in CONTROLS.items()},
    }
    out = args.run / "summary"
    out.mkdir(exist_ok=True)
    md = render(archive.with_suffix(".md").read_text(), report, encoding["TITLE"])
    (out / "v2-118-bus.md").write_text(md)
    (out / "v2-118-bus.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("Validated four configurations across 60 fits and 75,550 matched scenarios.")


if __name__ == "__main__":
    main()

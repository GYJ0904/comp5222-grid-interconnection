"""Check archived folds and export compact errors for the GINE depth study."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np


SEEDS = (13, 42, 2026)
GROUPS = ("training_groups", "validation_groups", "evaluation_groups")
ROWS = ("scenario_id", "pair_id", "pair", "bg_id", "profile", "y")
PREDICTIONS = {"gine": "pred_gine", "gps": "pred_graphgps"}


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fingerprint(array):
    packed = np.ascontiguousarray(array)
    return {"shape": list(array.shape), "dtype": array.dtype.str,
            "sha256": hashlib.sha256(packed.view(np.uint8)).hexdigest()}


def pair_mean(values, pairs):
    _, groups = np.unique(pairs, return_inverse=True)
    return float(np.mean(np.bincount(groups, weights=values) / np.bincount(groups)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--depth-results", type=Path, required=True)
    parser.add_argument("--teammate-results", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((args.depth_results / "teammate-audit/manifest.json").read_text())
    hashes = {}
    with np.load(args.teammate_results / "base/ieee118/data.npz") as data:
        for key, expected in manifest["base"].items():
            if fingerprint(data[key]) != expected:
                raise ValueError(f"Teammate data differ from audited manifest at {key}")
    with np.load(args.teammate_results / "path_flow/flow_features.npz") as data:
        if fingerprint(data["edge_flow_features"]) != manifest["flow_feature_fingerprint"]:
            raise ValueError("Teammate flow features differ from audited manifest")
    specs = {
        "gine5": (args.depth_results / "gine-5", "", "gine", 5),
        "gine8": (args.depth_results / "gine-8", "", "gine", 8),
        "gine3": (args.teammate_results / "gine_attention", "predictions", "gine", 3),
        "gps": (args.teammate_results / "edge_seeds", "predictions", "gps", 3),
    }
    reference = []
    for fold in range(5):
        path = args.teammate_results / f"gine_attention/seed_13/predictions/fold_{fold}.npz"
        with np.load(path) as data:
            reference.append({key: data[key] for key in ROWS})
    packet = {key: np.concatenate([row[key] for row in reference]) for key in ROWS if key != "y"}
    if len(np.unique(packet["scenario_id"])) != len(packet["scenario_id"]):
        raise ValueError("Duplicated held-out scenarios")
    packet["zero_mae"] = np.concatenate([np.abs(row["y"].astype(np.float64)).mean(1) for row in reference])
    metadata = {}
    for name, (root, subdirectory, model, layers) in specs.items():
        seed_errors = []
        metadata[name] = []
        for seed in SEEDS:
            fold_errors = []
            for fold in range(5):
                path = root / f"seed_{seed}" / subdirectory / f"fold_{fold}"
                meta = json.loads(path.with_suffix(".json").read_text())
                frozen = manifest["frozen_folds"][fold]
                if any(meta[key] != frozen[key] for key in GROUPS):
                    raise ValueError(f"Group split mismatch at {path}")
                if meta["target"] != "path" or meta["retain_new_line_inputs"] is not True:
                    raise ValueError(f"Input or target setting mismatch at {path}")
                if meta["training_seed"] != seed or meta["models"][model]["seed"] != seed + 9973 * fold:
                    raise ValueError(f"Seed mismatch at {path}")
                if name in ("gine5", "gine8") and meta["models"][model]["layers"] != layers:
                    raise ValueError(f"Depth mismatch at {path}")
                with np.load(path.with_suffix(".npz")) as data:
                    if any(not np.array_equal(data[key], reference[fold][key]) for key in ROWS):
                        raise ValueError(f"Row identities or labels differ at {path}")
                    residual = data[PREDICTIONS[model]].astype(np.float64) - reference[fold]["y"]
                    if not np.isfinite(residual).all():
                        raise ValueError(f"Non-finite predictions at {path}")
                fold_errors.append(np.stack((np.abs(residual).mean(1),
                                             np.abs(residual - residual.mean(1, keepdims=True)).mean(1))))
                key = f"{name}/seed_{seed}/fold_{fold}"
                hashes[key] = {extension: file_hash(path.with_suffix(extension)) for extension in (".json", ".npz")}
                metadata[name].append({"training_seed": seed, "fold": fold, **meta["models"][model]})
                if name in ("gine5", "gine8"):
                    destination = args.out / "folds" / name / f"seed_{seed}"
                    destination.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(path.with_suffix(".json"), destination)
            seed_errors.append(np.concatenate(fold_errors, axis=1))
        packet[name] = np.stack(seed_errors)
    np.savez_compressed(args.out / "scenario_errors.npz", **packet)
    scores = {}
    for profile, label in enumerate(("normal", "high_load")):
        selected = packet["profile"] == profile
        scores[label] = {}
        for name in specs:
            values = packet[name][:, 0, selected].mean(0)
            scores[label][name] = {
                "endpoint_pair_mae": pair_mean(values, packet["pair_id"][selected]),
                "scenario_mae": float(values.mean()),
                "median_scenario_mae": float(np.median(values)),
                "p95_scenario_mae": float(np.quantile(values, 0.95)),
            }
    previous = json.loads((args.depth_results / "teammate-audit/paired_report.json").read_text())
    for profile, label in enumerate(("normal", "high_load")):
        for name in specs:
            old = previous["profiles"][manifest["profiles"][profile]]["mae"][name]
            if not np.isclose(scores[label][name]["endpoint_pair_mae"], old, rtol=0, atol=1e-10):
                raise ValueError(f"Recomputed MAE differs for {label} {name}")
    output = {"seeds": SEEDS, "folds": 5, "scenarios": len(packet["scenario_id"]),
              "labels_checked_per_run": sum(row["y"].size for row in reference),
              "all_60_model_folds_aligned": True, "teammate_files_match_audited_manifest": True,
              "error_array_axes": ["training_seed", "mae_or_centered_mae", "scenario"],
              "metadata": metadata, "prediction_file_hashes": hashes, "scores": scores}
    (args.out / "verification.json").write_text(json.dumps(output, indent=2) + "\n")
    for name in ("paired_report.json", "manifest.json"):
        shutil.copy2(args.depth_results / "teammate-audit" / name, args.out / name)
    shutil.copy2(args.depth_results / "gine-depth-comparison.json", args.out)
    print(json.dumps({"scenarios": output["scenarios"], "scores": scores}, indent=2))


if __name__ == "__main__":
    main()

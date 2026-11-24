"""Verify held-out predictions and collect per-scenario errors for comparison."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


SEEDS = (13, 42, 2026)
FOLDS = range(5)
GROUP_KEYS = ("training_groups", "validation_groups", "evaluation_groups")
ROW_KEYS = ("scenario_id", "pair_id", "pair", "bg_id", "profile", "y")


def fold_digest(data):
    digest = hashlib.sha256()
    for key in ROW_KEYS:
        array = np.ascontiguousarray(data[key])
        digest.update(str((key, array.dtype.str, array.shape)).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def errors(residual):
    return np.stack((
        np.abs(residual).mean(axis=1),
        np.abs(residual - residual.mean(axis=1, keepdims=True)).mean(axis=1),
    )).astype(np.float32)


def collect(specs, frozen_folds):
    metadata = {"models": {}, "fold_digests": {}}
    columns = {}
    row_info = {}
    for label, root, model, prediction_key, levels in specs:
        records = []
        seed_errors = []
        for seed in SEEDS:
            values = []
            for fold in FOLDS:
                tag = f"fold_{fold}"
                ref = json.loads((frozen_folds / f"{tag}.json").read_text())
                path = root / f"seed_{seed}" / levels / tag
                run = json.loads(path.with_suffix(".json").read_text())
                if (
                    run["target"] != "path" or run["retain_new_line_inputs"] is not True
                    or run["training_seed"] != seed or run["fold"] != fold
                    or any(run[key] != ref[key] for key in GROUP_KEYS)
                ):
                    raise ValueError(f"Training protocol differs at {path}")
                entry = run["models"][model]
                if entry["seed"] != seed + 9973 * fold:
                    raise ValueError(f"Seed differs at {path}")
                records.append({"training_seed": seed, "fold": fold, **entry})
                with np.load(path.with_suffix(".npz"), allow_pickle=False) as data:
                    digest = fold_digest(data)
                    if metadata["fold_digests"].setdefault(tag, digest) != digest:
                        raise ValueError(f"Different test row identities or labels at {path}")
                    target = data["y"].astype(np.float64)
                    prediction = data[prediction_key]
                    if prediction.shape != target.shape or not np.isfinite(prediction).all():
                        raise ValueError(f"Bad prediction shape or values at {path}")
                    if fold not in row_info:
                        row_info[fold] = {
                            "scenario_id": data["scenario_id"],
                            "pair_id": data["pair_id"],
                            "profile": data["profile"],
                            "zero_error": errors(target),
                        }
                    values.append(errors(prediction.astype(np.float64) - target))
            seed_errors.append(np.concatenate(values, axis=1))
        metadata["models"][label] = records
        columns[label] = np.stack(seed_errors)
    rows = {
        key: np.concatenate([row_info[fold][key] for fold in FOLDS], axis=-1)
        for key in row_info[0]
    }
    scenario_ids = rows["scenario_id"]
    if len(scenario_ids) != 75550 or np.unique(scenario_ids).size != len(scenario_ids):
        raise ValueError("Expected 75,550 unique out-of-fold scenarios")
    return {**rows, **columns, "metadata": np.array(json.dumps(metadata))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--depth-run", type=Path, required=True)
    parser.add_argument("--baseline-run", type=Path, required=True)
    parser.add_argument("--hom-run", type=Path)
    parser.add_argument("--depth-controls", type=Path, help="HPC4 output from the matched three-layer models.")
    parser.add_argument("--flat-mlp", type=Path, help="HPC4 output from the matched Flat MLP.")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    original = args.depth_run
    run = args.baseline_run
    specs = [
        ("gine5", original / "gine-5", "gine", "pred_gine", ""),
        ("gine8", original / "gine-8", "gine", "pred_gine", ""),
        ("resgated", run / "resgated", "resgated", "pred_resgated", ""),
        ("resgated_mean", run / "resgated", "resgated_mean", "pred_resgated_mean", ""),
        ("gdt", run / "gdt", "gdt", "pred_gdt", ""),
    ]
    if args.hom_run is not None:
        specs.append(("hom_mpnn", args.hom_run / "hom_mpnn", "hom_mpnn", "pred_hom_mpnn", ""))
    if args.depth_controls is not None:
        specs.extend([
            ("gine3", args.depth_controls, "gine", "pred_gine", ""),
            ("gps", args.depth_controls, "gps", "pred_graphgps", ""),
        ])
    if args.flat_mlp is not None:
        specs.append(("mlp", args.flat_mlp, "mlp", "pred_flat_mlp", ""))
    packet = collect(specs, original / "data/folds")
    output = args.output or run / "benchmark-errors.npz"
    temporary = output.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **packet)
    temporary.replace(output)
    print(f"Saved benchmark errors for {len(packet['scenario_id'])} matched out-of-fold scenarios")


if __name__ == "__main__":
    main()

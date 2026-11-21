"""Plot the true path effect and model errors against hop distance from the endpoints.

The reference folds define the held-out scenarios. Each seed run supplies aligned
predictions for one or more models. For every existing bus the graph distance to
the nearer endpoint of its scenario's pair is computed on the pre-connection grid.
Buses are binned by that hop distance, and each bin reports the mean absolute true
path effect and the mean absolute prediction error per model, with a paired
bootstrap over endpoint pairs.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


SEEDS = (13, 42, 2026)
FOLDS = 5
ALIGNMENT_FIELDS = ("scenario_id", "pair_id", "pair", "profile", "y")
MODEL_LABELS = {
    "pred_flat_mlp": "Flat MLP",
    "pred_gine": "GINE",
    "pred_graphgps": "GraphGPS",
    "pred_corrupt_graphgps": "Rewired GPS",
    "pred_no_new_edge_messages": "No New-Edge Messages",
}


def load_folds(directory, reference=None):
    """Load the five folds and check them against the reference rows."""
    records = []
    seen_pairs = set()
    for fold in range(FOLDS):
        path = directory / f"fold_{fold}.npz"
        with np.load(path, allow_pickle=False) as record:
            entry = {name: record[name] for name in record.files if name in ALIGNMENT_FIELDS}
            models = {name: record[name] for name in record.files if name in MODEL_LABELS}
        for field in ALIGNMENT_FIELDS:
            if field not in entry:
                raise ValueError(f"Missing {field} in {path}")
        if reference is not None:
            for field in ALIGNMENT_FIELDS:
                if not np.array_equal(entry[field], reference[fold][0][field]):
                    raise ValueError(f"{path} differs from the reference fold in {field}")
        labels = entry["y"].astype(np.float64)
        if labels.ndim != 2 or not np.isfinite(labels).all():
            raise ValueError(f"Invalid labels in {path}")
        pairs = set(np.unique(entry["pair_id"]).tolist())
        if seen_pairs & pairs:
            raise ValueError(f"Held-out endpoint pairs occur in multiple folds: {path}")
        seen_pairs.update(pairs)
        for name, prediction in models.items():
            if prediction.shape != labels.shape or not np.isfinite(prediction).all():
                raise ValueError(f"Invalid {MODEL_LABELS[name]} predictions in {path}")
        records.append((entry, models))
    return records


def hop_distance_matrix(edge_index, n_bus):
    """All-pairs shortest path length in hops on the undirected pre-connection grid."""
    adjacency = [[] for _ in range(n_bus)]
    for a, b in edge_index.T:
        adjacency[int(a)].append(int(b))
        adjacency[int(b)].append(int(a))
    distance = np.full((n_bus, n_bus), -1, dtype=np.int16)
    for source in range(n_bus):
        frontier = [source]
        distance[source, source] = 0
        reach = 0
        while frontier:
            reach += 1
            next_frontier = []
            for node in frontier:
                for neighbor in adjacency[node]:
                    if distance[source, neighbor] < 0:
                        distance[source, neighbor] = reach
                        next_frontier.append(neighbor)
            frontier = next_frontier
    if np.any(distance < 0):
        raise ValueError("The pre-connection grid is not connected")
    return distance


def pair_bin_values(values, bins, pair_inverse):
    """Mean value per (hop bin, endpoint pair) over scenarios and buses."""
    rows, n_bus = values.shape
    flat_values = values.ravel().astype(np.float64)
    flat_bins = bins.ravel()
    flat_pairs = np.repeat(pair_inverse, n_bus)
    n_pairs = int(pair_inverse.max()) + 1
    key = flat_bins.astype(np.int64) * n_pairs + flat_pairs
    unique, group = np.unique(key, return_inverse=True)
    sums = np.bincount(group, weights=flat_values)
    counts = np.bincount(group)
    bin_of = unique // n_pairs
    pair_of = unique % n_pairs
    return {
        int(hop): (pair_of[bin_of == hop], sums[bin_of == hop] / counts[bin_of == hop])
        for hop in np.unique(flat_bins)
    }


def bootstrap_mean(pairs, values, reps, seed):
    """Mean over endpoint pairs with a bootstrap interval over pairs."""
    if pairs.size == 0:
        return {"pairs": 0, "mean": None, "ci95": None}
    mean = float(values.mean())
    if pairs.size == 1 or reps < 2:
        return {"pairs": int(pairs.size), "mean": mean, "ci95": [mean, mean]}
    rng = np.random.default_rng(seed)
    samples = []
    for start in range(0, reps, 128):
        draws = rng.integers(pairs.size, size=(min(128, reps - start), pairs.size))
        samples.append(values[draws].mean(axis=1))
    low, high = np.quantile(np.concatenate(samples), (0.025, 0.975))
    return {"pairs": int(pairs.size), "mean": mean, "ci95": [float(low), float(high)]}


def seed_average(runs, hops, reps, seed_offset):
    """Average per-pair bin values across seeds, then bootstrap the pair mean."""
    averaged = {}
    for hop in hops:
        per_seed = []
        for run in runs:
            if hop in run:
                per_seed.append(run[hop][1])
        if not per_seed:
            continue
        values = np.mean(per_seed, axis=0)
        pairs = runs[0][hop][0]
        averaged[hop] = bootstrap_mean(pairs, values, reps, seed_offset)
    return averaged


def profile_report(rows, predictions, distance, reps, bootstrap_seed):
    """Bin the true effect and each model's error by hop distance from the endpoints.

    ``predictions`` maps each model column name to a display label and a list of
    pooled per-seed prediction arrays aligned with ``rows``.
    """
    pair = rows["pair"].astype(np.int64)
    pair_id = rows["pair_id"]
    y = rows["y"].astype(np.float64)
    _, pair_inverse = np.unique(pair_id, return_inverse=True)
    n_bus = y.shape[1]
    to_a = distance[pair[:, 0]]
    to_b = distance[pair[:, 1]]
    bins = np.minimum(to_a, to_b).astype(np.int16)
    hops = sorted(int(hop) for hop in np.unique(bins))

    truth = pair_bin_values(np.abs(y), bins, pair_inverse)
    effect = {
        hop: bootstrap_mean(*truth[hop], reps, bootstrap_seed) for hop in hops
    }
    models = {}
    for name, (label, per_seed) in predictions.items():
        runs = [pair_bin_values(np.abs(pred - y), bins, pair_inverse) for pred in per_seed]
        models[name] = {
            "label": label,
            "mean_across_seeds": seed_average(runs, hops, reps, bootstrap_seed + 1),
        }
    return {"hops": hops, "effect": effect, "models": models}


def difference_report(candidate, reference, y, pair_inverse, bins, hops, reps, bootstrap_seed):
    """Per-hop GINE-minus-GraphGPS error gain, bootstrapped over endpoint pairs."""
    difference = {}
    for hop in hops:
        per_seed = []
        pairs = None
        for candidate_seed, reference_seed in zip(candidate, reference):
            error = np.abs(candidate_seed - y) - np.abs(reference_seed - y)
            pairs, values = pair_bin_values(error, bins, pair_inverse)[hop]
            per_seed.append(values)
        values = np.mean(per_seed, axis=0)
        difference[hop] = bootstrap_mean(pairs, values, reps, bootstrap_seed + 2)
    return difference


def plot_profile(path, scope, title, model_order):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    hops = scope["hops"]
    effect = [scope["effect"][hop]["mean"] for hop in hops]
    effect_low = [scope["effect"][hop]["ci95"][0] for hop in hops]
    effect_high = [scope["effect"][hop]["ci95"][1] for hop in hops]
    figure, (top, bottom) = plt.subplots(2, 1, figsize=(7, 7), sharex=True)
    top.fill_between(hops, effect_low, effect_high, alpha=0.2, color="tab:gray")
    top.plot(hops, effect, marker="o", color="tab:gray", label="|True path effect|")
    top.set_ylabel("Mean absolute effect ($/MWh)")
    top.set_title(title)
    top.legend()
    for name in model_order:
        if name not in scope["models"]:
            continue
        entry = scope["models"][name]["mean_across_seeds"]
        means = [entry[hop]["mean"] for hop in hops if hop in entry]
        lows = [entry[hop]["ci95"][0] for hop in hops if hop in entry]
        highs = [entry[hop]["ci95"][1] for hop in hops if hop in entry]
        used = [hop for hop in hops if hop in entry]
        bottom.fill_between(used, lows, highs, alpha=0.15)
        bottom.plot(used, means, marker="o", label=scope["models"][name]["label"])
    bottom.set_xlabel("Hop distance to the nearer endpoint")
    bottom.set_ylabel("Mean absolute error ($/MWh)")
    bottom.set_xticks(hops)
    bottom.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    matplotlib.pyplot.close(figure)


def write_tables(out, report):
    with (out / "hop_distance.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["profile", "series", "hop", "mean", "ci95_lower", "ci95_upper", "endpoint_pairs"])
        for profile, scope in report["by_profile"].items():
            for hop, entry in scope["effect"].items():
                writer.writerow([profile, "true_effect", hop, entry["mean"], *entry["ci95"], entry["pairs"]])
            for name, model in scope["models"].items():
                for hop, entry in model["mean_across_seeds"].items():
                    writer.writerow([profile, name, hop, entry["mean"], *entry["ci95"], entry["pairs"]])
            for name, gains in scope["gains"].items():
                for hop, entry in gains.items():
                    writer.writerow([profile, f"gain_{name}", hop, entry["mean"], *entry["ci95"], entry["pairs"]])


def write_markdown(out, report):
    api = report["api_profile"]
    lines = [
        "# IEEE 118-bus error versus hop distance",
        "",
        "Each existing bus is binned by its hop distance to the nearer endpoint of its "
        "scenario's pair on the pre-connection grid. Bins average the absolute true path "
        "effect and each model's absolute error over scenarios and buses. The 95% intervals "
        "resample endpoint pairs. Values are in $/MWh.",
        "",
    ]
    for profile, scope in report["by_profile"].items():
        title = "High-load API profile" if profile == api else profile
        lines.extend([
            f"## {title}",
            "",
            f"{scope['held_out_scenarios']:,} paired-feasible held-out scenarios across "
            f"{scope['held_out_endpoint_pairs']:,} endpoint pairs.",
            "",
            "| Hop distance | |True effect| | " +
            " | ".join(scope["models"][name]["label"] for name in report["model_order"] if name in scope["models"]) +
            " |",
            "|---:|---:|" + "---:|" * sum(name in scope["models"] for name in report["model_order"]),
        ])
        for hop in scope["hops"]:
            cells = [f"{scope['effect'][hop]['mean']:.3f}"]
            for name in report["model_order"]:
                if name in scope["models"]:
                    entry = scope["models"][name]["mean_across_seeds"].get(hop)
                    cells.append("—" if entry is None else f"{entry['mean']:.3f}")
            lines.append(f"| {hop} | " + " | ".join(cells) + " |")
        if scope["gains"]:
            lines.extend([
                "",
                "### GINE minus GraphGPS, by hop distance",
                "",
                "A positive gain means GINE has the larger error at that distance.",
                "",
                "| Hop distance | Mean gain [95% CI] | Endpoint pairs |",
                "|---:|---:|---:|",
            ])
            for name, gains in scope["gains"].items():
                for hop, entry in gains.items():
                    low, high = entry["ci95"]
                    lines.append(f"| {hop} | {entry['mean']:+.3f} [{low:+.3f}, {high:+.3f}] | {entry['pairs']} |")
        lines.append("")
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True,
                        help="Original path-effect predictions defining the held-out folds.")
    parser.add_argument("--data", type=Path, required=True,
                        help="Dataset with the pre-connection edge index (data.npz).")
    parser.add_argument("--runs", type=Path, action="append", default=[],
                        help="Seed-run root with seed_*/predictions; repeat per run.")
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bootstrap-reps", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=13)
    parser.add_argument("--gains", action="store_true",
                        help="Add the GINE-minus-GraphGPS error gain per hop bin.")
    args = parser.parse_args()
    if args.bootstrap_reps < 2:
        parser.error("--bootstrap-reps must be at least two")

    audit = json.loads(args.audit.read_text(encoding="utf-8"))
    with np.load(args.data, allow_pickle=False) as dataset:
        edge_index = dataset["edge_index"].astype(np.int64)
        n_bus = len(dataset["bus_ids"])
    if n_bus != 118:
        raise ValueError("This diagnostic targets the IEEE 118-bus dataset")
    distance = hop_distance_matrix(edge_index, n_bus)

    reference = load_folds(args.reference)
    rows = {
        field: np.concatenate([entry[field] for entry, _ in reference])
        for field in ALIGNMENT_FIELDS
    }
    labels = rows["y"]
    if len(rows["scenario_id"]) != np.unique(rows["scenario_id"]).size:
        raise ValueError("Some held-out scenarios occur more than once")

    # Collect (model, seed) predictions from the seed runs, then fall back
    # to the reference folds for models that no seed run provides.
    sources = {name: {} for name in MODEL_LABELS}
    for root in args.runs:
        for seed in SEEDS:
            directory = root / f"seed_{seed}" / "predictions"
            if not directory.is_dir():
                continue
            for _, models in load_folds(directory, reference):
                for name, prediction in models.items():
                    sources[name].setdefault(seed, []).append(prediction)
    for name in list(MODEL_LABELS):
        if not sources[name] and any(name in models for _, models in reference):
            for _, models in reference:
                sources[name].setdefault(13, []).append(models[name])
    predictions = {}
    for name, seed_map in sources.items():
        if not seed_map:
            continue
        pooled = [np.concatenate(seed_map[seed]) for seed in sorted(seed_map)]
        predictions[name] = (MODEL_LABELS[name], pooled)

    profiles = audit["profiles"]
    profile_of_row = rows["profile"]
    if not np.isin(profile_of_row, np.arange(len(profiles))).all():
        raise ValueError("Held-out profiles differ from the data audit")
    api_names = [name for name in profiles if name.endswith("__api")]
    if len(api_names) != 1:
        raise ValueError("Expected one high-load API profile")
    api = api_names[0]

    report = {
        "target": "dual_connection_lmp_minus_split_load_lmp",
        "distance": "minimum hop count to either endpoint on the pre-connection grid",
        "seeds": {name: sorted(seed_map) for name, seed_map in sources.items() if seed_map},
        "dataset_audit": audit,
        "api_profile": api,
        "model_order": [name for name in MODEL_LABELS if name in predictions],
        "by_profile": {},
    }
    for index, profile in enumerate(profiles):
        mask = profile_of_row == index
        scoped_rows = {field: values[mask] for field, values in rows.items()}
        scoped_predictions = {
            name: (label, [pred[mask] for pred in per_seed])
            for name, (label, per_seed) in predictions.items()
        }
        scope = profile_report(
            scoped_rows, scoped_predictions, distance,
            args.bootstrap_reps, args.bootstrap_seed + 100 * index,
        )
        scope["held_out_scenarios"] = int(mask.sum())
        scope["held_out_endpoint_pairs"] = int(np.unique(rows["pair_id"][mask]).size)
        scope["gains"] = {}
        if args.gains and "pred_gine" in predictions and "pred_graphgps" in predictions:
            gine = [pred[mask] for pred in predictions["pred_gine"][1]]
            gps = [pred[mask] for pred in predictions["pred_graphgps"][1]]
            count = min(len(gine), len(gps))
            pair = scoped_rows["pair"].astype(np.int64)
            _, pair_inverse = np.unique(scoped_rows["pair_id"], return_inverse=True)
            bins = np.minimum(distance[pair[:, 0]], distance[pair[:, 1]]).astype(np.int16)
            scope["gains"] = {
                "gine_minus_graphgps": difference_report(
                    gine[:count], gps[:count], scoped_rows["y"].astype(np.float64),
                    pair_inverse, bins, scope["hops"],
                    args.bootstrap_reps, args.bootstrap_seed + 100 * index,
                ),
            }
        report["by_profile"][profile] = scope

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    write_markdown(args.out, report)
    write_tables(args.out, report)
    for name, scope in report["by_profile"].items():
        title = "High-load API profile" if name == api else name
        plot_profile(args.out / f"hop_distance_{name}.png", scope, title, report["model_order"])
    print(f"Saved {args.out / 'report.md'}, tables, and plots", flush=True)


if __name__ == "__main__":
    main()
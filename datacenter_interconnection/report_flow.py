"""Compare flow-informed models with the saved direct path-effect evaluation."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from report import comparison_table, group_means, improvement_interval, metric_table, row_errors, summarize_errors


NEW_COLUMNS = {
    "flow_graphgps": "pred_graphgps",
    "flow_flat_mlp": "pred_flat_mlp",
    "flow_rewired_graphgps": "pred_corrupt_graphgps",
}
MODEL_NAMES = {
    "original_graphgps": "Original GraphGPS",
    "flow_graphgps": "Flow-informed GraphGPS",
    "flow_flat_mlp": "Flow-informed Flat MLP",
    "flow_rewired_graphgps": "Flow-informed GraphGPS with rewired edges",
}
ALIGNMENT_FIELDS = ("scenario_id", "pair_id", "pair", "profile", "y")
PRIMARY_MODEL = "flow_graphgps"
ORIGINAL_MODEL = "original_graphgps"
REFERENCES = (ORIGINAL_MODEL, "flow_flat_mlp", "flow_rewired_graphgps")


def read_predictions(directory, reference):
    rows = {key: [] for key in ("scenario_id", "pair_id", "profile")}
    errors = {model: [] for model in MODEL_NAMES}
    pairs = {}
    for fold in range(5):
        stem = f"fold_{fold}"
        source = directory / f"{stem}.npz"
        baseline = reference / f"{stem}.npz"
        original_spec = json.loads((reference / f"{stem}.json").read_text(encoding="utf-8"))
        new_spec = json.loads((directory / f"{stem}.json").read_text(encoding="utf-8"))
        for field in ("training_groups", "validation_groups", "evaluation_groups"):
            if new_spec[field] != original_spec[field]:
                raise ValueError(f"{stem} differs from the original split in {field}")
        with np.load(source, allow_pickle=False) as new, np.load(baseline, allow_pickle=False) as old:
            for field in ALIGNMENT_FIELDS:
                if not np.array_equal(new[field], old[field]):
                    raise ValueError(f"{stem} differs from the original evaluation in {field}")
            target = new["y"].astype(np.float64)
            if target.ndim != 2 or target.shape[1] != 118 or not np.isfinite(target).all():
                raise ValueError(f"Invalid IEEE 118-bus target in {source}")
            for key in rows:
                rows[key].append(new[key])
            fold_pairs = np.unique(new["pair_id"])
            if set(fold_pairs) & pairs.keys():
                raise ValueError(f"An endpoint pair appears in multiple folds ({stem})")
            buses = {entry["pair_id"]: entry["buses"] for entry in original_spec["coverage"]["by_pair"]}
            pairs.update({int(pair): (fold, *buses[int(pair)]) for pair in fold_pairs})

            predictions = {model: new[key] for model, key in NEW_COLUMNS.items()}
            predictions[ORIGINAL_MODEL] = old["pred_graphgps"]
            for model, prediction in predictions.items():
                if prediction.shape != target.shape or not np.isfinite(prediction).all():
                    raise ValueError(f"Invalid predictions for {MODEL_NAMES[model]} in {stem}")
                errors[model].append(row_errors(prediction - target))
    records = {key: np.concatenate(blocks) for key, blocks in rows.items()}
    if np.unique(records["scenario_id"]).size != len(records["scenario_id"]):
        raise ValueError("Some held-out scenarios occur more than once")
    pooled = {
        model: {key: np.concatenate([fold[key] for fold in folds]) for key in folds[0]}
        for model, folds in errors.items()
    }
    return records, pooled, pairs


def scope_summary(errors, pair_ids, subset, reps, seed):
    pair_ids = pair_ids[subset]
    scoped = {
        model: {name: values[subset] for name, values in estimates.items()}
        for model, estimates in errors.items()
    }
    return {
        "held_out_scenarios": int(len(pair_ids)),
        "held_out_endpoint_pairs": int(np.unique(pair_ids).size),
        "metrics": {model: summarize_errors(estimates, pair_ids) for model, estimates in scoped.items()},
        "comparisons": [
            {
                "candidate": PRIMARY_MODEL,
                "reference": baseline,
                "metrics": {
                    name: improvement_interval(scoped[baseline][name] - values, pair_ids, reps, seed)
                    for name, values in scoped[PRIMARY_MODEL].items()
                },
            }
            for baseline in REFERENCES
        ],
    }


def api_gain_summary(differences):
    improved = differences > 0
    worsened = differences < 0
    return {
        "endpoint_pairs": int(differences.size),
        "improved": int(improved.sum()),
        "worsened": int(worsened.sum()),
        "tied": int((differences == 0).sum()),
        "improved_fraction": float(improved.mean()),
        "mean_mae_gain": float(differences.mean()),
        "median_mae_gain": float(np.median(differences)),
        "mean_mae_gain_among_improved": float(differences[improved].mean()) if improved.any() else None,
        "mean_mae_increase_among_worsened": float(-differences[worsened].mean()) if worsened.any() else None,
    }


def write_api_csv(path, pair_ids, pair_metadata, errors):
    selected, counts = np.unique(pair_ids, return_counts=True)
    mae = {name: group_means(record["mae"], pair_ids) for name, record in errors.items()}
    gains = mae[ORIGINAL_MODEL] - mae[PRIMARY_MODEL]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "pair_id", "bus_a", "bus_b", "fold", "paired_scenarios", "original_graphgps_mae", "flow_graphgps_mae",
            "flow_flat_mlp_mae", "flow_rewired_graphgps_mae", "mae_gain",
        ])
        for index, (pair, count) in enumerate(zip(selected, counts)):
            fold, bus_a, bus_b = pair_metadata[int(pair)]
            writer.writerow([
                int(pair), bus_a, bus_b, fold, int(count), mae[ORIGINAL_MODEL][index], mae[PRIMARY_MODEL][index],
                mae["flow_flat_mlp"][index], mae["flow_rewired_graphgps"][index], gains[index],
            ])
    return gains


def plot_api(path, gains, summary, scenario_count):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    values = np.sort(gains)
    n = summary["endpoint_pairs"]
    improved, worsened, tied = (summary[key] for key in ("improved", "worsened", "tied"))
    mean = summary["mean_mae_gain"]
    ink, muted, grid = "#142539", "#45566B", "#DFE6EE"
    better, worse, neutral, mean_color = "#087C71", "#B45B4E", "#8B96A6", "#825505"
    scale = max(float(np.abs(values).max()) * 1.09, 0.1)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
    fig, ax = plt.subplots(figsize=(12.8, 7.0))
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(left=.105, right=.958, bottom=.223, top=.737)
    fig.text(.105, .94, f"Flow-informed GraphGPS lowers MAE for {improved} of {n} endpoint pairs",
             color=ink, fontsize=19.5, weight="bold", va="top")
    fig.text(.105, .878, f"IEEE 118-bus  |  High-load API  |  {scenario_count:,} held-out scenarios",
             color=muted, fontsize=11.4, va="top")
    fig.text(.105, .831, "Each bar is one endpoint pair, sorted by its MAE improvement.",
             color=muted, fontsize=11.2, va="top")

    ax.bar(np.arange(n), values, width=.96,
           color=np.select((values > 0, values < 0), (better, worse), default=neutral),
           linewidth=0, zorder=3)
    ax.axhline(0, color=ink, linewidth=1.2, linestyle=(0, (3, 3)), zorder=5, label="Equal MAE")
    ax.axhline(mean, color=mean_color, linewidth=1.7, zorder=4,
               label=f"Mean improvement  {mean:+.2f} $/MWh")
    ax.legend(loc="upper left", bbox_to_anchor=(0, 1.09), borderaxespad=0, frameon=False,
              ncol=2, handlelength=2.5, columnspacing=2.2, fontsize=10.6, labelcolor=ink)

    ax.set_xlim(-.5, n - .5)
    ax.set_ylim(-scale, scale)
    ax.set_xticks([])
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6, symmetric=True))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:+g}".replace("-", "−") if y else "0"))
    ax.set_ylabel("MAE improvement ($/MWh)", color=ink, fontsize=12, labelpad=12)
    ax.tick_params(axis="y", colors=muted, length=0, pad=8)
    ax.yaxis.grid(True, color=grid, linewidth=.8)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(grid)

    groupings = (
        (.25, worse, f"{worsened} pairs with higher MAE", "Mean increase",
         summary["mean_mae_increase_among_worsened"]),
        (.75, better, f"{improved} pairs with lower MAE", "Mean reduction",
         summary["mean_mae_gain_among_improved"]),
    )
    for x, color, label, detail, value in groupings:
        ax.text(x, -.142, label, transform=ax.transAxes, ha="center", va="center", color=color,
                fontsize=11.3, weight="bold")
        if value is not None:
            ax.text(x, -.211, f"{detail}  {value:.2f} $/MWh", transform=ax.transAxes,
                    ha="center", va="center", color=muted, fontsize=10.2)
    ax.text(.5, -.285, f"{tied} tied", transform=ax.transAxes, ha="center", va="center",
            color=muted, fontsize=9.6)
    fig.text(.105, .042, "Improvement = original GraphGPS MAE − flow-informed GraphGPS MAE.",
             fontsize=9.6, color=muted, va="center")
    fig.savefig(path, dpi=210, facecolor="white")
    plt.close(fig)


def write_markdown(path, report):
    gain = report["api_pair_gain"]
    items = [
        "# IEEE 118-bus flow-informed path-effect prediction",
        "",
        "All models predict the same nodal price difference between Dual and Split-Load. The reference is the "
        "saved GraphGPS from the original five folds. The three flow-informed models use identical preconnection "
        "flow features. The rewired ablation changes the endpoints used for message passing.",
        "",
        "In the high-load API profile, flow-informed GraphGPS lowered MAE for "
        f"**{gain['improved']} of {gain['endpoint_pairs']}** held-out endpoint pairs "
        f"(**{gain['improved_fraction']:.1%}**). MAE rose for {gain['worsened']} pairs "
        f"and tied for {gain['tied']}. The mean MAE improvement was "
        f"**{gain['mean_mae_gain']:+.4f} $/MWh**.",
        "",
        "Scenario means give each row equal weight. Pair-average metrics give each endpoint pair equal weight. "
        "Centered MAE removes the scenario-level mean across buses before measuring error. "
        "Confidence intervals use a paired bootstrap over endpoint pairs.",
        "",
    ]
    for title, section in [("All operating profiles", report["overall"]), *report["by_profile"].items()]:
        items.extend([
            f"## {title}",
            "",
            f"**{section['held_out_scenarios']:,}** held-out scenarios across "
            f"**{section['held_out_endpoint_pairs']:,}** endpoint pairs.",
            "",
            *metric_table("Prediction errors ($/MWh)", section["metrics"], MODEL_NAMES),
            *comparison_table(section["comparisons"], MODEL_NAMES),
        ])
    path.write_text("\n".join(items), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bootstrap-reps", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()
    if args.bootstrap_reps < 1:
        parser.error("--bootstrap-reps must be positive")

    audit = json.loads(args.audit.read_text(encoding="utf-8"))
    records, errors, pair_metadata = read_predictions(args.predictions, args.reference)
    profiles = audit["profiles"]
    profile = records["profile"]
    if len(profile) != audit["n_paired_feasible"] or not np.isin(profile, np.arange(len(profiles))).all():
        raise ValueError("Held-out coverage differs from the paired-feasible data audit")
    masks = {name: profile == index for index, name in enumerate(profiles)}
    for name, coverage in profiles.items():
        if masks[name].sum() != coverage["n_paired_feasible"]:
            raise ValueError(f"Held-out coverage differs from the data audit for {name}")
    api_names = [name for name in profiles if name.endswith("__api")]
    if len(api_names) != 1:
        raise ValueError("Expected one high-load API profile")
    api = masks[api_names[0]]
    pair_ids = records["pair_id"]
    args.out.mkdir(parents=True, exist_ok=True)
    api_errors = {model: {name: values[api] for name, values in metrics.items()} for model, metrics in errors.items()}
    gains = write_api_csv(args.out / "api_pair_mae_gain.csv", pair_ids[api], pair_metadata, api_errors)
    gain_summary = api_gain_summary(gains)
    report = {
        "target": "dual_connection_lmp_minus_split_load_lmp",
        "dataset_audit": audit,
        "overall": scope_summary(errors, pair_ids, slice(None), args.bootstrap_reps, args.seed),
        "by_profile": {
            name: scope_summary(errors, pair_ids, mask, args.bootstrap_reps, args.seed)
            for name, mask in masks.items()
        },
        "api_profile": api_names[0],
        "api_pair_gain": gain_summary,
    }
    (args.out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    write_markdown(args.out / "report.md", report)
    plot_api(args.out / "api_pair_mae_gain_ranked.png", gains, gain_summary, int(api.sum()))
    print(f"API improved={gain_summary['improved']}/{gains.size} mean_mae_gain={gains.mean():+.6f}", flush=True)


if __name__ == "__main__":
    main()

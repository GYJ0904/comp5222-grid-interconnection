"""Plot the held-out scene closest to the median GraphGPS path-effect error."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import SymLogNorm, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path


def median_case(predictions: Path, profile_indices: np.ndarray | None = None) -> dict:
    fold_paths = [predictions / f"fold_{fold}.npz" for fold in range(5)]
    scene_ids = []
    errors = []
    fold_rows = []
    for path in fold_paths:
        with np.load(path, allow_pickle=False) as records:
            ids = records["scenario_id"]
            if profile_indices is None:
                rows = np.arange(len(ids))
            else:
                rows = np.flatnonzero(np.isin(records["profile"], profile_indices))
            truth = records["y"][rows]
            estimate = records["pred_graphgps"][rows]
        errors.append(np.abs(estimate.astype(np.float64) - truth).mean(axis=1))
        scene_ids.append(ids[rows])
        fold_rows.append(rows)

    pooled_errors = np.concatenate(errors)
    pooled_ids = np.concatenate(scene_ids)
    if not len(pooled_ids):
        raise ValueError("No held-out scenarios match the requested profile.")
    median = float(np.median(pooled_errors))
    index = int(np.lexsort((pooled_ids, np.abs(pooled_errors - median)))[0])
    offsets = np.cumsum([0, *map(len, fold_rows)])
    fold = int(np.searchsorted(offsets, index, side="right") - 1)
    row = fold_rows[fold][index - offsets[fold]]
    with np.load(fold_paths[fold], allow_pickle=False) as records:
        case = {
            "fold": fold,
            "scenario_id": int(pooled_ids[index]),
            "n_held_out_scenarios": len(pooled_ids),
            "median_mae": median,
            "scenario_mae": float(pooled_errors[index]),
            "true": records["y"][row].copy(),
            "predicted": records["pred_graphgps"][row].copy(),
        }
        if profile_indices is not None:
            case["rewired"] = records["pred_corrupt_graphgps"][row].copy()
    return case


def graph_layout(edges: np.ndarray, bus_count: int) -> np.ndarray:
    """Use graph-distance stress and local separation for a schematic layout."""
    row, column = edges.T
    graph = csr_matrix((np.ones(len(edges)), (row, column)), shape=(bus_count, bus_count))
    graph = graph.maximum(graph.T)
    distances = shortest_path(graph, directed=False, unweighted=True)
    if not np.isfinite(distances).all():
        raise ValueError("The original grid must be connected for the graph-distance layout.")

    left, right = np.triu_indices(bus_count, 1)
    target = distances[left, right]
    weights = 1 / target**2

    # Classical multidimensional scaling provides a deterministic starting layout.
    distance_squared = distances**2
    row_mean = distance_squared.mean(axis=1)
    gram = -0.5 * (distance_squared - row_mean[:, None] - row_mean[None, :] + row_mean.mean())
    eigenvalues, eigenvectors = np.linalg.eigh(gram)
    initial = eigenvectors[:, -2:] * np.sqrt(eigenvalues[-2:].clip(min=0))

    def stress(flattened):
        positions = flattened.reshape(bus_count, 2)
        displacement = positions[left] - positions[right]
        length = np.sqrt(np.einsum("ij,ij->i", displacement, displacement) + 1e-12)
        residual = length - target
        overlap = np.minimum(length - 0.65, 0)
        loss = 0.5 * np.dot(weights, residual**2) + 4 * np.dot(overlap, overlap)
        derivative = (weights * residual + 8 * overlap) / length
        force = derivative[:, None] * displacement
        gradient = np.zeros_like(positions)
        np.add.at(gradient, left, force)
        np.add.at(gradient, right, -force)
        return loss, gradient.ravel()

    result = minimize(
        stress, initial.ravel(), jac=True, method="L-BFGS-B",
        options={"maxiter": 600, "ftol": 1e-10},
    )
    positions = result.x.reshape(bus_count, 2)
    positions -= positions.mean(axis=0)
    _, _, axes = np.linalg.svd(positions, full_matrices=False)
    positions = positions @ axes.T
    positions[:, 0] *= -1 if positions[0, 0] > 0 else 1
    positions[:, 1] *= -1 if positions[0, 1] < 0 else 1
    return positions / np.ptp(positions[:, 0])


def center_position(positions: np.ndarray, endpoints: np.ndarray) -> np.ndarray:
    first, second = positions[endpoints]
    midpoint = (first + second) / 2
    along = second - first
    perpendicular = np.array([-along[1], along[0]]) / np.linalg.norm(along)
    offsets = np.array([0.045, -0.045, 0.08, -0.08, 0.115, -0.115])
    anchors = midpoint + offsets[:, None] * perpendicular
    clearance = np.linalg.norm(anchors[:, None, :] - positions[None, :, :], axis=2).min(axis=1)
    return anchors[np.argmax(clearance - 0.45 * np.abs(offsets))]


def draw_panel(ax, positions, edges, endpoints, bus_ids, center, values, cmap, norm, title, focus=None):
    ax.add_collection(LineCollection(positions[edges], colors="#a7b2bf", linewidths=0.85, zorder=1))
    added_edges = np.stack((positions[endpoints], np.repeat(center[None, :], 2, axis=0)), axis=1)
    ax.add_collection(
        LineCollection(added_edges, colors="#222d3b", linestyles="dashed", linewidths=1.6, zorder=2)
    )
    scatter = ax.scatter(
        *positions.T, c=values, cmap=cmap, norm=norm, s=31,
        edgecolors="#354352", linewidths=0.45, zorder=3,
    )
    ax.scatter(
        *positions[endpoints].T, c=values[endpoints], cmap=cmap, norm=norm, s=100,
        edgecolors="#152538", linewidths=1.45, zorder=4,
    )
    ax.scatter(*center, marker="D", s=87, c="white", edgecolors="#222d3b", linewidths=1.65, zorder=5)
    labels = list(endpoints)
    if focus is not None and focus not in endpoints:
        focus_point = positions[focus]
        ax.scatter(*focus_point, s=110, facecolors="none", edgecolors="#152538", linewidths=1.25, zorder=4)
        labels.append(focus)
    for index in labels:
        point = positions[index]
        sign = 1 if point[1] >= center[1] else -1
        ax.annotate(
            f"Bus {bus_ids[index]}", point, xytext=(0, 8 * sign), textcoords="offset points",
            ha="center", va="bottom" if sign > 0 else "top", fontsize=8, weight="bold", color="#17283a",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.90, "pad": 1.0}, zorder=6,
        )
    all_positions = np.vstack((positions, center))
    ax.set_xlim(all_positions[:, 0].min() - 0.045, all_positions[:, 0].max() + 0.045)
    ax.set_ylim(all_positions[:, 1].min() - 0.06, all_positions[:, 1].max() + 0.06)
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.set_title(title, loc="left", color="#17283a", fontsize=15, weight="bold", pad=8)
    return scatter


def summarize_predictions(bus_ids, truth, estimate, rewired):
    tolerance = 1e-6
    correct_error = np.abs(estimate.astype(np.float64) - truth)
    rewired_error = np.abs(rewired.astype(np.float64) - truth)
    improvement = rewired_error - correct_error
    directional = {}
    for name, mask in (
        ("increase", truth > tolerance),
        ("decrease", truth < -tolerance),
        ("near_zero", np.abs(truth) <= tolerance),
    ):
        directional[name] = {"n_buses": int(mask.sum())}
        if not mask.any():
            continue
        directional[name].update(
            true_mean=float(np.mean(truth[mask], dtype=np.float64)),
            correct_edges_mean=float(np.mean(estimate[mask], dtype=np.float64)),
            rewired_edges_mean=float(np.mean(rewired[mask], dtype=np.float64)),
            correct_edges_mae=float(np.mean(correct_error[mask], dtype=np.float64)),
            rewired_edges_mae=float(np.mean(rewired_error[mask], dtype=np.float64)),
            n_buses_correct_edges_lower_error=int((improvement[mask] > tolerance).sum()),
            n_buses_rewired_edges_lower_error=int((improvement[mask] < -tolerance).sum()),
        )
        if name != "near_zero":
            sign = 1 if name == "increase" else -1
            directional[name].update(
                n_buses_correct_edges_matching_sign=int((sign * estimate[mask] > tolerance).sum()),
                n_buses_rewired_edges_matching_sign=int((sign * rewired[mask] > tolerance).sum()),
            )
    return {
        "correct_edges_mae": float(correct_error.mean(dtype=np.float64)),
        "rewired_edges_mae": float(rewired_error.mean(dtype=np.float64)),
        "mae_improvement_with_correct_edges": float(improvement.mean(dtype=np.float64)),
        "numerical_tolerance": tolerance,
        "directional_summary": directional,
        "by_bus": [
            {
                "bus": int(bus),
                "true_delta": float(truth[index]),
                "correct_edges_delta": float(estimate[index]),
                "rewired_edges_delta": float(rewired[index]),
                "abs_error_improvement_with_correct_edges": float(improvement[index]),
            }
            for index, bus in enumerate(bus_ids)
        ],
    }


def produce_figure(data: Path, predictions: Path, out: Path, profile_scope: str = "all") -> None:
    with np.load(data, allow_pickle=False) as original:
        profile_names = original["profile_names"]
        api_indices = np.flatnonzero(np.char.endswith(profile_names.astype(str), "__api"))
        case = median_case(predictions, api_indices if profile_scope == "api" else None)
        scene = case["scenario_id"]
        edges = original["edge_index"].T
        bus_ids = original["bus_ids"]
        endpoints = original["pair"][scene]
        demand = float(original["demand"][scene])
        background = int(original["bg_id"][scene])
        profile = str(profile_names[original["bg_profile"][background]])
    truth = case.pop("true")
    estimate = case.pop("predicted")
    rewired = case.pop("rewired", None)
    case.update(
        buses=bus_ids[endpoints].astype(int).tolist(),
        demand_mw=demand,
        background_id=background,
        profile=profile,
    )
    panels = [("DC-OPF reference", truth), ("GraphGPS prediction", estimate)]
    if rewired is not None:
        case["scenario_scope"] = "high-load API profile"
        case.update(summarize_predictions(bus_ids, truth, estimate, rewired))
        panels = [
            ("DC-OPF reference", truth),
            (f"Correct edges  |  MAE {case['correct_edges_mae']:.2f}", estimate),
            (f"Rewired edges  |  MAE {case['rewired_edges_mae']:.2f}", rewired),
        ]
    positions = graph_layout(edges, len(bus_ids))
    center = center_position(positions, endpoints)
    vmax = max(1e-6, *(float(np.max(np.abs(values))) for _, values in panels))
    case["shared_color_limits"] = [-vmax, vmax]
    focus = None
    if rewired is None:
        norm = TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)
        ticks = np.linspace(-vmax, vmax, 5)
        axis_label = "Additional change in nodal price, δ ($/MWh)"
    else:
        threshold = 3.0
        norm = SymLogNorm(threshold, vmin=-vmax, vmax=vmax)
        positive_ticks = [level for level in (3, 10, 30) if level < vmax * 0.92] + [vmax]
        ticks = [-level for level in positive_ticks[::-1]] + [0] + positive_ticks
        axis_label = "Additional change in nodal price, δ ($/MWh)  |  Symmetric log scale, linear within ±3"
        focus = int(np.argmax(np.abs(truth)))
        case["color_scale"] = {"type": "symmetric_log", "linear_threshold": threshold}
        case["largest_absolute_true_delta_bus"] = int(bus_ids[focus])

    fig, axes = plt.subplots(1, len(panels), figsize=(7.2 * len(panels), 6.4), facecolor="white")
    fig.subplots_adjust(left=0.038, right=0.962, top=0.81, bottom=0.25, wspace=0.11)
    fig.text(
        0.055, 0.93, "How the added transmission path changes nodal prices",
        fontsize=21, weight="bold", color="#17283a",
    )
    a, b = case["buses"]
    operating_profile = "High-load API profile" if profile.endswith("__api") else "Typical operating profile"
    scenario_note = (
        "  |  GraphGPS with correct and rewired edges" if rewired is not None
        else f"  |  Held-out MAE {case['scenario_mae']:.2f} $/MWh"
    )
    fig.text(
        0.056, 0.87,
        f"IEEE 118-bus  |  Buses {a} and {b}  |  {demand:g} MW  |  {operating_profile}{scenario_note}",
        fontsize=11, color="#485669",
    )
    for ax, (title, values) in zip(axes, panels):
        scatter = draw_panel(ax, positions, edges, endpoints, bus_ids, center, values, "RdBu_r", norm, title, focus)

    cax = fig.add_axes((0.30, 0.154, 0.40, 0.023))
    colorbar = fig.colorbar(scatter, cax=cax, orientation="horizontal")
    colorbar.set_ticks(ticks)
    if rewired is not None:
        colorbar.ax.xaxis.set_major_formatter(FuncFormatter(lambda level, _: f"{level:.3g}"))
    colorbar.set_label(axis_label, fontsize=10, labelpad=5)
    colorbar.outline.set_linewidth(0.5)
    colorbar.ax.tick_params(labelsize=8, length=2.5)
    handles = [
        Line2D([], [], color="#a7b2bf", linewidth=1, label="Original line"),
        Line2D([], [], color="#222d3b", linestyle="--", linewidth=1.6, label="Actual new connections"),
        Line2D([], [], color="#222d3b", linestyle="none", marker="D", markerfacecolor="white",
               markersize=6, label="Data center"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.50, 0.022), ncol=3,
               frameon=False, fontsize=9, labelcolor="#354352")
    out.mkdir(parents=True, exist_ok=True)
    basename = "api_median_case" if profile_scope == "api" else "median_case"
    fig.savefig(out / f"{basename}.png", dpi=200, facecolor="white")
    plt.close(fig)
    (out / f"{basename}.json").write_text(json.dumps(case, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--profile", choices=("all", "api"), default="all")
    args = parser.parse_args()
    produce_figure(args.data, args.predictions, args.out, args.profile)


if __name__ == "__main__":
    main()

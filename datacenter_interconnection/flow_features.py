"""Build candidate-specific DC flow features from the saved pre-connection states."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


# Both pinned PGLib case118 profiles use this MATPOWER base.
BASE_MVA = 100.0
HEADROOM_TOL = 1e-5
FEATURE_NAMES = (
    "dual_minus_split_flow_mw",
    "dual_thermal_headroom_mw",
    "split_thermal_headroom_mw",
)


def data_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def incidence_matrix(edge_index: np.ndarray, bus_count: int) -> np.ndarray:
    incidence = np.zeros((edge_index.shape[1], bus_count), dtype=np.float64)
    lines = np.arange(len(incidence))
    np.add.at(incidence, (lines, edge_index[0]), 1.0)
    np.add.at(incidence, (lines, edge_index[1]), -1.0)
    return incidence


def balance_weights(maximum: np.ndarray, generation: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    headroom = np.maximum(maximum - generation, 0.0)
    headroom[:, maximum <= 0] = 0.0
    total = headroom.sum(axis=1)
    fallback = total <= HEADROOM_TOL
    capacity = np.maximum(maximum, 0.0)
    if capacity.sum() <= HEADROOM_TOL:
        raise ValueError("IEEE 118-bus requires positive baseline generation capacity")
    weights = headroom / np.where(fallback, 1.0, total)[:, None]
    weights[fallback] = capacity / capacity.sum()
    return weights, total, fallback


def profile_features(
    out: np.ndarray,
    rows: np.ndarray,
    inputs: dict[str, np.ndarray],
    profile: int,
    incidence: np.ndarray,
    block_size: int,
) -> dict[str, int]:
    branch = inputs["edge_attr"][profile].astype(np.float64)
    beta = BASE_MVA / (branch[:, 0] * branch[:, 2])
    # Fix the first bus angle at zero. Relative angles and flows are invariant
    # to the choice of this reference.
    reduced_incidence = incidence[:, 1:]
    angle_flow = beta[:, None] * reduced_incidence
    laplacian = reduced_incidence.T @ angle_flow
    impedance = np.zeros((incidence.shape[1], incidence.shape[1]), dtype=np.float64)
    impedance[1:, 1:] = np.linalg.solve(laplacian, np.eye(len(laplacian)))
    flow_transfer = (beta[:, None] * incidence) @ impedance
    phase_flow = -beta * np.deg2rad(branch[:, 3])
    phase_injection = phase_flow @ incidence
    ratings = branch[:, 1]

    base_rows = np.flatnonzero((inputs["bg_profile"] == profile) & (inputs["baseline_status"] == 0))
    base_flow = inputs["bg_flow"][base_rows].astype(np.float64)
    net_injection = base_flow @ incidence
    base_angles = (net_injection - phase_injection) @ impedance.T
    generation = net_injection + inputs["bg_load"][base_rows]
    maximum = inputs["node_attr"][profile, :, 1]
    weights, headroom, fallback = balance_weights(maximum, generation)
    balance_angles = weights @ impedance.T
    balance_flows = weights @ flow_transfer.T
    base_indices = np.full(len(inputs["bg_profile"]), -1, dtype=np.int32)
    base_indices[base_rows] = np.arange(len(base_rows), dtype=np.int32)

    beyond_headroom = 0
    for start in range(0, len(rows), block_size):
        selection = rows[start:start + block_size]
        bg = base_indices[inputs["bg_id"][selection]]
        demand = inputs["demand"][selection].astype(np.float64)
        beyond_headroom += int(np.count_nonzero(demand > headroom[bg] + HEADROOM_TOL))
        a, b = inputs["pair"][selection].T
        links = inputs["new_edge_attr"][selection].astype(np.float64)
        effective_x = links[:, :, 0] * links[:, :, 2]
        path_x = effective_x.sum(axis=1)
        share_a = effective_x[:, 1] / path_x
        share_b = effective_x[:, 0] / path_x

        transfer_a = flow_transfer[:, a].T
        transfer_b = flow_transfer[:, b].T
        split_flow = base_flow[bg] + demand[:, None] * (
            balance_flows[bg] - share_a[:, None] * transfer_a - share_b[:, None] * transfer_b
        )
        angle_response_a = impedance[a, a] - impedance[b, a]
        angle_response_b = impedance[a, b] - impedance[b, b]
        split_angle_ab = base_angles[bg, a] - base_angles[bg, b] + demand * (
            balance_angles[bg, a] - balance_angles[bg, b]
            - share_a * angle_response_a - share_b * angle_response_b
        )

        # Eliminating the new degree-two load bus gives the Split-Load
        # injections plus one equivalent series path between a and b.
        # Its transfer uses a rank-one update to the reduced DC system.
        equivalent_transfer = split_angle_ab / (
            path_x / BASE_MVA + angle_response_a - angle_response_b
        )
        flow_difference = -(transfer_a - transfer_b) * equivalent_transfer[:, None]
        dual_flow = split_flow + flow_difference
        out[selection, :, 0] = flow_difference
        out[selection, :, 1] = np.where(ratings > 0, ratings - abs(dual_flow), 0.0)
        out[selection, :, 2] = np.where(ratings > 0, ratings - abs(split_flow), 0.0)

    return {
        "scenario_rows": len(rows),
        "baseline_feasible_backgrounds": len(base_rows),
        "capacity_weight_fallback_backgrounds": int(fallback.sum()),
        "scenario_rows_above_total_upward_headroom": beyond_headroom,
        "original_lines_without_thermal_rating": int(np.count_nonzero(ratings <= 0)),
    }


def generate(data: Path, out: Path, block_size: int) -> None:
    keys = (
        "bus_ids", "edge_index", "edge_attr", "node_attr", "profile_names", "bg_profile",
        "bg_id", "baseline_status", "bg_load", "bg_flow", "pair", "new_edge_attr", "demand",
    )
    with np.load(data, allow_pickle=False) as archive:
        inputs = {key: archive[key] for key in keys}

    profiles = inputs["profile_names"].tolist()
    if len(inputs["bus_ids"]) != 118 or not all("case118_ieee" in name for name in profiles):
        raise ValueError("The input must contain the pinned IEEE 118-bus profiles")
    new_edges = inputs["new_edge_attr"]
    if (
        not np.isfinite(new_edges).all()
        or np.any(new_edges[:, :, 0] <= 0)
        or np.any(new_edges[:, :, 2] <= 0)
        or np.any(new_edges[:, :, 3] != 0)
    ):
        raise ValueError("The equivalent path requires positive tap-adjusted reactances and zero phase shifts")
    old_edges = inputs["edge_attr"]
    if not np.isfinite(old_edges).all() or np.any(old_edges[:, :, 0] == 0) or np.any(old_edges[:, :, 2] <= 0):
        raise ValueError("The original grid requires finite, nonzero tap-adjusted reactances")

    incidence = incidence_matrix(inputs["edge_index"], len(inputs["bus_ids"]))
    scenarios = inputs["bg_id"]
    profile_by_row = inputs["bg_profile"][scenarios]
    has_baseline = inputs["baseline_status"][scenarios] == 0
    features = np.zeros((len(scenarios), len(incidence), len(FEATURE_NAMES)), dtype=np.float32)
    profiles_audit = {}
    for p, name in enumerate(profiles):
        rows = np.flatnonzero(has_baseline & (profile_by_row == p))
        profiles_audit[name] = profile_features(features, rows, inputs, p, incidence, block_size)
        print(f"{name}: computed DC flow features for {len(rows):,} scenario rows", flush=True)
    if not np.isfinite(features).all():
        raise ValueError("DC flow features contain a nonfinite value")

    dataset_sha256 = data_digest(data)
    out.parent.mkdir(parents=True, exist_ok=True)
    temp = out.with_suffix(out.suffix + ".partial")
    with temp.open("wb") as stream:
        np.savez(stream, edge_flow_features=features, data_sha256=dataset_sha256)
    temp.replace(out)
    meta = {
        "data_sha256": dataset_sha256,
        "base_mva": BASE_MVA,
        "feature_names": FEATURE_NAMES,
        "shape": features.shape,
        "profiles": profiles_audit,
        "generation_balance": (
            "Reconstruct nodal generation from baseline branch divergence plus baseline load. "
            "Allocate the incremental load by available upward headroom, using generator capacity "
            "shares for a background with no upward headroom. Use the same injections for both models."
        ),
        "flow_approximation": (
            "Solve lossless linear DC flow with original transformers and phases and the chosen injections. "
            "Eliminate the new load bus as an equivalent tie line plus Split-Load injections. "
            "No redispatch and no enforcement of line or generation limits."
        ),
        "thermal_headroom": (
            "Positive line rating minus absolute estimated flow in MW. "
            "Keep negative values. A line with no thermal rating uses zero headroom as a sentinel."
        ),
        "scenario_rows_without_baseline": int(np.count_nonzero(~has_baseline)),
        "missing_baseline_values": "Zero-filled. The original split excludes cases without feasible baseline OPF.",
    }
    metadata = out.with_suffix(".json")
    temp_metadata = metadata.with_suffix(".json.partial")
    temp_metadata.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    temp_metadata.replace(metadata)
    print(f"Saved {out} and {metadata}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--block-size", type=int, default=4096)
    args = parser.parse_args()
    if args.block_size < 1:
        parser.error("--block-size must be positive")
    generate(args.data, args.out, args.block_size)


if __name__ == "__main__":
    main()

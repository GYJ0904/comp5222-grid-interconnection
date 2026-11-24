"""Timing adapter for the project's SciPy/HiGHS paired DC-OPF oracle."""

import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import scipy


def prepare_solver(data_path, row_ids, project_root):
    """Return solve(row_id), stored labels, preparation metadata. solve.fresh builds its Dual matrix per call."""
    row_ids = np.asarray(row_ids, dtype=np.int64)
    if row_ids.ndim != 1 or not len(row_ids) or len(np.unique(row_ids)) != len(row_ids):
        raise ValueError("Expected a non-empty sequence of distinct raw scenario IDs")
    package = Path(project_root) / "datacenter_interconnection"
    spec = importlib.util.spec_from_file_location("benchmark_dc_opf", package / "data.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    with np.load(data_path, allow_pickle=False) as data:
        cases = [mod.load_case(package / "cases" / f"{name}.m") for name in data["profile_names"]]
        bg_profile = data["bg_profile"]
        bg_id = data["bg_id"][row_ids]
        all_pairs = data["pair"]
        endpoints = all_pairs[row_ids]
        demand = data["demand"][row_ids].astype(np.float64)
        stored_design = data["new_edge_attr"][row_ids]
        stored_bg = data["bg_load"]
        labels = (data["y"][row_ids] - data["split"][row_ids]).astype(np.float64)
        if not np.all(np.isfinite(labels)):
            raise ValueError("All scenarios must have feasible Dual and Split-Load solutions")

    # The source solver uses float64 loads and branches; the archive stores them
    # in float32. Reproduce the seed-13 inputs, then verify all measured rows.
    rng_bg, rng_pair = (np.random.default_rng(s) for s in np.random.SeedSequence(13).spawn(2))
    loads = []
    for j in bg_profile:
        buses = cases[j].buses
        load = buses[:, 2] * rng_bg.uniform(.9, 1.1) * rng_bg.uniform(.9, 1.1, len(buses)) + buses[:, 4]
        loads.append(load)
    loads = np.asarray(loads)
    if not np.array_equal(loads.astype(stored_bg.dtype), stored_bg):
        raise ValueError("Background input reconstruction differs from the archived V2 data")
    pair_count = len(np.unique(all_pairs, axis=0))
    designs_by_pair = dict(mod.choose_connections(cases, pair_count, 2, rng_pair)[0])
    entries = {}
    for i, row_id in enumerate(row_ids):
        pair = tuple(int(v) for v in endpoints[i])
        variants = designs_by_pair[pair]
        matches = np.where(np.all(variants.astype(stored_design.dtype) == stored_design[i], axis=(1, 2)))[0]
        if len(matches) != 1:
            raise ValueError(f"Connection parameters do not match raw scenario {row_id}")
        variant = int(matches[0])
        profile = int(bg_profile[bg_id[i]])
        entries[int(row_id)] = ((profile, pair, variant), loads[bg_id[i]], demand[i])

    def make_dual(key):
        profile, pair, variant = key
        case = cases[profile]
        design = designs_by_pair[pair][variant]
        weights = 1.0 / (design[:, 0] * design[:, 2])
        weights /= weights.sum()
        branches = mod.connection_branches(pair, design, case.bus_count)
        dual = mod.Dispatch(case, np.vstack((case.branches, branches)), case.bus_count + 1)
        return dual, weights

    start = time.perf_counter()
    old = {profile: mod.Dispatch(cases[profile], cases[profile].branches, cases[profile].bus_count)
           for profile in {entry[0][0] for entry in entries.values()}}
    base_elapsed = time.perf_counter() - start
    start = time.perf_counter()
    cached = {key: make_dual(key) for key in dict.fromkeys(entry[0] for entry in entries.values())}
    candidate_elapsed = time.perf_counter() - start

    def solve(row_id, fresh=False):
        key, load, level = entries[int(row_id)]
        profile, pair, _ = key
        dual, weights = make_dual(key) if fresh else cached[key]
        result_dual = dual.solve(np.append(load, level))
        split_load = load.copy()
        split_load[list(pair)] += weights * level
        result_split = old[profile].solve(split_load)
        if result_dual.status or result_split.status:
            raise RuntimeError(f"Solver failure at row {row_id}: {result_dual.status}, {result_split.status}")
        return result_dual.prices[:len(load)] - result_split.prices

    solve.fresh = lambda row_id: solve(row_id, fresh=True)
    def component(row_id, side):
        key, load, level = entries[int(row_id)]
        profile, pair, _ = key
        matrix, weights = cached[key]
        if side == "dual":
            result = matrix.solve(np.append(load, level))
        elif side == "split":
            demand = load.copy()
            demand[list(pair)] += weights * level
            result = old[profile].solve(demand)
        else:
            raise ValueError(side)
        if result.status:
            raise RuntimeError(f"Failed {side} solve at {row_id}")
        return result.prices[:len(load)]
    solve.component = component
    info = {
        "original_model_setup_seconds": base_elapsed,
        "all_dual_model_setup_seconds": candidate_elapsed,
        "unique_dual_models": len(cached),
        "scipy_version": scipy.__version__,
        "backend": "scipy.optimize.linprog(method='highs-ds', threads=1); two solves per row",
        "case_sha256": {case.name: case.checksum for case in cases},
        "precision_check": "Every selected design and all loads reproduce the float32 archived inputs when rounded from the source float64 generation.",
    }
    return solve, labels, info


def verify_solver(prediction, labels):
    prediction, labels = np.asarray(prediction), np.asarray(labels)
    if prediction.shape != labels.shape or not np.all(np.isfinite(prediction)):
        raise ValueError("Invalid solver result shape or non-finite value")
    absolute = np.abs(prediction - labels)
    info = {"max_abs_usd_per_mwh": float(absolute.max()), "mae_usd_per_mwh": float(absolute.mean())}
    if not np.allclose(prediction, labels, rtol=1e-4, atol=1e-3):
        raise ValueError(f"Fresh solver disagrees with V2 ground truth: {info}")
    return info

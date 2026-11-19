"""Generate interconnection price labels with lossless DC optimal power flow."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import re
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.optimize import OptimizeWarning, linprog


BASELINE_UNAVAILABLE = -2


def read_matrix(source: str, name: str) -> np.ndarray:
    match = re.search(rf"\bmpc\.{name}\s*=\s*\[([^\]]*)\]", source)
    if match is None:
        raise ValueError(f"Missing MATPOWER {name} matrix")
    return np.asarray([
        np.fromstring(row, sep=" ")
        for row in match[1].split(";")
        if row.strip()
    ])


@dataclass(frozen=True)
class Case:
    name: str
    checksum: str
    base_mva: float
    buses: np.ndarray
    branches: np.ndarray
    generators: np.ndarray
    costs: np.ndarray
    reference: int

    @property
    def bus_count(self) -> int:
        return len(self.buses)


def load_case(path: Path) -> Case:
    raw = path.read_bytes()
    source = re.sub(r"%[^\n]*", "", raw.decode("utf-8"))
    base_mva = float(re.search(r"mpc\.baseMVA\s*=\s*([\d.]+)", source)[1])
    buses = read_matrix(source, "bus")
    branches = read_matrix(source, "branch")
    generators = read_matrix(source, "gen")
    costs = read_matrix(source, "gencost")[:len(generators)]
    if np.any(costs[:, 0] != 2) or np.any(costs[:, 3] != 3):
        raise ValueError(f"{path.name} requires three-coefficient polynomial costs")

    bus_positions = {int(bus): index for index, bus in enumerate(buses[:, 0])}
    branches = branches[branches[:, 10] > 0].copy()
    branches[:, :2] = [[bus_positions[a], bus_positions[b]] for a, b in branches[:, :2]]
    online = (generators[:, 7] > 0) & np.any(generators[:, 8:10] != 0, axis=1)
    generators = generators[online].copy()
    costs = costs[online, 4:7].copy()
    generators[:, 0] = [bus_positions[node] for node in generators[:, 0]]
    if len(buses) == 14:
        if tuple(buses[generators[:, 0].astype(int), 0]) != (1, 2):
            raise ValueError("The 14-bus cost modification requires generators at buses 1 and 2")
        costs[:, 0] = (0.01, 0.02)

    return Case(path.stem, hashlib.sha256(raw).hexdigest(), base_mva,
                buses, branches, generators, costs, int(np.flatnonzero(buses[:, 1] == 3)[0]))


def branch_features(branches: np.ndarray) -> np.ndarray:
    tap = np.where(branches[:, 8] == 0, 1, branches[:, 8])
    angle_limit = np.max(np.abs(branches[:, 11:13]), axis=1)
    angle_limit = np.where(angle_limit == 0, 360, angle_limit)
    return np.column_stack((branches[:, 3], branches[:, 5], tap, branches[:, 9], angle_limit))


def generator_features(case: Case) -> np.ndarray:
    features = np.zeros((case.bus_count, 6))
    for node in np.unique(case.generators[:, 0].astype(int)):
        mask = case.generators[:, 0] == node
        generators = case.generators[mask]
        costs = case.costs[mask]
        features[node] = [generators[:, 9].sum(), generators[:, 8].sum(),
                          costs[:, 1].min(), costs[:, 1].max(),
                          costs[:, 0].mean(), len(generators)]
    return features


@dataclass
class Solution:
    status: int
    prices: np.ndarray | None = None
    flows: np.ndarray | None = None


class Dispatch:
    """Sparse DC-OPF model that admits different loads on a fixed network."""

    def __init__(self, case: Case, branches: np.ndarray, bus_count: int) -> None:
        self.costs = case.costs
        self.generator_count = len(case.generators)
        branch_count = len(branches)
        bus_indices_with_angle = np.arange(bus_count) != case.reference
        from_bus, to_bus = branches[:, :2].T.astype(int)
        rows = np.arange(branch_count)
        incidence = sparse.csr_matrix(
            (np.tile([1, -1], branch_count),
             (np.repeat(rows, 2), np.column_stack((from_bus, to_bus)).ravel())),
            shape=(branch_count, bus_count),
        )
        beta = case.base_mva / (branches[:, 3] * np.where(branches[:, 8] == 0, 1, branches[:, 8]))
        angle_flows = (sparse.diags(beta) @ incidence[:, bus_indices_with_angle]).tocsr()
        self.flow_offset = -beta * np.deg2rad(branches[:, 9])
        generator_incidence = sparse.csr_matrix(
            (np.ones(self.generator_count),
             (case.generators[:, 0].astype(int), np.arange(self.generator_count))),
            shape=(bus_count, self.generator_count),
        )
        self.balance = sparse.hstack((generator_incidence, -incidence.T @ angle_flows), format="csr")
        self.balance_offset = np.asarray(incidence.T @ self.flow_offset).ravel()
        self.flow_matrix = sparse.hstack(
            (sparse.csr_matrix((branch_count, self.generator_count)), angle_flows), format="csr"
        )

        rate = np.where(branches[:, 5] > 0, branches[:, 5], np.inf)
        lower = -rate - self.flow_offset
        upper = rate - self.flow_offset
        ang_min, ang_max = branches[:, 11:13].T
        enabled = np.any(branches[:, 11:13] != 0, axis=1)
        lower_angle = np.where(enabled & (ang_min > -360), np.deg2rad(ang_min), -np.inf)
        upper_angle = np.where(enabled & (ang_max < 360), np.deg2rad(ang_max), np.inf)
        left, right = beta * lower_angle, beta * upper_angle
        np.maximum(lower, np.minimum(left, right), out=lower)
        np.minimum(upper, np.maximum(left, right), out=upper)
        limits = np.concatenate((upper, -lower))
        mask = np.isfinite(limits)
        self.inequalities = sparse.vstack((self.flow_matrix, -self.flow_matrix), format="csr")[mask]
        self.inequality_rhs = limits[mask]
        self.bounds = list(zip(case.generators[:, 9], case.generators[:, 8]))
        self.bounds.extend([(None, None)] * (bus_count - 1))
        self.objective = np.zeros(self.balance.shape[1])
        self.two_generator_quadratic = bool(np.any(case.costs[:, 0]))
        if self.two_generator_quadratic:
            if self.generator_count != 2:
                raise ValueError("The quadratic reduction requires two generators")
            maximum_marginal_cost = case.costs[0, 1] + 2 * case.costs[0, 0] * case.generators[0, 8]
            minimum_marginal_cost = case.costs[1, 1] + 2 * case.costs[1, 0] * case.generators[1, 9]
            if maximum_marginal_cost >= minimum_marginal_cost:
                raise ValueError("The two-generator quadratic reduction requires ordered marginal costs")
            # Total generation is fixed. Minimizing generator 2 exactly minimizes
            # the quadratic cost when generator 1 is cheaper throughout its range.
            self.objective[1] = 1
        else:
            self.objective[:self.generator_count] = case.costs[:, 1]

    def solve(self, load: np.ndarray, *, include_flows: bool = False) -> Solution:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=OptimizeWarning, message="Unrecognized options detected.*")
            result = linprog(
                self.objective, A_ub=self.inequalities, b_ub=self.inequality_rhs,
                A_eq=self.balance, b_eq=load + self.balance_offset, bounds=self.bounds,
                method="highs-ds", options={"threads": 1},
            )
        if not result.success:
            return Solution(result.status)
        prices = result.eqlin.marginals
        if self.two_generator_quadratic:
            marginal_costs = self.costs[:, 1] + 2 * self.costs[:, 0] * result.x[:2]
            prices = marginal_costs[0] + (marginal_costs[1] - marginal_costs[0]) * prices
        flows = self.flow_matrix @ result.x + self.flow_offset if include_flows else None
        return Solution(result.status, prices, flows)


def connection_branches(pair: tuple[int, int], design: np.ndarray, new_node: int) -> np.ndarray:
    branches = np.zeros((2, 13))
    branches[:, 0] = pair
    branches[:, 1] = new_node
    branches[:, 3] = design[:, 0]
    branches[:, 5:8] = design[:, 1, None]
    branches[:, 8:10] = design[:, 2:4]
    branches[:, 10] = 1
    branches[:, 11] = -design[:, 4]
    branches[:, 12] = design[:, 4]
    return branches


@dataclass
class Scenarios:
    cases: list[Case]
    bg_profile: np.ndarray
    bg_load: np.ndarray
    bg_lmp: np.ndarray
    baseline_status: np.ndarray
    demands: np.ndarray


_SCENARIOS: Scenarios | None = None
_BASE_MODELS: list[Dispatch] = []


def prepare_worker(scenarios: Scenarios) -> None:
    global _SCENARIOS, _BASE_MODELS
    _SCENARIOS = scenarios
    _BASE_MODELS = [Dispatch(case, case.branches, case.bus_count) for case in scenarios.cases]


def evaluate_pair(task: tuple[tuple[int, int], np.ndarray]) -> tuple[np.ndarray, ...]:
    scenarios = _SCENARIOS
    pair, designs = task
    bus_count = scenarios.cases[0].bus_count
    shape = (len(designs), len(scenarios.bg_profile), len(scenarios.demands))
    dual = np.full((*shape, bus_count), np.nan, dtype=np.float32)
    split = np.full_like(dual, np.nan)
    dual_status = np.full(shape, BASELINE_UNAVAILABLE, dtype=np.int8)
    split_status = np.full_like(dual_status, BASELINE_UNAVAILABLE)
    for variant, design in enumerate(designs):
        weights = 1.0 / (design[:, 0] * design[:, 2])
        weights /= weights.sum()
        new_branches = connection_branches(pair, design, bus_count)
        for profile, case in enumerate(scenarios.cases):
            old_model = _BASE_MODELS[profile]
            dual_model = Dispatch(case, np.vstack((case.branches, new_branches)), bus_count + 1)
            background_ids = np.flatnonzero((scenarios.bg_profile == profile) & (scenarios.baseline_status == 0))
            for background in background_ids:
                baseline_prices = scenarios.bg_lmp[background]
                load = scenarios.bg_load[background]
                for level, demand in enumerate(scenarios.demands):
                    price_dual = dual_model.solve(np.append(load, demand))
                    price_load = load.copy()
                    price_load[list(pair)] += weights * demand
                    price_split = old_model.solve(price_load)
                    index = (variant, background, level)
                    dual_status[index] = price_dual.status
                    split_status[index] = price_split.status
                    if price_dual.status == 0:
                        dual[index] = price_dual.prices[:bus_count] - baseline_prices
                    if price_split.status == 0:
                        split[index] = price_split.prices - baseline_prices
    return dual, split, dual_status, split_status


def make_backgrounds(
    cases: list[Case], count: int, demands: np.ndarray, rng: np.random.Generator
) -> tuple[Scenarios, np.ndarray]:
    bus_count = cases[0].bus_count
    branch_count = len(cases[0].branches)
    profiles = np.arange(count) % len(cases)
    load = np.empty((count, bus_count))
    lmp = np.full_like(load, np.nan)
    flow = np.full((count, branch_count), np.nan)
    status = np.empty(count, dtype=np.int8)
    models = [Dispatch(case, case.branches, bus_count) for case in cases]
    for sample, profile in enumerate(profiles):
        buses = cases[profile].buses
        load[sample] = buses[:, 2] * rng.uniform(0.9, 1.1) * rng.uniform(0.9, 1.1, bus_count) + buses[:, 4]
        solution = models[profile].solve(load[sample], include_flows=True)
        status[sample] = solution.status
        if solution.status == 0:
            lmp[sample] = solution.prices
            flow[sample] = solution.flows
    return Scenarios(cases, profiles, load, lmp, status, demands), flow


def choose_connections(
    cases: list[Case], limit: int, variant_count: int, rng: np.random.Generator
) -> tuple[list[tuple[tuple[int, int], np.ndarray]], int]:
    voltage = cases[0].buses[:, 9]
    candidates = [(a, b) for a, b in itertools.combinations(range(cases[0].bus_count), 2)
                  if voltage[a] > 0 and voltage[a] == voltage[b]]
    count = len(candidates)
    if not count:
        raise ValueError("No two buses share a positive base voltage")
    indices = range(count) if not limit or limit >= count else np.sort(rng.choice(count, limit, replace=False))
    tasks = []
    for index in indices:
        designs = np.tile([0.10, 100, 1, 0, 30], (variant_count, 2, 1)).astype(float)
        designs[1:, :, 0] = rng.uniform(0.08, 0.20, (variant_count - 1, 2))
        designs[1:, :, 1] = rng.uniform(60, 120, (variant_count - 1, 2))
        tasks.append((candidates[index], designs))
    return tasks, count


def summarize(
    status: np.ndarray, dual_status: np.ndarray, split_status: np.ndarray,
) -> dict[str, int | dict[str, int]]:
    return {
        "n_baselines": int(len(status)),
        "n_baseline_feasible": int(np.count_nonzero(status == 0)),
        "n_attempted": int(len(dual_status)),
        "n_dual_feasible": int(np.count_nonzero(dual_status == 0)),
        "n_split_feasible": int(np.count_nonzero(split_status == 0)),
        "n_paired_feasible": int(np.count_nonzero((dual_status == 0) & (split_status == 0))),
        "dual_status_counts": {str(int(code)): int(np.count_nonzero(dual_status == code)) for code in np.unique(dual_status)},
        "split_status_counts": {str(int(code)): int(np.count_nonzero(split_status == code)) for code in np.unique(split_status)},
    }


def generate(args: argparse.Namespace) -> None:
    cases = [load_case(path) for path in args.case]
    first = cases[0]
    for case in cases[1:]:
        if (not np.array_equal(case.buses[:, [0, 9]], first.buses[:, [0, 9]]) or
                not np.array_equal(case.branches[:, :2], first.branches[:, :2])):
            raise ValueError("Case profiles must share ordered buses, voltages, and branch endpoints")
    if args.backgrounds < len(cases) or args.pairs < 0 or args.variants < 1 or args.workers < 1:
        raise ValueError("Require at least one background per profile, one variant, and one worker")
    demands = np.array([float(word) for word in args.demands.split(",")])
    if not len(demands) or not np.isfinite(demands).all() or np.any(demands <= 0):
        raise ValueError("Supply a comma-separated list of positive demands in MW")
    background_seed, pair_seed = np.random.SeedSequence(args.seed).spawn(2)
    scenarios, bg_flow = make_backgrounds(cases, args.backgrounds, demands, np.random.default_rng(background_seed))
    tasks, eligible = choose_connections(cases, args.pairs, args.variants, np.random.default_rng(pair_seed))
    base_shape = (len(tasks), args.variants, args.backgrounds, len(demands))
    samples = math.prod(base_shape)
    workers = min(args.workers, len(tasks), 61 if os.name == "nt" else len(tasks))
    print(f"Generating {samples:,} candidates across {len(tasks)} of {eligible} eligible pairs with {workers} workers",
          flush=True)
    y = np.empty((samples, first.bus_count), dtype=np.float32)
    split = np.empty_like(y)
    dual_status = np.empty(samples, dtype=np.int8)
    split_status = np.empty_like(dual_status)
    rows_per_pair = math.prod(base_shape[1:])
    with ProcessPoolExecutor(max_workers=workers, initializer=prepare_worker, initargs=(scenarios,)) as executor:
        futures = {executor.submit(evaluate_pair, task): index for index, task in enumerate(tasks)}
        for done, future in enumerate(as_completed(futures), start=1):
            index = futures.pop(future)
            block = slice(index * rows_per_pair, (index + 1) * rows_per_pair)
            dual_values, split_values, dual_codes, split_codes = future.result()
            y[block] = dual_values.reshape(-1, first.bus_count)
            split[block] = split_values.reshape(-1, first.bus_count)
            dual_status[block] = dual_codes.ravel()
            split_status[block] = split_codes.ravel()
            if done % 10 == 0 or done == len(tasks):
                print(f"Resolved {done}/{len(tasks)} endpoint pairs", flush=True)

    pair_id, variant_id, bg_id, demand_id = np.indices(base_shape, dtype=np.int32).reshape(4, -1)
    profile_names = [case.name for case in cases]
    pair_endpoints = np.asarray([pair for pair, _ in tasks], dtype=np.int32)
    designs = np.asarray([design for _, design in tasks], dtype=np.float32)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temp = args.out.with_name(f"{args.out.name}.partial")
    with temp.open("wb") as stream:
        np.savez(
            stream, bus_ids=first.buses[:, 0].astype(np.int32), edge_index=first.branches[:, :2].T.astype(np.int32),
            edge_attr=np.asarray([branch_features(c.branches) for c in cases], dtype=np.float32),
            node_attr=np.asarray([generator_features(c) for c in cases], dtype=np.float32),
            profile_names=np.asarray(profile_names), bg_profile=scenarios.bg_profile.astype(np.int32),
            bg_load=scenarios.bg_load.astype(np.float32), bg_lmp=scenarios.bg_lmp.astype(np.float32),
            bg_flow=bg_flow.astype(np.float32), bg_id=bg_id, pair=pair_endpoints[pair_id],
            new_edge_attr=designs[pair_id, variant_id], demand=demands[demand_id].astype(np.float32),
            y=y, split=split, baseline_status=scenarios.baseline_status,
            dual_status=dual_status, split_status=split_status,
        )
    temp.replace(args.out)

    audit = {
        **summarize(scenarios.baseline_status, dual_status, split_status),
        "seed": args.seed, "n_electrically_eligible_endpoint_pairs": eligible, "n_selected_endpoint_pairs": len(tasks),
        "endpoint_rule": "Matching positive nominal bus voltage, sampled uniformly without replacement",
        "load_background": "IID global and individual active load multipliers, both Uniform(0.9, 1.1); retain Gs",
        "demand_mw": demands.tolist(), "n_line_design_variants": args.variants,
        "new_lines": "Variant 0 x=0.10 p.u. and rate=100 MW; subsequent variants x~U(0.08,0.20), rate~U(60,120), independently for each leg; all designs use tap=1, shift=0, angle limits +/-30 deg",
        "status_codes": {"-2": "baseline unavailable", "0": "optimal", "1": "iteration limit", "2": "infeasible",
                         "3": "unbounded", "4": "numerical or solver failure"},
        "profiles": {},
    }
    for index, case in enumerate(cases):
        background_mask = scenarios.bg_profile == index
        row_mask = background_mask[bg_id]
        audit["profiles"][case.name] = {
            **summarize(scenarios.baseline_status[background_mask], dual_status[row_mask], split_status[row_mask]),
            "source_sha256": case.checksum,
            "n_buses": case.bus_count,
            "n_branches": len(case.branches),
            "n_active_capability_generators": len(case.generators),
            "synthetic_quadratic_costs": bool(np.any(case.costs[:, 0])),
        }
    audit_path = args.out.with_suffix(".audit.json")
    temp_audit = audit_path.with_suffix(".json.partial")
    temp_audit.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    temp_audit.replace(audit_path)
    print(f"Saved {args.out} and {audit_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", action="append", type=Path, required=True, help="Repeat for additional profiles")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--backgrounds", type=int, default=60, help="Number sampled across all profiles")
    parser.add_argument("--pairs", type=int, default=0, help="Maximum endpoint pairs; zero selects all")
    parser.add_argument("--variants", type=int, default=2)
    parser.add_argument("--demands", default="10,30,60", help="Comma-separated load levels in MW")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--seed", type=int, default=13)
    generate(parser.parse_args())


if __name__ == "__main__":
    main()

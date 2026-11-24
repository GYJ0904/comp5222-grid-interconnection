"""Measure warm single-query latency and steady-state cost for 72 candidate connections."""
import hashlib
import json
import os
import platform
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy
import torch

from online_features import OnlineFeatures
from predictor import Predictor
from solver import prepare_solver, verify_solver


ROOT = Path(__file__).resolve().parent
PROJECT = ROOT / "project"
sys.path.insert(0, str(PROJECT))
from datacenter_interconnection import models


def file_hash(path):
    with path.open("rb") as handle:
        digest = hashlib.sha256()
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
        return digest.hexdigest()


def elapsed(fn):
    start = perf_counter()
    result = fn()
    return 1000 * (perf_counter() - start), result


def stats(values):
    return {key: float(val) for key, val in zip(
        ("mean_ms", "median_ms", "p95_ms"), (np.mean(values), *np.quantile(values, [.5, .95]))
    )}


def rows_for_screening(data_path, archive):
    with np.load(data_path) as data:
        rows = archive["scenario_id"]
        mask = (archive["profile"] == 1) & (archive["bg_id"] == 1) & (data["demand"][rows] == 30)
        candidates = np.flatnonzero(mask)
        pairs = archive["pair_id"]
        # Select one feasible line design per held-out pair, independently of prices.
        rng = np.random.default_rng(5222)
        chosen = np.array([rng.choice(candidates[pairs[candidates] == pair])
                           for pair in np.unique(pairs[candidates])])
        rng.shuffle(chosen)
        assert len(chosen) == 72
        return rows[chosen], archive["pred_graphgps"][chosen], archive["y"][chosen]


def main(data_dir, fits):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    meta = json.loads((fits/"fold_0.json").read_text())
    config = meta["training_config"]
    assert config.get("mask_graph_encoding") == "rwse" and config["endpoint_pe_rwse"]
    assert config["seed"] == 13 and meta["fold"] == 0
    assert config["trainer_sha256"] == file_hash(PROJECT/"datacenter_interconnection/models.py")
    data_path = data_dir/"data.npz"
    flow_path = data_dir/"flow_features.npz"
    assert config["data_sha256"] == file_hash(data_path)
    assert config["flow_features_sha256"] == file_hash(flow_path)
    gpu = torch.device("cuda", 0)
    with np.load(fits/"fold_0.npz") as archive:
        rows, archived_pred, targets = rows_for_screening(data_path, archive)
        probe_rows = archive["scenario_id"][:128]
        probe_pred = archive["pred_graphgps"][:128]
    checkpoint = fits/"fold_0_gps.pt"
    init_features_ms, features = elapsed(lambda: OnlineFeatures(data_path, project_root=PROJECT))
    init_model_ms, predictor = elapsed(lambda: Predictor(features, models, checkpoint, gpu,
                                     edge_index=features.edge_index, mixed_precision=True))
    # Independent input check against the official frozen feature cache and dataset builder.
    reference = models.Dataset(data_path, gpu, 13, target="path", flow_features=flow_path,
                               use_endpoint_pe_rwse=True, mask_graph_encoding="rwse")
    checks = {}
    for name, inputs in (("sample", rows), ("original_batch", probe_rows)):
        expected = reference.inputs(torch.as_tensor(inputs, device=gpu, dtype=torch.long), False)
        actual = features.build(inputs, gpu, models)
        for field in ("node", "edge", "pair", "message_pair"):
            old = getattr(expected, field).cpu().numpy()
            new = getattr(actual, field).cpu().numpy()
            checks[f"{name}_{field}_max_abs"] = float(np.max(np.abs(old-new)))
            np.testing.assert_allclose(old, new, rtol=3e-6, atol=2e-5)
    ref_rows = torch.as_tensor(probe_rows, device=gpu, dtype=torch.long)
    def official():
        return models.predict(predictor.model, reference, predictor.scale, ref_rows, 128, False, True)
    standard = official()
    standard_repeat = official()
    reproduce = predictor.predict(probe_rows)
    metrics = {}
    for name, x, y in (("official_repetition", standard, standard_repeat),
                       ("official_vs_archive", standard, probe_pred),
                       ("online_vs_official", reproduce, standard),
                       ("online_vs_archive", reproduce, probe_pred)):
        diff = np.abs(x-y)
        metrics[name] = {"mean_abs": float(diff.mean()), "max_abs": float(diff.max())}
    checks["bf16_repeatability"] = metrics
    print("GPU prediction comparison:",metrics,flush=True)
    scale_mae = metrics["official_repetition"]["mean_abs"]
    assert metrics["online_vs_official"]["mean_abs"] <= .002 + 2 * scale_mae
    assert metrics["online_vs_archive"]["mean_abs"] <= .002 + 2 * max(scale_mae, metrics["official_vs_archive"]["mean_abs"])
    # CPU FP32 provides a deterministic input-and-weight parity check outside BF16 GPU reductions.
    cpu = torch.device("cpu")
    cpu_predictor = Predictor(features, models, checkpoint, cpu, edge_index=features.edge_index,
                              mixed_precision=False)
    ref_inputs = reference.inputs(ref_rows, False)
    raw_cpu = models.Inputs(*(getattr(ref_inputs, key).cpu() for key in ("node","edge","pair","message_pair")))
    cpu_expected = cpu_predictor.forward(cpu_predictor.scale.transform(raw_cpu))
    cpu_current = cpu_predictor.predict(probe_rows)
    checks["online_vs_cached_cpu_fp32_max_abs"] = float(np.max(np.abs(cpu_expected-cpu_current)))
    np.testing.assert_allclose(cpu_current, cpu_expected, rtol=1e-5, atol=.002)
    del reference
    current = predictor.predict(rows)
    checks["archived_selected_mae_delta"] = float(np.mean(np.abs(current-archived_pred)))
    checks["selected_model_mae"] = float(np.mean(np.abs(current-targets)))
    checks["selected_archived_mae"] = float(np.mean(np.abs(archived_pred-targets)))
    elapsed_init, result = elapsed(lambda: prepare_solver(data_path, rows, PROJECT))
    solve, solver_ref, setup_info = result
    np.testing.assert_allclose(solver_ref, targets, atol=.001, rtol=1e-5)
    costs = verify_solver(np.stack([solve(i) for i in rows]), solver_ref)
    fresh_costs = verify_solver(np.stack([solve.fresh(i) for i in rows]), solver_ref)

    # GPU outputs have already been copied back to host before stopping each timer.
    prepared = predictor.prepare(rows)
    single_inputs = [predictor.prepare(rows[i:i+1]) for i in range(len(rows))]
    for i in range(10):
        predictor.forward(single_inputs[i])
        predictor.predict(rows[i:i+1])
    for _ in range(3):
        predictor.predict(rows)
        cpu_predictor.predict(rows)
    for i in range(10):
        cpu_predictor.predict(rows[i:i+1])
    torch.cuda.synchronize()
    methods = {
        "graphgps_end_to_end": (lambda i: predictor.predict(rows[i:i+1]), lambda: predictor.predict(rows)),
        "graphgps_prepared": (lambda i: predictor.forward(single_inputs[i]), lambda: predictor.forward(prepared)),
        "graphgps_cpu_end_to_end": (lambda i: cpu_predictor.predict(rows[i:i+1]), lambda: cpu_predictor.predict(rows)),
        "opf_cached": (lambda i: solve(rows[i]), lambda: np.stack([solve(row) for row in rows])),
        "opf_new_candidate": (lambda i: solve.fresh(rows[i]), lambda: np.stack([solve.fresh(row) for row in rows])),
    }
    measurements = {key: {"single": [], "batch": []} for key in methods}
    order = np.random.default_rng(73)
    for repeat in range(5):
        for name in order.permutation(list(methods)):
            single, batch = methods[name]
            if repeat < 3:
                measurements[name]["single"].extend(
                    elapsed(lambda: single(i))[0] for i in order.permutation(len(rows))
                )
            measurements[name]["batch"].append(elapsed(batch)[0])
    result = {
        "job": os.environ["SLURM_JOB_ID"], "node": platform.node(), "gpu": torch.cuda.get_device_name(gpu),
        "torch": torch.__version__, "cuda": torch.version.cuda, "scipy": scipy.__version__, "numpy": np.__version__,
        "cpu": next(line.split(":",1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                    if line.startswith("model name")),
        "seed": 13, "fold": 0, "profile": "high", "background_id": 1, "demand_mw": 30,
        "rows": rows.tolist(), "checkpoint_sha256": file_hash(checkpoint),
        "validation": checks, "solver_validation": costs, "fresh_solver_validation": fresh_costs,
        "setup_ms": {"load_features": init_features_ms, "load_model": init_model_ms, "solver": elapsed_init},
        "solver_setup": setup_info, "raw_timings_ms": measurements,
        "timings": {key: {mode: stats(x) for mode,x in m.items()} for key,m in measurements.items()},
    }
    (ROOT/"latency.json").write_text(json.dumps(result, indent=2, allow_nan=False, default=str) + "\n")
    print(json.dumps(result["timings"],indent=2),flush=True)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))

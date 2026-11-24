"""Warm end-to-end latency at matched CPU budgets and on one GPU."""
import hashlib
import json
import multiprocessing as mp
import os
import platform
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy
from solver import prepare_solver, verify_solver

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT / "project"
sys.path.insert(0, str(PROJECT))
SOLVE = None


def solve_task(item):
    row, mode = item
    if mode == "cached":
        return SOLVE(row)
    if mode == "fresh":
        return SOLVE.fresh(row)
    return SOLVE.component(row, mode)


def physical_cores():
    result = {}
    for cpu in sorted(os.sched_getaffinity(0)):
        topology = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        key = tuple((topology / field).read_text().strip() for field in ("physical_package_id","core_id"))
        result.setdefault(key,cpu)
    return list(result.values())


def time_call(call):
    start = perf_counter()
    result = call()
    return 1000 * (perf_counter()-start), result


def summarize(times):
    return {"median_ms":float(np.median(times)),"mean_ms":float(np.mean(times)),
            "p95_ms":float(np.percentile(times,95)), "n":len(times)}


def main(data_dir, fits):
    global SOLVE
    previous = json.loads((ROOT/"previous.json").read_text())
    rows = np.array(previous["rows"], dtype=np.int64)
    assert len(set(rows)) == 72
    cores = physical_cores()[:8]
    if len(cores) < 8:
        raise RuntimeError(f"Expected 8 physical cores, got {cores}")
    os.sched_setaffinity(0, cores)
    SOLVE, target, _ = prepare_solver(data_dir/"data.npz",rows,PROJECT)
    # Fork before initializing CUDA or torch; processes inherit read-only LPs.
    pools = {n: mp.get_context("fork").Pool(n, initializer=os.sched_setaffinity, initargs=(0,cores[:n]))
             for n in (2,4,8)}
    import torch
    from online_features import OnlineFeatures
    from predictor import Predictor
    from datacenter_interconnection import models
    torch.set_num_interop_threads(1)
    torch.set_num_threads(1)
    features=OnlineFeatures(data_dir/"data.npz",project_root=PROJECT)
    checkpoint = fits/"fold_0_gps.pt"
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()==previous["checkpoint_sha256"]
    cpu=Predictor(features,models,checkpoint,"cpu",edge_index=features.edge_index,mixed_precision=False)
    gpu=Predictor(features,models,checkpoint,"cuda:0",edge_index=features.edge_index)
    batches={}
    singles={}
    for mode in ("cached","fresh"):
        batches[f"opf_{mode}_1"]=(1, lambda mode=mode: np.stack([solve_task((r,mode)) for r in rows]))
        for n,p in pools.items():
            batches[f"opf_{mode}_{n}"]=(n,lambda p=p,mode=mode: np.stack(p.map(
                solve_task, [(r,mode) for r in rows],chunksize=1)))
    # Two processes return Dual and Split prices separately to the parent.
    def pair_in_parallel(r):
        dual,split=pools[2].map(solve_task,[(r,"dual"),(r,"split")],chunksize=1)
        return dual-split
    singles["opf_one_core"]=(1,lambda i: SOLVE(rows[i]))
    singles["opf_two_cores"]=(2,lambda i: pair_in_parallel(rows[i]))
    for n in (1,8):
        batches[f"graphgps_cpu_{n}"]=(n,lambda: cpu.predict(rows))
        singles[f"graphgps_cpu_{n}"]=(n,lambda i: cpu.predict(rows[i:i+1]))
    batches["graphgps_gpu"]=(1,lambda: gpu.predict(rows))
    singles["graphgps_gpu"]=(1,lambda i: gpu.predict(rows[i:i+1]))
    def configure(n):
        os.sched_setaffinity(0, cores[:n])
        torch.set_num_threads(n if n==8 else 1)
    # Torch may retain per-thread affinity; keep the 8-thread team eligible
    # for the full allocation by first creating it with all eight cores.
    configure(8)
    cpu.predict(rows)
    rng=np.random.default_rng(91)
    times={mode:{label:[] for label in items} for mode,items in (("single",singles),("batch",batches))}
    validation={}
    cpu_ref=cpu.predict(rows)
    with np.load(fits/"fold_0.npz") as archived:
        look={row:i for i,row in enumerate(archived["scenario_id"])}
        idx=[look[r] for r in rows]
        expected=archived["pred_graphgps"][idx]
        np.testing.assert_allclose(target,archived["y"][idx],rtol=0,atol=0)
    for label,(n,method) in batches.items():
        configure(n)
        value=method()
        method()
        if label.startswith("opf"):
            validation[label]=verify_solver(value,target)
        elif label.startswith("graphgps_cpu"):
            np.testing.assert_allclose(value,cpu_ref,rtol=1e-4,atol=2e-3)
        else:
            validation[label] = {"mean_abs_vs_archive":float(np.abs(value-expected).mean())}
            assert validation[label]["mean_abs_vs_archive"]<.2
    configured=np.stack([pair_in_parallel(r) for r in rows])
    validation["opf_two_cores_single"]=verify_solver(configured,target)
    for label,(n,fn) in singles.items():
        configure(n)
        for i in range(8):
            fn(i)
    # Warm each method after switching resources. Interleave the order of
    # methods across passes; pool creation/model loading precede timed calls.
    for repeat in range(7):
        for label in rng.permutation(list(batches)):
            n,fn=batches[label]
            configure(n); fn()
            times["batch"][label].append(time_call(fn)[0])
        if repeat < 3:
            for label in rng.permutation(list(singles)):
                n, fn=singles[label]
                configure(n); fn(0)
                times["single"][label].extend(time_call(lambda:fn(i))[0] for i in rng.permutation(72))
    for p in pools.values():
        p.close();p.join()
    summary={m:{k:summarize(v) for k,v in table.items()} for m,table in times.items()}
    result={"job":os.environ["SLURM_JOB_ID"],"node":platform.node(),"cpus":cores,
            "cpu":next(line.split(":",1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines() if line.startswith("model name")),
            "gpu":torch.cuda.get_device_name(0),"scipy":scipy.__version__,"torch":torch.__version__,
            "rows":rows.tolist(),"checkpoint_sha256":previous["checkpoint_sha256"],
            "validation":validation,"time_ms":times,"summary":summary}
    (ROOT/"parallel.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps(summary),flush=True)


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))

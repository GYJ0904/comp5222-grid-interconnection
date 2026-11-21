"""Exercise the CUDA training pass with only fold 0 training samples."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from datacenter_interconnection.models import Dataset, Normalizer, make_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("hidden", type=int)
    parser.add_argument("names", nargs="+")
    parser.add_argument("--layers", type=int, default=3)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(13)
    data = args.source
    dataset = Dataset(
        data / "data.npz", torch.device("cuda:0"), 13, "path", data / "flow_features.npz", 13,
    )
    metadata = json.loads((data / "folds/fold_0.json").read_text())
    eligible = np.flatnonzero(
        np.isin(dataset.pair_id, metadata["training_groups"]) & dataset.target_available
    )
    sample = np.random.default_rng(13).choice(eligible, size=128, replace=False)
    rows = dataset.tensor(sample, torch.long)
    inputs = Normalizer(dataset, rows).transform(dataset.inputs(rows, False))
    mixed_precision = torch.cuda.is_bf16_supported()
    print(f"torch={torch.__version__} cuda={torch.version.cuda} bfloat16={mixed_precision}")
    for name in args.names:
        torch.cuda.reset_peak_memory_stats()
        model = make_model(name, dataset, args.hidden, True, args.layers)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=mixed_precision):
            prediction = model(inputs)
        if prediction.shape != (128, 118) or not torch.isfinite(prediction).all():
            raise RuntimeError(f"Invalid smoke-test predictions for {name}")
        prediction.float().square().mean().backward()
        for parameter in model.parameters():
            if parameter.grad is None or not torch.isfinite(parameter.grad).all():
                raise RuntimeError(f"Invalid smoke-test gradient for {name}")
        print(
            f"{name}: parameters={sum(p.numel() for p in model.parameters())} "
            f"peak_training_mib={torch.cuda.max_memory_allocated() / 2**20:.1f}",
            flush=True,
        )
        del model, prediction


if __name__ == "__main__":
    main()

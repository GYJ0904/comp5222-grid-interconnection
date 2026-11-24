"""Check the v2 input ablation using real training examples."""

import json
import sys
from pathlib import Path

import numpy as np
import torch

from datacenter_interconnection.models import Dataset, Normalizer, make_model


def main():
    data = Path(sys.argv[1])
    dataset = Dataset(
        data / "data.npz", torch.device("cuda:0"), 13, "path", data / "flow_features.npz", 13,
    )
    fold = json.loads((data / "folds/fold_0.json").read_text())
    training = dataset.target_available & np.isin(dataset.pair_id, fold["training_groups"])
    kept = training & (np.abs(dataset.y) <= 10000).all(axis=1)
    assert np.flatnonzero(training & ~kept).tolist() == [12921, 50524]
    indices = np.random.default_rng(13).choice(np.flatnonzero(kept), size=128, replace=False)
    rows = dataset.tensor(indices, torch.long)
    inputs = dataset.inputs(rows, rewired=False)
    full_scale = Normalizer(dataset, rows)
    hidden_flow_scale = Normalizer(dataset, rows, mask_estimated_flow=True)
    full = full_scale.transform(inputs)
    masked = hidden_flow_scale.transform(inputs)
    assert torch.equal(full.node, masked.node)
    assert torch.equal(full.edge[..., :6], masked.edge[..., :6])
    assert torch.equal(full.edge[..., -1], masked.edge[..., -1])
    assert torch.count_nonzero(masked.edge[..., 6:-1]).item() == 0
    assert torch.count_nonzero(full.edge[..., 6:-1]).item() > 0
    model = make_model("gps", dataset, 64, True, 3)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        result = model(masked)
    assert result.shape == (128, 118) and torch.isfinite(result).all()
    loss = torch.nn.functional.l1_loss(result.float(), dataset.target[rows] / 40)
    loss.backward()
    assert any(p.grad is not None for p in model.parameters())
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    print("v2 smoke test passed: L1 gradients finite, and exactly three flow channels masked.")


if __name__ == "__main__":
    main()

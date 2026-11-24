"""Serve the held-out fold's trained GraphGPS + endpoint PE for latency measurement."""

from pathlib import Path
from types import SimpleNamespace

import torch


class Predictor:
    def __init__(self, features, models_module, ckpt_path, device, *, edge_index, mixed_precision=True):
        self.features = features
        self.module = models_module
        self.device = torch.device(device)
        self.mixed_precision = mixed_precision and self.device.type == "cuda"
        if self.mixed_precision and not torch.cuda.is_bf16_supported():
            raise ValueError("The archived GPU predictor requires bfloat16 support.")
        if self.device.type == "cuda":
            torch.set_float32_matmul_precision("high")

        path = Path(ckpt_path)
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        expected = {"model": "gps", "layers": 3, "hidden": 64,
                    "retain_new_line_inputs": True, "mask_estimated_flow": False}
        if any(checkpoint.get(key) != value for key, value in expected.items()):
            raise ValueError(f"Unexpected checkpoint configuration at {path}")
        self.scale = self.module.Normalizer.__new__(self.module.Normalizer)
        self.scale.mask_estimated_flow = checkpoint["mask_estimated_flow"]
        for key in ("target_mean", "target_scale", "node_mean", "node_scale", "edge_mean", "edge_scale"):
            setattr(self.scale, key, checkpoint[key].to(device=self.device))
        graph = SimpleNamespace(
            device=self.device,
            edge_index=torch.as_tensor(edge_index, dtype=torch.long, device=self.device),
            node_dim=self.scale.node_mean.numel() + 3,
            edge_dim=self.scale.edge_mean.numel() + 1,
        )
        self.model = self.module.make_model(
            "gps", graph, checkpoint["hidden"], checkpoint["retain_new_line_inputs"], checkpoint["layers"]
        )
        self.model.load_state_dict(checkpoint["state_dict"], strict=True)
        self.model.eval()
        if sum(weight.numel() for weight in self.model.parameters()) != 131780:
            raise ValueError("Expected the 131,780-parameter GraphGPS encoding model.")

    @torch.inference_mode()
    def prepare(self, row_ids):
        """Construct fresh candidate features, transfer to device and apply the fold's scaler."""
        return self.scale.transform(self.features.build(row_ids, self.device, self.module))

    @torch.inference_mode()
    def forward(self, normalized):
        """Time from resident normalized graph to 118 usable CPU prices in physical units."""
        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.mixed_precision):
            estimate = self.model(normalized)
        return (estimate.float() * self.scale.target_scale + self.scale.target_mean).cpu().numpy()

    def predict(self, row_ids):
        return self.forward(self.prepare(row_ids))

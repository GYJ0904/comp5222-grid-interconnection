"""Train and evaluate nodal price predictors on held-out connection pairs."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


MODEL_KEYS = {
    "mlp": "pred_flat_mlp",
    "tabm": "pred_tabm",
    "gine": "pred_gine",
    "resgated": "pred_resgated",
    "resgated_mean": "pred_resgated_mean",
    "gdt": "pred_gdt",
    "hom_mpnn": "pred_hom_mpnn",
    "gps": "pred_graphgps",
    "gps_shared_query": "pred_gps_shared_query",
    "rewired_gps": "pred_corrupt_graphgps",
    "no_new_edge_messages": "pred_no_new_edge_messages",
    "global_only": "pred_global_only",
}
DEFAULT_MODELS = ("mlp", "gine", "gps", "rewired_gps")


@dataclass
class Inputs:
    node: torch.Tensor
    edge: torch.Tensor
    pair: torch.Tensor
    message_pair: torch.Tensor


def endpoint_pe_rwse(edge_index: np.ndarray, pairs: np.ndarray, buses: int) -> np.ndarray:
    """Two preconnection hop distances and three candidate-graph return probabilities."""
    original = np.zeros((buses, buses), dtype=np.float32)
    source, destination = edge_index
    original[source, destination] = 1
    original[destination, source] = 1
    hops = np.where(original > 0, 1.0, np.inf)
    np.fill_diagonal(hops, 0)
    for via in range(buses):
        np.minimum(hops, hops[:, via, None] + hops[None, via, :], out=hops)
    # A disconnected endpoint is farther than any finite path.
    hops = np.where(np.isfinite(hops), hops, buses)
    encoded = np.empty((len(pairs), buses + 1, 5), dtype=np.float32)
    encoded[:, :buses, :2] = hops[pairs].transpose(0, 2, 1)
    encoded[:, buses, :2] = 1  # The new node connects directly to both endpoints.

    edited = np.zeros((buses + 1, buses + 1), dtype=np.float32)
    edited[:buses, :buses] = original
    for index, pair in enumerate(pairs):
        edited[buses, :] = edited[:, buses] = 0
        edited[buses, pair] = edited[pair, buses] = 1
        degree = edited.sum(axis=1, keepdims=True).clip(min=1)
        transition = edited / degree
        for channel in (2, 3, 4):
            transition = transition @ transition
            encoded[index, :, channel] = transition.diagonal()
    return encoded


class Dataset:
    def __init__(
        self, path: Path, device: torch.device, seed: int, target: str = "total",
        flow_features: Path | None = None, rewire_seed: int | None = None,
        use_endpoint_pe_rwse: bool = False,
        mask_graph_encoding: str | None = None,
    ):
        with np.load(path, allow_pickle=False) as file:
            arrays = {name: file[name] for name in file.files}

        self.pair = arrays["pair"].astype(np.int64)
        self.pair = np.sort(self.pair, axis=1)
        pairs, self.pair_id = np.unique(self.pair, axis=0, return_inverse=True)
        self.background = arrays["bg_id"].astype(np.int64)
        self.bg_profile = arrays["bg_profile"].astype(np.int64)
        self.profile_names = arrays["profile_names"]
        self.bus_ids = arrays["bus_ids"]
        self.y = arrays["y"]
        self.split = arrays["split"]
        self.dual_status = arrays["dual_status"]
        self.split_status = arrays["split_status"]
        self.baseline_status = arrays["baseline_status"]
        self.feasible = (self.dual_status == 0) & np.isfinite(self.y).all(axis=1)
        self.split_feasible = (self.split_status == 0) & np.isfinite(self.split).all(axis=1)
        self.target_name = target
        self.target_available = self.feasible
        if target == "path":
            self.target_available = self.feasible & self.split_feasible
            self.y = np.full_like(self.y, np.nan)
            paired = self.target_available
            self.y[paired] = arrays["y"][paired] - self.split[paired]
        self.device = device
        self.n_bus = self.y.shape[1]
        self.edge_index = torch.as_tensor(arrays["edge_index"], dtype=torch.long, device=device)
        self.node_encoding = None
        if use_endpoint_pe_rwse:
            encoding = endpoint_pe_rwse(arrays["edge_index"], pairs, self.n_bus)
            if mask_graph_encoding is not None:
                channels = {"endpoint-pe": slice(0, 2), "rwse": slice(2, 5)}
                encoding[..., channels[mask_graph_encoding]] = 0
            self.node_encoding = self.tensor(encoding)
            self.encoding_pair = self.tensor(self.pair_id, torch.long)

        # Use only information available before the new interconnection.
        prior_node = np.concatenate(
            (
                arrays["node_attr"][self.bg_profile],
                arrays["bg_load"][..., None],
                np.nan_to_num(arrays["bg_lmp"], nan=0.0)[..., None],
            ),
            axis=-1,
        )
        prior_edge = np.concatenate(
            (
                arrays["edge_attr"][self.bg_profile],
                np.nan_to_num(arrays["bg_flow"], nan=0.0)[..., None],
                np.zeros((*arrays["bg_flow"].shape, 1), dtype=np.float32),
            ),
            axis=-1,
        )
        new_edge = np.concatenate(
            (
                arrays["new_edge_attr"],
                np.zeros((len(self.y), 2, 1), dtype=np.float32),
                np.ones((len(self.y), 2, 1), dtype=np.float32),
            ),
            axis=-1,
        )
        preceding_new_node = np.zeros((len(self.y), prior_node.shape[-1]), dtype=np.float32)
        preceding_new_node[:, -2] = arrays["demand"]

        # Preserve the new node's degree and all pre-existing transmission lines.
        # The real endpoints remain available as input node indicators.
        self.rewire_seed = seed if rewire_seed is None else rewire_seed
        rng = np.random.default_rng(self.rewire_seed + 314159)
        wrong_pair = rng.integers(self.n_bus, size=self.pair.shape)
        for i in range(2):
            invalid = (wrong_pair[:, i, None] == self.pair).any(axis=1)
            if i == 1:
                invalid |= wrong_pair[:, 1] == wrong_pair[:, 0]
            while np.any(invalid):
                wrong_pair[invalid, i] = rng.integers(self.n_bus, size=int(invalid.sum()))
                invalid = (wrong_pair[:, i, None] == self.pair).any(axis=1)
                if i == 1:
                    invalid |= wrong_pair[:, 1] == wrong_pair[:, 0]

        self.old_node = self.tensor(prior_node)
        self.old_edge = self.tensor(prior_edge)
        self.new_node = self.tensor(preceding_new_node)
        self.node_dim = self.old_node.shape[-1] + 3
        if self.node_encoding is not None:
            self.node_dim += self.node_encoding.shape[-1]
        self.new_edge = self.tensor(new_edge)
        self.flow_features = None
        if flow_features is not None:
            with np.load(flow_features, allow_pickle=False) as features:
                edge_flow = features["edge_flow_features"]
            if edge_flow.shape != (len(self.y), self.old_edge.shape[1], 3):
                raise ValueError("Flow features must provide three values per scenario and original line.")
            if not np.isfinite(edge_flow).all():
                raise ValueError("Flow features must be finite.")
            self.flow_features = self.tensor(edge_flow)
        self.edge_dim = self.old_edge.shape[-1] + (3 if self.flow_features is not None else 0)
        self.true_pair = self.tensor(self.pair, torch.long)
        self.wrong_pair = self.tensor(wrong_pair, torch.long)
        self.bg = self.tensor(self.background, torch.long)
        self.target = self.tensor(self.y)

    def tensor(self, value: np.ndarray, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        return torch.as_tensor(value, dtype=dtype, device=self.device)

    def inputs(self, rows: torch.Tensor, rewired: bool) -> Inputs:
        bgs = self.bg[rows]
        endpoints = self.true_pair[rows]
        new_nodes = self.new_node[rows, None, :]
        nodes = torch.cat((self.old_node[bgs], new_nodes), dim=1)
        if self.node_encoding is not None:
            nodes = torch.cat((nodes, self.node_encoding[self.encoding_pair[rows]]), dim=-1)
        indicators = nodes.new_zeros((len(rows), self.n_bus + 1, 3))
        sample = torch.arange(len(rows), device=self.device)
        indicators[:, self.n_bus, 0] = 1
        indicators[sample, endpoints[:, 0], 1] = 1
        indicators[sample, endpoints[:, 1], 2] = 1
        nodes = torch.cat((nodes, indicators), dim=-1)
        edges = torch.cat((self.old_edge[bgs], self.new_edge[rows]), dim=1)
        if self.flow_features is not None:
            original = self.flow_features[rows]
            flow = torch.cat((original, original.new_zeros((len(rows), 2, 3))), dim=1)
            edges = torch.cat((edges[..., :-1], flow, edges[..., -1:]), dim=-1)
        message_pair = self.wrong_pair[rows] if rewired else endpoints
        return Inputs(nodes, edges, endpoints, message_pair)

    def feature_scales(self, train_rows: torch.Tensor) -> tuple[torch.Tensor, ...]:
        # Each physical input channel is standardized from the training fold.
        bgs = self.bg[train_rows].unique()
        old_node = self.old_node[bgs].flatten(0, 1)
        new_node = self.new_node[train_rows]
        old_edge = self.old_edge[bgs, :, :-1].flatten(0, 1)
        new_edge = self.new_edge[train_rows, :, :-1].flatten(0, 1)
        node = torch.cat((old_node, new_node), dim=0)
        edge = torch.cat((old_edge, new_edge), dim=0)
        node_mean = node.mean(dim=0)
        node_scale = node.std(dim=0, unbiased=False)
        if self.node_encoding is not None:
            # Fit the topology channels on training pairs only, weighting each pair once.
            pair_groups = self.encoding_pair[train_rows].unique()
            encoding = self.node_encoding[pair_groups].flatten(0, 1)
            encoding_std, encoding_mean = torch.std_mean(encoding, dim=0, unbiased=False)
            node_mean = torch.cat((node_mean, encoding_mean))
            node_scale = torch.cat((node_scale, encoding_std))
        edge_mean = edge.mean(dim=0)
        edge_scale = edge.std(dim=0, unbiased=False)
        if self.flow_features is not None:
            flow_scale, flow_mean = torch.std_mean(
                self.flow_features[train_rows].flatten(0, 1), dim=0, unbiased=False,
            )
            edge_mean = torch.cat((edge_mean, flow_mean))
            edge_scale = torch.cat((edge_scale, flow_scale))
        return (
            node_mean,
            node_scale.clamp_min(1e-6),
            edge_mean,
            edge_scale.clamp_min(1e-6),
        )


class Normalizer:
    def __init__(
        self, dataset: Dataset, train_rows: torch.Tensor, mask_estimated_flow: bool = False,
    ):
        self.mask_estimated_flow = mask_estimated_flow
        self.node_mean, self.node_scale, self.edge_mean, self.edge_scale = (
            dataset.feature_scales(train_rows)
        )
        self.target_mean = dataset.target[train_rows].mean()
        self.target_scale = dataset.target[train_rows].std(unbiased=False).clamp_min(1e-6)

    def transform(self, samples: Inputs) -> Inputs:
        regular_node, flags = samples.node[..., :-3], samples.node[..., -3:]
        nodes = torch.cat(((regular_node - self.node_mean) / self.node_scale, flags), dim=-1)
        # Keep the signed flow and phase origin at zero in message passing.
        regular_edge, is_new = samples.edge[..., :-1], samples.edge[..., -1:]
        edges = (regular_edge - self.edge_mean) / self.edge_scale
        edges[..., 3] = regular_edge[..., 3] / self.edge_scale[3]
        edges[..., 5] = regular_edge[..., 5] / self.edge_scale[5]
        if self.edge_mean.numel() > 6:
            edges[..., 6] = regular_edge[..., 6] / self.edge_scale[6]
            edges[..., 6:] = edges[..., 6:] * (1 - is_new)
            if self.mask_estimated_flow:
                edges[..., 6:] = 0
        edges = torch.cat((edges, is_new), dim=-1)
        return Inputs(nodes, edges, samples.pair, samples.message_pair)


class FlatMLP(nn.Module):
    def __init__(self, node_dim: int, edge_dim: int, n_bus: int, n_edge: int, hidden: int):
        super().__init__()
        width = 2 * hidden
        self.network = nn.Sequential(
            nn.Linear(node_dim * (n_bus + 1) + edge_dim * (n_edge + 2), width),
            nn.LayerNorm(width),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(width, width),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(width, n_bus),
        )

    def forward(self, inputs: Inputs) -> torch.Tensor:
        return self.network(torch.cat((inputs.node.flatten(1), inputs.edge.flatten(1)), dim=-1))


class TabMBaseline(nn.Module):
    def __init__(self, n_features: int, n_bus: int):
        super().__init__()
        from tabm import TabM

        self.network = TabM.make(
            n_num_features=n_features,
            d_out=n_bus,
            n_blocks=2,
            d_block=96,
            k=8,
            dropout=0.1,
        )

    def forward(self, inputs: Inputs) -> torch.Tensor:
        return self.network(torch.cat((inputs.node.flatten(1), inputs.edge.flatten(1)), dim=-1))


class GINELayer(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.epsilon = nn.Parameter(torch.zeros(1))
        self.update = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, hidden))

    def forward(
        self,
        nodes: torch.Tensor,
        edge_messages: torch.Tensor,
        source: torch.Tensor,
        destination: torch.Tensor,
    ) -> torch.Tensor:
        flat = nodes.flatten(0, 1)
        messages = torch.relu(flat[source] + edge_messages)
        incoming = messages.new_zeros(flat.shape)
        incoming.index_add_(0, destination, messages)
        return self.update((1 + self.epsilon) * nodes + incoming.reshape_as(nodes))


class GraphLayer(nn.Module):
    def __init__(
        self, hidden: int, global_attention: bool, local_messages: bool, shared_query: bool = False,
    ):
        super().__init__()
        self.shared_query = shared_query
        self.local = GINELayer(hidden) if local_messages else None
        self.attention = (
            nn.MultiheadAttention(hidden, 4, dropout=0.1, batch_first=True)
            if global_attention else None
        )
        self.local_norm = nn.LayerNorm(hidden) if local_messages else None
        self.global_norm = nn.LayerNorm(hidden) if global_attention else None
        self.output_norm = nn.LayerNorm(hidden)
        self.dropout = nn.Dropout(0.1)
        self.feedforward = nn.Sequential(
            nn.Linear(hidden, 2 * hidden),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(2 * hidden, hidden),
        )

    def forward(
        self, nodes: torch.Tensor, edge: torch.Tensor, source: torch.Tensor, destination: torch.Tensor
    ) -> torch.Tensor:
        if self.local is None:
            joined = torch.zeros_like(nodes)
        else:
            local = self.local(nodes, edge, source, destination)
            joined = self.local_norm(nodes + self.dropout(local))
        if self.attention is not None:
            query = nodes.mean(dim=1, keepdim=True) if self.shared_query else nodes
            attention, _ = self.attention(query, nodes, nodes, need_weights=False)
            if self.shared_query:
                attention = attention.expand_as(nodes)
            joined = joined + self.global_norm(nodes + self.dropout(attention))
        return self.output_norm(joined + self.dropout(self.feedforward(joined)))


class GraphModel(nn.Module):
    def __init__(
        self,
        edge_index: torch.Tensor,
        hidden: int,
        node_dim: int,
        edge_dim: int,
        global_attention: bool,
        local_messages: bool,
        new_edge_messages: bool = True,
        retain_new_line_inputs: bool = False,
        layers: int = 3,
        shared_query: bool = False,
    ):
        super().__init__()
        self.register_buffer("old_edge_index", edge_index.clone(), persistent=False)
        reverse_sign = torch.ones(edge_dim)
        reverse_sign[[3, 5]] = -1
        if edge_dim > 7:
            reverse_sign[6] = -1
        self.register_buffer("reverse_sign", reverse_sign, persistent=False)
        self.node_encoder = nn.Linear(node_dim, hidden)
        self.edge_encoder = nn.Linear(edge_dim, hidden)
        self.layers = nn.ModuleList(
            GraphLayer(hidden, global_attention, local_messages, shared_query) for _ in range(layers)
        )
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 1))
        self.local_messages = local_messages
        self.new_edge_messages = new_edge_messages
        self.retain_new_line_inputs = retain_new_line_inputs

    def encode_nodes(self, inputs: Inputs) -> torch.Tensor:
        nodes = self.node_encoder(inputs.node)
        if self.retain_new_line_inputs or not self.local_messages:
            # Keep the true endpoint descriptors independent of message topology.
            sample = torch.arange(len(nodes), device=nodes.device)[:, None]
            side = torch.zeros_like(nodes)
            side[sample, inputs.pair] = self.edge_encoder(inputs.edge[:, -2:])
            nodes = nodes + side
        return nodes

    def directed_edges(self, inputs: Inputs) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch, n_nodes, _ = inputs.node.shape
        from_bus = self.old_edge_index[0].expand(batch, -1)
        to_bus = self.old_edge_index[1].expand(batch, -1)
        attributes = inputs.edge
        if self.new_edge_messages:
            from_bus = torch.cat((from_bus, inputs.message_pair), dim=1)
            to_bus = torch.cat((to_bus, torch.full_like(inputs.message_pair, n_nodes - 1)), dim=1)
        else:
            attributes = attributes[:, :self.old_edge_index.shape[1]]
        offset = torch.arange(batch, device=inputs.node.device)[:, None] * n_nodes
        source = (torch.cat((from_bus, to_bus), dim=1) + offset).flatten()
        destination = (torch.cat((to_bus, from_bus), dim=1) + offset).flatten()
        directed = torch.cat((attributes, attributes * self.reverse_sign), dim=1)
        edge = self.edge_encoder(directed).flatten(0, 1)
        return edge, source, destination

    def forward(self, inputs: Inputs) -> torch.Tensor:
        nodes = self.encode_nodes(inputs)
        if self.local_messages:
            edge, source, destination = self.directed_edges(inputs)
        else:
            source = destination = edge = None
        for layer in self.layers:
            nodes = layer(nodes, edge, source, destination)
        return self.head(nodes[:, :-1]).squeeze(-1)


class ResGatedLayer(nn.Module):
    """Edge-conditioned gates with an optional per-graph mean broadcast."""

    def __init__(self, hidden: int, broadcast_mean: bool):
        super().__init__()
        self.node_projection = nn.Linear(hidden, 3 * hidden)
        self.edge_projection = nn.Linear(hidden, 2 * hidden)
        self.local_norm = nn.LayerNorm(hidden)
        self.output_norm = nn.LayerNorm(hidden)
        self.dropout = nn.Dropout(0.1)
        self.feedforward = nn.Sequential(
            nn.Linear(hidden, 2 * hidden),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(2 * hidden, hidden),
        )
        self.broadcast_mean = broadcast_mean

    def forward(self, nodes, edge, source, destination):
        flat = nodes.flatten(0, 1)
        query, key, value = self.node_projection(flat).chunk(3, dim=-1)
        edge_gate, edge_value = self.edge_projection(edge).chunk(2, dim=-1)
        gate = torch.sigmoid(query[destination] + key[source] + edge_gate)
        message = gate * (value[source] + edge_value)
        incoming = message.new_zeros(flat.shape)
        incoming.index_add_(0, destination, message)
        joined = self.local_norm(nodes + self.dropout(incoming.reshape_as(nodes)))
        if self.broadcast_mean:
            joined = joined + joined.mean(dim=1, keepdim=True)
        return self.output_norm(joined + self.dropout(self.feedforward(joined)))


class GDTLayer(nn.Module):
    """Node-token attention with the shared additive graph bias."""

    def __init__(self, hidden: int, heads: int):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(hidden, 3 * hidden)
        self.attention_output = nn.Linear(hidden, hidden)
        self.attention_norm = nn.LayerNorm(hidden)
        self.output_norm = nn.LayerNorm(hidden)
        self.dropout = nn.Dropout(0.1)
        self.feedforward = nn.Sequential(
            nn.Linear(hidden, 3 * hidden),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(3 * hidden, hidden),
        )

    def forward(self, nodes: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        batch, n_nodes, hidden = nodes.shape
        packed = self.qkv(nodes).reshape(batch, n_nodes, 3, self.heads, hidden // self.heads)
        query, key, value = packed.permute(2, 0, 3, 1, 4).unbind()
        attention = F.scaled_dot_product_attention(
            query, key, value, attn_mask=bias, dropout_p=0.1 if self.training else 0.0,
        )
        attention = self.attention_output(attention.transpose(1, 2).reshape_as(nodes))
        joined = self.attention_norm(nodes + self.dropout(attention))
        return self.output_norm(joined + self.dropout(self.feedforward(joined)))


class GridGDT(GraphModel):
    """Compact GDT with directed line-feature bias and a shortest-path encoding."""

    def __init__(self, edge_index, hidden, node_dim, edge_dim, retain_new_line_inputs, layers):
        super().__init__(
            edge_index, hidden, node_dim, edge_dim, global_attention=False, local_messages=True,
            retain_new_line_inputs=retain_new_line_inputs, layers=0,
        )
        heads = 4
        self.layers = nn.ModuleList(GDTLayer(hidden, heads) for _ in range(layers))
        self.edge_bias = nn.Linear(hidden, heads)
        self.distance_bias = nn.Embedding(17, heads)
        # Original topology is shared by all scenarios. The only graph edit adds two lines.
        # Infinity is encoded by 16, the last distance bucket.
        edges = edge_index.cpu()
        buses = int(edges.max()) + 1
        distance = torch.full((buses, buses), 16, dtype=torch.long)
        distance.fill_diagonal_(0)
        u, v = edges
        distance[u, v] = distance[v, u] = 1
        for k in range(buses):
            distance = torch.minimum(distance, distance[:, k, None] + distance[None, k, :])
        self.register_buffer("original_distance", distance, persistent=False)

    def edited_distances(self, endpoints: torch.Tensor) -> torch.Tensor:
        old = self.original_distance
        to_a = old[endpoints[:, 0]]
        to_b = old[endpoints[:, 1]]
        via_a_b = to_a[:, :, None] + 2 + to_b[:, None, :]
        via_b_a = via_a_b.transpose(1, 2)
        old_to_old = torch.minimum(old, torch.minimum(via_a_b, via_b_a))
        to_new = (torch.minimum(to_a, to_b) + 1).clamp_max(16)
        upper = torch.cat((old_to_old, to_new[:, :, None]), dim=2)
        lower = torch.cat((to_new, to_new.new_zeros((len(to_new), 1))), dim=1)
        return torch.cat((upper, lower[:, None, :]), dim=1)

    def forward(self, inputs: Inputs) -> torch.Tensor:
        nodes = self.encode_nodes(inputs)
        batch, n_nodes, _ = nodes.shape
        edge, source, destination = self.directed_edges(inputs)
        line_bias = self.edge_bias(edge)
        # Row is the destination (query), column the source (key).
        # Add a contribution from each circuit, including parallel circuits.
        pair_index = destination * n_nodes + source.remainder(n_nodes)
        heads = line_bias.shape[-1]
        dense = line_bias.new_zeros((batch * n_nodes * n_nodes, heads))
        dense.index_add_(0, pair_index, line_bias)
        bias = dense.reshape(batch, n_nodes, n_nodes, heads)
        bias = bias + self.distance_bias(self.edited_distances(inputs.message_pair)).to(bias.dtype)
        bias = bias.permute(0, 3, 1, 2)
        # Align strides for the memory-efficient CUDA attention kernel.
        pad = (-n_nodes) % 8
        bias = F.pad(bias.contiguous(), (0, pad))[..., :n_nodes]
        for layer in self.layers:
            nodes = layer(nodes, bias)
        return self.head(nodes[:, :-1]).squeeze(-1)


class HomMPNNLayer(nn.Module):
    """Update directed line states, then sum the updated states at each bus."""

    def __init__(self, hidden: int):
        super().__init__()
        self.update_line = nn.Sequential(
            nn.Linear(3 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, hidden),
        )
        self.update_bus = nn.Sequential(
            nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, hidden),
        )

    def forward(
        self, nodes: torch.Tensor, lines: torch.Tensor,
        source: torch.Tensor, destination: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        flat = nodes.flatten(0, 1)
        line_input = torch.cat((flat[destination], flat[source], lines), dim=-1)
        lines = lines + self.update_line(line_input)
        incoming = lines.new_zeros(flat.shape)
        incoming.index_add_(0, destination, lines)
        bus_input = torch.cat((flat, incoming), dim=-1)
        return nodes + self.update_bus(bus_input).reshape_as(nodes), lines


class HomMPNN(GraphModel):
    """Adapt Rajaei et al., Eq. (7), to price regression at all original buses."""

    def __init__(
        self, edge_index: torch.Tensor, hidden: int, node_dim: int, edge_dim: int,
        retain_new_line_inputs: bool, layers: int,
    ):
        super().__init__(
            edge_index, hidden, node_dim, edge_dim, global_attention=False, local_messages=True,
            retain_new_line_inputs=retain_new_line_inputs, layers=0,
        )
        self.layers = nn.ModuleList(HomMPNNLayer(hidden) for _ in range(layers))

    def forward(self, inputs: Inputs) -> torch.Tensor:
        nodes = self.encode_nodes(inputs)
        lines, source, destination = self.directed_edges(inputs)
        for layer in self.layers:
            nodes, lines = layer(nodes, lines, source, destination)
        return self.head(nodes[:, :-1]).squeeze(-1)


def make_model(
    name: str, dataset: Dataset, hidden: int, retain_new_line_inputs: bool = False,
    layers: int = 3,
) -> nn.Module:
    node_dim = dataset.node_dim
    edge_dim = dataset.edge_dim
    if name == "mlp":
        model = FlatMLP(node_dim, edge_dim, dataset.n_bus, dataset.edge_index.shape[1], hidden)
    elif name == "tabm":
        n_features = node_dim * (dataset.n_bus + 1) + edge_dim * (dataset.edge_index.shape[1] + 2)
        model = TabMBaseline(n_features, dataset.n_bus)
    elif name == "gdt":
        model = GridGDT(dataset.edge_index, hidden, node_dim, edge_dim, retain_new_line_inputs, layers)
    elif name == "hom_mpnn":
        model = HomMPNN(
            dataset.edge_index, hidden, node_dim, edge_dim, retain_new_line_inputs, layers,
        )
    else:
        gated = name in {"resgated", "resgated_mean"}
        model = GraphModel(
            dataset.edge_index,
            hidden,
            node_dim,
            edge_dim,
            global_attention=name != "gine",
            local_messages=name != "global_only",
            new_edge_messages=name != "no_new_edge_messages",
            retain_new_line_inputs=retain_new_line_inputs,
            layers=0 if gated else layers,
            shared_query=name == "gps_shared_query",
        )
        if gated:
            model.layers = nn.ModuleList(
                ResGatedLayer(hidden, broadcast_mean=(name == "resgated_mean")) for _ in range(layers)
            )
    return model.to(dataset.device)


def split_groups(group_ids: np.ndarray, n_folds: int, seed: int):
    groups = np.unique(group_ids)
    if len(groups) < n_folds + 1:
        raise ValueError("Grouped cross-validation requires more connection pairs than folds.")
    shuffled = np.random.default_rng(seed).permutation(groups)
    held_out_groups = np.array_split(shuffled, n_folds)
    for fold, eval_groups in enumerate(held_out_groups):
        candidate = np.concatenate([group for i, group in enumerate(held_out_groups) if i != fold])
        candidate = np.random.default_rng(seed + fold + 1).permutation(candidate)
        n_val = max(1, int(round(0.15 * len(candidate))))
        yield candidate[n_val:], candidate[:n_val], eval_groups


def atomic_npz(path: Path, content: dict) -> None:
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    with temp.open("wb") as handle:
        np.savez_compressed(handle, **content)
    os.replace(temp, path)


def atomic_json(path: Path, content: dict) -> None:
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(content, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temp, path)


def predict(
    model: nn.Module,
    dataset: Dataset,
    scale: Normalizer,
    rows: torch.Tensor,
    batch_size: int,
    rewired: bool,
    mixed_precision: bool,
) -> np.ndarray:
    model.eval()
    predictions = []
    with torch.inference_mode():
        for row in rows.split(batch_size):
            inputs = scale.transform(dataset.inputs(row, rewired))
            with torch.autocast(device_type=dataset.device.type, dtype=torch.bfloat16, enabled=mixed_precision):
                outputs = model(inputs)
            outputs = outputs.float()
            if outputs.ndim == 3:
                outputs = outputs.mean(dim=1)
            outputs = outputs * scale.target_scale + scale.target_mean
            predictions.append(outputs.cpu().numpy())
    return np.concatenate(predictions, axis=0)


def train(
    name: str,
    dataset: Dataset,
    scale: Normalizer,
    train_rows: torch.Tensor,
    val_rows: torch.Tensor,
    eval_rows: torch.Tensor,
    args: argparse.Namespace,
    fold: int,
    checkpoint: Path,
) -> tuple[np.ndarray, dict]:
    started = time.monotonic()
    seed = args.seed + 9973 * fold
    torch.manual_seed(seed)
    permutation = torch.Generator().manual_seed(seed)
    model = make_model(name, dataset, args.hidden, args.retain_new_line_inputs, args.layers)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    loss_fn = nn.L1Loss() if args.loss == "l1" else nn.SmoothL1Loss()
    rewired = name == "rewired_gps"
    best_value = float("inf")
    best_parameters = None
    best_epoch = 0
    epochs_run = 0
    val_indices = val_rows.cpu().numpy()
    actual_val = dataset.y[val_indices]
    val_profile = dataset.bg_profile[dataset.background[val_indices]]
    best_profile_mae = {}
    n_params = sum(param.numel() for param in model.parameters())
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(len(train_rows), generator=permutation).to(dataset.device)
        epoch_loss = torch.zeros((), device=dataset.device)
        for row in train_rows[order].split(args.batch_size):
            inputs = scale.transform(dataset.inputs(row, rewired))
            target = (dataset.target[row] - scale.target_mean) / scale.target_scale
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=dataset.device.type, dtype=torch.bfloat16, enabled=args.mixed_precision
            ):
                estimate = model(inputs)
            if estimate.ndim == 3:
                # Supervise every TabM member and average their predictions at evaluation.
                target = target[:, None, :].expand_as(estimate)
            loss = loss_fn(estimate.float(), target)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            epoch_loss += loss.detach() * len(row)
        validation = predict(
            model, dataset, scale, val_rows, args.batch_size, rewired, args.mixed_precision
        )
        absolute_error = np.abs(validation - actual_val)
        val_mae = float(absolute_error.mean())
        if not math.isfinite(val_mae):
            raise RuntimeError(f"Non-finite validation MAE for {name} fold {fold} epoch {epoch}")
        if val_mae < best_value - 1e-7:
            best_value = val_mae
            best_epoch = epoch
            best_profile_mae = {
                str(dataset.profile_names[profile]): float(absolute_error[val_profile == profile].mean())
                for profile in np.unique(val_profile)
            }
            best_parameters = {
                key: value.detach().cpu().clone() for key, value in model.state_dict().items()
            }
        epochs_run = epoch
        print(
            f"fold={fold} model={name} epoch={epoch} "
            f"loss={epoch_loss.item() / len(train_rows):.6f} val_mae={val_mae:.6f}",
            flush=True,
        )
        if epoch - best_epoch >= args.patience:
            break

    model.load_state_dict(best_parameters)
    prediction = predict(
        model, dataset, scale, eval_rows, args.batch_size, rewired, args.mixed_precision
    )
    if not np.isfinite(prediction).all():
        raise RuntimeError(f"Non-finite evaluation prediction for {name} fold {fold}")
    temp = checkpoint.with_suffix(f".{os.getpid()}.tmp")
    torch.save(
        {
            "state_dict": best_parameters,
            "target_mean": scale.target_mean.cpu(),
            "target_scale": scale.target_scale.cpu(),
            "node_mean": scale.node_mean.cpu(),
            "node_scale": scale.node_scale.cpu(),
            "edge_mean": scale.edge_mean.cpu(),
            "edge_scale": scale.edge_scale.cpu(),
            "best_epoch": best_epoch,
            "hidden": args.hidden,
            "layers": args.layers,
            "model": name,
            "retain_new_line_inputs": args.retain_new_line_inputs,
            "mask_estimated_flow": args.mask_estimated_flow,
        },
        temp,
    )
    os.replace(temp, checkpoint)
    return prediction, {
        "seed": seed,
        "layers": args.layers,
        "parameter_count": n_params,
        "epochs_run": epochs_run,
        "best_epoch": best_epoch,
        "validation_mae": best_value,
        "validation_mae_by_profile": best_profile_mae,
        "duration_seconds": time.monotonic() - started,
        "device": str(dataset.device),
        "mixed_precision": "bfloat16" if args.mixed_precision else "float32",
    }


def coverage(dataset: Dataset, rows: np.ndarray) -> dict:
    profiles = dataset.bg_profile[dataset.background[rows]]
    layouts = np.unique(dataset.pair_id[rows])
    paired = dataset.feasible[rows] & dataset.split_feasible[rows]
    details = {
        "candidate_rows": int(len(rows)),
        "dual_feasible_rows": int(dataset.feasible[rows].sum()),
        "paired_feasible_rows": int(paired.sum()),
        "candidate_pairs": int(len(layouts)),
        "dual_feasible_pairs": int(len(np.unique(dataset.pair_id[rows[dataset.feasible[rows]]]))),
        "paired_feasible_pairs": int(len(np.unique(dataset.pair_id[rows[paired]]))),
        "by_profile": {},
        "by_pair": [],
    }
    for index in np.unique(profiles):
        mask = profiles == index
        details["by_profile"][str(dataset.profile_names[index])] = {
            "candidate_rows": int(mask.sum()),
            "dual_feasible_rows": int(dataset.feasible[rows][mask].sum()),
            "paired_feasible_rows": int(paired[mask].sum()),
        }
    for layout in layouts:
        mask = dataset.pair_id[rows] == layout
        first = rows[np.flatnonzero(mask)[0]]
        details["by_pair"].append({
            "pair_id": int(layout),
            "buses": dataset.bus_ids[dataset.pair[first]].astype(int).tolist(),
            "candidate_rows": int(mask.sum()),
            "dual_feasible_rows": int(dataset.feasible[rows][mask].sum()),
            "paired_feasible_rows": int(paired[mask].sum()),
        })
    return details


def run_fold(
    dataset: Dataset, groups: tuple, fold: int, args: argparse.Namespace, fingerprint: str
) -> None:
    train_groups, val_groups, eval_groups = groups
    eval_all = np.flatnonzero(np.isin(dataset.pair_id, eval_groups))
    train_np = np.flatnonzero(np.isin(dataset.pair_id, train_groups) & dataset.target_available)
    val_np = np.flatnonzero(np.isin(dataset.pair_id, val_groups) & dataset.target_available)
    eval_np = eval_all[dataset.target_available[eval_all]]
    train_excluded = np.array([], dtype=np.int64)
    val_excluded = np.array([], dtype=np.int64)
    if args.train_label_cap is not None:
        train_outliers = (np.abs(dataset.y[train_np]) > args.train_label_cap).any(axis=1)
        val_outliers = (np.abs(dataset.y[val_np]) > args.train_label_cap).any(axis=1)
        train_excluded, val_excluded = train_np[train_outliers], val_np[val_outliers]
        train_np, val_np = train_np[~train_outliers], val_np[~val_outliers]
    result_path = args.out / f"fold_{fold}.npz"
    metadata_path = args.out / f"fold_{fold}.json"
    if result_path.is_file() and metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata["fingerprint"] != fingerprint:
            raise ValueError(f"Existing fold has different configuration: {metadata_path}")
        print(f"fold={fold} completed, reusing {result_path}", flush=True)
        return
    if min(len(train_np), len(val_np), len(eval_np)) == 0:
        raise ValueError(f"No feasible samples for training, validation, or evaluation in fold {fold}.")

    metadata = {
        "fingerprint": fingerprint,
        "training_config": args.training_config,
        "runtime": {
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "device_name": torch.cuda.get_device_name(dataset.device) if dataset.device.type == "cuda" else "cpu",
        },
        "label_filter": {
            "training_kept": len(train_np),
            "validation_kept": len(val_np),
            "training_excluded_ids": train_excluded.tolist(),
            "validation_excluded_ids": val_excluded.tolist(),
        },
        "target": dataset.target_name,
        "fold": fold,
        "training_seed": args.seed,
        "rewire_seed": dataset.rewire_seed,
        "retain_new_line_inputs": args.retain_new_line_inputs,
        "training_groups": train_groups.tolist(),
        "validation_groups": val_groups.tolist(),
        "evaluation_groups": eval_groups.tolist(),
        "coverage": coverage(dataset, eval_all),
        "profile_names": dataset.profile_names.tolist(),
        "models": {},
    }
    if dataset.target_name == "path":
        split = np.zeros_like(dataset.y[eval_np])
    else:
        split = dataset.split[eval_np].copy()
        split[~dataset.split_feasible[eval_np]] = np.nan
    output = {
        "scenario_id": eval_np,
        "pair_id": dataset.pair_id[eval_np],
        "pair": dataset.pair[eval_np],
        "bg_id": dataset.background[eval_np],
        "profile": dataset.bg_profile[dataset.background[eval_np]],
        "y": dataset.y[eval_np],
        "split": split,
    }
    train_rows = dataset.tensor(train_np, torch.long)
    val_rows = dataset.tensor(val_np, torch.long)
    eval_rows = dataset.tensor(eval_np, torch.long)
    normalization = Normalizer(dataset, train_rows, args.mask_estimated_flow)
    metadata["training_target_std"] = normalization.target_scale.item()
    print(
        f"fold={fold} train_removed={train_excluded.tolist()} val_removed={val_excluded.tolist()} "
        f"test_rows={len(eval_np)} target_std={metadata['training_target_std']:.3f}",
        flush=True,
    )
    for name in args.models:
        part = args.out / f"fold_{fold}_{name}.npz"
        if part.is_file():
            with np.load(part, allow_pickle=False) as cached:
                info = json.loads(cached["metadata"].item())
                if cached["fingerprint"].item() != fingerprint:
                    raise ValueError(f"Existing model output has different configuration: {part}")
                output[MODEL_KEYS[name]] = cached["prediction"]
            print(f"fold={fold} model={name} completed, reusing {part}", flush=True)
        else:
            estimate, info = train(
                name,
                dataset,
                normalization,
                train_rows,
                val_rows,
                eval_rows,
                args,
                fold,
                args.out / f"fold_{fold}_{name}.pt",
            )
            output[MODEL_KEYS[name]] = estimate
            atomic_npz(part, {
                "prediction": estimate,
                "metadata": np.array(json.dumps(info)),
                "fingerprint": np.array(fingerprint),
            })
            gc.collect()
        metadata["models"][name] = info
    atomic_npz(result_path, output)
    atomic_json(metadata_path, metadata)
    print(f"fold={fold} saved {result_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--flow-features", type=Path, help="Precomputed flow differences and headroom per line.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--endpoint-pe-rwse", action="store_true",
                        help="Add distances to the two endpoints and 2/4/8-step return probabilities.")
    parser.add_argument("--mask-graph-encoding", choices=("endpoint-pe", "rwse"),
                        help="Zero the selected encoding channels while retaining the joint model size.")
    parser.add_argument("--mask-estimated-flow", action="store_true",
                        help="Zero only the three estimated flow channels in normalized inputs.")
    parser.add_argument("--train-label-cap", type=float,
                        help="Exclude train/validation scenarios with any |label| above this value.")
    parser.add_argument("--loss", choices=("smooth_l1", "l1"), default="smooth_l1")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--precision", choices=("auto", "float32"), default="auto")
    parser.add_argument("--target", choices=("total", "path"), default="total")
    parser.add_argument("--models", nargs="+", choices=MODEL_KEYS, default=list(DEFAULT_MODELS))
    parser.add_argument("--retain-new-line-inputs", action="store_true",
                        help="Give graph models the line descriptors at their true endpoints as inputs.")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--layers", type=int, default=3, help="Number of graph propagation layers.")
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--rewire-seed", type=int, help="Fix the rewired endpoint mapping independently of training.")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--fold", type=int, help="Run one zero-based fold for parallel execution.")
    parser.add_argument("--reference-folds", type=Path, help="Use saved training, validation, and evaluation groups.")
    args = parser.parse_args()
    if args.mask_graph_encoding and not args.endpoint_pe_rwse:
        parser.error("--mask-graph-encoding requires --endpoint-pe-rwse.")
    if args.mask_estimated_flow and args.flow_features is None:
        parser.error("--mask-estimated-flow requires --flow-features.")
    if args.train_label_cap is not None and (
        not math.isfinite(args.train_label_cap) or args.train_label_cap <= 0
    ):
        parser.error("--train-label-cap must be positive and finite.")
    if args.hidden < 4 or args.hidden % 4:
        parser.error("--hidden must be a positive multiple of four for attention heads.")
    if min(args.epochs, args.batch_size, args.threads, args.patience, args.layers) < 1 or args.folds < 2:
        parser.error("Training sizes must be positive, and --folds must be at least two.")
    if args.fold is not None and not 0 <= args.fold < args.folds:
        parser.error("--fold is outside the range of zero-based fold indices.")
    if len(set(args.models)) != len(args.models):
        parser.error("Specify each model once.")
    if "no_new_edge_messages" in args.models and not args.retain_new_line_inputs:
        parser.error("The no-new-edge-messages ablation requires --retain-new-line-inputs.")
    if args.rewire_seed is None:
        args.rewire_seed = args.seed
    if min(args.seed, args.rewire_seed) < 0:
        parser.error("Training and rewiring seeds must be nonnegative.")
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )
    torch.set_num_threads(args.threads)
    args.mixed_precision = (
        args.precision == "auto" and device.type == "cuda" and torch.cuda.is_bf16_supported()
    )
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    args.out.mkdir(parents=True, exist_ok=True)
    config = {
        key: getattr(args, key)
        for key in (
            "models", "epochs", "patience", "batch_size", "hidden", "layers", "seed",
            "learning_rate", "folds", "precision", "target", "rewire_seed", "retain_new_line_inputs",
            "mask_estimated_flow", "train_label_cap", "loss",
        )
    }
    data_hash = hashlib.sha256()
    with args.data.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            data_hash.update(block)
    config["data_sha256"] = data_hash.hexdigest()
    if args.flow_features is not None:
        with np.load(args.flow_features, allow_pickle=False) as features:
            if features["data_sha256"].item() != config["data_sha256"]:
                raise ValueError("The flow features were generated from a different dataset.")
        feature_hash = hashlib.sha256()
        with args.flow_features.open("rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                feature_hash.update(block)
        config["flow_features_sha256"] = feature_hash.hexdigest()
    if "tabm" in args.models:
        from importlib.metadata import version

        config["tabm_version"] = version("tabm")
        config["rtdl_num_embeddings_version"] = version("rtdl-num-embeddings")
    if args.endpoint_pe_rwse:
        config["endpoint_pe_rwse"] = True
    if args.mask_graph_encoding:
        config["mask_graph_encoding"] = args.mask_graph_encoding
    config["trainer_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    groups_by_fold = None
    if args.reference_folds is not None:
        groups_by_fold = []
        fold_hash = hashlib.sha256()
        for fold in range(args.folds):
            raw = (args.reference_folds / f"fold_{fold}.json").read_bytes()
            fold_hash.update(raw)
            record = json.loads(raw)
            groups_by_fold.append(tuple(np.asarray(record[key], dtype=np.int64) for key in (
                "training_groups", "validation_groups", "evaluation_groups",
            )))
        config["reference_folds_sha256"] = fold_hash.hexdigest()
    args.training_config = config
    fingerprint = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    dataset = Dataset(
        args.data, device, args.seed, args.target, args.flow_features,
        rewire_seed=args.rewire_seed, use_endpoint_pe_rwse=args.endpoint_pe_rwse,
        mask_graph_encoding=args.mask_graph_encoding,
    )
    print(
        f"device={device} target={args.target} eligible={dataset.target_available.sum()} "
        f"scenarios={len(dataset.y)} groups={len(np.unique(dataset.pair_id))}",
        flush=True,
    )
    if groups_by_fold is None:
        groups_by_fold = split_groups(dataset.pair_id, args.folds, args.seed)
    for fold, groups in enumerate(groups_by_fold):
        if args.fold is None or args.fold == fold:
            run_fold(dataset, groups, fold, args, fingerprint)


if __name__ == "__main__":
    main()

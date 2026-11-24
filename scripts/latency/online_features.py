"""Online preconnection inputs for the V2 endpoint-PE-only GraphGPS checkpoint.

The archive supplies scenario requests and observed base states, never target
prices or candidate-specific flow/encoding arrays. The model normalizes the
returned tensors with its saved fold statistics outside this module.
"""
from pathlib import Path
import numpy as np


class OnlineFeatures:
    def __init__(self, data_npz, project_root=None):
        with np.load(data_npz, allow_pickle=False) as data:
            # User-supplied requests: id is used only as a compact way to replay
            # the held-out candidate's background, end buses, links and demand.
            self.background = data["bg_id"]
            self.pair = data["pair"].astype(np.int64)
            self.links = data["new_edge_attr"]
            self.demand = data["demand"]
            self.edge_index = data["edge_index"].astype(np.int64)
            self.bg_profile = data["bg_profile"]
            self.valid_background = data["baseline_status"] == 0
            node_attr, branch = data["node_attr"], data["edge_attr"]
            base_flow, load, lmp = data["bg_flow"], data["bg_load"], data["bg_lmp"]
        if (self.pair[:, 0] > self.pair[:, 1]).any():
            raise ValueError("Expected the archived endpoint order to align with the two new lines")
        self.n_bus = node_attr.shape[1]
        self.n_edge = len(self.edge_index.T)
        self.base_nodes = np.concatenate((node_attr[self.bg_profile], load[..., None],
                                          np.nan_to_num(lmp, nan=0.)[..., None]), axis=-1).astype(np.float32)
        self.base_edges = np.concatenate((branch[self.bg_profile], np.nan_to_num(base_flow, nan=0.)[..., None]),
                                         axis=-1).astype(np.float32)
        node_channels, edge_channels = self.base_nodes.shape[2], self.base_edges.shape[2]
        self.node_dim = node_channels + 5 + 3
        self.edge_dim = edge_channels + 3 + 1
        from_bus, to_bus = self.edge_index
        incidence = np.zeros((self.n_edge, self.n_bus), dtype=np.float64)
        labels = np.arange(self.n_edge)
        np.add.at(incidence, (labels, from_bus), 1)
        np.add.at(incidence, (labels, to_bus), -1)
        self.hops = np.full((self.n_bus, self.n_bus), np.inf, dtype=np.float32)
        self.hops[from_bus, to_bus] = self.hops[to_bus, from_bus] = 1
        np.fill_diagonal(self.hops, 0)
        for middle in range(self.n_bus):
            np.minimum(self.hops, self.hops[:, middle, None] + self.hops[None, middle, :], out=self.hops)
        self.hops = np.where(np.isfinite(self.hops), self.hops, self.n_bus)

        # Grid matrices and preconnection states are common to all proposals.
        # The transfer, thermal margins and node encodings for proposed lines
        # are computed only inside arrays(), i.e. within end-to-end timing.
        self.grid = []
        self.base_flows = base_flow.astype(np.float64)
        self.angles = np.zeros((len(load), self.n_bus))
        self.balance_angles = np.zeros_like(self.angles)
        self.balance_flows = np.zeros((len(load), self.n_edge))
        for profile, attrs in enumerate(branch.astype(np.float64)):
            beta = 100. / (attrs[:, 0] * attrs[:, 2])
            reduced = incidence[:, 1:]
            inverse = np.zeros((self.n_bus, self.n_bus))
            inverse[1:, 1:] = np.linalg.solve(reduced.T @ (beta[:, None] * reduced), np.eye(self.n_bus - 1))
            transfer = (beta[:, None] * incidence) @ inverse
            rows = np.flatnonzero((self.bg_profile == profile) & self.valid_background)
            injection = self.base_flows[rows] @ incidence
            phase_injection = (-beta * np.deg2rad(attrs[:, 3])) @ incidence
            self.angles[rows] = (injection - phase_injection) @ inverse.T
            maximum = node_attr[profile, :, 1]
            headroom = np.maximum(maximum - (injection + load[rows]), 0.)
            headroom[:, maximum <= 0] = 0.
            total = headroom.sum(axis=1)
            fallback = total <= 1e-5
            weights = headroom / np.where(fallback, 1., total)[:, None]
            weights[fallback] = np.maximum(maximum, 0.) / np.maximum(maximum, 0.).sum()
            self.balance_angles[rows] = weights @ inverse.T
            self.balance_flows[rows] = weights @ transfer.T
            self.grid.append((attrs[:, 1], inverse, transfer))

    def arrays(self, row_ids):
        rows = np.atleast_1d(np.asarray(row_ids, dtype=np.int64))
        backgrounds = self.background[rows]
        if not np.all(self.valid_background[backgrounds]):
            raise ValueError("Cannot predict without a valid preconnection state")
        pairs, links, demands = self.pair[rows], self.links[rows], self.demand[rows]
        profiles = self.bg_profile[backgrounds]
        bsz = len(rows)
        nodes = np.zeros((bsz, self.n_bus+1, self.node_dim), dtype=np.float32)
        edges = np.zeros((bsz, self.n_edge+2, self.edge_dim), dtype=np.float32)
        nfeat, efeat = self.base_nodes.shape[2], self.base_edges.shape[2]
        nodes[:, :self.n_bus, :nfeat] = self.base_nodes[backgrounds]
        nodes[:, self.n_bus, nfeat-2] = demands
        nodes[:, :self.n_bus, nfeat:nfeat+2] = self.hops[pairs].transpose(0, 2, 1)
        nodes[:, self.n_bus, nfeat:nfeat+2] = 1
        # Three RWSE channels stay zero, as during training with --mask-graph-encoding rwse.
        nodes[:, self.n_bus, -3] = 1
        nodes[np.arange(bsz), pairs[:, 0], -2] = 1
        nodes[np.arange(bsz), pairs[:, 1], -1] = 1
        edges[:, :self.n_edge, :efeat] = self.base_edges[backgrounds]
        edges[:, self.n_edge:, :links.shape[-1]] = links
        edges[:, self.n_edge:, -1] = 1
        for p in np.unique(profiles):
            idx = np.flatnonzero(profiles == p)
            ratings, inverse, transfer = self.grid[p]
            bg = backgrounds[idx]
            a, b = pairs[idx].T
            link = links[idx].astype(np.float64)
            demand = demands[idx].astype(np.float64)
            reactance = link[:, :, 0] * link[:, :, 2]
            path = reactance.sum(axis=1)
            share_a, share_b = reactance[:, 1] / path, reactance[:, 0] / path
            fa, fb = transfer[:, a].T, transfer[:, b].T
            split_flow = self.base_flows[bg] + demand[:, None] * (
                self.balance_flows[bg] - share_a[:, None] * fa - share_b[:, None] * fb
            )
            response_a, response_b = inverse[a, a] - inverse[b, a], inverse[a, b] - inverse[b, b]
            split_angle = self.angles[bg, a] - self.angles[bg, b] + demand * (
                self.balance_angles[bg, a] - self.balance_angles[bg, b]
                - share_a * response_a - share_b * response_b
            )
            equivalent = split_angle / (path / 100. + response_a - response_b)
            delta = -(fa - fb) * equivalent[:, None]
            edges[idx, :self.n_edge, efeat] = delta
            edges[idx, :self.n_edge, efeat+1] = np.where(ratings > 0, ratings - np.abs(split_flow + delta), 0.)
            edges[idx, :self.n_edge, efeat+2] = np.where(ratings > 0, ratings - np.abs(split_flow), 0.)
        return nodes, edges, pairs

    def build(self, row_ids, device, models_module):
        import torch
        nodes, edges, pairs = (torch.as_tensor(x, device=device) for x in self.arrays(row_ids))
        return models_module.Inputs(nodes, edges, pairs, pairs)

    def validate(self, rows, reference_dataset, models_module):
        import torch
        expected = reference_dataset.inputs(torch.as_tensor(rows, device=reference_dataset.device), False)
        actual = self.build(rows, reference_dataset.device, models_module)
        differences = {}
        for key in ('node', 'edge', 'pair', 'message_pair'):
            x, y = getattr(actual, key), getattr(expected, key)
            torch.testing.assert_close(x, y, rtol=2e-6, atol=1e-5)
            differences[key] = float((x - y).abs().max().cpu())
        return differences

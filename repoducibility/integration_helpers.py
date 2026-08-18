from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch_geometric.loader import DataLoader


def prepare_graph(data, add_ba2_labels=False):
    """Clone a graph and add the fields required by the integrated methods."""
    data = data.clone()
    data.y = data.y.reshape(1, -1).long()

    if data.get("edge_weight", None) is None:
        data.edge_weight = torch.ones(data.edge_index.size(1), dtype=data.x.dtype)
    if data.get("edge_attr", None) is None:
        data.edge_attr = None

    if add_ba2_labels:
        node_label = torch.zeros(data.num_nodes, dtype=torch.float)
        motif_nodes = torch.arange(20, min(25, data.num_nodes))
        node_label[motif_nodes] = 1
        row, col = data.edge_index
        edge_label = (
            (row >= 20)
            & (row < 25)
            & (col >= 20)
            & (col < 25)
        ).float()
        data.node_label = node_label
        data.edge_label = edge_label

    return data


def prepare_graph_list(dataset, add_ba2_labels=False):
    return [prepare_graph(data, add_ba2_labels=add_ba2_labels) for data in dataset]


def make_graph_splits(dataset, seed=42, train_ratio=0.8, valid_ratio=0.1):
    """Return stratified train/validation/test index lists."""
    labels = np.asarray([int(data.y.reshape(-1)[0]) for data in dataset])
    indices = np.arange(len(dataset))
    holdout_ratio = 1.0 - train_ratio
    train_idx, holdout_idx = train_test_split(
        indices,
        test_size=holdout_ratio,
        stratify=labels,
        random_state=seed,
    )

    valid_fraction_of_holdout = valid_ratio / holdout_ratio
    valid_idx, test_idx = train_test_split(
        holdout_idx,
        test_size=1.0 - valid_fraction_of_holdout,
        stratify=labels[holdout_idx],
        random_state=seed,
    )
    return {
        "train": train_idx.tolist(),
        "valid": valid_idx.tolist(),
        "test": test_idx.tolist(),
    }


def split_graph_list(graphs, splits):
    return (
        [graphs[i] for i in splits["train"]],
        [graphs[i] for i in splits["valid"]],
        [graphs[i] for i in splits["test"]],
    )


def make_loaders(train_set, valid_set, test_set, batch_size=32):
    return {
        "train": DataLoader(train_set, batch_size=batch_size, shuffle=True),
        "valid": DataLoader(valid_set, batch_size=batch_size, shuffle=False),
        "test": DataLoader(test_set, batch_size=batch_size, shuffle=False),
    }


def dataset_info(graphs):
    if not graphs:
        raise ValueError("Cannot infer dataset information from an empty split")
    labels = torch.cat([data.y.reshape(-1) for data in graphs])
    return SimpleNamespace(
        num_features=int(graphs[0].x.size(-1)),
        num_classes=int(labels.max().item()) + 1,
    )


def binary_auc(y_true, scores):
    from sklearn.metrics import roc_auc_score

    y_true = np.asarray(y_true)
    scores = np.asarray(scores)
    if np.unique(y_true).size < 2:
        return float("nan")
    return float(roc_auc_score(y_true, scores))

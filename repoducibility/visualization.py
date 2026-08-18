from __future__ import annotations

from collections import defaultdict
import io

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import networkx as nx
import numpy as np
import torch
from torch_geometric.data import Data
from torch_geometric.utils import to_networkx


MUTAG_NODE_TYPES = ["C", "N", "O", "F", "I", "Cl", "Br"]
MUTAG_NODE_COLORS = ["orange", "magenta", "green", "blue", "cyan", "red", "lime"]


def _top_mask(scores, fraction=0.5):
    scores = torch.as_tensor(scores).detach().cpu().reshape(-1)
    if scores.numel() == 0:
        return torch.zeros(0, dtype=torch.bool)
    count = max(1, int(np.ceil(scores.numel() * fraction)))
    mask = torch.zeros(scores.numel(), dtype=torch.bool)
    mask[torch.topk(scores, count).indices] = True
    return mask


def _undirected_values(edge_index, values, reducer):
    values = None if values is None else torch.as_tensor(values).detach().cpu().reshape(-1)
    grouped = defaultdict(list)
    edges = edge_index.detach().cpu().t().tolist()
    for position, (source, target) in enumerate(edges):
        key = tuple(sorted((int(source), int(target))))
        if values is not None and position < values.numel():
            grouped[key].append(values[position].item())
        else:
            grouped[key].append(1.0)
    return {key: [reducer(values)] for key, values in grouped.items()}, values is not None


def _node_style(data, dataset_name):
    dataset_name = dataset_name.lower().replace("_", "-")
    if dataset_name == "mutag" and data.x is not None and data.x.size(-1) >= len(MUTAG_NODE_TYPES):
        atom_indices = data.x.argmax(dim=-1).detach().cpu().tolist()
        colors = [MUTAG_NODE_COLORS[index % len(MUTAG_NODE_COLORS)] for index in atom_indices]
        labels = {
            index: MUTAG_NODE_TYPES[atom % len(MUTAG_NODE_TYPES)]
            for index, atom in enumerate(atom_indices)
        }
        return colors, labels
    return ["orange"] * data.num_nodes, {index: str(index) for index in range(data.num_nodes)}


def render_graph_explanation(
    data,
    *,
    method_name,
    dataset_name,
    pred_class=None,
    node_scores=None,
    edge_scores=None,
    node_selected=None,
    edge_selected=None,
    prototype_ids=None,
    selection_fraction=0.5,
):
    """Render an explanation using the notebook's LogiX/GSAT visual language."""
    data = data.to("cpu")
    graph_data = Data(edge_index=data.edge_index, num_nodes=data.num_nodes)
    graph = to_networkx(graph_data, to_undirected=True)
    positions = nx.kamada_kawai_layout(graph)
    node_colors, node_labels = _node_style(data, dataset_name)

    if edge_selected is None and edge_scores is not None:
        edge_selected = _top_mask(edge_scores, selection_fraction)
    if node_selected is None:
        if node_scores is not None:
            node_selected = _top_mask(node_scores, selection_fraction)
        elif edge_selected is not None:
            node_selected = torch.zeros(data.num_nodes, dtype=torch.bool)
            selected_edges = torch.as_tensor(edge_selected).detach().cpu().bool().reshape(-1)
            for selected, (source, target) in zip(selected_edges, data.edge_index.t().tolist()):
                if selected:
                    node_selected[int(source)] = True
                    node_selected[int(target)] = True
        else:
            node_selected = torch.zeros(data.num_nodes, dtype=torch.bool)
    else:
        node_selected = torch.as_tensor(node_selected).detach().cpu().bool().reshape(-1)
    if node_selected.numel() != data.num_nodes:
        node_selected = torch.nn.functional.pad(
            node_selected[:data.num_nodes],
            (0, max(0, data.num_nodes - node_selected.numel())),
        )

    edge_index = data.edge_index
    edge_selected_map, has_edge_selection = _undirected_values(edge_index, edge_selected, max)
    graph_edges = list(graph.edges())
    edge_colors, edge_widths = [], []
    for source, target in graph_edges:
        key = tuple(sorted((int(source), int(target))))
        selected = bool(edge_selected_map.get(key, [0])[0]) if has_edge_selection else False
        if not has_edge_selection and node_selected.numel():
            selected = bool(node_selected[source]) and bool(node_selected[target])
        edge_colors.append("black" if selected else "lightgray")
        edge_widths.append(3 if selected else 1)

    node_sizes = [500 if bool(node_selected[index]) else 200 for index in range(data.num_nodes)]
    border_colors = ["black"] * data.num_nodes
    legend_handles = []
    if prototype_ids is not None:
        prototype_ids = torch.as_tensor(prototype_ids).detach().cpu().reshape(-1)
        palette = plt.cm.tab10
        border_colors = [
            palette(int(prototype_ids[index].item()) % 10)
            if index < prototype_ids.numel() else "black"
            for index in range(data.num_nodes)
        ]
        unique_ids = sorted(set(int(value) for value in prototype_ids.tolist()))
        legend_handles = [
            Line2D(
                [0], [0], marker="o", color="white",
                markerfacecolor=palette(identifier % 10),
                markeredgecolor=palette(identifier % 10),
                label=f"Prototype {identifier}", markersize=8,
            )
            for identifier in unique_ids
        ]

    figure, axis = plt.subplots(1, 1, figsize=(8, 6))
    nx.draw(
        graph,
        positions,
        node_color=node_colors,
        labels=node_labels,
        node_size=node_sizes,
        with_labels=True,
        ax=axis,
        edge_color=edge_colors,
        width=edge_widths,
        edgecolors=border_colors,
        linewidths=1,
    )
    #title = f"{method_name} | Predicted class: {pred_class}" if pred_class is not None else method_name
    title = ""
    axis.set_title(title)
    if legend_handles:
        axis.legend(handles=legend_handles, loc="best", frameon=True)
    figure.tight_layout()
    return figure


def display_figure(figure, *, dpi=150):
    """Display a Matplotlib figure as an explicit notebook image payload."""
    from IPython.display import Image, display

    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=dpi, bbox_inches="tight")
    display(Image(data=buffer.getvalue()))
    plt.close(figure)

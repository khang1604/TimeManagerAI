"""Greedy graph coloring algorithms (natural order vs degree-descending / Welsh-Powell)."""

from __future__ import annotations

from dataclasses import dataclass

import networkx as nx


@dataclass(frozen=True)
class ColoringResult:
    """Result of greedy graph coloring."""

    strategy: str
    colors: dict[str, int]
    num_colors: int
    is_valid: bool


def greedy_color_graph(graph: nx.Graph, strategy: str = "degree_desc") -> ColoringResult:
    """Assign smallest valid integer color >= 0 to each node.

    Strategies:
    - 'natural': preserve insertion/node order
    - 'degree_desc': sort nodes by descending degree (Welsh-Powell)
    """
    if strategy == "degree_desc":
        nodes = [n for n, _ in sorted(graph.degree(), key=lambda x: (-x[1], str(x[0])))]
    elif strategy == "natural":
        nodes = list(graph.nodes())
    else:
        raise ValueError(f"Unknown coloring strategy: {strategy}")

    colors: dict[str, int] = {}
    for node in nodes:
        used = {colors[nbr] for nbr in graph.neighbors(node) if nbr in colors}
        color = 0
        while color in used:
            color += 1
        colors[node] = color

    is_valid = all(colors[u] != colors[v] for u, v in graph.edges())
    num_colors = (max(colors.values()) + 1) if colors else 0
    return ColoringResult(
        strategy=strategy,
        colors=colors,
        num_colors=num_colors,
        is_valid=is_valid,
    )

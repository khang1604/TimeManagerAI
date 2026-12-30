"""Conflict graph construction G = (V, E_h U E_s) for schedule events."""

from __future__ import annotations

import networkx as nx

from src.perception.schemas import ConflictEdge, ScheduleEvent

REST_HEAVY_MINUTES = 60.0
REST_NORMAL_MINUTES = 45.0


def resolve_travel_minutes(
    loc_a: str | None,
    loc_b: str | None,
    travel_lookup: dict[tuple[str, str], float] | None = None,
) -> float | None:
    """Return user-supplied travel minutes between two locations, or None if not provided."""
    if not loc_a or not loc_b:
        if travel_lookup and ("*", "*") in travel_lookup:
            return max(0.0, float(travel_lookup[("*", "*")]))
        return None
    a_norm = loc_a.strip().lower()
    b_norm = loc_b.strip().lower()
    if a_norm == b_norm:
        return 0.0
    if not travel_lookup:
        return None
    if (loc_a, loc_b) in travel_lookup:
        return max(0.0, float(travel_lookup[(loc_a, loc_b)]))
    if (loc_b, loc_a) in travel_lookup:
        return max(0.0, float(travel_lookup[(loc_b, loc_a)]))
    for (k_a, k_b), val in travel_lookup.items():
        if (k_a.strip().lower(), k_b.strip().lower()) in ((a_norm, b_norm), (b_norm, a_norm)):
            return max(0.0, float(val))
    if ("*", "*") in travel_lookup:
        return max(0.0, float(travel_lookup[("*", "*")]))
    return None


def build_conflict_graph(
    events: list[ScheduleEvent],
    travel_lookup: dict[tuple[str, str], float] | None = None,
) -> tuple[nx.Graph, list[ConflictEdge]]:
    """Build undirected conflict graph G = (V, E_h U E_s) from ScheduleEvents.

    Hard edge (E_h): half-open intervals overlap (max(s_i, s_j) < min(e_i, e_j))
    or gap between consecutive events is strictly less than user-supplied travel time T_move.
    Soft edge (E_s): effective rest r = gap - T_move < required rest B (45-60 min).
    """
    graph = nx.Graph()
    edges: list[ConflictEdge] = []
    travel_map = travel_lookup or {}

    for ev in events:
        graph.add_node(ev.event_id, event=ev)

    ordered = sorted(events, key=lambda e: e.start_at)
    for i, ev_a in enumerate(ordered):
        for ev_b in ordered[i + 1 :]:
            overlap = max(ev_a.start_at, ev_b.start_at) < min(ev_a.end_at, ev_b.end_at)
            if overlap:
                edge = ConflictEdge(
                    event_a=ev_a.event_id,
                    event_b=ev_b.event_id,
                    edge_type="hard",
                    reason="time_overlap",
                    gap_minutes=0.0,
                    required_minutes=0.0,
                )
                graph.add_edge(ev_a.event_id, ev_b.event_id, **edge.model_dump())
                edges.append(edge)
                continue

            gap_min = (ev_b.start_at - ev_a.end_at).total_seconds() / 60.0
            if gap_min > 180.0:
                continue

            t_move = resolve_travel_minutes(ev_a.location_id, ev_b.location_id, travel_map)
            effective_move = t_move if t_move is not None else 0.0
            req_rest = REST_HEAVY_MINUTES if ev_a.is_heavy_study else REST_NORMAL_MINUTES
            total_required = effective_move + req_rest

            if t_move is not None and t_move > 0.0 and gap_min < t_move:
                edge = ConflictEdge(
                    event_a=ev_a.event_id,
                    event_b=ev_b.event_id,
                    edge_type="hard",
                    reason="insufficient_travel_time",
                    gap_minutes=round(gap_min, 1),
                    required_minutes=round(t_move, 1),
                )
                graph.add_edge(ev_a.event_id, ev_b.event_id, **edge.model_dump())
                edges.append(edge)
            elif gap_min < total_required:
                edge = ConflictEdge(
                    event_a=ev_a.event_id,
                    event_b=ev_b.event_id,
                    edge_type="soft",
                    reason="insufficient_rest_buffer",
                    gap_minutes=round(gap_min, 1),
                    required_minutes=round(total_required, 1),
                )
                graph.add_edge(ev_a.event_id, ev_b.event_id, **edge.model_dump())
                edges.append(edge)

    return graph, edges

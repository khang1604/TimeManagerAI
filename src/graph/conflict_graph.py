"""Conflict graph construction G = (V, E_h U E_s) for schedule events."""

from __future__ import annotations

import re
import networkx as nx

from src.perception.schemas import ConflictEdge, ScheduleEvent

DEFAULT_TRAVEL_MINUTES = 20.0
REST_HEAVY_MINUTES = 60.0
REST_NORMAL_MINUTES = 45.0


def estimate_travel_minutes(
    loc_a: str | None,
    loc_b: str | None,
    travel_map: dict[tuple[str, str], float] | None = None,
    default_minutes: float = DEFAULT_TRAVEL_MINUTES,
) -> float:
    """Estimate travel minutes between two locations, treating same-building rooms as 0."""
    if not loc_a or not loc_b:
        return 0.0
    a_norm = loc_a.strip().lower()
    b_norm = loc_b.strip().lower()
    if a_norm == b_norm:
        return 0.0
    if travel_map and (loc_a, loc_b) in travel_map:
        return travel_map[(loc_a, loc_b)]
    # Same campus/building room codes like E1-08.16 vs E1-08.14 or B1-02 vs B1-05
    m_a = re.match(r"^([a-z]+\d+)[-\s.]", a_norm)
    m_b = re.match(r"^([a-z]+\d+)[-\s.]", b_norm)
    if m_a and m_b and m_a.group(1) == m_b.group(1):
        return 0.0
    return default_minutes


def build_conflict_graph(
    events: list[ScheduleEvent],
    travel_lookup: dict[tuple[str, str], float] | None = None,
) -> tuple[nx.Graph, list[ConflictEdge]]:
    """Build undirected conflict graph G = (V, E_h U E_s) from ScheduleEvents.

    Hard edge (E_h): half-open intervals overlap (max(s_i, s_j) < min(e_i, e_j))
    or gap between consecutive events is strictly less than travel time T_move.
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

            t_move = estimate_travel_minutes(ev_a.location_id, ev_b.location_id, travel_map)

            req_rest = REST_HEAVY_MINUTES if ev_a.is_heavy_study else REST_NORMAL_MINUTES
            total_required = t_move + req_rest

            if gap_min < t_move:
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

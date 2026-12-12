"""Semantic network linking Student, Courses, WorkShifts, Locations, and Travel Times."""

from __future__ import annotations

import networkx as nx

from src.perception.schemas import ScheduleEvent


def build_semantic_network(
    student_id: str,
    events: list[ScheduleEvent],
    travel_lookup: dict[tuple[str, str], float] | None = None,
) -> nx.DiGraph:
    """Build directed semantic network for context-aware schedule reasoning."""
    net = nx.DiGraph()
    net.add_node(student_id, node_type="Student")
    travel_map = travel_lookup or {}

    locations: set[str] = set()
    for ev in events:
        node_type = "Course" if ev.event_type == "study" else "WorkShift"
        relation = "attends" if ev.event_type == "study" else "registers"
        net.add_node(
            ev.event_id,
            node_type=node_type,
            title=ev.title,
            difficulty=ev.difficulty,
            start_at=ev.start_at.isoformat(),
            end_at=ev.end_at.isoformat(),
            location_id=ev.location_id,
        )
        net.add_edge(student_id, ev.event_id, relation=relation)
        if ev.location_id:
            locations.add(ev.location_id)
            net.add_node(ev.location_id, node_type="Location")
            net.add_edge(ev.event_id, ev.location_id, relation="located_at")

    for (loc_a, loc_b), minutes in travel_map.items():
        if loc_a in locations or loc_b in locations:
            net.add_edge(loc_a, loc_b, relation="travel_minutes", minutes=minutes)

    return net

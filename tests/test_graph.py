"""Unit tests for conflict graph and greedy graph coloring (RQ1)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from src.graph.conflict_graph import build_conflict_graph
from src.graph.greedy_coloring import greedy_color_graph
from src.perception.schemas import ScheduleEvent

TZ_VN = timezone(timedelta(hours=7))


def test_demo_1130_conflict_graph_and_coloring() -> None:
    """Verify mandatory 11:30 scenario creates hard travel edge and valid coloring."""
    study = ScheduleEvent(
        event_id="STUDY_0730",
        student_id="SV001",
        title="Trí tuệ nhân tạo",
        event_type="study",
        start_at=datetime(2026, 12, 7, 7, 30, tzinfo=TZ_VN),
        end_at=datetime(2026, 12, 7, 11, 30, tzinfo=TZ_VN),
        difficulty=5,
        location_id="Campus",
        is_fixed=True,
    )
    shift_bad = ScheduleEvent(
        event_id="WORK_1130",
        student_id="SV001",
        title="Ca ban đầu",
        event_type="work",
        start_at=datetime(2026, 12, 7, 11, 30, tzinfo=TZ_VN),
        end_at=datetime(2026, 12, 7, 15, 30, tzinfo=TZ_VN),
        location_id="Store_Q1",
    )
    shift_alt = ScheduleEvent(
        event_id="WORK_1300",
        student_id="SV001",
        title="Ca thay thế",
        event_type="work",
        start_at=datetime(2026, 12, 7, 13, 0, tzinfo=TZ_VN),
        end_at=datetime(2026, 12, 7, 17, 0, tzinfo=TZ_VN),
        location_id="Store_Q1",
    )
    travel = {("Campus", "Store_Q1"): 20.0}
    graph, edges = build_conflict_graph([study, shift_bad, shift_alt], travel_lookup=travel)

    edge_pairs = {(e.event_a, e.event_b): e for e in edges}
    assert edge_pairs[("STUDY_0730", "WORK_1130")].edge_type == "hard"
    assert edge_pairs[("STUDY_0730", "WORK_1130")].reason == "insufficient_travel_time"
    assert ("STUDY_0730", "WORK_1300") not in edge_pairs  # 90 min >= 20 + 60 = 80 min

    res_nat = greedy_color_graph(graph, strategy="natural")
    res_deg = greedy_color_graph(graph, strategy="degree_desc")
    assert res_nat.is_valid is True
    assert res_deg.is_valid is True
    assert res_deg.num_colors >= 2

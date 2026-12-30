"""Tests for Forward Chaining and Semantic Network covering mandatory TC01-TC08."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from src.knowledge.forward_chaining import run_forward_chaining
from src.knowledge.semantic_network import build_semantic_network
from src.perception.schemas import ScheduleEvent

TZ_VN = timezone(timedelta(hours=7))
TRAVEL = {("Campus", "Store_Q1"): 20.0}


def _ev(
    eid: str,
    etype: str,
    sh: int,
    sm: int,
    eh: int,
    em: int,
    diff: int | None = None,
    loc: str | None = "Campus",
    day: int = 7,
    end_day: int | None = None,
) -> ScheduleEvent:
    return ScheduleEvent(
        event_id=eid,
        student_id="SV001",
        title=eid,
        event_type=etype,  # type: ignore[arg-type]
        start_at=datetime(2026, 12, day, sh, sm, tzinfo=TZ_VN),
        end_at=datetime(2026, 12, end_day or day, eh, em, tzinfo=TZ_VN),
        difficulty=diff,
        location_id=loc,
    )


def test_tc01_time_overlap() -> None:
    """TC01: Overlapping study and work triggers HardConflict + RequireRescheduling."""
    _, preds = run_forward_chaining([_ev("S1", "study", 8, 0, 11, 0), _ev("W1", "work", 10, 0, 14, 0)])
    assert {"HardConflict", "RequireRescheduling"}.issubset(preds)


def test_tc02_demo_1130_zero_gap() -> None:
    """TC02: Study ends 11:30, work starts 11:30 triggers TravelConflict & ShortGapWarning."""
    s = _ev("S1", "study", 7, 30, 11, 30, diff=5, loc="Campus")
    w = _ev("W1", "work", 11, 30, 15, 30, loc="Store_Q1")
    _, preds = run_forward_chaining([s, w], travel_lookup=TRAVEL)
    assert {"TravelConflict", "ShortGapWarning", "HighFatigueWarning", "RequireRescheduling"}.issubset(preds)


def test_tc03_heavy_course_close_shift() -> None:
    """TC03: Heavy study + work with 40 min gap (20 move + 20 rest < 60) -> HighFatigueWarning."""
    s = _ev("S1", "study", 7, 30, 11, 30, diff=5, loc="Campus")
    w = _ev("W1", "work", 12, 10, 16, 10, loc="Store_Q1")
    _, preds = run_forward_chaining([s, w], travel_lookup=TRAVEL)
    assert {"HighFatigueWarning", "ShortGapWarning"}.issubset(preds)
    assert "TravelConflict" not in preds


def test_tc04_insufficient_travel() -> None:
    """TC04: 10 min gap < 20 min travel -> TravelConflict."""
    s = _ev("S1", "study", 8, 0, 10, 0, diff=2, loc="Campus")
    w = _ev("W1", "work", 10, 10, 14, 10, loc="Store_Q1")
    _, preds = run_forward_chaining([s, w], travel_lookup=TRAVEL)
    assert "TravelConflict" in preds


def test_tc05_sufficient_rest_and_travel() -> None:
    """TC05: 90 min gap >= 20 move + 60 heavy rest -> no conflict warnings."""
    s = _ev("S1", "study", 7, 30, 11, 30, diff=5, loc="Campus")
    w = _ev("W1", "work", 13, 0, 17, 0, loc="Store_Q1")
    violations, preds = run_forward_chaining([s, w], travel_lookup=TRAVEL)
    assert violations == []
    assert "HardConflict" not in preds


def test_tc06_accumulated_load() -> None:
    """TC06: 6+ consecutive active days with high weekly load -> AccumulatedLoadWarning."""
    _, preds = run_forward_chaining([], consecutive_active_days=6, total_weekly_hours=50.0)
    assert "AccumulatedLoadWarning" in preds


def test_tc07_missing_location_clarification() -> None:
    """TC07: Missing location triggers MissingLocationClarification."""
    _, preds = run_forward_chaining([_ev("W1", "work", 13, 0, 17, 0, loc=None)])
    assert "MissingLocationClarification" in preds


def test_tc08_overnight_shift_and_semantic_network() -> None:
    """TC08: Overnight shift crossing midnight is valid and represented in Semantic Network."""
    w = _ev("W_NIGHT", "work", 22, 0, 2, 0, loc="Store_Q1", day=7, end_day=8)
    _, preds = run_forward_chaining([w])
    assert "ValidOvernightShift" in preds
    net = build_semantic_network("SV001", [w], travel_lookup=TRAVEL)
    assert net.has_edge("SV001", "W_NIGHT")


def test_tc09_missing_travel_time_requests_clarification() -> None:
    """TC09: Two consecutive events at different locations without user travel time emit MissingTravelTimeClarification."""
    s = _ev("S1", "study", 8, 0, 10, 0, diff=2, loc="Campus")
    w = _ev("W1", "work", 10, 10, 14, 10, loc="Store_Q1")
    _, preds = run_forward_chaining([s, w], travel_lookup={})
    assert "MissingTravelTimeClarification" in preds
    assert "TravelConflict" not in preds


def test_tc10_fixed_study_overlap_requires_timetable_check() -> None:
    """TC10: Two overlapping fixed study classes emit TimetableCheckRequired."""
    s1 = _ev("S1", "study", 7, 30, 11, 30, diff=4, loc="Hutech")
    s2 = _ev("S2", "study", 8, 0, 11, 0, diff=4, loc="E1-08.16")
    _, preds = run_forward_chaining([s1, s2], travel_lookup={})
    assert {"HardConflict", "TimetableCheckRequired"}.issubset(preds)

"""Unit tests for canonical Pydantic v2 schemas."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from src.perception.schemas import (
    OverloadPrediction,
    ScheduleEvent,
    SolverResult,
    WorkShiftCandidate,
)

TZ_VN = timezone(timedelta(hours=7))


def test_schedule_event_valid_and_overnight_shift() -> None:
    """Overnight shift crossing midnight is valid when end_at > start_at."""
    event = ScheduleEvent(
        event_id="EVT_NIGHT_01",
        student_id="SV001",
        title="Ca đêm",
        event_type="work",
        start_at=datetime(2026, 12, 7, 22, 0, tzinfo=TZ_VN),
        end_at=datetime(2026, 12, 8, 2, 0, tzinfo=TZ_VN),
        location_id="Store_Q1",
    )
    assert event.duration_minutes == 240.0
    assert event.is_heavy_study is False


def test_schedule_event_missing_timezone_rejected() -> None:
    """Naive datetimes without timezone must fail validation."""
    with pytest.raises(ValidationError):
        ScheduleEvent(
            event_id="EVT_BAD_TZ",
            student_id="SV001",
            title="Học AI",
            event_type="study",
            start_at=datetime(2026, 12, 7, 7, 30),
            end_at=datetime(2026, 12, 7, 11, 30),
        )


def test_schedule_event_end_before_start_rejected() -> None:
    """end_at <= start_at must fail validation."""
    with pytest.raises(ValidationError):
        ScheduleEvent(
            event_id="EVT_BAD_ORDER",
            student_id="SV001",
            title="Học AI",
            event_type="study",
            start_at=datetime(2026, 12, 7, 11, 30, tzinfo=TZ_VN),
            end_at=datetime(2026, 12, 7, 7, 30, tzinfo=TZ_VN),
        )


def test_schedule_event_allows_missing_location_and_difficulty() -> None:
    """Missing location_id or difficulty stays None (never guessed)."""
    event = ScheduleEvent(
        event_id="EVT_NO_LOC",
        student_id="SV001",
        title="Ca sáng",
        event_type="work",
        start_at=datetime(2026, 12, 7, 8, 0, tzinfo=TZ_VN),
        end_at=datetime(2026, 12, 7, 12, 0, tzinfo=TZ_VN),
    )
    assert event.location_id is None
    assert event.difficulty is None


def test_work_shift_candidate_conversion() -> None:
    """WorkShiftCandidate converts cleanly to draft ScheduleEvent."""
    shift = WorkShiftCandidate(
        shift_id="SH_ALT_1300",
        title="Ca chiều thay thế",
        start_at=datetime(2026, 12, 7, 13, 0, tzinfo=TZ_VN),
        end_at=datetime(2026, 12, 7, 17, 0, tzinfo=TZ_VN),
        location_id="Store_Q1",
        priority=2,
    )
    event = shift.to_schedule_event(student_id="SV001")
    assert event.event_type == "work"
    assert event.status == "draft"
    assert event.duration_minutes == 240.0


def test_overload_prediction_and_solver_result_contracts() -> None:
    """Verify 3-class OverloadPrediction and SolverResult validation."""
    pred = OverloadPrediction(
        student_id="SV001",
        week=5,
        risk_level=2,
        probabilities={"0": 0.05, "1": 0.2, "2": 0.75},
    )
    res = SolverResult(
        solver_name="cp_sat",
        status="OPTIMAL",
        selected_shift_ids=["SH_ALT_1300"],
        hard_conflicts=0,
        soft_penalty=0.0,
        objective_value=0.0,
        solve_time_ms=12.5,
    )
    assert pred.risk_level == 2
    assert res.status == "OPTIMAL"

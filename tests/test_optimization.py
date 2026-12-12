"""Tests for Greedy, Hill Climbing, and OR-Tools CP-SAT solvers (RQ3)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from src.optimization.cp_sat_solver import solve_personal_cpsat
from src.optimization.greedy import solve_personal_greedy
from src.optimization.hill_climbing import solve_personal_hill_climbing
from src.perception.schemas import ScheduleEvent, WorkShiftCandidate

TZ_VN = timezone(timedelta(hours=7))
TRAVEL = {("Campus", "Store_Q1"): 20.0}


def test_solvers_pick_1300_alternative_in_demo_1130() -> None:
    """All solvers avoid 11:30 shift and select 13:00-17:00 alternative when available."""
    fixed_study = ScheduleEvent(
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
    candidates = [
        WorkShiftCandidate(
            shift_id="SH_1130",
            title="Ca ban đầu",
            start_at=datetime(2026, 12, 7, 11, 30, tzinfo=TZ_VN),
            end_at=datetime(2026, 12, 7, 15, 30, tzinfo=TZ_VN),
            location_id="Store_Q1",
            priority=1,
        ),
        WorkShiftCandidate(
            shift_id="SH_1300",
            title="Ca thay thế",
            start_at=datetime(2026, 12, 7, 13, 0, tzinfo=TZ_VN),
            end_at=datetime(2026, 12, 7, 17, 0, tzinfo=TZ_VN),
            location_id="Store_Q1",
            priority=2,
        ),
    ]

    res_greedy = solve_personal_greedy([fixed_study], candidates, 1, "SV001", TRAVEL)
    res_hc = solve_personal_hill_climbing([fixed_study], candidates, 1, "SV001", TRAVEL)
    res_cp = solve_personal_cpsat([fixed_study], candidates, 1, "SV001", TRAVEL)

    assert res_greedy.selected_shift_ids == ["SH_1300"]
    assert res_hc.selected_shift_ids == ["SH_1300"]
    assert res_cp.selected_shift_ids == ["SH_1300"]
    assert res_cp.status == "OPTIMAL"
    assert res_cp.hard_conflicts == 0

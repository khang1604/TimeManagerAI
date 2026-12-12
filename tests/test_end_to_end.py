"""End-to-end integration test covering the mandatory 11:30 scenario and SQLite confirmation."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

from src.agent.controller import TimeManagerController
from src.database.repository import ScheduleRepository
from src.perception.schemas import WorkShiftCandidate
from src.perception.text_parser import parse_schedule_text

TZ_VN = timezone(timedelta(hours=7))


def test_end_to_end_demo_1130_with_confirmation(tmp_path: Path) -> None:
    """Verify full pipeline: NLU -> Graph -> Rules -> CP-SAT -> XGBoost+SHAP -> User Confirm -> SQLite."""
    db_path = tmp_path / "test_tm.db"
    repo = ScheduleRepository(db_path=db_path)
    controller = TimeManagerController(repository=repo)

    events = parse_schedule_text(
        "SV001: Môn nặng 07:30-11:30, ca làm 11:30-15:30"
    )
    # Attach exact locations for the demo
    events[0] = events[0].model_copy(update={"location_id": "Campus", "is_fixed": True, "difficulty": 5})
    events[1] = events[1].model_copy(update={"location_id": "Store_Q1"})

    candidates = [
        WorkShiftCandidate(
            shift_id="WORK_1130",
            title="Ca ban đầu",
            start_at=datetime(2026, 12, 7, 11, 30, tzinfo=TZ_VN),
            end_at=datetime(2026, 12, 7, 15, 30, tzinfo=TZ_VN),
            location_id="Store_Q1",
            priority=1,
        ),
        WorkShiftCandidate(
            shift_id="WORK_1300",
            title="Ca thay thế",
            start_at=datetime(2026, 12, 7, 13, 0, tzinfo=TZ_VN),
            end_at=datetime(2026, 12, 7, 17, 0, tzinfo=TZ_VN),
            location_id="Store_Q1",
            priority=2,
        ),
    ]

    resp = controller.analyze_and_propose(
        student_id="SV001",
        events=events,
        available_shifts=candidates,
        target_shifts=1,
    )
    assert resp.solver_result is not None
    assert resp.solver_result.selected_shift_ids == ["WORK_1300"]
    assert resp.requires_confirmation is True
    assert repo.list_student_events("SV001") == []  # Not saved before confirmation

    saved_count = controller.confirm_and_save(resp)
    assert saved_count == 2
    assert len(repo.list_student_events("SV001")) == 2

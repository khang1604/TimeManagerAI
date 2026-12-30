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
    controller = TimeManagerController(repository=repo, travel_lookup={("Campus", "Store_Q1"): 20.0})

    events = parse_schedule_text(
        "SV001: Môn nặng 07:30-11:30, ca làm 11:30-15:30",
        base_date="2026-12-07",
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


def test_7_day_multi_warning_schedule_end_to_end(tmp_path: Path) -> None:
    """Verify 7-day heavy schedule triggers travel, rest, fatigue, missing-loc, overnight, and streak warnings."""
    repo = ScheduleRepository(db_path=tmp_path / "weekly_tm.db")
    controller = TimeManagerController(repository=repo, travel_lookup={("Campus", "Store_Q1"): 20.0})

    prompt = (
        "SV001 thứ 2 học AI nặng 07:30-11:30 tại Campus rồi làm 11:30-15:30 tại Store_Q1; "
        "thứ 3 đến thứ 6 học 08:00-12:00 tại Campus và làm tối 18:00-22:00 tại Store_Q1; "
        "thứ 7 làm ca đêm 22:00-02:00 tại Store_Q1; chủ nhật học nhóm 14:00-17:00"
    )
    events = parse_schedule_text(prompt, base_date="2026-12-07")
    assert len(events) == 12

    resp = controller.analyze_and_propose(student_id="SV001", events=events, target_shifts=1)
    conclusions = {v.conclusion for v in resp.violations}
    assert {
        "TravelConflict",
        "ShortGapWarning",
        "HighFatigueWarning",
        "AccumulatedLoadWarning",
        "MissingLocationClarification",
    }.issubset(conclusions)
    assert "CP-SAT" not in resp.explanation_vi
    assert "SHAP" not in resp.explanation_vi
    assert "[R0" not in resp.explanation_vi


def test_missing_travel_time_requests_user_input_and_followup_works(tmp_path: Path) -> None:
    """Without user-supplied travel minutes, system asks the user instead of guessing 20 min."""
    from src.api.server import AnalyzeTextRequest, analyze_text

    res_no_travel = analyze_text(
        AnalyzeTextRequest(
            text="Thứ 2 học AI 07:30-11:30 tại Campus, làm ca 11:30-15:30 tại Store_Q1",
            use_gpu=False,
            client_today="2026-05-06",
        )
    )
    conclusions = {v["conclusion"] for v in res_no_travel["violations"]}
    assert "MissingTravelTimeClarification" in conclusions
    assert "TravelConflict" not in conclusions
    assert res_no_travel["before_events"][0]["start_at"].startswith("2026-05-04T07:30")

    res_followup = analyze_text(
        AnalyzeTextRequest(
            text="à từ trường chạy qua quán đó mất tầm 30 phút á",
            use_gpu=False,
            saved_events=res_no_travel["proposed_events"],
            pending_before_events=res_no_travel["before_events"],
            client_today="2026-05-06",
        )
    )
    followup_conclusions = {v["conclusion"] for v in res_followup["violations"]}
    assert "TravelConflict" in followup_conclusions
    assert "MissingTravelTimeClarification" not in followup_conclusions
    assert "30 phút" in res_followup["explanation_vi"]
    assert "WORK_ORIG" not in res_followup["explanation_vi"]


def test_fixed_study_overlap_blocks_proposal_and_warns_timetable_check() -> None:
    """Overlapping fixed study classes do not produce a broken proposal and warn user to check timetable."""
    from src.api.server import AnalyzeTextRequest, analyze_text

    res = analyze_text(
        AnalyzeTextRequest(
            text="Thứ 2 học AI 07:30-11:30 tại Hutech, Thứ 2 học Bảo mật 08:00-11:00 tại E1",
            use_gpu=False,
            client_today="2026-12-30",
        )
    )
    conclusions = {v["conclusion"] for v in res["violations"]}
    assert "TimetableCheckRequired" in conclusions
    assert res["has_unresolved_conflict"] is True
    assert res["proposed_events"] == []
    assert "kiểm tra lại thời khóa biểu" in res["explanation_vi"].lower()
    assert "Bạn có muốn lưu lịch này không?" not in res["explanation_vi"]


def test_conversational_chat_clean_reply_and_xgboost_grounding(monkeypatch) -> None:
    """Conversational Q&A passes clean raw user text, grounds system prompt with XGBoost, and strips robotic prefixes."""
    from src.api import server as api_server

    captured: dict[str, str] = {}

    class _MockChatQwen:
        def generate_text(self, system_prompt: str, user_prompt: str, history=None) -> str:
            captured["system"] = system_prompt
            captured["user"] = user_prompt
            return (
                "Tin nhắn của bạn: Mức độ quá tải tuần này thế nào?\n"
                "Trả lời của TimeManager AI: Tuần này mức áp lực của bạn đang ở mức Thấp.\n"
                "Ghi chú hệ thống: Bạn vẫn còn nhiều thời gian nghỉ ngơi."
            )

    monkeypatch.setattr(api_server, "_get_qwen", lambda: _MockChatQwen())
    res = api_server.analyze_text(
        api_server.AnalyzeTextRequest(
            text="Mức độ quá tải tuần này thế nào?",
            use_gpu=True,
            saved_events=[
                {
                    "event_id": "E1",
                    "student_id": "SV001",
                    "title": "Toán rời rạc",
                    "event_type": "study",
                    "start_at": "2026-12-28T08:00:00+07:00",
                    "end_at": "2026-12-28T10:00:00+07:00",
                    "location_id": "P.302",
                    "is_fixed": True,
                }
            ],
        )
    )
    assert captured["user"] == "Mức độ quá tải tuần này thế nào?"
    assert "XGBoost: Thấp" in captured["system"]
    assert "Tin nhắn của bạn:" not in res["explanation_vi"]
    assert "Trả lời của TimeManager AI:" not in res["explanation_vi"]
    assert "Ghi chú hệ thống:" not in res["explanation_vi"]
    assert "Tuần này mức áp lực của bạn đang ở mức Thấp." in res["explanation_vi"]


def test_audit_regressions_csv_error_advisory_overlap_and_two_day_work_shifts(monkeypatch) -> None:
    """Verify malformed CSV doesn't 500, advisory '?' doesn't hide fixed overlap, and multi-day work shifts aren't dropped."""
    from src.api import server as api_server

    # 1) Malformed CSV returns clean Vietnamese message instead of raising 500
    bad_csv = api_server.analyze_text(
        api_server.AnalyzeTextRequest(
            text="event_id,student_id,title,event_type,start_at,end_at\nE1,SV001,Test,study,not-a-date,bad",
            use_gpu=False,
        )
    )
    assert bad_csv["is_chat"] is True
    assert "CSV" in bad_csv["explanation_vi"]

    # 2) Advisory '?' on overlapping fixed study classes preserves TimetableCheckRequired warning
    called_llm = {"called": False}

    class _ShouldNotOverrideBackend:
        def generate_json(self, prompt: str) -> str:
            raise ValueError("force offline fallback")

        def generate_text(self, system_prompt: str, user_prompt: str, history=None) -> str:
            called_llm["called"] = True
            return "Lịch này ổn."

    monkeypatch.setattr(api_server, "_get_qwen", lambda: _ShouldNotOverrideBackend())
    ov = api_server.analyze_text(
        api_server.AnalyzeTextRequest(
            text="Thứ 3 học AI 07:30-11:30 ở Hutech, Thứ 3 học Bảo mật 09:00-11:30 ở E1-08.14 có ổn không?",
            use_gpu=True,
            client_today="2026-12-30",
        )
    )
    assert ov["has_unresolved_conflict"] is True
    assert called_llm["called"] is False
    assert "kiểm tra lại thời khóa biểu" in ov["explanation_vi"].lower()

    # 3) Work shift before study (07:30-11:30 work -> 11:30-15:30 study) triggers candidates and doesn't drop other days
    res_before = api_server.analyze_text(
        api_server.AnalyzeTextRequest(
            text="Thứ 2 làm ca 07:30-11:30 ở Store_Q1, Thứ 2 học AI 11:30-15:30 ở Campus; Thứ 4 làm ca 07:30-11:30 ở Store_Q1, Thứ 4 học CTDL 11:30-15:30 ở Campus",
            use_gpu=False,
            travel_minutes=20,
            client_today="2026-12-30",
        )
    )
    assert len(res_before["proposed_events"]) == 4

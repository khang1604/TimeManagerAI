"""End-to-end integration tests covering the Hybrid AI pipeline, CP-SAT, XGBoost+SHAP, and SQLite."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

from src.agent.controller import TimeManagerController
from src.api import server as api_server
from src.api.server import AnalyzeTextRequest, analyze_text
from src.database.repository import ScheduleRepository
from src.perception.schemas import ScheduleEvent, WorkShiftCandidate

TZ_VN = timezone(timedelta(hours=7))


class _MockAiBackend:
    """Mock Qwen3-4B backend implementing generate_structured_json + generate_text."""

    def __init__(self, decision: dict[str, Any], reply_fn: Any = None) -> None:
        self.decision = decision
        self.reply_fn = reply_fn
        self.captured: list[dict[str, str]] = []

    def generate_structured_json(
        self,
        system_prompt: str,
        user_prompt: str,
        history: list[dict[str, str]] | None = None,
        max_new_tokens: int = 384,
    ) -> str:
        return json.dumps(self.decision, ensure_ascii=False)

    def generate_text(
        self,
        system_prompt: str,
        user_prompt: str,
        history: list[dict[str, str]] | None = None,
        max_new_tokens: int = 220,
        temperature: float | None = None,
        use_adapter: bool = False,
    ) -> str:
        self.captured.append({"system": system_prompt, "user": user_prompt})
        if self.reply_fn is None:
            return "Mình đã kiểm tra lịch trình và phản hồi theo dữ liệu hệ thống."
        return self.reply_fn(system_prompt, user_prompt)


def test_end_to_end_demo_1130_with_confirmation(tmp_path: Path) -> None:
    """Verify full pipeline: Perception -> Graph -> Rules -> CP-SAT -> XGBoost+SHAP -> Confirm -> SQLite."""
    db_path = tmp_path / "test_tm.db"
    repo = ScheduleRepository(db_path=db_path)
    controller = TimeManagerController(repository=repo, travel_lookup={("Campus", "Store_Q1"): 20.0})

    events = [
        ScheduleEvent(
            event_id="STD_001",
            student_id="SV001",
            title="Môn nặng",
            event_type="study",
            start_at=datetime(2026, 12, 7, 7, 30, tzinfo=TZ_VN),
            end_at=datetime(2026, 12, 7, 11, 30, tzinfo=TZ_VN),
            difficulty=5,
            location_id="Campus",
            is_fixed=True,
            priority=1,
        ),
        ScheduleEvent(
            event_id="WRK_001",
            student_id="SV001",
            title="Ca làm",
            event_type="work",
            start_at=datetime(2026, 12, 7, 11, 30, tzinfo=TZ_VN),
            end_at=datetime(2026, 12, 7, 15, 30, tzinfo=TZ_VN),
            location_id="Store_Q1",
            is_fixed=False,
            priority=3,
        ),
    ]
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
    assert repo.list_student_events("SV001") == []

    saved_count = controller.confirm_and_save(resp)
    assert saved_count == 2
    assert len(repo.list_student_events("SV001")) == 2


def test_7_day_multi_warning_schedule_end_to_end(tmp_path: Path) -> None:
    """Verify 7-day heavy schedule triggers travel, rest, fatigue, missing-loc, overnight, and streak warnings."""
    repo = ScheduleRepository(db_path=tmp_path / "weekly_tm.db")
    controller = TimeManagerController(repository=repo, travel_lookup={("Campus", "Store_Q1"): 20.0})

    events = [
        ScheduleEvent(
            event_id="E1", student_id="SV001", title="Học AI nặng", event_type="study",
            start_at=datetime(2026, 12, 7, 7, 30, tzinfo=TZ_VN), end_at=datetime(2026, 12, 7, 11, 30, tzinfo=TZ_VN),
            difficulty=5, location_id="Campus", is_fixed=True,
        ),
        ScheduleEvent(
            event_id="E2", student_id="SV001", title="Làm ca", event_type="work",
            start_at=datetime(2026, 12, 7, 11, 30, tzinfo=TZ_VN), end_at=datetime(2026, 12, 7, 15, 30, tzinfo=TZ_VN),
            location_id="Store_Q1", is_fixed=False,
        ),
    ]
    for idx, day_num in enumerate((8, 9, 10, 11), start=3):
        events.append(
            ScheduleEvent(
                event_id=f"S{idx}", student_id="SV001", title="Học", event_type="study",
                start_at=datetime(2026, 12, day_num, 8, 0, tzinfo=TZ_VN), end_at=datetime(2026, 12, day_num, 12, 0, tzinfo=TZ_VN),
                location_id="Campus", is_fixed=True,
            )
        )
        events.append(
            ScheduleEvent(
                event_id=f"W{idx}", student_id="SV001", title="Làm tối", event_type="work",
                start_at=datetime(2026, 12, day_num, 18, 0, tzinfo=TZ_VN), end_at=datetime(2026, 12, day_num, 22, 0, tzinfo=TZ_VN),
                location_id="Store_Q1", is_fixed=False,
            )
        )
    events.extend([
        ScheduleEvent(
            event_id="SAT_W", student_id="SV001", title="Làm ca đêm", event_type="work",
            start_at=datetime(2026, 12, 12, 22, 0, tzinfo=TZ_VN), end_at=datetime(2026, 12, 13, 2, 0, tzinfo=TZ_VN),
            location_id="Store_Q1", is_fixed=False,
        ),
        ScheduleEvent(
            event_id="SUN_S", student_id="SV001", title="Học nhóm", event_type="study",
            start_at=datetime(2026, 12, 13, 14, 0, tzinfo=TZ_VN), end_at=datetime(2026, 12, 13, 17, 0, tzinfo=TZ_VN),
            location_id=None, is_fixed=True,
        ),
    ])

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


def test_missing_travel_time_requests_user_input_and_followup_works() -> None:
    """Without user-supplied travel minutes, system asks the user; AI follow-up extracts minutes cleanly."""
    nlu_t1 = _MockAiBackend(
        {
            "intent": "add_or_update",
            "events": [
                {"title": "Học AI", "type": "study", "days": [2], "start": "07:30", "end": "11:30", "loc": "Campus", "fixed": True},
                {"title": "Làm ca", "type": "work", "days": [2], "start": "11:30", "end": "15:30", "loc": "Store_Q1", "fixed": False},
            ],
        }
    )
    with patch("src.api.server._get_qwen", return_value=nlu_t1):
        res_no_travel = analyze_text(
            AnalyzeTextRequest(
                text="Thứ 2 học AI 07:30-11:30 tại Campus, làm ca 11:30-15:30 tại Store_Q1",
                client_today="2026-05-06",
            )
        )
    conclusions = {v["conclusion"] for v in res_no_travel["violations"]}
    assert "MissingTravelTimeClarification" in conclusions
    assert "TravelConflict" not in conclusions
    assert res_no_travel["before_events"][0]["start_at"].startswith("2026-05-04T07:30")

    nlu_t2 = _MockAiBackend(
        {"intent": "supply_travel", "travel_minutes": 30},
        reply_fn=lambda _s, _u: "Với 30 phút di chuyển, bạn cần dời ca làm sang khung 13:00–17:00 để đủ thời gian nghỉ. Mức áp lực tuần ở mức Thấp, bạn có muốn lưu lịch này không?",
    )
    with patch("src.api.server._get_qwen", return_value=nlu_t2):
        res_followup = analyze_text(
            AnalyzeTextRequest(
                text="à từ trường chạy qua quán đó mất tầm 30 phút á",
                awaiting_travel=True,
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
    nlu = _MockAiBackend(
        {
            "intent": "add_or_update",
            "events": [
                {"title": "Học AI", "type": "study", "days": [2], "start": "07:30", "end": "11:30", "loc": "Hutech", "fixed": True},
                {"title": "Học Bảo mật", "type": "study", "days": [2], "start": "08:00", "end": "11:00", "loc": "E1", "fixed": True},
            ],
        },
        reply_fn=lambda _s, _u: "Hai môn học cố định bị trùng giờ nhau nên mình chưa thể đề xuất lịch, bạn vui lòng kiểm tra lại thời khóa biểu nhé.",
    )
    with patch("src.api.server._get_qwen", return_value=nlu):
        res = analyze_text(
            AnalyzeTextRequest(
                text="Thứ 2 học AI 07:30-11:30 tại Hutech, Thứ 2 học Bảo mật 08:00-11:00 tại E1",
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
    mock_backend = _MockAiBackend(
        {"intent": "qa"},
        reply_fn=lambda _s, _u: (
            "Tin nhắn của bạn: Mức độ quá tải tuần này thế nào?\n"
            "Trả lời của TimeManager AI: Tuần này mức áp lực của bạn đang ở mức Thấp.\n"
            "Ghi chú hệ thống: Bạn vẫn còn nhiều thời gian nghỉ ngơi."
        ),
    )
    monkeypatch.setattr(api_server, "_get_qwen", lambda: mock_backend)
    res = api_server.analyze_text(
        api_server.AnalyzeTextRequest(
            text="Mức độ quá tải tuần này thế nào?",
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
    assert mock_backend.captured[0]["user"] == "Mức độ quá tải tuần này thế nào?"
    assert "XGBoost: Thấp" in mock_backend.captured[0]["system"]
    assert "Tin nhắn của bạn:" not in res["explanation_vi"]
    assert "Trả lời của TimeManager AI:" not in res["explanation_vi"]
    assert "Ghi chú hệ thống:" not in res["explanation_vi"]
    assert "Tuần này mức áp lực của bạn đang ở mức Thấp." in res["explanation_vi"]


def test_audit_regressions_csv_error_advisory_overlap_and_two_day_work_shifts(monkeypatch) -> None:
    """Verify malformed CSV doesn't 500, advisory '?' doesn't hide fixed overlap, and multi-day work shifts work."""
    # 1) Malformed CSV returns clean Vietnamese message instead of raising 500
    monkeypatch.setattr(
        api_server,
        "_get_qwen",
        lambda: _MockAiBackend(
            {"intent": "qa"},
            reply_fn=lambda _s, _u: "Tệp CSV chưa đúng định dạng cột hoặc múi giờ ISO-8601, bạn kiểm tra lại giúp mình nhé.",
        ),
    )
    bad_csv = api_server.analyze_text(
        api_server.AnalyzeTextRequest(
            text="event_id,student_id,title,event_type,start_at,end_at\nE1,SV001,Test,study,not-a-date,bad",
        )
    )
    assert bad_csv["is_chat"] is True
    assert "CSV" in bad_csv["explanation_vi"]

    # 2) Advisory '?' on overlapping fixed study classes triggers AI self-correction on 'Lịch này ổn.'
    bad_advisory = _MockAiBackend(
        {
            "intent": "add_or_update",
            "is_advisory": True,
            "events": [
                {"title": "Học AI", "type": "study", "days": [3], "start": "07:30", "end": "11:30", "loc": "Hutech", "fixed": True},
                {"title": "Học Bảo mật", "type": "study", "days": [3], "start": "09:00", "end": "11:30", "loc": "E1-08.14", "fixed": True},
            ],
        },
        reply_fn=lambda sys_p, _u: (
            "Hai môn học cố định bị trùng giờ nhau, bạn vui lòng kiểm tra lại thời khóa biểu nhé."
            if "CẢNH BÁO TỰ SỬA" in sys_p
            else "Lịch này ổn."
        ),
    )
    monkeypatch.setattr(api_server, "_get_qwen", lambda: bad_advisory)
    ov = api_server.analyze_text(
        api_server.AnalyzeTextRequest(
            text="Thứ 3 học AI 07:30-11:30 ở Hutech, Thứ 3 học Bảo mật 09:00-11:30 ở E1-08.14 có ổn không?",
            client_today="2026-12-30",
        )
    )
    assert ov["has_unresolved_conflict"] is True
    assert len(bad_advisory.captured) == 2  # Attempt 1 flagged -> Attempt 2 AI self-corrected!
    assert "lịch này ổn" not in ov["explanation_vi"].lower()
    assert "kiểm tra lại thời khóa biểu" in ov["explanation_vi"].lower()

    # 3) Work shift before study on two different days preserves all 4 events cleanly
    two_day = _MockAiBackend(
        {
            "intent": "add_or_update",
            "events": [
                {"title": "Làm ca", "type": "work", "days": [2], "start": "07:30", "end": "11:30", "loc": "Store_Q1", "fixed": False},
                {"title": "Học AI", "type": "study", "days": [2], "start": "11:30", "end": "15:30", "loc": "Campus", "fixed": True},
                {"title": "Làm ca", "type": "work", "days": [4], "start": "07:30", "end": "11:30", "loc": "Store_Q1", "fixed": False},
                {"title": "Học CTDL", "type": "study", "days": [4], "start": "11:30", "end": "15:30", "loc": "Campus", "fixed": True},
            ],
        }
    )
    monkeypatch.setattr(api_server, "_get_qwen", lambda: two_day)
    res_before = api_server.analyze_text(
        api_server.AnalyzeTextRequest(
            text="Thứ 2 làm ca 07:30-11:30 ở Store_Q1, Thứ 2 học AI 11:30-15:30 ở Campus; Thứ 4 làm ca 07:30-11:30 ở Store_Q1, Thứ 4 học CTDL 11:30-15:30 ở Campus",
            travel_minutes=20,
            client_today="2026-12-30",
        )
    )
    assert len(res_before["proposed_events"]) == 4


def test_slot_filling_gate_and_recurring_weekly_schedule() -> None:
    """Missing day/location holds pending draft instead of guessing today; follow-up expands weekly cleanly."""
    nlu_t1 = _MockAiBackend(
        {
            "intent": "add_or_update",
            "missing_fields": ["day", "location"],
            "events": [{"title": "Học Bảo mật thông tin", "type": "study", "days": [2], "start": "07:30", "end": "11:45", "loc": None, "fixed": True}],
        },
        reply_fn=lambda _s, _u: "Bạn cho mình biết thêm môn này học vào ngày hoặc thứ nào và tại địa điểm nào nhé.",
    )
    with patch("src.api.server._get_qwen", return_value=nlu_t1):
        t1 = analyze_text(
            AnalyzeTextRequest(
                text="tôi học môn bảo mật thông tin từ 7g30 tới 11g45",
                client_today="2027-01-02",
            )
        )
    assert t1["is_chat"] is True
    assert t1["needs_clarification"] is True
    assert t1["pending_draft_text"]
    assert "ngày hoặc thứ" in t1["explanation_vi"].lower()
    assert "địa điểm" in t1["explanation_vi"].lower()

    nlu_t2 = _MockAiBackend(
        {
            "intent": "add_or_update",
            "repeat_until": "2027-02-07",
            "events": [{"title": "Học Bảo mật thông tin", "type": "study", "days": [2], "start": "07:30", "end": "11:45", "loc": "Hutech quận 9", "fixed": True}],
        }
    )
    with patch("src.api.server._get_qwen", return_value=nlu_t2):
        t2 = analyze_text(
            AnalyzeTextRequest(
                text="vào mỗi thứ 2 hàng tuần từ bây giờ cho tới đầu tháng 2 ở Hutech quận 9",
                pending_draft_text=t1["pending_draft_text"],
                client_today="2027-01-02",
            )
        )
    assert t2.get("is_chat") is not True
    assert t2["pending_draft_text"] == ""
    assert [e["start_at"][:10] for e in t2["proposed_events"]] == [
        "2027-01-04",
        "2027-01-11",
        "2027-01-18",
        "2027-01-25",
        "2027-02-01",
    ]
    assert t2["overload_before"]["risk_level"] == 0


def test_recurring_badminton_and_next_week_workshop_travel_conflict_flow() -> None:
    """Weekly badminton meets next-week workshop, asks travel directly in chat, then CP-SAT resolves."""
    nlu_t1 = _MockAiBackend(
        {
            "intent": "add_or_update",
            "repeat_weeks": 4,
            "events": [{"title": "Đánh cầu lông", "type": "personal", "days": [4], "start": "15:00", "end": "17:00", "loc": "sân cầu Trúc Long", "fixed": False}],
        }
    )
    with patch("src.api.server._get_qwen", return_value=nlu_t1):
        t1 = analyze_text(
            AnalyzeTextRequest(
                text="chiều thứ 4 hàng tuần lúc 3h tới 5h tôi có lịch đi đánh cầu lông ở sân cầu Trúc Long",
                client_today="2027-01-02",
            )
        )
    assert len(t1["proposed_events"]) == 4
    assert t1["proposed_events"][0]["start_at"].startswith("2027-01-06T15:00")
    assert t1["proposed_events"][0]["event_type"] == "personal"

    nlu_t2 = _MockAiBackend(
        {
            "intent": "add_or_update",
            "events": [{"title": "Tham gia hội thảo", "type": "study", "date": "2027-01-06", "start": "14:00", "end": "15:00", "loc": "trường học", "fixed": True}],
        },
        reply_fn=lambda _s, _u: "Từ trường học qua sân cầu Trúc Long bạn đi mất khoảng bao nhiêu phút vậy?",
    )
    with patch("src.api.server._get_qwen", return_value=nlu_t2):
        t2 = analyze_text(
            AnalyzeTextRequest(
                text="thứ 4 tuần sau tôi có lịch tham gia hội thảo lúc 14h tới 15h ở trường học",
                saved_events=t1["proposed_events"],
                client_today="2027-01-02",
            )
        )
    assert t2["awaiting_travel"] is True
    assert t2["proposed_events"] == []
    assert t2["focus_date"] == "2027-01-06"
    assert "trường học" in t2["explanation_vi"].lower()
    assert "sân cầu trúc long" in t2["explanation_vi"].lower()

    nlu_t3 = _MockAiBackend({"intent": "supply_travel", "travel_minutes": 45})
    with patch("src.api.server._get_qwen", return_value=nlu_t3):
        t3 = analyze_text(
            AnalyzeTextRequest(
                text="45 phút",
                awaiting_travel=True,
                pending_before_events=t2["before_events"],
                client_today="2027-01-02",
            )
        )
    conclusions = {v["conclusion"] for v in t3["violations"]}
    assert "TravelConflict" in conclusions
    assert "ShortGapWarning" in conclusions
    assert t3["awaiting_travel"] is False
    assert t3["has_unresolved_conflict"] is False
    jan06_events = [e for e in t3["proposed_events"] if e["start_at"].startswith("2027-01-06")]
    assert len(jan06_events) == 2
    badminton_jan06 = next(e for e in jan06_events if e["event_type"] == "personal")
    assert badminton_jan06["start_at"][11:16] == "16:30"
    assert badminton_jan06["end_at"][11:16] == "18:30"
    assert len(t3["proposed_events"]) == 5


def test_chat_reject_clear_proposal_and_targeted_day_delete() -> None:
    """AI-routed rejection, targeted deletion, and clear_all update events cleanly."""
    sample_events = [
        {
            "event_id": "MON_1",
            "student_id": "SV001",
            "title": "Học Bảo mật thông tin",
            "event_type": "study",
            "start_at": "2026-12-28T07:30:00+07:00",
            "end_at": "2026-12-28T11:45:00+07:00",
            "location_id": "Hutech quận 9",
            "is_fixed": True,
        },
        {
            "event_id": "SUN_1",
            "student_id": "SV001",
            "title": "Học Bảo mật",
            "event_type": "study",
            "start_at": "2027-01-03T07:30:00+07:00",
            "end_at": "2027-01-03T11:45:00+07:00",
            "location_id": "HUTECH quận 9",
            "is_fixed": True,
        },
    ]

    with patch("src.api.server._get_qwen", return_value=_MockAiBackend({"intent": "reject_proposal"})):
        res = analyze_text(
            AnalyzeTextRequest(
                text="GIỜ XÓA HẾT CÁC LỊCH Ở BẢNG ĐỀ XUẤT",
                pending_before_events=sample_events,
                client_today="2027-01-02",
            )
        )
    assert res.get("action") == "clear_proposal"
    assert res["proposed_events"] == []
    assert "ngoài phạm vi" not in res["explanation_vi"].lower()

    with patch("src.api.server._get_qwen", return_value=_MockAiBackend({"intent": "delete_events", "delete_event_ids": ["SUN_1"]})):
        del_sun = analyze_text(
            AnalyzeTextRequest(
                text="bạn xóa lịch ngày cn giùm tôi đi??",
                saved_events=sample_events,
                client_today="2027-01-02",
            )
        )
    assert del_sun.get("action") == "delete_events"
    assert del_sun["deleted_event_ids"] == ["SUN_1"]
    assert [e["event_id"] for e in del_sun["proposed_events"]] == ["MON_1"]

    with patch("src.api.server._get_qwen", return_value=_MockAiBackend({"intent": "clear_all"})):
        clr_all = analyze_text(
            AnalyzeTextRequest(
                text="xóa hết lịch",
                saved_events=sample_events,
                client_today="2027-01-02",
            )
        )
    assert clr_all.get("action") == "clear_all"

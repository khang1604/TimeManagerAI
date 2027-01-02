"""Tests for unified AI-first Semantic NLU routing (no brittle Vietnamese keyword regexes)."""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import patch

from src.api.server import AnalyzeTextRequest, analyze_text
from src.perception.semantic_nlu import parse_nlu_decision_json


class _SemanticFakeQwen:
    """Mock Qwen3-4B backend implementing generate_structured_json + generate_text."""

    def __init__(self, nlu_payload: dict[str, Any] | list[dict[str, Any]] | str, nlg_reply: str = "") -> None:
        self.nlu_payload = nlu_payload
        self.nlg_reply = nlg_reply
        self.nlu_calls: list[dict[str, Any]] = []

    def generate_structured_json(
        self,
        system_prompt: str,
        user_prompt: str,
        history: list[dict[str, str]] | None = None,
        max_new_tokens: int = 384,
    ) -> str:
        self.nlu_calls.append({"system": system_prompt, "user": user_prompt, "history": history})
        if isinstance(self.nlu_payload, str):
            return self.nlu_payload
        return json.dumps(self.nlu_payload, ensure_ascii=False)

    def generate_text(
        self,
        system_prompt: str,
        user_prompt: str,
        history: list[dict[str, str]] | None = None,
        max_new_tokens: int = 160,
    ) -> str:
        return self.nlg_reply or "Mình đã xử lý xong yêu cầu lịch trình của bạn."


_SAMPLE_EVENTS = [
    {
        "event_id": "EV_BM",
        "student_id": "SV001",
        "title": "Bảo mật thông tin",
        "event_type": "study",
        "start_at": "2027-01-04T07:30:00+07:00",
        "end_at": "2027-01-04T11:40:00+07:00",
        "difficulty": 4,
        "location_id": "E1-08.16",
        "is_fixed": True,
        "priority": 1,
        "source": "vision_parser",
        "status": "draft",
    },
    {
        "event_id": "EV_AI",
        "student_id": "SV001",
        "title": "Trí tuệ nhân tạo",
        "event_type": "study",
        "start_at": "2027-01-04T12:30:00+07:00",
        "end_at": "2027-01-04T16:40:00+07:00",
        "difficulty": 4,
        "location_id": "E1-08.14",
        "is_fixed": True,
        "priority": 1,
        "source": "vision_parser",
        "status": "draft",
    },
]


def test_parse_nlu_decision_handles_lora_array_and_clamps_bounds() -> None:
    """Parser must handle both full JSON objects and direct LoRA event arrays safely."""
    arr_dec = parse_nlu_decision_json('[{"title":"Học AI","days":[2],"start":"07:30","end":"11:30","loc":"E1"}]')
    assert arr_dec is not None
    assert arr_dec.intent == "add_or_update"
    assert len(arr_dec.events) == 1

    # Fenced JSON object with nested arrays must preserve the outer object (not extract inner array!)
    fenced_obj = parse_nlu_decision_json(
        '```json\n{"intent":"delete_events","delete_event_ids":["EV_AI"],"events":[],"missing_fields":[]}\n```'
    )
    assert fenced_obj is not None
    assert fenced_obj.intent == "delete_events"
    assert fenced_obj.delete_event_ids == ["EV_AI"]

    clamped = parse_nlu_decision_json('{"intent":"repeat_existing","repeat_weeks":99,"travel_minutes":500}')
    assert clamped is not None
    assert clamped.repeat_weeks is None  # out of 1..16 range rejected
    assert clamped.travel_minutes is None  # out of 0..240 range rejected


def test_semantic_nlu_handles_novel_vietnamese_phrasings_without_regexes() -> None:
    """Arbitrary slang/natural Vietnamese ('cứ vậy thêm 3 tuần nữa nha', 'chốt kèo', 'bỏ môn chiều ra') routes via AI."""
    # 1. Novel slang repeat_existing ('cứ y chang vầy thêm 3 tuần nữa nha' — AI reads travel_minutes from history)
    fake_repeat = _SemanticFakeQwen(
        {"intent": "repeat_existing", "repeat_weeks": 3, "travel_minutes": 10},
        nlg_reply="Mình đã giữ lịch hiện tại và nhân bản đều cho 3 tuần kế tiếp giúp bạn. Mức áp lực hiện tại ở mức Thấp, bạn có muốn lưu lịch này không?",
    )
    with patch("src.api.server._get_qwen", return_value=fake_repeat):
        res_rep = analyze_text(
            AnalyzeTextRequest(
                text="cứ y chang vầy thêm 3 tuần nữa nha",
                use_gpu=True,
                pending_proposed_events=_SAMPLE_EVENTS,
                history=[{"role": "user", "content": "đi bộ khoảng 10 phút"}],
                client_today="2027-01-02",
            )
        )
    assert res_rep.get("is_chat", False) is False
    assert res_rep["awaiting_travel"] is False
    assert res_rep["travel_minutes"] == 10.0
    assert res_rep["focus_date"] == "2027-01-04"  # stays anchored on Week 1
    assert len(res_rep["proposed_events"]) == 8  # 2 anchor + 6 future over 3 weeks

    # 2. Novel slang confirm_save ('chốt kèo luôn bạn ơi')
    fake_confirm = _SemanticFakeQwen(
        {"intent": "confirm_save"},
        nlg_reply="Mình đã lưu xong 2 buổi lịch này cho bạn rồi nhé.",
    )
    with patch("src.api.server._get_qwen", return_value=fake_confirm):
        res_save = analyze_text(
            AnalyzeTextRequest(
                text="chốt kèo luôn bạn ơi",
                use_gpu=True,
                pending_proposed_events=_SAMPLE_EVENTS,
                client_today="2027-01-02",
            )
        )
    assert res_save["action"] == "confirm_save"
    assert len(res_save["proposed_events"]) == 2

    # 3. Semantic delete_events by ID ('thôi gỡ môn chiều thứ 2 ra giúp mình')
    fake_del = _SemanticFakeQwen(
        {"intent": "delete_events", "delete_event_ids": ["EV_AI"]},
        nlg_reply="Mình đã xóa buổi Trí tuệ nhân tạo chiều thứ 2 khỏi lịch rồi nhé.",
    )
    with patch("src.api.server._get_qwen", return_value=fake_del):
        res_del = analyze_text(
            AnalyzeTextRequest(
                text="thôi gỡ môn chiều thứ 2 ra giúp mình",
                use_gpu=True,
                pending_proposed_events=_SAMPLE_EVENTS,
                client_today="2027-01-02",
            )
        )
    assert res_del["action"] == "delete_events"
    assert res_del["deleted_event_ids"] == ["EV_AI"]
    assert len(res_del["proposed_events"]) == 1

    # 4. Semantic supply_travel ('chạy xe cỡ mười phút tới nơi')
    fake_travel = _SemanticFakeQwen(
        {"intent": "supply_travel", "travel_minutes": 10},
        nlg_reply="Với 10 phút di chuyển cùng tòa nhà, hai buổi chỉ còn 40 phút nghỉ nên hơi gấp. Mức áp lực hiện tại ở mức Thấp, bạn có muốn lưu lịch này không?",
    )
    with patch("src.api.server._get_qwen", return_value=fake_travel):
        res_tr = analyze_text(
            AnalyzeTextRequest(
                text="chạy xe cỡ mười phút tới nơi",
                use_gpu=True,
                awaiting_travel=True,
                pending_before_events=_SAMPLE_EVENTS,
                client_today="2027-01-02",
            )
        )
    assert res_tr["awaiting_travel"] is False
    assert len(res_tr["proposed_events"]) == 2

    # 5. Semantic out_of_scope ('chỉ giúp mình nấu phở bò')
    fake_oos = _SemanticFakeQwen(
        {"intent": "out_of_scope"},
        nlg_reply="Xin lỗi, nội dung này ngoài phạm vi hỗ trợ xếp lịch học và ca làm của TimeManager AI.",
    )
    with patch("src.api.server._get_qwen", return_value=fake_oos):
        res_oos = analyze_text(
            AnalyzeTextRequest(
                text="chỉ giúp mình nấu phở bò",
                use_gpu=True,
                client_today="2027-01-02",
            )
        )
    assert res_oos["is_chat"] is True
    assert "phạm vi" in res_oos["explanation_vi"].lower()


def test_semantic_nlu_multiturn_shared_location_never_loops() -> None:
    """When AI provides shared_location + full events (even with minor typo), system proceeds without looping."""
    fake_loc = _SemanticFakeQwen(
        {
            "intent": "add_or_update",
            "repeat_weeks": 3,
            "shared_location": "Hutech Thủ Đức",
            "missing_fields": ["location"],  # even if over-cautious LLM flagged location, all events have loc!
            "events": [
                {"title": "Học Bảo mật thông tin", "type": "study", "days": [2], "start": "07:30", "end": "11:30", "loc": "Hutech Thủ Đức", "fixed": True},
                {"title": "Học AI", "type": "study", "days": [2], "start": "12:30", "end": "16:30", "loc": "Hute Duc Thủ Đức", "fixed": True},
            ],
        },
        nlg_reply="Mình đã xếp lịch học Bảo mật thông tin và AI tại Hutech Thủ Đức cho 3 tuần liên tiếp. Hai buổi cách nhau 60 phút nghỉ nên khá ổn, mức áp lực ở mức Thấp, bạn có muốn lưu lịch này không?",
    )
    with patch("src.api.server._get_qwen", return_value=fake_loc):
        res = analyze_text(
            AnalyzeTextRequest(
                text="học cùng tòa nhà hutech thủ đức",
                use_gpu=True,
                pending_draft_text="sáng thứ 2 học bảo mật thông tin, chiều thứ 2 học AI, tôi học 3 tuần liên tiếp. sáng 7h30-11h30 chiều 12h30-4h30",
                client_today="2027-01-02",
            )
        )
    assert res.get("is_chat", False) is False
    assert res["awaiting_travel"] is False  # typo 'Hute Duc Thủ Đức' snapped to 'Hutech Thủ Đức' -> zero false travel prompt!
    assert len(res["proposed_events"]) == 6  # 2 events x 3 weeks
    assert all(ev["location_id"] == "Hutech Thủ Đức" for ev in res["proposed_events"])

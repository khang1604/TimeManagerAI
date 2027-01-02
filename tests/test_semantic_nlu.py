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
                {"title": "Học Bảo mật thông tin", "type": "study", "days": ["Thứ 2"], "start": "07:30", "end": "11:30", "loc": "Hutech Thủ Đức", "fixed": True},
                {"title": "Học AI", "type": "study", "days": ["Thứ 2"], "start": "12:30", "end": "16:30", "loc": "Hute Duc Thủ Đức", "fixed": True},
                {"title": "Học CSDL", "type": "study", "days": ["Thứ 3"], "start": "07:30", "end": "11:30", "loc": "Hutech Thủ Đức", "fixed": True},
                {"title": "Học Thực hành", "type": "study", "days": ["Thứ 6"], "start": "07:30", "end": "11:30", "loc": "Hutech Thủ Đức", "fixed": True},
            ],
        },
        nlg_reply="Mình đã xếp lịch học 4 môn tại Hutech Thủ Đức cho 3 tuần liên tiếp. Mức áp lực hiện ở mức Thấp, bạn có muốn lưu lịch này không?",
    )
    with patch("src.api.server._get_qwen", return_value=fake_loc):
        res = analyze_text(
            AnalyzeTextRequest(
                text="học cùng tòa nhà hutech thủ đức",
                use_gpu=True,
                pending_draft_text="sáng thứ 2 học bảo mật thông tin, chiều thứ 2 học AI, sáng thứ 3 học CSDL, sáng thứ 6 học thực hành, tôi học 3 tuần liên tiếp. sáng 7h30-11h30 chiều 12h30-4h30",
                client_today="2027-01-02",
            )
        )
    assert res.get("is_chat", False) is False
    assert res["awaiting_travel"] is False  # typo 'Hute Duc Thủ Đức' snapped to 'Hutech Thủ Đức' -> zero false travel prompt!
    assert len(res["proposed_events"]) == 12  # 4 events x 3 weeks
    assert all(ev["location_id"] == "Hutech Thủ Đức" for ev in res["proposed_events"])
    by_title = {}
    for ev in res["proposed_events"]:
        by_title.setdefault(ev["title"], []).append(ev["start_at"][:10])
    assert by_title["Học Bảo mật thông tin"] == ["2027-01-04", "2027-01-11", "2027-01-18"]
    assert by_title["Học AI"] == ["2027-01-04", "2027-01-11", "2027-01-18"]
    assert by_title["Học CSDL"] == ["2027-01-05", "2027-01-12", "2027-01-19"]
    assert by_title["Học Thực hành"] == ["2027-01-08", "2027-01-15", "2027-01-22"]


def test_one_month_mixed_weekly_one_off_truncated_salvage_and_vague_prompt() -> None:
    """1-month prompt expands weekly items 4x while keeping one-off dated events once; truncated JSON salvages cleanly; vague prompt asks."""
    # 1. Truncated JSON salvage recovers complete event objects safely
    truncated = (
        '{"intent":"add_or_update","repeat_weeks":4,"travel_minutes":20,"events":['
        '{"title":"Học Bảo mật","type":"study","days":["Thứ 2"],"start":"07:30","end":"11:40","loc":"E1-08.16","weekly":true},'
        '{"title":"Về quê Đồng Nai","type":"personal","date":"2027-01-16","start":"08:00","end":"20:00","loc":"Đồng Nai","weekly":false},'
        '{"title":"Bị cắt giữa chừng","type":"wor'
    )
    salvaged = parse_nlu_decision_json(truncated)
    assert salvaged is not None
    assert salvaged.intent == "add_or_update"
    assert salvaged.repeat_weeks == 4
    assert salvaged.travel_minutes == 20.0
    assert len(salvaged.events) == 2

    # 2. Mixed 1-month schedule: weekly classes/work repeat 4x, one-off trip home & workshop appear ONLY once
    fake_month = _SemanticFakeQwen(
        {
            "intent": "add_or_update",
            "repeat_until": "2027-01-31",
            "travel_minutes": 20,
            "events": [
                {"title": "Bảo mật thông tin", "type": "study", "days": ["Thứ 2"], "start": "07:30", "end": "11:40", "loc": "E1-08.16", "weekly": True, "fixed": True},
                {"title": "Làm cafe", "type": "work", "days": ["Thứ 6"], "start": "12:00", "end": "16:00", "loc": "The Coffee House Thủ Đức", "weekly": True, "fixed": False},
                {"title": "Thực hành bảo mật", "type": "study", "days": ["Thứ 6"], "start": "07:30", "end": "11:40", "loc": "E1-10.14", "weekly": True, "fixed": True},
                {"title": "Về quê Đồng Nai", "type": "personal", "date": "2027-01-16", "start": "08:00", "end": "20:00", "loc": "Đồng Nai", "weekly": False, "fixed": True},
                {"title": "Hội thảo hướng nghiệp", "type": "study", "date": "2027-01-21", "start": "08:30", "end": "11:00", "loc": "HUTECH E1", "weekly": False, "fixed": True},
            ],
        },
        nlg_reply="Mình đã xếp trọn tháng 1 gồm lịch học, ca làm (đã dời ca Thứ 6 sang 13:00–17:00 để kịp di chuyển 20 phút), hội thảo 21/01 và chuyến về quê 16/01. Mức áp lực ở mức Thấp, bạn có muốn lưu lịch này không?",
    )
    with patch("src.api.server._get_qwen", return_value=fake_month):
        res_m = analyze_text(
            AnalyzeTextRequest(
                text="Lịch tháng 1 gồm học, làm thêm, hội thảo 21/01 và về quê 16/01",
                client_today="2027-01-02",
            )
        )
    assert res_m.get("is_chat", False) is False
    # 3 weekly x 4 weeks = 12 + 2 one-off = 14 total
    assert len(res_m["proposed_events"]) == 14
    home_evs = [e for e in res_m["proposed_events"] if "Về quê" in e["title"]]
    assert [e["start_at"][:10] for e in home_evs] == ["2027-01-16"]
    ws_evs = [e for e in res_m["proposed_events"] if "Hội thảo" in e["title"]]
    assert [e["start_at"][:10] for e in ws_evs] == ["2027-01-21"]

    # 3. Vague 1-month prompt without concrete days/hours/locations -> asks clarification without inventing fake events
    fake_vague = _SemanticFakeQwen(
        {"intent": "add_or_update", "events": [], "missing_fields": ["day", "time", "location"]},
        nlg_reply="Mình hiểu tháng 1 bạn khá bận với việc học, làm thêm, thể thao và về quê, nhưng để lên lịch chính xác bạn cho mình biết rõ các ngày cụ thể, khung giờ bắt đầu–kết thúc và địa điểm từng hoạt động nhé.",
    )
    with patch("src.api.server._get_qwen", return_value=fake_vague):
        res_v = analyze_text(
            AnalyzeTextRequest(
                text="Tháng 1 này mình hơi bận, đầu tuần đi học vài buổi, giữa tuần làm thêm ở quán cafe, rảnh chơi thể thao, giữa tháng về quê ăn giỗ...",
                client_today="2027-01-02",
            )
        )
    assert res_v["needs_clarification"] is True
    assert res_v["pending_draft_text"]
    assert "ngày" in res_v["explanation_vi"].lower() and "giờ" in res_v["explanation_vi"].lower()

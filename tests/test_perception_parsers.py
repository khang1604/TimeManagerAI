"""Offline tests for text_parser and vision_parser Adapter contracts."""

from __future__ import annotations

from datetime import date
import json
import sys
from pathlib import Path
from types import SimpleNamespace

from src.perception.text_parser import (
    QwenTextBackend,
    expand_weekly_recurrence,
    extract_recurrence_spec,
    extract_user_travel_minutes,
    has_explicit_date_cue,
    parse_schedule_text,
)
from src.perception.vision_parser import OcrQwenAdapter, format_ocr_grid_lines, parse_ocr_grid_events


class _MockOcrEngine:
    def extract_lines(self, image_path: Path) -> list[str]:
        return [
            "Nhân viên | Thứ Hai",
            "An (SV001) | 13:00-17:00",
            "Bình (SV002) | 07:30-11:30",
        ]


class _MockJsonLlm:
    def generate_json(self, prompt: str) -> str:
        assert "An" in prompt
        return json.dumps(
            [
                {
                    "event_id": "IMG_001",
                    "student_id": "SV001",
                    "title": "Ca chiều",
                    "event_type": "work",
                    "start_at": "2026-12-07T13:00:00+07:00",
                    "end_at": "2026-12-07T17:00:00+07:00",
                    "location_id": "Store_Q1",
                    "is_fixed": False,
                    "priority": 2,
                    "source": "vision_parser",
                    "status": "draft",
                }
            ]
        )


def test_rule_fallback_text_parser_extracts_demo_1130() -> None:
    """Offline fallback parser handles the mandatory 11:30 scenario."""
    text = "SV001: Môn nặng 07:30-11:30, ca làm 11:30-15:30"
    events = parse_schedule_text(text)
    assert len(events) == 2
    assert events[0].event_type == "study"
    assert events[0].difficulty == 5
    assert events[1].event_type == "work"
    assert events[1].duration_minutes == 240.0


def test_ocr_qwen_adapter_contract(tmp_path: Path) -> None:
    """OcrQwenAdapter extracts and validates ScheduleEvent list from mock OCR + LLM."""
    dummy_img = tmp_path / "shift_table.png"
    dummy_img.write_bytes(b"fake-image-bytes")

    adapter = OcrQwenAdapter(ocr_engine=_MockOcrEngine(), text_llm=_MockJsonLlm())
    result = adapter.parse_image(dummy_img, target_person="An", student_id="SV001")
    assert result.backend_name == "ocr_qwen3_4b"
    assert result.valid_json is True
    assert len(result.events) == 1
    assert result.events[0].student_id == "SV001"


def test_parse_schedule_text_repairs_4bit_tz_glitch() -> None:
    """Sanitizer repairs corrupted +07:XX timezone suffix from 4-bit LLM output."""

    class _GlitchBackend:
        def generate_json(self, prompt: str) -> str:
            return json.dumps(
                [
                    {
                        "event_id": "EVT001",
                        "student_id": "SV001",
                        "title": "AI",
                        "event_type": "study",
                        "start_at": "2026-12-07T07:30:00+07:00",
                        "end_at": "2026-12-07T11:30:00+07:ัน",
                        "difficulty": 5,
                        "location_id": "Campus",
                        "is_fixed": True,
                        "priority": 1,
                        "source": "qwen3_4b",
                        "status": "confirmed",
                    }
                ]
            )

    events = parse_schedule_text("dummy", backend=_GlitchBackend())
    assert len(events) == 1
    assert events[0].end_at.hour == 11
    assert events[0].end_at.minute == 30


def test_parse_schedule_text_repairs_overnight_and_000_tz() -> None:
    """Sanitizer repairs +07:000, omitted student_id/event_type, and overnight end_at."""

    class _OvernightGlitchBackend:
        def generate_json(self, prompt: str) -> str:
            return json.dumps(
                [
                    {
                        "event_id": "1",
                        "title": "Ca đêm",
                        "start_at": "2026-12-07T22:00:00+07:00",
                        "end_at": "2026-12-07T02:00:00+07:000",
                    }
                ]
            )

    events = parse_schedule_text(
        "dummy",
        backend=_OvernightGlitchBackend(),
        default_student_id="SV009",
        default_event_type="work",
    )
    assert len(events) == 1
    assert events[0].student_id == "SV009"
    assert events[0].event_type == "work"
    assert events[0].end_at.day == 8


def test_parse_7_day_conversational_schedule_fallback() -> None:
    """Offline fallback parses 7-day Vietnamese chat with 'rưỡi', '8h-12h', and multi-day ranges."""
    text = (
        "thứ 2 học AI khá nặng từ 7 rưỡi đến 11 rưỡi ở Campus rồi chạy qua Store_Q1 làm 11 rưỡi tới 3 rưỡi chiều; "
        "thứ 3 đến thứ 6 ngày nào cũng học 8h-12h ở Campus và làm tối 18h-22h ở Store_Q1; "
        "thứ 7 làm ca đêm 22h đến 2h sáng ở Store_Q1; chủ nhật học nhóm 14h-17h"
    )
    events = parse_schedule_text(text, base_date="2026-12-07")
    assert len(events) == 12
    assert {e.start_at.date().day for e in events} == {7, 8, 9, 10, 11, 12, 13}


def test_parse_compact_ai_days_format() -> None:
    """Compact Qwen3-4B JSON format using days:[2..8] expands into full ScheduleEvents."""

    class _CompactAiBackend:
        def generate_json(self, prompt: str) -> str:
            return json.dumps(
                [
                    {"title": "Học AI", "type": "study", "days": [2], "start": "07:30", "end": "11:30", "diff": 5, "loc": "Campus", "fixed": True},
                    {"title": "Học", "type": "study", "days": [3, 4, 5, 6], "start": "08:00", "end": "12:00", "loc": "Campus", "fixed": True},
                    {"title": "Ca đêm", "type": "work", "days": [7], "start": "22:00", "end": "02:00", "loc": "Store_Q1", "fixed": False},
                ]
            )

    events = parse_schedule_text("dummy", backend=_CompactAiBackend(), base_date="2026-12-07")
    assert len(events) == 6
    assert events[0].difficulty == 5
    assert events[-1].end_at.day == 13


def test_qwen_text_backend_loads_lora_when_present_and_falls_back(tmp_path: Path, monkeypatch) -> None:
    """QwenTextBackend wraps the base model with PeftModel if adapter_config.json exists."""
    base_model = object()
    lora_model = object()
    peft_calls: list[tuple[object, str]] = []

    class _FakeAutoTokenizer:
        @staticmethod
        def from_pretrained(model_id: str) -> str:
            return f"tok:{model_id}"

    class _FakeAutoModel:
        @staticmethod
        def from_pretrained(model_id: str, **kwargs) -> object:
            return base_model

    class _FakePeftModel:
        @staticmethod
        def from_pretrained(model: object, adapter_path: str) -> object:
            peft_calls.append((model, adapter_path))
            return lora_model

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(float16="fp16"))
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            AutoModelForCausalLM=_FakeAutoModel,
            AutoTokenizer=_FakeAutoTokenizer,
            BitsAndBytesConfig=lambda **kwargs: kwargs,
        ),
    )
    monkeypatch.setitem(sys.modules, "peft", SimpleNamespace(PeftModel=_FakePeftModel))

    # Case 1: missing adapter_config.json -> base model fallback
    missing_dir = tmp_path / "missing_lora"
    backend_base = QwenTextBackend(load_in_4bit=False, lora_path=missing_dir)
    backend_base._ensure_loaded()
    assert backend_base._model is base_model
    assert peft_calls == []

    # Case 2: adapter_config.json exists -> PeftModel wraps base_model
    adapter_dir = tmp_path / "lora_best"
    adapter_dir.mkdir()
    (adapter_dir / "adapter_config.json").write_text("{}", encoding="utf-8")
    monkeypatch.setenv("TIMEMANAGER_LORA_PATH", str(adapter_dir))
    backend_lora = QwenTextBackend(load_in_4bit=False)
    backend_lora._ensure_loaded()
    assert backend_lora._model is lora_model
    assert peft_calls == [(base_model, str(adapter_dir))]


def test_repair_5h_chieu_and_trailing_preposition_title() -> None:
    """Repair 4-bit LLM off-by-one '5h chiều' -> 17:00 and strip trailing 'từ' from title, plus offline fallback."""

    class _Glitch5hBackend:
        def generate_json(self, prompt: str) -> str:
            return json.dumps(
                [
                    {
                        "title": "Học từ",
                        "type": "study",
                        "days": [4],
                        "start": "07:30",
                        "end": "18:00",
                        "loc": "trường HUTECH quận 9",
                        "fixed": True,
                    }
                ],
                ensure_ascii=False,
            )

    raw = "Thứ 4 tôi học từ sáng đến 5h chiều ở trường HUTECH quận 9 thì có nên làm ca tối ko"
    prompt = f"Trích xuất JSON.\nVăn bản: {raw}"

    llm_events = parse_schedule_text(prompt, backend=_Glitch5hBackend())
    assert len(llm_events) == 1
    assert llm_events[0].title == "Học"
    assert llm_events[0].start_at.strftime("%H:%M") == "07:30"
    assert llm_events[0].end_at.strftime("%H:%M") == "17:00"

    offline_events = parse_schedule_text(raw, backend=None)
    assert len(offline_events) == 1
    assert offline_events[0].event_type == "study"
    assert offline_events[0].start_at.strftime("%H:%M") == "07:30"
    assert offline_events[0].end_at.strftime("%H:%M") == "17:00"


def test_extract_user_travel_minutes_and_realtime_dates() -> None:
    """Verify user travel time parsing and exact calendar date synchronization."""
    assert extract_user_travel_minutes("di chuyển 25 phút") == 25.0
    assert extract_user_travel_minutes("chạy qua mất 1 tiếng rưỡi") == 90.0
    assert extract_user_travel_minutes("mất 20p đi lại") == 20.0
    assert extract_user_travel_minutes("Thứ 2 học 07:30-11:30") is None

    events = parse_schedule_text(
        "hôm nay học 08:00-11:00; ngày mai làm ca 14:00-18:00; ngày 20/05 học 07:30-11:30",
        backend=None,
        reference_date=date(2026, 5, 6),
    )
    assert [e.start_at.date().isoformat() for e in events] == ["2026-05-06", "2026-05-07", "2026-05-20"]

    # Mock LLM omitting 'date' on a 'Ngày mai' prompt -> deterministically anchored to tomorrow
    class _ForgotTomorrowDateBackend:
        def generate_json(self, prompt: str) -> str:
            return json.dumps(
                [
                    {"title": "Học Bảo mật", "type": "study", "days": [2], "start": "08:00", "end": "11:00", "loc": "E1-08.16", "fixed": True},
                    {"title": "Đi làm thêm", "type": "work", "days": [2], "start": "13:00", "end": "17:00", "loc": "Q9", "fixed": False},
                ],
                ensure_ascii=False,
            )

    tomorrow_events = parse_schedule_text(
        "Hôm nay là 2026-12-30.\nVăn bản: Ngày mai mình có tiết Bảo mật 8h-11h ở E1-08.16, chiều đi làm thêm 13h-17h ở Q9",
        backend=_ForgotTomorrowDateBackend(),
        base_date="2026-12-28",
        reference_date=date(2026, 12, 30),
    )
    assert [e.start_at.date().isoformat() for e in tomorrow_events] == ["2026-12-31", "2026-12-31"]


def test_repair_saturday_overnight_multi_ruoi_and_clean_fallback_titles() -> None:
    """Fix Saturday overnight drift to Sunday, multi-event '3 rưỡi chiều' -> 15:30, and clean E1-08.14 fallback."""

    class _DriftedSaturdayBackend:
        def generate_json(self, prompt: str) -> str:
            return json.dumps(
                [{"title": "Làm ca đêm", "type": "work", "days": [8], "start": "22:00", "end": "02:00", "loc": "Store_Q1", "fixed": False}],
                ensure_ascii=False,
            )

    sat_events = parse_schedule_text(
        "Văn bản: Thứ 7 làm ca đêm từ 22h đến 2h sáng ở Store_Q1",
        backend=_DriftedSaturdayBackend(),
        base_date="2026-12-28",
        reference_date=date(2026, 12, 30),
    )
    assert len(sat_events) == 1
    assert sat_events[0].start_at.date().isoformat() == "2027-01-02"
    assert sat_events[0].end_at.date().isoformat() == "2027-01-03"

    class _DroppedHalfHourBackend:
        def generate_json(self, prompt: str) -> str:
            return json.dumps(
                [
                    {"title": "Học AI", "type": "study", "days": [2], "start": "07:30", "end": "11:30", "loc": "Hutech quận 9", "fixed": True},
                    {"title": "Làm ca", "type": "work", "days": [2], "start": "11:30", "end": "15:00", "loc": "quán cafe Thủ Đức", "fixed": False},
                ],
                ensure_ascii=False,
            )

    half_events = parse_schedule_text(
        "Văn bản: Thứ 2 tuần này mình học AI từ 7 rưỡi tới 11 rưỡi ở Hutech quận 9, xong chạy qua quán cafe Thủ Đức làm ca 11 rưỡi đến 3 rưỡi chiều",
        backend=_DroppedHalfHourBackend(),
        base_date="2026-12-28",
        reference_date=date(2026, 12, 30),
    )
    assert half_events[1].end_at.strftime("%H:%M") == "15:30"

    fb_events = parse_schedule_text(
        "Thứ 3 mình học Trí tuệ nhân tạo 07:30-11:30 ở Hutech, cùng thứ 3 học Bảo mật thông tin 09:00-11:30 ở E1-08.14",
        backend=None,
        base_date="2026-12-28",
        reference_date=date(2026, 12, 30),
    )
    assert len(fb_events) == 2
    assert fb_events[0].title == "Học Trí tuệ nhân tạo"
    assert fb_events[1].title == "Học Bảo mật thông tin"
    assert fb_events[1].location_id == "E1-08.14"


def test_parse_flexible_llm_hhmm_strings() -> None:
    """Compact LLM times like '7h30', '17h', '24:00' parse safely without ValueError."""

    class _FlexibleTimeBackend:
        def generate_json(self, prompt: str) -> str:
            return json.dumps(
                [
                    {"title": "Học AI", "type": "study", "days": [2], "start": "7h30", "end": "11h", "loc": "Hutech", "fixed": True},
                    {"title": "Ca tối", "type": "work", "days": [2], "start": "20:00:00", "end": "24:00", "loc": "Store_Q1", "fixed": False},
                ],
                ensure_ascii=False,
            )

    events = parse_schedule_text("dummy", backend=_FlexibleTimeBackend(), base_date="2026-12-28")
    assert len(events) == 2
    assert events[0].start_at.strftime("%H:%M") == "07:30"
    assert events[0].end_at.strftime("%H:%M") == "11:00"
    assert events[1].end_at.strftime("%H:%M") == "00:00"
    assert events[1].end_at.date().isoformat() == "2026-12-29"


def test_format_and_parse_hutech_timetable_grid_ocr(tmp_path: Path) -> None:
    """Spatial OCR grid parser strips left Tiết axis and maps HUTECH courses to exact weekday columns."""

    def _box(x0: float, y0: float, x1: float, y1: float, text: str) -> tuple[list[list[float]], str, float]:
        return ([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], text, 0.95)

    detections = [
        # Header row: Thứ 2 (cx=200), Thứ 3 (cx=400), Thứ 4 (cx=600, empty), Thứ 5 (cx=800)
        _box(160, 10, 240, 35, "Thứ 2"),
        _box(360, 10, 440, 35, "Thứ 3"),
        _box(560, 10, 640, 35, "Thứ 4"),
        _box(760, 10, 840, 35, "Thứ 5"),
        # Left Tiết axis (cx=50 < left_axis_cut=100) -> MUST be ignored
        _box(10, 50, 90, 72, "Tiết 1"),
        _box(10, 74, 90, 92, "06:40 - 07:30"),
        _box(10, 110, 90, 132, "Tiết 2"),
        _box(10, 134, 90, 152, "07:30 - 08:20"),
        # Thứ 2 morning course
        _box(120, 110, 280, 130, "Bảo mật thông tin - CMP174"),
        _box(120, 134, 280, 152, "Phòng: E1-08.16"),
        _box(120, 156, 280, 174, "Tiết: 2 - 6"),
        _box(120, 178, 280, 196, "07:30 - 11:40"),
        _box(120, 200, 280, 218, "ĐIỂM DANH : CÓ"),
        # Thứ 2 afternoon course (separated vertically)
        _box(120, 320, 280, 340, "Trí tuệ nhân tạo - CMP180"),
        _box(120, 344, 280, 362, "Phòng: E1-08.14"),
        _box(120, 366, 280, 384, "Tiết: 7 - 11"),
        _box(120, 388, 280, 406, "12:30 - 16:40"),
        # Thứ 3 morning course
        _box(320, 110, 480, 130, "Thực hành quản trị cơ sở dữ liệu - COS324"),
        _box(320, 134, 480, 152, "Phòng: E1-10.02/2"),
        _box(320, 156, 480, 174, "07:30 - 11:40"),
        # Thứ 5 morning course (Thứ 4 intentionally empty)
        _box(720, 110, 880, 130, "Thực hành bảo mật thông tin - CMP302"),
        _box(720, 134, 880, 152, "Phòng: E1-10.04/1"),
        _box(720, 156, 880, 174, "Tiết: 2 - 6"),
    ]

    lines = format_ocr_grid_lines(detections)
    assert len(lines) == 4
    assert all("06:40" not in line for line in lines)
    assert lines[0].startswith("[Thứ 2]")
    assert lines[1].startswith("[Thứ 2]")
    assert lines[2].startswith("[Thứ 3]")
    assert lines[3].startswith("[Thứ 5]")

    events = parse_ocr_grid_events(lines, student_id="SV001", base_date="2026-12-28")
    assert len(events) == 4
    assert [(e.start_at.date().isoformat(), e.start_at.strftime("%H:%M"), e.end_at.strftime("%H:%M"), e.location_id) for e in events] == [
        ("2026-12-28", "07:30", "11:40", "E1-08.16"),
        ("2026-12-28", "12:30", "16:40", "E1-08.14"),
        ("2026-12-29", "07:30", "11:40", "E1-10.02/2"),
        ("2026-12-31", "07:30", "11:40", "E1-10.04/1"),
    ]

    # Verify OcrQwenAdapter resolves structured grid lines via fast-path without calling LLM
    class _GridOcrEngine:
        def extract_lines(self, image_path: Path) -> list[str]:
            return lines

    class _FailIfCalledLlm:
        def generate_json(self, prompt: str) -> str:
            raise AssertionError("LLM should not be called when deterministic grid fast-path succeeds")

    dummy = tmp_path / "hutech.png"
    dummy.write_bytes(b"img")
    adapter = OcrQwenAdapter(ocr_engine=_GridOcrEngine(), text_llm=_FailIfCalledLlm())
    res = adapter.parse_image(dummy, target_person="An", student_id="SV001", base_date="2026-12-28")
    assert len(res.events) == 4


def test_weekly_recurrence_g_time_personal_and_bare_travel() -> None:
    """Verify 7g30 parsing, personal activity classification, future-only weekly recurrence, and bare travel."""
    assert has_explicit_date_cue("học Bảo mật 7g30 tới 11g45 ở Hutech") is False
    assert has_explicit_date_cue("vào mỗi thứ 2 hàng tuần từ bây giờ cho tới đầu tháng 2") is True

    assert extract_user_travel_minutes("45", allow_bare_duration=False) is None
    assert extract_user_travel_minutes("45", allow_bare_duration=True) == 45.0
    assert extract_user_travel_minutes("25 phút", allow_bare_duration=True) == 25.0
    assert extract_user_travel_minutes("nửa tiếng", allow_bare_duration=True) == 30.0
    assert extract_user_travel_minutes("học 8h-11h", allow_bare_duration=True) is None

    # Monday recurrence from Saturday 2027-01-02 until early Feb -> 5 future Mondays, never 2026-12-28
    today = date(2027, 1, 2)
    text_mon = "tôi học môn bảo mật thông tin từ 7g30 tới 11g45 vào mỗi thứ 2 hàng tuần từ bây giờ cho tới đầu tháng 2 ở Hutech quận 9"
    base_evs = parse_schedule_text(text_mon, backend=None, base_date="2026-12-28", reference_date=today)
    rec = extract_recurrence_spec(text_mon, reference_date=today)
    assert rec.is_weekly is True
    assert rec.until_date == date(2027, 2, 7)
    exp = expand_weekly_recurrence(base_evs, rec, reference_date=today)
    assert [e.start_at.date().isoformat() for e in exp] == [
        "2027-01-04",
        "2027-01-11",
        "2027-01-18",
        "2027-01-25",
        "2027-02-01",
    ]
    assert exp[0].start_at.strftime("%H:%M") == "07:30"
    assert exp[0].end_at.strftime("%H:%M") == "11:45"

    # Afternoon badminton without explicit end date -> 15:00-17:00 personal, 4 future Wednesdays
    text_wed = "chiều thứ 4 hàng tuần lúc 3h tới 5h tôi có lịch đi đánh cầu lông ở sân cầu Trúc Long"
    wed_base = parse_schedule_text(text_wed, backend=None, base_date="2026-12-28", reference_date=today)
    assert wed_base[0].event_type == "personal"
    assert wed_base[0].is_fixed is False
    assert wed_base[0].start_at.strftime("%H:%M") == "15:00"
    assert wed_base[0].end_at.strftime("%H:%M") == "17:00"
    wed_rec = extract_recurrence_spec(text_wed, reference_date=today)
    assert wed_rec.used_default_weeks is True
    wed_exp = expand_weekly_recurrence(wed_base, wed_rec, reference_date=today)
    assert [e.start_at.date().isoformat() for e in wed_exp] == [
        "2027-01-06",
        "2027-01-13",
        "2027-01-20",
        "2027-01-27",
    ]

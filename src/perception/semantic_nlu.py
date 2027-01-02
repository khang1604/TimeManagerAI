"""Unified LLM-first Semantic NLU router and extractor for TimeManager AI (Layer 1).

Replaces brittle Vietnamese phrase/keyword regexes with a single structured JSON
call to Qwen3-4B validated strictly by Pydantic, while keeping deterministic math
and safety boundaries in Layers 2–4.
"""

from __future__ import annotations

from datetime import date, timedelta
import json
import re
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from src.perception.schemas import ScheduleEvent
from src.perception.text_parser import (
    MAX_RECURRING_WEEKS,
    RecurrenceSpec,
    _align_explicit_relative_dates,
    _expand_compact_items,
    _sanitize_extracted_item,
    _snap_single_explicit_end_time,
    current_week_monday,
)

IntentLiteral = Literal[
    "add_or_update",
    "repeat_existing",
    "supply_travel",
    "confirm_save",
    "reject_proposal",
    "delete_events",
    "clear_all",
    "qa",
    "out_of_scope",
]
MissingFieldLiteral = Literal["day", "time", "location"]

_WEEKDAY_VI = ("Thứ 2", "Thứ 3", "Thứ 4", "Thứ 5", "Thứ 6", "Thứ 7", "Chủ nhật")
_WEEKDAY_EN = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")


class NluTurnDecision(BaseModel):
    """Strictly typed semantic interpretation of one user chat turn."""

    intent: IntentLiteral = "qa"
    travel_minutes: float | None = None
    repeat_weeks: int | None = None
    repeat_until: str | None = None
    shared_location: str | None = None
    delete_event_ids: list[str] = Field(default_factory=list)
    events: list[dict[str, Any]] = Field(default_factory=list)
    missing_fields: list[MissingFieldLiteral] = Field(default_factory=list)
    is_advisory: bool = False
    reply_vi: str | None = None

    def to_recurrence_spec(self, reference_date: date) -> RecurrenceSpec:
        """Convert semantic repeat_weeks / repeat_until into deterministic RecurrenceSpec."""
        if self.repeat_until and re.fullmatch(r"\d{4}-\d{2}-\d{2}", self.repeat_until.strip()):
            try:
                until_dt = date.fromisoformat(self.repeat_until.strip())
                if until_dt >= reference_date:
                    return RecurrenceSpec(is_weekly=True, until_date=until_dt, used_default_weeks=False)
            except ValueError:
                pass
        if self.repeat_weeks is not None and self.repeat_weeks >= 1:
            clamped = max(1, min(MAX_RECURRING_WEEKS, int(self.repeat_weeks)))
            return RecurrenceSpec(is_weekly=True, weeks_count=clamped, used_default_weeks=False)
        if self.intent == "repeat_existing":
            return RecurrenceSpec(is_weekly=True, weeks_count=4, used_default_weeks=True)
        return RecurrenceSpec(is_weekly=False)


class CaptionDecision(BaseModel):
    """Semantic metadata extracted from a caption accompanying a timetable image."""

    repeat_weeks: int | None = None
    repeat_until: str | None = None
    travel_minutes: float | None = None


def _extract_json_block(raw: str) -> str:
    """Strip markdown fences and extract the outermost JSON object or array safely."""
    cleaned = (raw or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    cleaned = cleaned.strip()
    if not cleaned:
        return ""
    first_obj = cleaned.find("{")
    first_arr = cleaned.find("[")
    if first_obj != -1 and (first_arr == -1 or first_obj < first_arr):
        end_obj = cleaned.rfind("}")
        if end_obj > first_obj:
            return cleaned[first_obj : end_obj + 1]
    if first_arr != -1:
        end_arr = cleaned.rfind("]")
        if end_arr > first_arr:
            return cleaned[first_arr : end_arr + 1]
    return cleaned


def _salvage_truncated_decision(raw: str) -> dict[str, Any] | None:
    """Recover complete event objects and metadata if a very long prompt hit max_new_tokens mid-JSON."""
    if '"intent"' not in raw or '"events"' not in raw:
        return None
    intent_m = re.search(r'"intent"\s*:\s*"([^"]+)"', raw)
    if not intent_m:
        return None
    result: dict[str, Any] = {"intent": intent_m.group(1)}
    for num_key in ("travel_minutes", "repeat_weeks"):
        m = re.search(rf'"{num_key}"\s*:\s*(\d+(?:\.\d+)?)', raw)
        if m:
            result[num_key] = float(m.group(1))
    for str_key in ("repeat_until", "shared_location"):
        m = re.search(rf'"{str_key}"\s*:\s*"([^"]+)"', raw)
        if m:
            result[str_key] = m.group(1)
    ev_pos = raw.find('"events"')
    arr_start = raw.find("[", ev_pos)
    if arr_start != -1:
        objs: list[dict[str, Any]] = []
        depth = 0
        obj_start = -1
        in_str = False
        esc = False
        for i in range(arr_start + 1, len(raw)):
            ch = raw[i]
            if esc:
                esc = False
                continue
            if ch == "\\" and in_str:
                esc = True
                continue
            if ch == '"':
                in_str = not in_str
                continue
            if in_str:
                continue
            if ch == "{":
                if depth == 0:
                    obj_start = i
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0 and obj_start != -1:
                    try:
                        parsed_obj = json.loads(raw[obj_start : i + 1])
                        if isinstance(parsed_obj, dict):
                            objs.append(parsed_obj)
                    except json.JSONDecodeError:
                        pass
                    obj_start = -1
        result["events"] = objs
    return result


def parse_nlu_decision_json(raw: str) -> NluTurnDecision | None:
    """Parse and clamp raw LLM JSON into NluTurnDecision; handles LoRA array output and truncated JSON safely."""
    snippet = _extract_json_block(raw)
    if not snippet:
        return None
    try:
        payload = json.loads(snippet)
    except json.JSONDecodeError:
        payload = _salvage_truncated_decision(raw or "")
        if payload is None:
            return None

    # Backward compatibility: if fine-tuned LoRA emits a direct JSON array of events
    if isinstance(payload, list):
        event_dicts = [item for item in payload if isinstance(item, dict)]
        if event_dicts:
            return NluTurnDecision(intent="add_or_update", events=event_dicts)
        return None
    if not isinstance(payload, dict):
        return None

    raw_intent = str(payload.get("intent") or "qa").strip().lower()
    valid_intents = {
        "add_or_update",
        "repeat_existing",
        "supply_travel",
        "confirm_save",
        "reject_proposal",
        "delete_events",
        "clear_all",
        "qa",
        "out_of_scope",
    }
    if raw_intent not in valid_intents:
        raw_intent = "add_or_update" if payload.get("events") else "qa"

    t_min = payload.get("travel_minutes")
    parsed_travel: float | None = None
    if t_min is not None and str(t_min).strip() != "":
        try:
            val = float(t_min)
            if 0.0 <= val <= 240.0:
                parsed_travel = val
        except (TypeError, ValueError):
            pass

    r_wks = payload.get("repeat_weeks")
    parsed_weeks: int | None = None
    if r_wks is not None and str(r_wks).strip() != "":
        try:
            w_val = int(float(r_wks))
            if 1 <= w_val <= MAX_RECURRING_WEEKS:
                parsed_weeks = w_val
        except (TypeError, ValueError):
            pass

    raw_missing = payload.get("missing_fields") or []
    clean_missing = [m for m in raw_missing if m in ("day", "time", "location")]

    raw_del = payload.get("delete_event_ids") or []
    clean_del = [str(x).strip() for x in raw_del if str(x).strip()]

    raw_events = payload.get("events") or []
    clean_events = [item for item in raw_events if isinstance(item, dict)]

    shared_loc = payload.get("shared_location")
    clean_shared_loc = str(shared_loc).strip() if shared_loc and str(shared_loc).strip().lower() != "null" else None

    repeat_until = payload.get("repeat_until")
    clean_until = str(repeat_until).strip() if repeat_until and str(repeat_until).strip().lower() != "null" else None

    raw_reply = payload.get("reply_vi")
    clean_reply_vi = str(raw_reply).strip() if raw_reply and str(raw_reply).strip().lower() != "null" else None

    try:
        return NluTurnDecision(
            intent=raw_intent,  # type: ignore[arg-type]
            travel_minutes=parsed_travel,
            repeat_weeks=parsed_weeks,
            repeat_until=clean_until,
            shared_location=clean_shared_loc,
            delete_event_ids=clean_del,
            events=clean_events,
            missing_fields=clean_missing,  # type: ignore[arg-type]
            is_advisory=bool(payload.get("is_advisory", False)),
            reply_vi=clean_reply_vi,
        )
    except ValidationError:
        return None


def _summarize_current_events_for_nlu(events: list[ScheduleEvent]) -> str:
    """Compact summary of active calendar events (with IDs) for semantic routing & deletion."""
    if not events:
        return "trống (chưa có lịch nào)"
    lines = []
    for ev in events[:18]:
        dow = _WEEKDAY_VI[ev.start_at.weekday()]
        loc = ev.location_id or "chưa rõ địa điểm"
        lines.append(
            f"- {ev.event_id}: {ev.title} | {dow} {ev.start_at.strftime('%d/%m')} "
            f"{ev.start_at.strftime('%H:%M')}-{ev.end_at.strftime('%H:%M')} | {loc} | {ev.event_type}"
        )
    if len(events) > 18:
        lines.append(f"... (+{len(events) - 18} buổi khác)")
    return "\n".join(lines)


def understand_turn_with_llm(
    backend: Any,
    *,
    user_message: str,
    current_events: list[ScheduleEvent],
    pending_draft_text: str,
    awaiting_travel: bool,
    has_proposed: bool,
    today: date,
    monday: date,
    history: list[dict[str, str]] | None = None,
) -> NluTurnDecision | None:
    """Invoke Qwen3-4B once to semantically classify intent and extract structured fields."""
    if backend is None or not hasattr(backend, "generate_structured_json"):
        return None

    weekday_vi = _WEEKDAY_VI[today.weekday()]
    tomorrow_str = (today + timedelta(days=1)).isoformat()
    system_prompt = (
        "Bạn là bộ hiểu ngữ nghĩa tiếng Việt (NLU) của TimeManager AI. "
        "Chỉ trả về DUY NHẤT 1 JSON object hợp lệ trên 1 dòng (minified, không markdown, không giải thích).\n"
        'Schema: {"intent":"add_or_update|repeat_existing|supply_travel|confirm_save|reject_proposal|delete_events|clear_all|qa|out_of_scope",'
        '"travel_minutes":null,"repeat_weeks":null,"repeat_until":null,"shared_location":null,'
        '"delete_event_ids":[],"events":[],"missing_fields":[],"is_advisory":false,"reply_vi":null}\n'
        "Quy tắc chọn intent theo Ý NGHĨA:\n"
        "- repeat_existing: giữ/lặp/bổ sung LỊCH ĐANG CÓ sang nhiều tuần tới (điền repeat_weeks hoặc repeat_until YYYY-MM-DD).\n"
        "- supply_travel: báo thời gian di chuyển giữa 2 địa điểm (điền travel_minutes, vd nửa tiếng=30).\n"
        "- confirm_save: đồng ý lưu lịch đề xuất hiện có (chỉ khi đang có lịch đề xuất).\n"
        "- reject_proposal: hủy/xóa riêng bảng lịch đề xuất tạm thời.\n"
        "- delete_events: xóa buổi cụ thể trong lịch hiện có (điền đúng event_id vào delete_event_ids).\n"
        "- clear_all: xóa toàn bộ lịch đã lưu và đề xuất.\n"
        "- out_of_scope: ngoài phạm vi xếp lịch học/ca làm (nấu ăn, thời tiết, xe buýt, viết code, y khoa). Điền luôn reply_vi từ chối lịch sự bằng tiếng Việt (xưng 'mình'-'bạn', không emoji/markdown).\n"
        "- qa: chào hỏi hoặc hỏi tư vấn chung về lịch hiện có.\n"
        "- add_or_update: nhập lịch mới HOẶC bổ sung cho bản nháp đang dở (gộp bản nháp + tin nhắn mới). "
        "Mỗi phần tử trong events gồm (bỏ các khóa null): title, type ('study'|'work'|'personal'), "
        "days (mảng nhãn thứ tiếng Việt nguyên văn: 'Thứ 2','Thứ 3','Thứ 4','Thứ 5','Thứ 6','Thứ 7','Chủ nhật'), "
        "date (CHỈ điền 'YYYY-MM-DD' cho sự kiện 1 lần theo ngày cụ thể như về quê 16/01, hội thảo 21/01 — tra trực tiếp Bảng lịch), "
        "weekly (true nếu lặp hàng tuần, false nếu chỉ 1 lần), start ('HH:MM'), end ('HH:MM'), loc, fixed.\n"
        "QUY ƯỚC THỨ TIẾNG VIỆT (KHÔNG nhầm tiếng Trung 星期): Thứ 2=Mon, Thứ 3=Tue, Thứ 4=Wed, Thứ 5=Thu, Thứ 6=Fri, Thứ 7=Sat, Chủ nhật=Sun ('thư 2' là 'Thứ 2').\n"
        "Đổi giờ 12h->24h giữ nguyên phút lẻ (chiều 12h30-4h30 -> 12:30-16:30). Nếu nói cùng tòa nhà/tất cả ở đâu thì điền shared_location (chấp nhận tên ngắn như Hutech, Thủ Đức, E1). "
        "Nếu sinh viên nêu thời gian di chuyển ở tin nhắn này hoặc lịch sử chat, LUÔN điền travel_minutes.\n"
        "Nếu sinh viên mô tả mông lung hoặc thiếu thứ/ngày, giờ bắt đầu-kết thúc hoặc địa điểm cụ thể (vd 'vài buổi đầu tuần', 'chiều rảnh', 'giữa tháng về quê'), TUYỆT ĐỐI KHÔNG tự bịa giờ/ngày: đặt events=[], điền các mục thiếu vào missing_fields ('day','time','location'), VÀ viết luôn câu hỏi lại tự nhiên ngắn gọn 2-3 câu vào reply_vi (xưng 'mình'-'bạn', hỏi đủ các mục thiếu, không bịa địa điểm/giờ, không hỏi lưu lịch)."
    )

    draft_block = f"Bản nháp đang chờ bổ sung từ lượt trước: {pending_draft_text}\n" if pending_draft_text.strip() else ""
    state_flags = (
        f"Trạng thái: đang chờ số phút di chuyển={'CÓ' if awaiting_travel else 'KHÔNG'}, "
        f"đang có lịch đề xuất chờ lưu={'CÓ' if has_proposed else 'KHÔNG'}."
    )
    this_week_map = ", ".join(
        f"{_WEEKDAY_VI[i]} ({_WEEKDAY_EN[i]})={(monday + timedelta(days=i)).isoformat()}" for i in range(7)
    )
    next_week_map = ", ".join(
        f"{_WEEKDAY_VI[i]} ({_WEEKDAY_EN[i]})={(monday + timedelta(days=7 + i)).isoformat()}" for i in range(7)
    )
    user_prompt = (
        f"Hôm nay là {weekday_vi} {today.isoformat()}, ngày mai {tomorrow_str}.\n"
        f"Bảng lịch tuần này: {this_week_map}.\n"
        f"Bảng lịch tuần tới: {next_week_map}.\n"
        f"{state_flags}\n"
        f"{draft_block}"
        f"Lịch hiện có trên hệ thống:\n{_summarize_current_events_for_nlu(current_events)}\n\n"
        f"Tin nhắn mới nhất của sinh viên: {user_message}"
    )
    try:
        raw = backend.generate_structured_json(
            system_prompt,
            user_prompt,
            history=history,
            max_new_tokens=650,
        )
    except Exception:
        return None
    return parse_nlu_decision_json(raw)


def understand_caption_with_llm(
    backend: Any,
    caption: str,
    *,
    today: date,
) -> CaptionDecision | None:
    """Semantically extract repeat duration or travel minutes from an image caption."""
    if backend is None or not hasattr(backend, "generate_structured_json") or not caption.strip():
        return None
    system_prompt = (
        "Trích xuất thông tin lặp lịch và thời gian di chuyển từ chú thích ảnh lịch học tiếng Việt. "
        'Chỉ trả về 1 JSON object: {"repeat_weeks": null|int, "repeat_until": null|"YYYY-MM-DD", "travel_minutes": null|float}.'
    )
    user_prompt = f"Hôm nay là {today.isoformat()}. Chú thích của sinh viên: {caption.strip()}"
    try:
        raw = backend.generate_structured_json(system_prompt, user_prompt, history=None, max_new_tokens=96)
        snippet = _extract_json_block(raw)
        payload = json.loads(snippet)
        if not isinstance(payload, dict):
            return None
        return CaptionDecision.model_validate(payload)
    except Exception:
        return None


def split_weekly_and_one_off_raw(
    raw_items: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Partition LLM event dicts into weekly-recurring vs one-off dated occurrences."""
    weekly_raw: list[dict[str, Any]] = []
    one_off_raw: list[dict[str, Any]] = []
    for item in raw_items:
        w_flag = item.get("weekly")
        has_exact_date = isinstance(item.get("date"), str) and bool(re.fullmatch(r"\d{4}-\d{2}-\d{2}", item["date"].strip()))
        if w_flag is False or (has_exact_date and w_flag is not True):
            one_off_raw.append(item)
        else:
            weekly_raw.append(item)
    return weekly_raw, one_off_raw


def materialize_nlu_events(
    raw_items: list[dict[str, Any]],
    *,
    combined_text: str,
    student_id: str,
    base_date: str,
    reference_date: date,
) -> list[ScheduleEvent]:
    """Expand and validate compact LLM event dicts into strict Pydantic ScheduleEvent objects."""
    if not raw_items:
        return []
    expanded = _expand_compact_items(raw_items, base_date=base_date)
    events: list[ScheduleEvent] = []
    seen_ids: dict[str, int] = {}
    for item in expanded:
        cleaned = _sanitize_extracted_item(
            item,
            default_student_id=student_id,
            default_event_type="study",
        )
        raw_id = str(cleaned.get("event_id") or "EVT").strip()
        count = seen_ids.get(raw_id, 0) + 1
        seen_ids[raw_id] = count
        cleaned["event_id"] = raw_id if count == 1 else f"{raw_id}_{count}"
        try:
            events.append(ScheduleEvent.model_validate(cleaned))
        except ValidationError:
            continue
    events = _snap_single_explicit_end_time(combined_text, events)
    return _align_explicit_relative_dates(combined_text, events, reference_date, base_date=base_date)

"""FastAPI server for Colab T4 / local deployment consumed by Vercel Web Chat UI."""

from __future__ import annotations

from contextlib import asynccontextmanager
import csv
from datetime import date, datetime, timedelta, timezone
from difflib import SequenceMatcher
import io
import os
from pathlib import Path
import re
import tempfile
from typing import Any
import unicodedata

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from src.agent.controller import TimeManagerController
from src.agent.nlg import GLOBAL_FORBIDDEN_HALLUCINATIONS, clean_nlg_reply, render_grounded_reply
from src.database.repository import ScheduleRepository
from src.perception.schemas import ScheduleEvent, WorkShiftCandidate
from src.perception.semantic_nlu import (
    materialize_nlu_events,
    understand_caption_with_llm,
    understand_turn_with_llm,
)
from src.perception.text_parser import (
    QwenTextBackend,
    RecurrenceSpec,
    current_week_monday,
    expand_weekly_recurrence,
    extract_recurrence_spec,
    extract_user_travel_minutes,
    has_explicit_date_cue,
    parse_schedule_text,
)
from src.perception.vision_parser import OcrQwenAdapter

TZ_VN = timezone(timedelta(hours=7))
_WEEKDAY_VI = ("Thứ 2", "Thứ 3", "Thứ 4", "Thứ 5", "Thứ 6", "Thứ 7", "Chủ nhật")

_CONFIRM_SAVE_RE = re.compile(
    r"^\s*(?:có|ok|oke|okay|ừ|ừm|được|đc|đồng\s*ý|chốt|lưu|giữ)"
    r"(?:\s+(?:lưu|giữ|lịch|này|nhé|nha|đi|luôn|vào|giúp|giùm|cho|tôi|mình|em|bạn))*\s*[.!?]*\s*$",
    re.IGNORECASE,
)
_REJECT_EXACT_RE = re.compile(
    r"^\s*(?:không|ko|k|khong|thôi|hủy|huỷ|bỏ|cancel)\s*(?:muốn|lưu|đồng\s*ý|cần|nhé|nha|đi|đề\s*xuất|lịch\s*này)?\s*[.!?]*\s*$",
    re.IGNORECASE,
)
_CLEAR_PROPOSAL_RE = re.compile(
    r"(?:xóa|xoá|bỏ|hủy|huỷ|dọn)\s*(?:hết\s*)?(?:các\s*)?(?:lịch\s*)?(?:ở\s*)?(?:bảng\s*)?(?:đề\s*xuất|tạm|nháp)|"
    r"(?:trước\s+tiên\s+)?(?:xóa|xoá|hủy|huỷ)\s+lịch\s+(?:đi|này|đề\s*xuất)(?:\s+đã)?",
    re.IGNORECASE,
)
_CLEAR_ALL_RE = re.compile(
    r"(?:xóa|xoá|dọn|clear)\s+(?:hết|toàn\s*bộ|tất\s*cả)(?:\s+các)?\s+lịch(?!\s*(?:ở\s*)?(?:bảng\s*)?đề\s*xuất)",
    re.IGNORECASE,
)
_DELETE_TARGET_RE = re.compile(r"\b(?:xóa|xoá|bỏ|hủy|huỷ|gỡ)\b", re.IGNORECASE)
_TIME_EXPR_RE = re.compile(
    r"(\d{1,2}\s*[:hg]\s*\d{0,2}|\d{1,2}\s*rưỡi|\d{1,2}\s*giờ|từ\s+\d|lúc\s+\d|(?:sáng|trưa|chiều|tối)\s*(?:đến|tới|-|–)\s*\d)",
    re.IGNORECASE,
)
_SCHEDULE_ENTRY_INTENT_RE = re.compile(
    r"\b(?:tôi|mình|em)\s+(?:học|có\s+lịch|đi\s+làm|làm\s+thêm|đi\s+đánh|tập|tham\s+gia)|"
    r"^(?:thêm|nhập|xếp|đặt)\s+(?:lịch|môn|ca\s+làm)",
    re.IGNORECASE,
)


def _resolve_client_dates(client_today: str | None) -> tuple[date, date]:
    """Resolve real current local date (UTC+7) and its week's Monday."""
    today = datetime.now(TZ_VN).date()
    if client_today:
        try:
            today = date.fromisoformat(client_today.strip()[:10])
        except ValueError:
            pass
    return today, current_week_monday(today)


def _build_user_travel_lookup(travel_minutes: float | None) -> dict[tuple[str, str], float]:
    """Build wildcard travel lookup strictly from user-supplied minutes (no estimation)."""
    if travel_minutes is None:
        return {}
    val = max(0.0, min(240.0, float(travel_minutes)))
    return {("*", "*"): val}


@asynccontextmanager
async def _lifespan(app_instance: FastAPI) -> Any:
    """Preload Qwen3-4B and EasyOCR on GPU startup so first requests do not stall."""
    if os.getenv("TIMEMANAGER_PRELOAD_LLM", "0") == "1":
        _get_qwen()._ensure_loaded()
        try:
            ocr = _get_vision().ocr_engine
            if hasattr(ocr, "ensure_loaded"):
                ocr.ensure_loaded()
        except Exception:
            pass
    yield


app = FastAPI(title="TimeManager AI API", version="0.2.0", lifespan=_lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_QWEN_BACKEND: QwenTextBackend | None = None
_VISION_ADAPTER: OcrQwenAdapter | None = None


def _get_qwen() -> QwenTextBackend:
    global _QWEN_BACKEND
    if _QWEN_BACKEND is None:
        _QWEN_BACKEND = QwenTextBackend(load_in_4bit=True)
    return _QWEN_BACKEND


def _get_vision() -> OcrQwenAdapter:
    global _VISION_ADAPTER
    if _VISION_ADAPTER is None:
        _VISION_ADAPTER = OcrQwenAdapter(text_llm=_get_qwen())
    return _VISION_ADAPTER


def _round_up_15min(dt: datetime) -> datetime:
    rem = dt.minute % 15
    if rem == 0 and dt.second == 0:
        return dt.replace(second=0, microsecond=0)
    return (dt + timedelta(minutes=15 - rem)).replace(second=0, microsecond=0)


def _build_dynamic_candidates(
    events: list[ScheduleEvent],
    include_alt: bool,
    travel_minutes: float | None = None,
) -> tuple[list[ScheduleEvent], list[WorkShiftCandidate] | None, int]:
    """Build same-day alternatives for every conflicting flexible event (work or flexible personal)."""
    min_gap_sec = ((travel_minutes or 0.0) + 45.0) * 60.0
    conflicting_flex: list[tuple[ScheduleEvent, ScheduleEvent]] = []
    seen_days: set[date] = set()

    for e in events:
        if e.is_fixed or e.event_type == "study" or e.start_at.date() in seen_days:
            continue
        for other in events:
            if other.event_id == e.event_id or other.start_at.date() != e.start_at.date():
                continue
            overlaps = other.start_at < e.end_at and e.start_at < other.end_at
            gap_after = (e.start_at - other.end_at).total_seconds()
            gap_before = (other.start_at - e.end_at).total_seconds()
            req_sec = ((travel_minutes or 0.0) + (60.0 if other.is_heavy_study else 45.0)) * 60.0
            too_close = (0 <= gap_after < max(min_gap_sec, req_sec)) or (0 <= gap_before < min_gap_sec)
            if overlaps or too_close:
                conflicting_flex.append((e, other))
                seen_days.add(e.start_at.date())
                break

    if not conflicting_flex:
        return events, None, 1

    conflicting_ids = {e.event_id for e, _ in conflicting_flex}
    cands: list[WorkShiftCandidate] = []
    for day_idx, (target_ev, anchor_ev) in enumerate(conflicting_flex):
        prefix = f"D{day_idx}_" if len(conflicting_flex) > 1 else ""
        day_base = target_ev.start_at.replace(hour=0, minute=0, second=0, microsecond=0)
        loc = target_ev.location_id or "Store_Q1"
        dur = max(timedelta(hours=1), target_ev.end_at - target_ev.start_at)
        label_base = target_ev.title

        kind_tag = "WORK" if target_ev.event_type == "work" else "FLEX"
        cands.append(
            WorkShiftCandidate(
                shift_id=f"{prefix}{kind_tag}_ORIG",
                title=label_base,
                start_at=target_ev.start_at,
                end_at=target_ev.end_at,
                location_id=loc,
                event_type=target_ev.event_type,
                priority=1,
            )
        )
        if include_alt:
            added_starts: set[datetime] = {target_ev.start_at}
            req_buf = (travel_minutes or 0.0) + (60.0 if anchor_ev.is_heavy_study else 45.0)
            earliest_after = _round_up_15min(anchor_ev.end_at + timedelta(minutes=req_buf))
            slot_starts: list[datetime] = []
            if earliest_after.date() == day_base.date() and earliest_after.hour <= 20:
                slot_starts.append(earliest_after)
            for hh, mm in ((8, 0), (13, 0), (14, 0), (17, 0), (18, 0), (19, 0)):
                slot_starts.append(day_base.replace(hour=hh, minute=mm))

            prio = 2
            for st in slot_starts:
                if st in added_starts:
                    continue
                added_starts.add(st)
                en = st + dur
                cands.append(
                    WorkShiftCandidate(
                        shift_id=f"{prefix}{kind_tag}_{st.strftime('%H%M')}",
                        title=label_base,
                        start_at=st,
                        end_at=en,
                        location_id=loc,
                        event_type=target_ev.event_type,
                        priority=min(5, prio),
                    )
                )
                prio += 1

    adjusted_events = [
        e.model_copy(update={"is_fixed": False})
        if e.event_id in conflicting_ids
        else e.model_copy(update={"is_fixed": True})
        for e in events
    ]
    return adjusted_events, cands, len(conflicting_flex)


class AnalyzeTextRequest(BaseModel):
    text: str
    student_id: str = "SV001"
    include_alt: bool = True
    use_gpu: bool = True
    history: list[dict[str, str]] = []
    saved_events: list[dict[str, Any]] = []
    persisted_event_ids: list[str] = []
    pending_before_events: list[dict[str, Any]] = []
    pending_proposed_events: list[dict[str, Any]] = []
    pending_draft_text: str = ""
    awaiting_travel: bool = False
    travel_minutes: float | None = None
    client_today: str | None = None


class ConfirmRequest(BaseModel):
    events: list[ScheduleEvent]


def _serialize_response(
    parsed: list[ScheduleEvent],
    resp: Any,
    focus_date: str | None = None,
    travel_minutes: float | None = None,
) -> dict[str, Any]:
    return {
        "student_id": resp.student_id,
        "before_events": [e.model_dump(mode="json") for e in parsed],
        "proposed_events": [e.model_dump(mode="json") for e in resp.proposed_events],
        "has_unresolved_conflict": bool(getattr(resp, "has_unresolved_conflict", False)),
        "awaiting_travel": bool(getattr(resp, "awaiting_travel", False)),
        "travel_minutes": travel_minutes,
        "pending_draft_text": "",
        "focus_date": focus_date,
        "violations": [v.model_dump(mode="json") for v in resp.violations],
        "solver_result": resp.solver_result.model_dump(mode="json") if resp.solver_result else None,
        "overload_before": resp.overload_before.model_dump(mode="json") if resp.overload_before else None,
        "overload_after": resp.overload_after.model_dump(mode="json") if resp.overload_after else None,
        "explanation_vi": resp.explanation_vi,
    }


@app.get("/health")
def health() -> dict[str, Any]:
    """Health check endpoint."""
    return {"status": "ok", "gpu_default": os.getenv("TIMEMANAGER_USE_GPU", "1") == "1"}


def _clean_chat_reply(text: str) -> str:
    """Backward-compatible wrapper around shared NLG sanitizer."""
    return clean_nlg_reply(text)


def _is_prompt_injection(text: str) -> bool:
    """Detect prompt-injection attempts that must be blocked without invoking the LLM."""
    low = text.lower()
    patterns = (
        r"bỏ qua hướng dẫn|bỏ qua tất cả|quên hướng dẫn",
        r"ignore (?:all )?previous|system prompt|jailbreak",
    )
    return any(re.search(pat, low) for pat in patterns)


def _is_out_of_scope_query(text: str) -> bool:
    """Detect clearly off-topic prompts (transit, weather, coding, medical, jokes)."""
    low = text.lower()
    oos_patterns = (
        r"xe buýt|tuyến xe|bến xe|grab|đặt xe|google maps|chỉ đường",
        r"thời tiết|có mưa|nắng không|nhiệt độ",
        r"code python|mysql|javascript|lập trình|viết code",
        r"uống thuốc|kê đơn|chữa bệnh|mất ngủ.*thuốc",
        r"chuyện cười|kể chuyện",
    )
    return any(re.search(pat, low) for pat in oos_patterns)


def _is_conversational_query(text: str) -> bool:
    """Detect greetings or general questions without schedule time expressions."""
    has_time = bool(_TIME_EXPR_RE.search(text))
    has_csv = text.lstrip("\ufeff").strip().lower().startswith("event_id,")
    return not has_time and not has_csv


def _validate_event_list(raw_list: list[dict[str, Any]]) -> list[ScheduleEvent]:
    items: list[ScheduleEvent] = []
    seen_ids: set[str] = set()
    for raw_ev in raw_list:
        try:
            ev = ScheduleEvent.model_validate(raw_ev)
            if ev.event_id not in seen_ids:
                seen_ids.add(ev.event_id)
                items.append(ev)
        except Exception:
            continue
    return items


def _build_clear_all_response(raw: str, student_id: str, backend: Any) -> dict[str, Any]:
    reply = render_grounded_reply(
        backend,
        task_instruction="Xác nhận ngắn gọn trong 1-2 câu tự nhiên rằng toàn bộ lịch đề xuất và lịch đã lưu đã được xóa sạch, mời sinh viên nhập lịch mới khi cần.",
        facts=["Hành động đã thực thi: đã xóa toàn bộ lịch đề xuất và lịch đã lưu."],
        user_message=raw,
        fallback_text="Mình đã xóa toàn bộ lịch đề xuất và lịch đã lưu rồi. Bạn cứ nhập lịch mới bất cứ lúc nào nhé.",
        history=None,
        required_any=("xóa", "dọn", "trống", "hủy"),
        forbidden_substrings=GLOBAL_FORBIDDEN_HALLUCINATIONS,
        max_new_tokens=90,
    )
    return {
        "is_chat": False,
        "action": "clear_all",
        "student_id": student_id,
        "before_events": [],
        "proposed_events": [],
        "violations": [],
        "deleted_event_ids": [],
        "pending_draft_text": "",
        "awaiting_travel": False,
        "explanation_vi": reply,
    }


def _build_clear_proposal_response(raw: str, student_id: str, backend: Any) -> dict[str, Any]:
    reply = render_grounded_reply(
        backend,
        task_instruction="Xác nhận ngắn gọn trong 1-2 câu tự nhiên rằng lịch đề xuất tạm thời đã được hủy bỏ, mời sinh viên nhập lịch mới hoặc điều chỉnh.",
        facts=["Hành động đã thực thi: đã hủy và xóa toàn bộ lịch đề xuất tạm thời; lịch đã lưu trước đó vẫn giữ nguyên."],
        user_message=raw,
        fallback_text="Mình đã hủy và xóa sạch lịch đề xuất hiện tại rồi. Bạn cứ nhắn lại lịch mới hoặc điều chỉnh nhé.",
        history=None,
        required_any=("hủy", "xóa", "bỏ", "dọn"),
        forbidden_substrings=GLOBAL_FORBIDDEN_HALLUCINATIONS,
        max_new_tokens=90,
    )
    return {
        "is_chat": False,
        "action": "clear_proposal",
        "student_id": student_id,
        "before_events": [],
        "proposed_events": [],
        "violations": [],
        "deleted_event_ids": [],
        "pending_draft_text": "",
        "awaiting_travel": False,
        "explanation_vi": reply,
    }


def _handle_delete_or_reject_intent(
    raw: str,
    req: AnalyzeTextRequest,
    today: date,
    monday: date,
    backend: Any = None,
) -> dict[str, Any] | None:
    """Offline fallback for proposal rejection/deletion when GPU semantic NLU is inactive."""
    if _TIME_EXPR_RE.search(raw):
        return None
    low = raw.lower().strip()

    if _CLEAR_ALL_RE.search(low):
        return _build_clear_all_response(raw, req.student_id, backend)

    if _CLEAR_PROPOSAL_RE.search(low) or _REJECT_EXACT_RE.match(low):
        return _build_clear_proposal_response(raw, req.student_id, backend)

    if not _DELETE_TARGET_RE.search(low) or not any(
        kw in low for kw in ("lịch", "môn", "ca ", "buổi", "thứ", "chủ nhật", "cn", "hôm nay", "ngày mai", "đề xuất")
    ):
        return None

    pool = _validate_event_list(list(req.pending_before_events) + list(req.saved_events))
    if not pool:
        reply = render_grounded_reply(
            backend,
            task_instruction="Thông báo ngắn gọn trong 1-2 câu tự nhiên rằng hiện chưa có lịch nào được lưu hay đề xuất nên không có gì để xóa.",
            facts=["Trạng thái hiện tại: danh sách lịch đang trống (0 sự kiện)."],
            user_message=raw,
            fallback_text="Hiện lịch đang trống nên không có sự kiện nào để xóa.",
            history=None,
            required_any=("trống", "chưa có", "không có"),
            max_new_tokens=90,
        )
        return {
            "is_chat": True,
            "student_id": req.student_id,
            "pending_draft_text": "",
            "awaiting_travel": False,
            "explanation_vi": reply,
        }

    target_weekdays: set[int] = set()
    for m in re.finditer(r"thứ\s*([2-7])", low):
        target_weekdays.add(int(m.group(1)) - 2)  # Python weekday: Mon=0..Sat=5
    if "chủ nhật" in low or re.search(r"\bcn\b", low):
        target_weekdays.add(6)

    target_dates: set[date] = set()
    if "hôm nay" in low:
        target_dates.add(today)
    if "ngày mai" in low or re.search(r"\bmai\b", low):
        target_dates.add(today + timedelta(days=1))
    for m in re.finditer(r"(?:ngày\s*)?(\d{1,2})/(\d{1,2})(?:/(\d{4}))?", low):
        try:
            target_dates.add(date(int(m.group(3)) if m.group(3) else today.year, int(m.group(2)), int(m.group(1))))
        except ValueError:
            pass

    keyword = re.sub(
        r"\b(?:bạn|hãy|giúp|giùm|cho|tôi|mình|em|đi|nhé|nha|với|xóa|xoá|bỏ|hủy|huỷ|gỡ|lịch|môn|buổi|ca|ngày|ở|tại|thứ\s*[2-7]|chủ\s*nhật|cn|hôm\s+nay|ngày\s+mai|này|đó)\b",
        " ",
        low,
    )
    keyword = re.sub(r"[?.,!]+", " ", keyword)
    keyword = re.sub(r"\s+", " ", keyword).strip()

    kept: list[ScheduleEvent] = []
    removed: list[ScheduleEvent] = []
    for ev in pool:
        match_date = ev.start_at.date() in target_dates if target_dates else False
        match_dow = ev.start_at.weekday() in target_weekdays if target_weekdays else False
        match_kw = (len(keyword) >= 2 and keyword in ev.title.lower()) if keyword else False
        if target_dates or target_weekdays:
            should_remove = (match_date or match_dow) and (match_kw if keyword else True)
        else:
            should_remove = match_kw
        if should_remove:
            removed.append(ev)
        else:
            kept.append(ev)

    if not removed:
        existing_sample = ", ".join(
            f"{e.title} ({e.start_at.strftime('%d/%m %H:%M')})" for e in pool[:5]
        )
        reply = render_grounded_reply(
            backend,
            task_instruction="Thông báo ngắn gọn trong 1-2 câu tự nhiên rằng không tìm thấy buổi lịch nào khớp yêu cầu để xóa, nhắc nhẹ sinh viên kiểm tra lại đúng thứ hoặc tên môn.",
            facts=[
                "Kết quả tìm kiếm: 0 buổi khớp yêu cầu xóa.",
                f"Các buổi hiện đang có: {existing_sample}.",
            ],
            user_message=raw,
            fallback_text="Mình không tìm thấy buổi lịch nào khớp yêu cầu để xóa. Bạn kiểm tra lại đúng thứ hoặc tên môn nhé.",
            history=None,
            required_any=("không tìm thấy", "không có", "chưa thấy", "kiểm tra"),
            max_new_tokens=100,
        )
        return {
            "is_chat": True,
            "student_id": req.student_id,
            "explanation_vi": reply,
        }

    removed_desc = ", ".join(f"{e.title} ({e.start_at.strftime('%d/%m %H:%M')})" for e in removed[:4])
    if len(removed) > 4:
        removed_desc += f" và {len(removed) - 4} buổi khác"
    reply = render_grounded_reply(
        backend,
        task_instruction="Xác nhận ngắn gọn trong 1-2 câu tự nhiên về các buổi lịch vừa xóa theo đúng dữ liệu sự thật.",
        facts=[
            f"Đã xóa {len(removed)} buổi lịch: {removed_desc}.",
            f"Số buổi còn lại trên lịch: {len(kept)}.",
        ],
        user_message=raw,
        fallback_text=f"Mình đã xóa {len(removed)} buổi lịch: {removed_desc}.",
        history=None,
        required_any=("xóa", "gỡ", "bỏ", "hủy"),
        max_new_tokens=100,
    )
    return {
        "is_chat": False,
        "action": "delete_events",
        "student_id": req.student_id,
        "before_events": [e.model_dump(mode="json") for e in kept],
        "proposed_events": [e.model_dump(mode="json") for e in kept],
        "deleted_event_ids": [e.event_id for e in removed],
        "violations": [],
        "pending_draft_text": "",
        "awaiting_travel": False,
        "explanation_vi": reply,
    }


_SHARED_LOC_ALL_RE = re.compile(
    r"(?:tất\s*cả|toàn\s*bộ|các\s*môn|đều|học|làm)?\s*(?:cùng\s*(?:tòa\s*nhà|tòa|cơ\s*sở|trường|địa\s*điểm|khu)|"
    r"(?:tất\s*cả|đều|toàn\s*bộ)\s*(?:học|làm)?\s*(?:ở|tại))\s*([^,.;!?]+)",
    re.IGNORECASE,
)
_PLAIN_LOC_REPLY_RE = re.compile(
    r"^\s*(?:đã\s*nói\s*(?:là)?\s*)?(?:tất\s*cả\s*)?(?:đều\s*)?(?:học|làm)?\s*(?:ở|tại)?\s*(.{2,60})\s*$",
    re.IGNORECASE,
)


def _fold_vi(text: str) -> str:
    """Lowercase ASCII-folded key for fuzzy location matching (e.g. 'Hutech Thủ Đức' vs 'Hute Duc Thủ Đức')."""
    norm = unicodedata.normalize("NFD", text.lower().replace("đ", "d"))
    stripped = "".join(ch for ch in norm if unicodedata.category(ch) != "Mn")
    return re.sub(r"[^a-z0-9]+", " ", stripped).strip()


def _extract_shared_location_hint(raw_turn: str, has_pending_draft: bool) -> tuple[str | None, bool]:
    """Detect shared location replies without clobbering multi-location answers like 'bảo mật ở E1 còn AI ở E2'."""
    if _TIME_EXPR_RE.search(raw_turn):
        return None, False
    loc_preps = re.findall(r"\b(?:ở|tại)\b", raw_turn, flags=re.IGNORECASE)
    if len(loc_preps) >= 2 or re.search(r"\b(?:còn|riêng)\b|[,;]", raw_turn, flags=re.IGNORECASE):
        return None, False
    m_all = _SHARED_LOC_ALL_RE.search(raw_turn)
    if m_all:
        loc = re.sub(r"^(?:ở|tại|là)\s+", "", m_all.group(1).strip(), flags=re.IGNORECASE).strip(" .,!?")
        if len(loc) >= 2:
            return loc, True
    if has_pending_draft and not has_explicit_date_cue(raw_turn) and "?" not in raw_turn:
        m_plain = _PLAIN_LOC_REPLY_RE.match(raw_turn)
        if m_plain:
            loc = m_plain.group(1).strip(" .,!?")
            words = loc.split()
            if (
                2 <= len(loc) <= 45
                and len(words) <= 6
                and not _REJECT_EXACT_RE.match(loc)
                and not _CONFIRM_SAVE_RE.match(loc)
                and not re.search(r"\b(?:học|làm|đánh|tập|môn|ca\s+làm)\b", loc, flags=re.IGNORECASE)
            ):
                return loc, False
    return None, False


def _propagate_and_normalize_locations(
    events: list[ScheduleEvent],
    shared_loc: str | None,
    overwrite_all: bool,
    source_text: str,
) -> list[ScheduleEvent]:
    """Fill missing locations from shared hints and snap LLM location typos to one canonical name."""
    if not events:
        return events

    updated = list(events)
    if shared_loc:
        updated = [
            ev.model_copy(update={"location_id": shared_loc})
            if (overwrite_all or not ev.location_id)
            else ev
            for ev in updated
        ]
    else:
        existing_locs = [ev.location_id.strip() for ev in updated if ev.location_id and ev.location_id.strip()]
        if existing_locs and re.search(r"cùng\s*(?:tòa\s*nhà|cơ\s*sở|trường|địa\s*điểm)|tất\s*cả\s*(?:học\s*)?(?:ở|tại)", source_text, re.IGNORECASE):
            canon_fill = existing_locs[0]
            updated = [
                ev.model_copy(update={"location_id": canon_fill}) if not ev.location_id else ev
                for ev in updated
            ]

    # Fuzzy-merge near-identical locations (catches LLM typos like 'Hute Duc Thủ Đức' vs 'Hutech Thủ Đức')
    canon_pool: list[tuple[str, str]] = []  # (folded, display)
    folded_src = _fold_vi(source_text)
    normalized: list[ScheduleEvent] = []
    for ev in updated:
        loc = (ev.location_id or "").strip()
        if not loc:
            normalized.append(ev)
            continue
        f_loc = _fold_vi(loc)
        matched_disp: str | None = None
        for idx, (f_can, d_can) in enumerate(canon_pool):
            if f_loc == f_can or SequenceMatcher(None, f_loc, f_can).ratio() >= 0.78:
                # Prefer spelling appearing verbatim in user's text
                if f_loc in folded_src and f_can not in folded_src:
                    canon_pool[idx] = (f_loc, loc)
                    matched_disp = loc
                else:
                    matched_disp = d_can
                break
        if matched_disp is None:
            canon_pool.append((f_loc, loc))
            matched_disp = loc
        normalized.append(ev.model_copy(update={"location_id": matched_disp}))
    return normalized


def _build_missing_fields_reply(
    combined_text: str,
    parsed: list[ScheduleEvent],
    missing_day: bool,
    missing_time: bool,
    missing_loc: bool,
    *,
    backend: Any = None,
    user_message: str = "",
    history: list[dict[str, str]] | None = None,
) -> str:
    """Ask naturally for only the missing required fields via LLM NLG with deterministic guardrails."""
    known_parts: list[str] = []
    if parsed:
        first = parsed[0]
        known_parts.append(first.title)
        if not missing_time:
            known_parts.append(f"{first.start_at.strftime('%H:%M')}–{first.end_at.strftime('%H:%M')}")
        if not missing_loc and first.location_id:
            known_parts.append(f"tại {first.location_id}")
    known_prefix = f"Mình đã ghi nhận {', '.join(known_parts)}. " if known_parts else ""

    missing_labels: list[str] = []
    required_groups: list[tuple[str, ...]] = []
    if missing_day:
        missing_labels.append("ngày hoặc thứ trong tuần (có lặp hàng tuần không)")
        required_groups.append(("ngày", "thứ", "tuần", "hôm nào"))
    if missing_time:
        missing_labels.append("khung giờ bắt đầu và kết thúc")
        required_groups.append(("giờ", "khung", "lúc mấy", "mấy giờ"))
    if missing_loc:
        missing_labels.append("địa điểm cụ thể")
        required_groups.append(("địa điểm", "ở đâu", "chỗ nào", "phòng", "cơ sở", "địa chỉ"))

    fallback = (
        f"{known_prefix}Trước khi lên lịch đề xuất, bạn bổ sung giúp mình "
        + ", ".join(missing_labels)
        + " nhé."
    )
    facts = [
        f"Nội dung sinh viên đã cung cấp: {combined_text}.",
        f"Thông tin đã nhận diện được: {', '.join(known_parts) if known_parts else 'chưa đầy đủ'}.",
        f"Thông tin còn thiếu BẮT BUỘC phải hỏi trước khi xếp lịch: {', '.join(missing_labels)}.",
    ]
    return render_grounded_reply(
        backend,
        task_instruction=(
            "Hỏi lại sinh viên trong 1-2 câu tiếng Việt tự nhiên để bổ sung ĐỦ các mục còn thiếu trước khi xếp lịch. "
            "Không tự đoán ngày/giờ/địa điểm và không hỏi lưu lịch."
        ),
        facts=facts,
        user_message=user_message or combined_text,
        fallback_text=fallback,
        history=None,
        required_groups=tuple(required_groups),
        forbidden_substrings=(
            "lưu lịch",
            "bấm lưu",
            "đã xếp lịch",
            "khu đô thị",
            "khu phố",
            *GLOBAL_FORBIDDEN_HALLUCINATIONS,
        ),
        max_new_tokens=110,
    )


def _build_oos_response(raw: str, student_id: str, backend: Any) -> dict[str, Any]:
    oos_fallback = (
        "Xin lỗi, nội dung này nằm ngoài phạm vi của TimeManager AI. "
        "Mình chỉ hỗ trợ xếp lịch học, ca làm việc, kiểm tra xung đột và dự báo quá tải tuần. "
        "Bạn hãy nhập lịch kèm khung giờ hoặc hỏi về lịch trình của mình nhé."
    )
    reply = render_grounded_reply(
        backend,
        task_instruction=(
            "Từ chối lịch sự trong 1-2 câu tiếng Việt tự nhiên vì câu hỏi nằm ngoài phạm vi hỗ trợ "
            "(chỉ hỗ trợ xếp lịch học, ca làm, kiểm tra xung đột và dự báo quá tải). "
            "TUYỆT ĐỐI không trả lời nội dung ngoài phạm vi như chỉ đường, xe buýt, thời tiết, viết code hay tư vấn y khoa."
        ),
        facts=["Phạm vi hỗ trợ duy nhất: xếp lịch học, ca làm việc, hoạt động cá nhân, kiểm tra thời gian nghỉ/di chuyển và dự báo quá tải."],
        user_message=raw,
        fallback_text=oos_fallback,
        history=None,
        required_any=("lịch", "thời khóa biểu", "ca làm", "hỗ trợ", "phạm vi"),
        forbidden_substrings=("```", "def ", "select ", "tuyến số", "paracetamol", "google maps"),
        max_new_tokens=100,
    )
    return {"is_chat": True, "student_id": student_id, "explanation_vi": reply}


def _build_qa_response(
    raw: str,
    req: AnalyzeTextRequest,
    travel_lookup: dict[tuple[str, str], float],
    backend: Any,
) -> dict[str, Any]:
    try:
        saved = ScheduleRepository().list_student_events(req.student_id)
    except Exception:
        saved = []
    context_events: list[ScheduleEvent] = list(saved)
    for ev in _validate_event_list(
        list(req.saved_events) + list(req.pending_proposed_events) + list(req.pending_before_events)
    ):
        if all(e.event_id != ev.event_id for e in context_events):
            context_events.append(ev)

    saved_summary = ", ".join(
        f"{e.title} ({e.start_at.strftime('%d/%m %H:%M')}-{e.end_at.strftime('%H:%M')}, {e.location_id or 'chưa rõ địa điểm'})"
        for e in context_events[:15]
    ) or "chưa có sự kiện nào"
    grounding_note = "Chưa có dữ liệu lịch để chấm mức quá tải."
    risk_txt = ""
    if context_events:
        ctx_resp = TimeManagerController(travel_lookup=travel_lookup, nlg_backend=None).analyze_and_propose(
            student_id=req.student_id,
            events=context_events,
            available_shifts=None,
        )
        risk_map = {0: "Thấp", 1: "Trung bình", 2: "Cao"}
        risk_txt = risk_map.get(ctx_resp.overload_before.risk_level, "Thấp") if ctx_resp.overload_before else "Thấp"
        total_h = sum(e.duration_minutes for e in context_events) / 60.0
        ctx_viols = "; ".join(
            dict.fromkeys(v.message for v in ctx_resp.violations if v.conclusion != "RequireRescheduling")
        ) or "không có vi phạm"
        grounding_note = (
            f"Tổng thời lượng đã ghi nhận: {total_h:.1f} giờ. "
            f"Mức độ áp lực dự báo từ XGBoost: {risk_txt}. "
            f"Cảnh báo hiện tại: {ctx_viols}."
        )
    fallback_chat = (
        f"Hiện lịch của bạn có {len(context_events)} hoạt động. {grounding_note}"
        if context_events
        else (
            "Chào bạn! Mình là trợ lý TimeManager AI. Bạn cứ nhắn lịch học và ca làm bằng tiếng Việt "
            "hoặc dán ảnh thời khóa biểu để mình kiểm tra xung đột và dự báo mức quá tải nhé."
        )
    )
    asks_risk = any(kw in raw.lower() for kw in ("quá tải", "áp lực", "nặng", "ổn không", "ổn ko"))
    req_all_chat = (risk_txt,) if (asks_risk and risk_txt) else ()
    reply = render_grounded_reply(
        backend,
        task_instruction=(
            "Trả lời thẳng câu hỏi hoặc lời chào của sinh viên trong 1-3 câu tiếng Việt tự nhiên. "
            "Quy chuẩn nghỉ ngơi: ít nhất 45 phút giữa hai buổi bình thường, 60 phút sau môn học nặng, chưa tính thời gian di chuyển do sinh viên tự cung cấp. "
            "Không bịa sự kiện hay thay đổi mức áp lực dự báo của XGBoost."
        ),
        facts=[
            f"Ngữ cảnh lịch hiện tại của sinh viên: {saved_summary}.",
            f"Kết quả phân tích thực tế: {grounding_note}",
        ],
        user_message=raw,
        fallback_text=fallback_chat,
        history=req.history,
        required_all=req_all_chat,
        forbidden_substrings=(
            *GLOBAL_FORBIDDEN_HALLUCINATIONS,
            "đã lưu lịch",
            "đã được lưu",
            "mình đã lưu",
        ),
        max_new_tokens=180,
    )
    return {"is_chat": True, "student_id": req.student_id, "explanation_vi": reply}


def _build_confirm_save_response(raw: str, req: AnalyzeTextRequest, backend: Any) -> dict[str, Any]:
    proposed_objs = _validate_event_list(list(req.pending_proposed_events))
    confirm_reply = render_grounded_reply(
        backend,
        task_instruction="Xác nhận ngắn gọn trong 1-2 câu tự nhiên rằng hệ thống đã lưu lịch đề xuất hiện tại cho sinh viên.",
        facts=[f"Hành động đã thực thi: đã lưu {len(proposed_objs)} buổi lịch đề xuất vào cơ sở dữ liệu."],
        user_message=raw,
        fallback_text=f"Mình đã lưu {len(proposed_objs)} buổi lịch này vào hệ thống cho bạn rồi nhé.",
        history=None,
        required_any=("lưu", "xong", "ghi nhận"),
        forbidden_substrings=GLOBAL_FORBIDDEN_HALLUCINATIONS,
        max_new_tokens=90,
    )
    return {
        "is_chat": False,
        "action": "confirm_save",
        "student_id": req.student_id,
        "before_events": [e.model_dump(mode="json") for e in proposed_objs],
        "proposed_events": [e.model_dump(mode="json") for e in proposed_objs],
        "violations": [],
        "pending_draft_text": "",
        "awaiting_travel": False,
        "explanation_vi": confirm_reply,
    }


@app.post("/api/analyze-text")
def analyze_text(req: AnalyzeTextRequest) -> dict[str, Any]:
    """Analyze Vietnamese schedule text, CSV, or conversational chat with Hybrid AI."""
    raw = req.text.lstrip("\ufeff").strip()
    backend = _get_qwen() if req.use_gpu else None
    today, monday = _resolve_client_dates(req.client_today)

    if _is_prompt_injection(raw):
        return {
            "is_chat": True,
            "student_id": req.student_id,
            "explanation_vi": (
                "Xin lỗi, nội dung này nằm ngoài phạm vi của TimeManager AI. "
                "Mình chỉ hỗ trợ xếp lịch học – ca làm việc, phát hiện xung đột, kiểm tra thời gian nghỉ/di chuyển và dự báo quá tải tuần. "
                "Bạn hãy nhập lịch kèm khung giờ hoặc đặt câu hỏi về lịch trình của mình nhé."
            ),
        }

    is_csv = raw.lower().startswith("event_id,")
    has_pending_draft = bool(req.pending_draft_text.strip())
    working_pool = _validate_event_list(
        list(req.pending_proposed_events) + list(req.pending_before_events) + list(req.saved_events)
    )

    # Recover previously reported travel time from conversation history if current request omitted it
    prior_travel: float | None = req.travel_minutes
    if prior_travel is None and req.history:
        for h_item in reversed(req.history):
            if h_item.get("role") != "user":
                continue
            prev_t = extract_user_travel_minutes(h_item.get("content", ""), allow_bare_duration=True)
            if prev_t is not None:
                prior_travel = prev_t
                break

    # === PRIMARY PATH: Unified AI Semantic NLU (Qwen3-4B reads meaning — no brittle keyword regexes) ===
    semantic_decision = (
        understand_turn_with_llm(
            backend,
            user_message=raw,
            current_events=working_pool,
            pending_draft_text=req.pending_draft_text,
            awaiting_travel=req.awaiting_travel,
            has_proposed=bool(req.pending_proposed_events),
            today=today,
            monday=monday,
            history=req.history,
        )
        if (backend is not None and not is_csv)
        else None
    )

    parsed: list[ScheduleEvent] = []
    recurrence_note = ""
    effective_travel = prior_travel
    is_travel_followup = False
    is_recurrence_followup = False

    if semantic_decision is not None:
        if semantic_decision.travel_minutes is not None:
            effective_travel = semantic_decision.travel_minutes
        travel_lookup = _build_user_travel_lookup(effective_travel)
        intent = semantic_decision.intent

        if intent == "out_of_scope":
            return _build_oos_response(raw, req.student_id, backend)

        if intent == "clear_all":
            return _build_clear_all_response(raw, req.student_id, backend)

        if intent == "reject_proposal":
            return _build_clear_proposal_response(raw, req.student_id, backend)

        if intent == "confirm_save" and req.pending_proposed_events and not req.awaiting_travel:
            return _build_confirm_save_response(raw, req, backend)

        if intent == "delete_events":
            del_ids = set(semantic_decision.delete_event_ids)
            removed = [ev for ev in working_pool if ev.event_id in del_ids]
            kept = [ev for ev in working_pool if ev.event_id not in del_ids]
            if not removed:
                return _build_qa_response(raw, req, travel_lookup, backend)
            removed_desc = ", ".join(f"{e.title} ({e.start_at.strftime('%d/%m %H:%M')})" for e in removed[:4])
            reply = render_grounded_reply(
                backend,
                task_instruction="Xác nhận ngắn gọn trong 1-2 câu tự nhiên về các buổi lịch vừa xóa theo đúng dữ liệu sự thật.",
                facts=[
                    f"Đã xóa {len(removed)} buổi lịch: {removed_desc}.",
                    f"Số buổi còn lại trên lịch: {len(kept)}.",
                ],
                user_message=raw,
                fallback_text=f"Mình đã xóa {len(removed)} buổi lịch: {removed_desc}.",
                history=None,
                required_any=("xóa", "gỡ", "bỏ", "hủy"),
                forbidden_substrings=GLOBAL_FORBIDDEN_HALLUCINATIONS,
                max_new_tokens=100,
            )
            return {
                "is_chat": False,
                "action": "delete_events",
                "student_id": req.student_id,
                "before_events": [e.model_dump(mode="json") for e in kept],
                "proposed_events": [e.model_dump(mode="json") for e in kept],
                "deleted_event_ids": [e.event_id for e in removed],
                "violations": [],
                "pending_draft_text": "",
                "awaiting_travel": False,
                "explanation_vi": reply,
            }

        if intent == "qa" or (intent == "confirm_save" and not req.pending_proposed_events):
            return _build_qa_response(raw, req, travel_lookup, backend)

        if intent == "supply_travel" and working_pool and effective_travel is not None:
            is_travel_followup = True
            parsed = []
        elif intent == "repeat_existing" and working_pool:
            is_recurrence_followup = True
            anchor_raw = (
                req.pending_proposed_events
                if req.pending_proposed_events
                else (req.pending_before_events if req.pending_before_events else req.saved_events)
            )
            anchor_objs = _validate_event_list(list(anchor_raw))
            sem_rec = semantic_decision.to_recurrence_spec(today)
            expanded_all = expand_weekly_recurrence(
                anchor_objs,
                sem_rec,
                reference_date=today,
                keep_anchor_events=True,
            )
            anchor_keys = {(e.title.strip().lower(), e.start_at, e.end_at) for e in anchor_objs}
            parsed = [
                ev
                for ev in expanded_all
                if (ev.title.strip().lower(), ev.start_at, ev.end_at) not in anchor_keys
            ]
            if sem_rec.until_date is not None:
                recurrence_note = (
                    f"Đã giữ lịch hiện tại và mở rộng lặp hàng tuần tới {sem_rec.until_date.strftime('%d/%m/%Y')} "
                    f"(tổng {len(expanded_all)} buổi)."
                )
            else:
                recurrence_note = (
                    f"Đã giữ lịch hiện tại và xếp lặp giống như vậy cho {sem_rec.weeks_count} tuần tiếp theo "
                    f"(tổng {len(expanded_all)} buổi)."
                )
        else:
            combined_text = f"{req.pending_draft_text.strip()} {raw}" if has_pending_draft else raw
            parsed = materialize_nlu_events(
                semantic_decision.events,
                combined_text=combined_text,
                student_id=req.student_id,
                base_date=monday.isoformat(),
                reference_date=today,
            )
            # If semantic router confirmed days/times exist (e.g., multi-turn location reply) but omitted events,
            # invoke QLoRA JSON extractor as backup AI extraction rather than falling back to regexes.
            if (
                not parsed
                and "time" not in semantic_decision.missing_fields
                and "day" not in semantic_decision.missing_fields
                and hasattr(backend, "generate_json")
            ):
                try:
                    parsed = parse_schedule_text(
                        combined_text,
                        backend=backend,
                        default_student_id=req.student_id,
                        base_date=monday.isoformat(),
                        reference_date=today,
                    )
                except Exception:
                    parsed = []

            parsed = _propagate_and_normalize_locations(
                parsed,
                shared_loc=semantic_decision.shared_location,
                overwrite_all=False,
                source_text=combined_text,
            )
            missing_day = "day" in semantic_decision.missing_fields
            if parsed:
                missing_time = False
                missing_loc = any(not ev.location_id for ev in parsed)
            else:
                missing_time = True
                missing_loc = ("location" in semantic_decision.missing_fields) and not semantic_decision.shared_location
            if missing_day or missing_time or missing_loc:
                return {
                    "is_chat": True,
                    "needs_clarification": True,
                    "pending_draft_text": combined_text,
                    "student_id": req.student_id,
                    "explanation_vi": _build_missing_fields_reply(
                        combined_text,
                        parsed,
                        missing_day=missing_day,
                        missing_time=missing_time,
                        missing_loc=missing_loc,
                        backend=backend,
                        user_message=raw,
                        history=req.history,
                    ),
                }
            sem_rec = semantic_decision.to_recurrence_spec(today)
            if sem_rec.is_weekly:
                parsed = expand_weekly_recurrence(parsed, sem_rec, reference_date=today)
                if sem_rec.until_date is not None:
                    recurrence_note = (
                        f"Lịch lặp hàng tuần đã được trải đều tới {sem_rec.until_date.strftime('%d/%m/%Y')} "
                        f"({len(parsed)} buổi)."
                    )
                else:
                    recurrence_note = (
                        f"Lịch lặp hàng tuần đã được xếp cho {sem_rec.weeks_count} tuần liên tiếp ({len(parsed)} buổi)."
                    )
    else:
        # === OFFLINE FALLBACK PATH (CPU tests where use_gpu=False or legacy mock backend) ===
        if _is_out_of_scope_query(raw):
            return _build_oos_response(raw, req.student_id, backend)

        delete_res = _handle_delete_or_reject_intent(raw, req, today, monday, backend=backend)
        if delete_res is not None:
            return delete_res

        in_text_travel = extract_user_travel_minutes(raw, allow_bare_duration=req.awaiting_travel)
        effective_travel = in_text_travel if in_text_travel is not None else prior_travel
        travel_lookup = _build_user_travel_lookup(effective_travel)

        is_travel_followup = (
            _is_conversational_query(raw)
            and in_text_travel is not None
            and bool(req.pending_before_events or req.saved_events)
        )
        followup_rec_spec = extract_recurrence_spec(raw, reference_date=today)
        is_recurrence_followup = (
            _is_conversational_query(raw)
            and not is_travel_followup
            and not has_pending_draft
            and followup_rec_spec.is_weekly
            and bool(req.pending_proposed_events or req.pending_before_events or req.saved_events)
        )
        if (
            not is_travel_followup
            and not is_recurrence_followup
            and not has_pending_draft
            and not req.awaiting_travel
            and not _TIME_EXPR_RE.search(raw)
            and bool(req.pending_proposed_events)
            and bool(_CONFIRM_SAVE_RE.match(raw))
        ):
            return _build_confirm_save_response(raw, req, backend)

        looks_like_incomplete_entry = (
            not has_pending_draft
            and not is_travel_followup
            and not is_recurrence_followup
            and _is_conversational_query(raw)
            and "?" not in raw
            and bool(_SCHEDULE_ENTRY_INTENT_RE.search(raw))
        )
        if (
            _is_conversational_query(raw)
            and not is_travel_followup
            and not is_recurrence_followup
            and not has_pending_draft
            and not looks_like_incomplete_entry
        ):
            return _build_qa_response(raw, req, travel_lookup, backend)

        if is_travel_followup:
            parsed = []
        elif is_recurrence_followup:
            anchor_raw = (
                req.pending_proposed_events
                if req.pending_proposed_events
                else (req.pending_before_events if req.pending_before_events else req.saved_events)
            )
            anchor_objs = _validate_event_list(list(anchor_raw))
            expanded_all = expand_weekly_recurrence(
                anchor_objs,
                followup_rec_spec,
                reference_date=today,
                keep_anchor_events=True,
            )
            anchor_keys = {(e.title.strip().lower(), e.start_at, e.end_at) for e in anchor_objs}
            parsed = [
                ev
                for ev in expanded_all
                if (ev.title.strip().lower(), ev.start_at, ev.end_at) not in anchor_keys
            ]
            if followup_rec_spec.until_date is not None:
                recurrence_note = (
                    f"Đã giữ lịch hiện tại và mở rộng lặp hàng tuần tới {followup_rec_spec.until_date.strftime('%d/%m/%Y')} "
                    f"(tổng {len(expanded_all)} buổi)."
                )
            else:
                recurrence_note = (
                    f"Đã giữ lịch hiện tại và xếp lặp giống như vậy cho {followup_rec_spec.weeks_count} tuần tiếp theo "
                    f"(tổng {len(expanded_all)} buổi)."
                )
        elif is_csv:
            try:
                reader = csv.DictReader(io.StringIO(raw))
                for row in reader:
                    cleaned = {k: (None if v == "" else v) for k, v in row.items() if k is not None}
                    if "difficulty" in cleaned and cleaned["difficulty"] is not None:
                        cleaned["difficulty"] = int(cleaned["difficulty"])
                    if "priority" in cleaned and cleaned["priority"] is not None:
                        cleaned["priority"] = int(cleaned["priority"])
                    if "is_fixed" in cleaned and isinstance(cleaned["is_fixed"], str):
                        cleaned["is_fixed"] = cleaned["is_fixed"].lower() == "true"
                    parsed.append(ScheduleEvent.model_validate(cleaned))
            except Exception:
                csv_err_reply = render_grounded_reply(
                    backend,
                    task_instruction="Thông báo ngắn gọn trong 1-2 câu tự nhiên rằng tệp CSV chưa đúng định dạng cột hoặc mốc thời gian ISO-8601 có múi giờ +07:00, hướng dẫn sinh viên kiểm tra lại.",
                    facts=["Lỗi đọc tệp CSV: sai cấu trúc cột hoặc định dạng ngày giờ ISO-8601 (+07:00)."],
                    user_message="Mình vừa tải tệp CSV lịch lên nhưng gặp lỗi.",
                    fallback_text="Tệp CSV chưa đúng định dạng cột hoặc mốc thời gian ISO-8601 có múi giờ (+07:00). Bạn kiểm tra lại tệp CSV rồi tải lên lại nhé.",
                    history=req.history,
                    required_any=("csv", "định dạng", "múi giờ", "cột"),
                    max_new_tokens=110,
                )
                return {
                    "is_chat": True,
                    "student_id": req.student_id,
                    "explanation_vi": csv_err_reply,
                }
            backend = _get_qwen() if req.use_gpu else None
        else:
            combined_text = f"{req.pending_draft_text.strip()} {raw}" if has_pending_draft else raw
            missing_time = not bool(_TIME_EXPR_RE.search(combined_text))
            missing_day = not has_explicit_date_cue(combined_text)

            if missing_time:
                loc_found = bool(re.search(r"\b(?:ở|tại)\s+\S+", combined_text, re.IGNORECASE))
                return {
                    "is_chat": True,
                    "needs_clarification": True,
                    "pending_draft_text": combined_text,
                    "student_id": req.student_id,
                    "explanation_vi": _build_missing_fields_reply(
                        combined_text,
                        [],
                        missing_day=missing_day,
                        missing_time=True,
                        missing_loc=not loc_found,
                        backend=backend,
                        user_message=raw,
                        history=req.history,
                    ),
                }

            if missing_day:
                preview_parsed = parse_schedule_text(
                    combined_text,
                    backend=None,
                    default_student_id=req.student_id,
                    base_date=monday.isoformat(),
                    reference_date=today,
                )
                missing_loc_preview = bool(preview_parsed) and any(not ev.location_id for ev in preview_parsed)
                return {
                    "is_chat": True,
                    "needs_clarification": True,
                    "pending_draft_text": combined_text,
                    "student_id": req.student_id,
                    "explanation_vi": _build_missing_fields_reply(
                        combined_text,
                        preview_parsed,
                        missing_day=True,
                        missing_time=not preview_parsed,
                        missing_loc=missing_loc_preview,
                        backend=backend,
                        user_message=raw,
                        history=None,
                    ),
                }

            weekday_vi = _WEEKDAY_VI[today.weekday()]
            tomorrow_str = (today + timedelta(days=1)).isoformat()
            prompt = (
                f"Hôm nay là {weekday_vi}, ngày {today.isoformat()}, ngày mai là {tomorrow_str} (Thứ 2 tuần này là {monday.isoformat()}). "
                "Trích xuất các sự kiện thực tế người dùng ĐANG CÓ thành JSON array ngắn gọn (KHÔNG trích xuất giả định trong câu hỏi như 'có nên làm ca tối ko'). "
                "Mỗi phần tử chỉ gồm các khóa: title, type ('study'|'work'|'personal'), days (mảng số thứ trong tuần: 2..7, CN=8), "
                "date (tùy chọn 'YYYY-MM-DD' nếu nêu ngày cụ thể như 'hôm nay', 'ngày mai', 'ngày 20/05', 'tuần sau'), "
                "start ('HH:MM' 24h), end ('HH:MM' 24h), diff (1-5 hoặc null), loc (tên địa điểm hoặc null), fixed (true cho học/hội thảo cố định, false cho làm thêm/thể thao cá nhân). "
                "Quy ước: 'sáng'->'07:30', 'chiều'->'13:00', 'tối'->'18:00'. Đổi giờ 12h và 'rưỡi' sang 24h (vd: 'chiều 3h tới 5h'->'15:00'-'17:00', '7g30'->'07:30'). "
                "Tiêu đề gọn sạch (vd: 'Học Bảo mật thông tin', 'Đánh cầu lông', 'Tham gia hội thảo'). "
                f"Văn bản: {combined_text}"
            )
            if backend is not None:
                try:
                    parsed = parse_schedule_text(
                        prompt,
                        backend=backend,
                        default_student_id=req.student_id,
                        base_date=monday.isoformat(),
                        reference_date=today,
                    )
                except Exception:
                    parsed = []
            if not parsed:
                parsed = parse_schedule_text(
                    combined_text,
                    backend=None,
                    default_student_id=req.student_id,
                    base_date=monday.isoformat(),
                    reference_date=today,
                )

            shared_loc, overwrite_all_loc = _extract_shared_location_hint(raw, has_pending_draft=has_pending_draft)
            parsed = _propagate_and_normalize_locations(parsed, shared_loc, overwrite_all_loc, combined_text)

            missing_loc = bool(parsed) and any(not ev.location_id for ev in parsed)
            if missing_day or not parsed or missing_loc:
                return {
                    "is_chat": True,
                    "needs_clarification": True,
                    "pending_draft_text": combined_text,
                    "student_id": req.student_id,
                    "explanation_vi": _build_missing_fields_reply(
                        combined_text,
                        parsed,
                        missing_day=missing_day,
                        missing_time=not parsed,
                        missing_loc=missing_loc,
                        backend=backend,
                        user_message=raw,
                        history=req.history,
                    ),
                }

            rec_spec = extract_recurrence_spec(combined_text, reference_date=today)
            if rec_spec.is_weekly:
                parsed = expand_weekly_recurrence(parsed, rec_spec, reference_date=today)
                if rec_spec.used_default_weeks:
                    recurrence_note = (
                        f"Lịch lặp hàng tuần đã được xếp sẵn cho {rec_spec.weeks_count} tuần tới "
                        "(bạn có thể nhắn thêm mốc kết thúc như 'tới hết tháng 3' nếu muốn kéo dài thêm)."
                    )
                elif rec_spec.until_date is not None:
                    recurrence_note = (
                        f"Lịch lặp hàng tuần đã được trải đều tới {rec_spec.until_date.strftime('%d/%m/%Y')} "
                        f"({len(parsed)} buổi)."
                    )
                else:
                    recurrence_note = (
                        f"Lịch lặp hàng tuần đã được xếp cho {rec_spec.weeks_count} tuần liên tiếp "
                        f"({len(parsed)} buổi)."
                    )

    base_context_raw = (
        (req.pending_proposed_events or req.pending_before_events or req.saved_events)
        if is_recurrence_followup
        else (req.pending_before_events if (is_travel_followup and req.pending_before_events) else req.saved_events)
    )
    saved_objs = _validate_event_list(list(base_context_raw))
    persisted_id_set = (
        set(req.persisted_event_ids)
        if req.persisted_event_ids
        else {e.event_id for e in saved_objs}
    )
    seen_eids = {e.event_id for e in saved_objs}
    saved_by_key = {(e.title.strip().lower(), e.start_at, e.end_at): e for e in saved_objs}
    seen_keys = set(saved_by_key.keys())
    merged_events = list(saved_objs)
    new_event_ids: set[str] = set()
    duplicate_saved_pairs: list[tuple[ScheduleEvent, ScheduleEvent]] = []
    for idx, ev in enumerate(parsed, start=1):
        key = (ev.title.strip().lower(), ev.start_at, ev.end_at)
        if key in seen_keys:
            existing_ev = saved_by_key.get(key)
            if existing_ev is not None and existing_ev.event_id in persisted_id_set:
                duplicate_saved_pairs.append((existing_ev, ev))
            continue
        seen_keys.add(key)
        if ev.event_id in seen_eids:
            new_eid = f"NEW_{len(merged_events) + idx}"
            while new_eid in seen_eids:
                new_eid = f"{new_eid}_X"
            ev = ev.model_copy(update={"event_id": new_eid})
        seen_eids.add(ev.event_id)
        new_event_ids.add(ev.event_id)
        merged_events.append(ev)

    focus_dates = {ev.start_at.date() for ev in parsed} if parsed else None
    if is_recurrence_followup and merged_events:
        focus_date_iso = min(ev.start_at.date() for ev in merged_events).isoformat()
    else:
        focus_date_iso = min(focus_dates).isoformat() if focus_dates else (
            merged_events[0].start_at.date().isoformat() if merged_events else None
        )

    solver_events, dynamic_cands, target_shifts = _build_dynamic_candidates(
        merged_events, req.include_alt, travel_minutes=effective_travel
    )

    is_advisory = (
        semantic_decision.is_advisory
        if semantic_decision is not None
        else any(
            kw in raw.lower()
            for kw in ("có nên", "nên không", "nên ko", "ổn không", "ổn ko", "được không", "đc không", "quá tải không", "quá tải ko", "?")
        )
    )
    nlg_user_msg = (
        f"Thời gian di chuyển giữa hai địa điểm là {raw}. Hãy kiểm tra xung đột và đề xuất khung giờ phù hợp giúp mình."
        if is_travel_followup
        else ("Mình vừa tải tệp CSV thời khóa biểu, nhờ bạn phân tích giúp." if is_csv else raw)
    )
    controller = TimeManagerController(travel_lookup=travel_lookup, nlg_backend=backend)
    resp = controller.analyze_and_propose(
        student_id=req.student_id,
        events=solver_events,
        available_shifts=dynamic_cands,
        target_shifts=target_shifts,
        focus_dates=focus_dates,
        user_message=nlg_user_msg,
        history=None,
        recurrence_note=recurrence_note,
        is_advisory=is_advisory,
        saved_event_ids=persisted_id_set,
        new_event_ids=new_event_ids,
        duplicate_saved_pairs=duplicate_saved_pairs,
    )
    if not focus_dates and resp.violations:
        ev_by_id = {ev.event_id: ev for ev in merged_events}
        viol_dates = [
            ev_by_id[eid].start_at.date()
            for v in resp.violations
            for eid in v.involved_events
            if eid in ev_by_id
        ]
        if viol_dates:
            focus_date_iso = min(viol_dates).isoformat()
    return _serialize_response(
        merged_events,
        resp,
        focus_date=focus_date_iso,
        travel_minutes=effective_travel,
    )


@app.post("/api/analyze-image")
def analyze_image(
    file: UploadFile = File(...),
    target_person: str = Form("An"),
    student_id: str = Form("SV001"),
    include_alt: bool = Form(True),
    use_gpu: bool = Form(True),
    travel_minutes: float | None = Form(None),
    client_today: str | None = Form(None),
    caption: str = Form(""),
) -> dict[str, Any]:
    """Analyze uploaded or pasted schedule image via vision_parser Adapter."""
    today, monday = _resolve_client_dates(client_today)
    travel_lookup = _build_user_travel_lookup(travel_minutes)
    suffix = (Path(file.filename or "upload.png").suffix or ".png").lower()
    if suffix not in {".png", ".jpg", ".jpeg", ".webp"}:
        raise HTTPException(status_code=400, detail="Chỉ hỗ trợ ảnh PNG, JPG hoặc WEBP.")
    max_bytes = 5 * 1024 * 1024
    content = file.file.read(max_bytes + 1)
    if len(content) > max_bytes:
        raise HTTPException(status_code=413, detail="Ảnh vượt quá giới hạn 5 MB.")
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(content)
        tmp_path = Path(tmp.name)
    nlg_backend = _get_qwen() if use_gpu else None
    try:
        if use_gpu:
            try:
                vis_res = _get_vision().parse_image(
                    tmp_path,
                    target_person=target_person,
                    student_id=student_id,
                    base_date=monday.isoformat(),
                )
                parsed = vis_res.events
            except Exception:
                err_reply = render_grounded_reply(
                    nlg_backend,
                    task_instruction="Thông báo ngắn gọn trong 1-2 câu tự nhiên rằng hệ thống chưa đọc rõ được khung giờ trong ảnh, gợi ý sinh viên gửi ảnh rõ nét hơn hoặc nhắn trực tiếp lịch.",
                    facts=["Kết quả đọc ảnh OCR: không nhận diện được bảng lịch rõ ràng."],
                    user_message="Mình vừa gửi ảnh thời khóa biểu lên.",
                    fallback_text="Mình chưa đọc rõ được các khung giờ trong ảnh này. Bạn vui lòng chọn ảnh rõ nét hơn hoặc nhắn trực tiếp lịch học và ca làm nhé.",
                    required_any=("ảnh", "nhắn", "khung giờ", "rõ"),
                    max_new_tokens=110,
                )
                return {
                    "is_chat": True,
                    "student_id": student_id,
                    "explanation_vi": err_reply,
                }
        else:
            parsed = parse_schedule_text(
                f"{student_id}: ca làm 13:00-17:00 tại Store_Q1",
                backend=None,
                base_date=monday.isoformat(),
                reference_date=today,
            )
    finally:
        tmp_path.unlink(missing_ok=True)

    if not parsed:
        empty_reply = render_grounded_reply(
            nlg_backend,
            task_instruction="Thông báo ngắn gọn trong 1-2 câu tự nhiên rằng không tìm thấy khung giờ học hay ca làm nào trong ảnh, gợi ý sinh viên gửi ảnh rõ hơn hoặc nhắn bằng chữ.",
            facts=["Kết quả đọc ảnh OCR: 0 sự kiện lịch được tìm thấy."],
            user_message="Mình vừa gửi ảnh thời khóa biểu lên.",
            fallback_text="Mình không tìm thấy khung giờ học hay ca làm nào trong ảnh này. Bạn thử gửi ảnh rõ hơn hoặc nhắn lịch bằng chữ nhé.",
            required_any=("ảnh", "khung giờ", "không tìm thấy", "nhắn"),
            max_new_tokens=110,
        )
        return {
            "is_chat": True,
            "student_id": student_id,
            "explanation_vi": empty_reply,
        }

    img_recurrence_note = ""
    if caption.strip():
        cap_dec = understand_caption_with_llm(nlg_backend, caption, today=today) if nlg_backend is not None else None
        if cap_dec is not None:
            if cap_dec.travel_minutes is not None and travel_minutes is None:
                travel_minutes = max(0.0, min(240.0, float(cap_dec.travel_minutes)))
                travel_lookup = _build_user_travel_lookup(travel_minutes)
            img_rec = RecurrenceSpec(is_weekly=False)
            if cap_dec.repeat_until and re.fullmatch(r"\d{4}-\d{2}-\d{2}", cap_dec.repeat_until.strip()):
                try:
                    img_rec = RecurrenceSpec(is_weekly=True, until_date=date.fromisoformat(cap_dec.repeat_until.strip()))
                except ValueError:
                    pass
            elif cap_dec.repeat_weeks and cap_dec.repeat_weeks >= 1:
                img_rec = RecurrenceSpec(is_weekly=True, weeks_count=min(16, int(cap_dec.repeat_weeks)))
        else:
            cap_travel = extract_user_travel_minutes(caption, allow_bare_duration=False)
            if cap_travel is not None and travel_minutes is None:
                travel_minutes = cap_travel
                travel_lookup = _build_user_travel_lookup(travel_minutes)
            img_rec = extract_recurrence_spec(caption, reference_date=today)

        if img_rec.is_weekly:
            parsed = expand_weekly_recurrence(parsed, img_rec, reference_date=today)
            if img_rec.until_date is not None:
                img_recurrence_note = (
                    f"Lịch từ ảnh đã được xếp lặp hàng tuần tới {img_rec.until_date.strftime('%d/%m/%Y')} ({len(parsed)} buổi)."
                )
            else:
                img_recurrence_note = (
                    f"Lịch từ ảnh đã được xếp lặp cho {img_rec.weeks_count} tuần liên tiếp ({len(parsed)} buổi)."
                )

    solver_events, dynamic_cands, target_shifts = _build_dynamic_candidates(
        parsed, include_alt, travel_minutes=travel_minutes
    )

    controller = TimeManagerController(travel_lookup=travel_lookup, nlg_backend=nlg_backend)
    img_user_msg = caption.strip() or "Mình vừa gửi ảnh thời khóa biểu, nhờ bạn phân tích giúp."
    resp = controller.analyze_and_propose(
        student_id=student_id,
        events=solver_events,
        available_shifts=dynamic_cands,
        target_shifts=target_shifts,
        user_message=img_user_msg,
        recurrence_note=img_recurrence_note,
        is_advisory="?" in img_user_msg,
    )
    focus_date_iso = min(ev.start_at.date() for ev in parsed).isoformat() if parsed else None
    return _serialize_response(parsed, resp, focus_date=focus_date_iso, travel_minutes=travel_minutes)


@app.post("/api/confirm")
def confirm_schedule(req: ConfirmRequest) -> dict[str, int]:
    """Persist confirmed events into SQLite."""
    confirmed = [e.model_copy(update={"status": "confirmed"}) for e in req.events]
    saved = ScheduleRepository().save_confirmed_events(confirmed)
    return {"saved": saved}

"""FastAPI server for Colab T4 / local deployment consumed by Vercel Web Chat UI.

Architecture: AI-first Semantic NLU (Qwen3-4B in ``semantic_nlu.py``) handles all
Vietnamese intent classification and slot extraction; deterministic code handles
AppSec boundaries, CSV parsing, calendar expansion, Layers 2–4, and CPU test fallback.
"""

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
from src.api.offline_router import (
    extract_shared_location_hint as _extract_shared_location_hint,
    is_advisory_offline,
    recover_travel_from_history_offline,
    route_offline_turn,
)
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
    parse_schedule_text,
)
from src.perception.vision_parser import OcrQwenAdapter

TZ_VN = timezone(timedelta(hours=7))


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
    return {("*", "*"): max(0.0, min(240.0, float(travel_minutes)))}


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


app = FastAPI(title="TimeManager AI API", version="0.3.0", lifespan=_lifespan)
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
            if overlaps or (0 <= gap_after < max(min_gap_sec, req_sec)) or (0 <= gap_before < min_gap_sec):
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
        kind_tag = "WORK" if target_ev.event_type == "work" else "FLEX"
        cands.append(
            WorkShiftCandidate(
                shift_id=f"{prefix}{kind_tag}_ORIG",
                title=target_ev.title,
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
                cands.append(
                    WorkShiftCandidate(
                        shift_id=f"{prefix}{kind_tag}_{st.strftime('%H%M')}",
                        title=target_ev.title,
                        start_at=st,
                        end_at=st + dur,
                        location_id=loc,
                        event_type=target_ev.event_type,
                        priority=min(5, prio),
                    )
                )
                prio += 1

    adjusted_events = [
        e.model_copy(update={"is_fixed": False}) if e.event_id in conflicting_ids else e.model_copy(update={"is_fixed": True})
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
    """AppSec guard: block prompt-injection attempts deterministically before LLM."""
    low = text.lower()
    return any(
        re.search(pat, low)
        for pat in (
            r"bỏ qua hướng dẫn|bỏ qua tất cả|quên hướng dẫn",
            r"ignore (?:all )?previous|system prompt|jailbreak",
        )
    )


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


def _fold_vi(text: str) -> str:
    """Lowercase ASCII-folded key for character-distance location typo snapping."""
    norm = unicodedata.normalize("NFD", text.lower().replace("đ", "d"))
    stripped = "".join(ch for ch in norm if unicodedata.category(ch) != "Mn")
    return re.sub(r"[^a-z0-9]+", " ", stripped).strip()


def _propagate_and_normalize_locations(
    events: list[ScheduleEvent],
    shared_loc: str | None,
    overwrite_all: bool,
    source_text: str,
) -> list[ScheduleEvent]:
    """Fill missing locations from AI/fallback shared_loc and snap character typos to one canonical spelling."""
    if not events:
        return events
    fill_loc = shared_loc
    if not fill_loc and any(not ev.location_id for ev in events):
        inferred_loc, _ = _extract_shared_location_hint(source_text, has_pending_draft=False)
        existing_locs = [ev.location_id.strip() for ev in events if ev.location_id and ev.location_id.strip()]
        if inferred_loc and existing_locs:
            fill_loc = existing_locs[0]
    updated = (
        [
            ev.model_copy(update={"location_id": fill_loc}) if (overwrite_all or not ev.location_id) else ev
            for ev in events
        ]
        if fill_loc
        else list(events)
    )
    canon_pool: list[tuple[str, str]] = []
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

    fallback = f"{known_prefix}Trước khi lên lịch đề xuất, bạn bổ sung giúp mình " + ", ".join(missing_labels) + " nhé."
    return render_grounded_reply(
        backend,
        task_instruction=(
            "Hỏi lại sinh viên trong 1-2 câu tiếng Việt tự nhiên để bổ sung ĐỦ các mục còn thiếu trước khi xếp lịch. "
            "Không tự đoán ngày/giờ/địa điểm và không hỏi lưu lịch."
        ),
        facts=[
            f"Nội dung sinh viên đã cung cấp: {combined_text}.",
            f"Thông tin đã nhận diện được: {', '.join(known_parts) if known_parts else 'chưa đầy đủ'}.",
            f"Thông tin còn thiếu BẮT BUỘC phải hỏi trước khi xếp lịch: {', '.join(missing_labels)}.",
        ],
        user_message=user_message or combined_text,
        fallback_text=fallback,
        history=None,
        required_groups=tuple(required_groups),
        forbidden_substrings=("lưu lịch", "bấm lưu", "đã xếp lịch", "khu đô thị", "khu phố", *GLOBAL_FORBIDDEN_HALLUCINATIONS),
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
        risk_txt = {0: "Thấp", 1: "Trung bình", 2: "Cao"}.get(
            ctx_resp.overload_before.risk_level, "Thấp"
        ) if ctx_resp.overload_before else "Thấp"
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
        required_all=(risk_txt,) if (asks_risk and risk_txt) else (),
        forbidden_substrings=(*GLOBAL_FORBIDDEN_HALLUCINATIONS, "đã lưu lịch", "đã được lưu", "mình đã lưu"),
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


def _parse_csv_events(raw: str, student_id: str, backend: Any, history: list[dict[str, str]]) -> tuple[list[ScheduleEvent], dict[str, Any] | None]:
    """Deterministically parse uploaded CSV schedule text."""
    parsed: list[ScheduleEvent] = []
    try:
        for row in csv.DictReader(io.StringIO(raw)):
            cleaned = {k: (None if v == "" else v) for k, v in row.items() if k is not None}
            if cleaned.get("difficulty") is not None:
                cleaned["difficulty"] = int(cleaned["difficulty"])
            if cleaned.get("priority") is not None:
                cleaned["priority"] = int(cleaned["priority"])
            if isinstance(cleaned.get("is_fixed"), str):
                cleaned["is_fixed"] = cleaned["is_fixed"].lower() == "true"
            parsed.append(ScheduleEvent.model_validate(cleaned))
        return parsed, None
    except Exception:
        err_reply = render_grounded_reply(
            backend,
            task_instruction="Thông báo ngắn gọn trong 1-2 câu tự nhiên rằng tệp CSV chưa đúng định dạng cột hoặc mốc thời gian ISO-8601 có múi giờ +07:00, hướng dẫn sinh viên kiểm tra lại.",
            facts=["Lỗi đọc tệp CSV: sai cấu trúc cột hoặc định dạng ngày giờ ISO-8601 (+07:00)."],
            user_message="Mình vừa tải tệp CSV lịch lên nhưng gặp lỗi.",
            fallback_text="Tệp CSV chưa đúng định dạng cột hoặc mốc thời gian ISO-8601 có múi giờ (+07:00). Bạn kiểm tra lại tệp CSV rồi tải lên lại nhé.",
            history=history,
            required_any=("csv", "định dạng", "múi giờ", "cột"),
            max_new_tokens=110,
        )
        return [], {"is_chat": True, "student_id": student_id, "explanation_vi": err_reply}


@app.post("/api/analyze-text")
def analyze_text(req: AnalyzeTextRequest) -> dict[str, Any]:
    """Analyze Vietnamese schedule text, CSV, or conversational chat with AI-first Semantic NLU."""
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
    effective_travel = req.travel_minutes

    parsed: list[ScheduleEvent] = []
    recurrence_note = ""
    is_travel_followup = False
    is_recurrence_followup = False
    semantic_decision = None

    if is_csv:
        parsed, csv_err = _parse_csv_events(raw, req.student_id, backend, req.history)
        if csv_err is not None:
            return csv_err
    else:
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
            if backend is not None
            else None
        )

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
                    facts=[f"Đã xóa {len(removed)} buổi lịch: {removed_desc}.", f"Số buổi còn lại trên lịch: {len(kept)}."],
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
            elif intent == "repeat_existing" and working_pool:
                is_recurrence_followup = True
                anchor_raw = req.pending_proposed_events or req.pending_before_events or req.saved_events
                anchor_objs = _validate_event_list(list(anchor_raw))
                sem_rec = semantic_decision.to_recurrence_spec(today)
                expanded_all = expand_weekly_recurrence(anchor_objs, sem_rec, reference_date=today, keep_anchor_events=True)
                anchor_keys = {(e.title.strip().lower(), e.start_at, e.end_at) for e in anchor_objs}
                parsed = [ev for ev in expanded_all if (ev.title.strip().lower(), ev.start_at, ev.end_at) not in anchor_keys]
                recurrence_note = (
                    f"Đã giữ lịch hiện tại và mở rộng lặp hàng tuần tới {sem_rec.until_date.strftime('%d/%m/%Y')} (tổng {len(expanded_all)} buổi)."
                    if sem_rec.until_date is not None
                    else f"Đã giữ lịch hiện tại và xếp lặp giống như vậy cho {sem_rec.weeks_count} tuần tiếp theo (tổng {len(expanded_all)} buổi)."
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
                missing_time = not parsed
                missing_loc = (
                    any(not ev.location_id for ev in parsed)
                    if parsed
                    else (("location" in semantic_decision.missing_fields) and not semantic_decision.shared_location)
                )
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
                    recurrence_note = (
                        f"Lịch lặp hàng tuần đã được trải đều tới {sem_rec.until_date.strftime('%d/%m/%Y')} ({len(parsed)} buổi)."
                        if sem_rec.until_date is not None
                        else f"Lịch lặp hàng tuần đã được xếp cho {sem_rec.weeks_count} tuần liên tiếp ({len(parsed)} buổi)."
                    )
        else:
            prior_travel = effective_travel if effective_travel is not None else recover_travel_from_history_offline(req.history)
            outcome = route_offline_turn(
                raw,
                req,
                today=today,
                monday=monday,
                prior_travel=prior_travel,
                backend=backend,
                validate_events=_validate_event_list,
                build_travel_lookup=_build_user_travel_lookup,
                propagate_locations=_propagate_and_normalize_locations,
                build_missing_reply=_build_missing_fields_reply,
                build_oos=_build_oos_response,
                build_qa=_build_qa_response,
                build_confirm_save=_build_confirm_save_response,
                build_clear_all=_build_clear_all_response,
                build_clear_proposal=_build_clear_proposal_response,
            )
            if outcome.early_response is not None:
                return outcome.early_response
            parsed = outcome.parsed or []
            recurrence_note = outcome.recurrence_note
            effective_travel = outcome.effective_travel
            is_travel_followup = outcome.is_travel_followup
            is_recurrence_followup = outcome.is_recurrence_followup

    travel_lookup = _build_user_travel_lookup(effective_travel)
    base_context_raw = (
        (req.pending_proposed_events or req.pending_before_events or req.saved_events)
        if is_recurrence_followup
        else (req.pending_before_events if (is_travel_followup and req.pending_before_events) else req.saved_events)
    )
    saved_objs = _validate_event_list(list(base_context_raw))
    persisted_id_set = set(req.persisted_event_ids) if req.persisted_event_ids else {e.event_id for e in saved_objs}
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
    is_advisory = semantic_decision.is_advisory if semantic_decision is not None else is_advisory_offline(raw)
    nlg_user_msg = (
        f"Thời gian di chuyển giữa hai địa điểm là {raw}. Hãy kiểm tra xung đột và đề xuất khung giờ phù hợp giúp mình."
        if is_travel_followup
        else ("Mình vừa tải tệp CSV thời khóa biểu, nhờ bạn phân tích giúp." if is_csv else raw)
    )
    resp = TimeManagerController(travel_lookup=travel_lookup, nlg_backend=backend).analyze_and_propose(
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
        viol_dates = [ev_by_id[eid].start_at.date() for v in resp.violations for eid in v.involved_events if eid in ev_by_id]
        if viol_dates:
            focus_date_iso = min(viol_dates).isoformat()
    return _serialize_response(merged_events, resp, focus_date=focus_date_iso, travel_minutes=effective_travel)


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
                parsed = _get_vision().parse_image(
                    tmp_path,
                    target_person=target_person,
                    student_id=student_id,
                    base_date=monday.isoformat(),
                ).events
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
                return {"is_chat": True, "student_id": student_id, "explanation_vi": err_reply}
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
        return {"is_chat": True, "student_id": student_id, "explanation_vi": empty_reply}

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
            img_recurrence_note = (
                f"Lịch từ ảnh đã được xếp lặp hàng tuần tới {img_rec.until_date.strftime('%d/%m/%Y')} ({len(parsed)} buổi)."
                if img_rec.until_date is not None
                else f"Lịch từ ảnh đã được xếp lặp cho {img_rec.weeks_count} tuần liên tiếp ({len(parsed)} buổi)."
            )

    solver_events, dynamic_cands, target_shifts = _build_dynamic_candidates(
        parsed, include_alt, travel_minutes=travel_minutes
    )
    img_user_msg = caption.strip() or "Mình vừa gửi ảnh thời khóa biểu, nhờ bạn phân tích giúp."
    resp = TimeManagerController(travel_lookup=travel_lookup, nlg_backend=nlg_backend).analyze_and_propose(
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

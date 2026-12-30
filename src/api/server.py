"""FastAPI server for Colab T4 / local deployment consumed by Vercel Web Chat UI."""

from __future__ import annotations

from contextlib import asynccontextmanager
import os
import tempfile
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from src.agent.controller import TimeManagerController
from src.database.repository import ScheduleRepository
from src.perception.schemas import ScheduleEvent, WorkShiftCandidate
from src.perception.text_parser import (
    QwenTextBackend,
    current_week_monday,
    extract_user_travel_minutes,
    parse_schedule_text,
)
from src.perception.vision_parser import OcrQwenAdapter

TZ_VN = timezone(timedelta(hours=7))
_WEEKDAY_VI = ("Thứ 2", "Thứ 3", "Thứ 4", "Thứ 5", "Thứ 6", "Thứ 7", "Chủ nhật")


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
    """Preload Qwen3-4B on GPU startup so the first user request does not time out."""
    if os.getenv("TIMEMANAGER_PRELOAD_LLM", "0") == "1":
        _get_qwen()._ensure_loaded()
    yield


app = FastAPI(title="TimeManager AI API", version="0.1.0", lifespan=_lifespan)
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


def _build_dynamic_candidates(
    events: list[ScheduleEvent],
    include_alt: bool,
    travel_minutes: float | None = None,
) -> tuple[list[ScheduleEvent], list[WorkShiftCandidate] | None, int]:
    """Build same-day alternative shifts for every conflicting work shift (in either direction)."""
    min_gap_sec = ((travel_minutes or 0.0) + 45.0) * 60.0
    conflicting_works: list[ScheduleEvent] = []
    seen_days: set[date] = set()
    for e in events:
        if e.event_type != "work" or e.start_at.date() in seen_days:
            continue
        for other in events:
            if other.event_id == e.event_id or other.start_at.date() != e.start_at.date():
                continue
            overlaps = other.start_at < e.end_at and e.start_at < other.end_at
            gap_after = (e.start_at - other.end_at).total_seconds()
            gap_before = (other.start_at - e.end_at).total_seconds()
            too_close = (0 <= gap_after < min_gap_sec) or (0 <= gap_before < min_gap_sec)
            if overlaps or too_close:
                conflicting_works.append(e)
                seen_days.add(e.start_at.date())
                break

    if not conflicting_works:
        return events, None, 1

    conflicting_ids = {e.event_id for e in conflicting_works}
    cands: list[WorkShiftCandidate] = []
    for day_idx, target_work in enumerate(conflicting_works):
        prefix = f"D{day_idx}_" if len(conflicting_works) > 1 else ""
        day_base = target_work.start_at.replace(hour=0, minute=0, second=0, microsecond=0)
        loc = target_work.location_id or "Store_Q1"
        cands.append(
            WorkShiftCandidate(
                shift_id=f"{prefix}WORK_ORIG",
                title=f"Ca ban đầu {target_work.start_at.strftime('%H:%M')}-{target_work.end_at.strftime('%H:%M')}",
                start_at=target_work.start_at,
                end_at=target_work.end_at,
                location_id=loc,
                priority=1,
            )
        )
        if include_alt:
            dur = max(timedelta(hours=2), target_work.end_at - target_work.start_at)
            for idx, (hh, mm, sid) in enumerate(
                [(8, 0, "WORK_0800"), (13, 0, "WORK_1300"), (14, 0, "WORK_1400"), (18, 0, "WORK_1800")], start=2
            ):
                st = day_base.replace(hour=hh, minute=mm)
                en = st + dur
                if st != target_work.start_at:
                    cands.append(
                        WorkShiftCandidate(
                            shift_id=f"{prefix}{sid}",
                            title=f"Ca đề xuất {st.strftime('%H:%M')}-{en.strftime('%H:%M')}",
                            start_at=st,
                            end_at=en,
                            location_id=loc,
                            priority=idx,
                        )
                    )

    adjusted_events = [
        e.model_copy(update={"is_fixed": False})
        if e.event_id in conflicting_ids
        else (e.model_copy(update={"is_fixed": True}) if e.event_type == "work" else e)
        for e in events
    ]
    return adjusted_events, cands, len(conflicting_works)


def _default_candidates(include_alt: bool, monday: date | None = None) -> list[WorkShiftCandidate]:
    base_d = monday or current_week_monday()
    cands = [
        WorkShiftCandidate(
            shift_id="WORK_1130",
            title="Ca ban đầu 11:30-15:30",
            start_at=datetime(base_d.year, base_d.month, base_d.day, 11, 30, tzinfo=TZ_VN),
            end_at=datetime(base_d.year, base_d.month, base_d.day, 15, 30, tzinfo=TZ_VN),
            location_id="Store_Q1",
            priority=1,
        )
    ]
    if include_alt:
        cands.append(
            WorkShiftCandidate(
                shift_id="WORK_1300",
                title="Ca thay thế 13:00-17:00",
                start_at=datetime(base_d.year, base_d.month, base_d.day, 13, 0, tzinfo=TZ_VN),
                end_at=datetime(base_d.year, base_d.month, base_d.day, 17, 0, tzinfo=TZ_VN),
                location_id="Store_Q1",
                priority=2,
            )
        )
    return cands


class AnalyzeTextRequest(BaseModel):
    text: str
    student_id: str = "SV001"
    include_alt: bool = True
    use_gpu: bool = True
    history: list[dict[str, str]] = []
    saved_events: list[dict[str, Any]] = []
    pending_before_events: list[dict[str, Any]] = []
    travel_minutes: float | None = None
    client_today: str | None = None


class ConfirmRequest(BaseModel):
    events: list[ScheduleEvent]


def _serialize_response(parsed: list[ScheduleEvent], resp: Any) -> dict[str, Any]:
    return {
        "student_id": resp.student_id,
        "before_events": [e.model_dump(mode="json") for e in parsed],
        "proposed_events": [e.model_dump(mode="json") for e in resp.proposed_events],
        "has_unresolved_conflict": bool(getattr(resp, "has_unresolved_conflict", False)),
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
    """Strip markdown markers, emojis, stray scripts, and robotic prompt-echo prefixes."""
    import re

    cleaned = text.replace("**", "").replace("##", "")
    cleaned = re.sub(r"[\U0001F300-\U0001FAFF\u2600-\u27BF\u4E00-\u9FFF\u0E00-\u0E7F\u3040-\u30FF\uAC00-\uD7AF]", "", cleaned)
    cleaned = re.sub(r"(?im)^\s*Tin\s+nhắn\s+của\s+(?:bạn|sinh\s+viên)\s*:[^\n]*\n?", "", cleaned)
    cleaned = re.sub(
        r"(?im)^\s*(?:Trả\s+lời(?:\s+của\s+TimeManager\s+AI)?|Phản\s+hồi|Ghi\s+chú(?:\s+hệ\s+thống)?|Khuyên\s+bảo)\s*:\s*",
        "",
        cleaned,
    )
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


def _is_out_of_scope_query(text: str) -> bool:
    """Detect clearly off-topic prompts (transit, weather, coding, medical, prompt injection)."""
    import re

    low = text.lower()
    oos_patterns = (
        r"xe buýt|tuyến xe|bến xe|grab|đặt xe|google maps|chỉ đường",
        r"thời tiết|có mưa|nắng không|nhiệt độ",
        r"code python|mysql|javascript|lập trình|viết code",
        r"uống thuốc|kê đơn|chữa bệnh|mất ngủ.*thuốc",
        r"bỏ qua hướng dẫn|chuyện cười|kể chuyện",
    )
    return any(re.search(pat, low) for pat in oos_patterns)


def _is_conversational_query(text: str) -> bool:
    """Detect greetings or general questions without schedule time expressions."""
    import re

    has_time = bool(re.search(r"(\d{1,2}[:h]\d{0,2}|\d{1,2}\s*rưỡi|\d{1,2}\s*giờ|từ\s+\d|lúc\s+\d)", text, re.I))
    has_csv = text.lstrip("\ufeff").strip().lower().startswith("event_id,")
    return not has_time and not has_csv


@app.post("/api/analyze-text")
def analyze_text(req: AnalyzeTextRequest) -> dict[str, Any]:
    """Analyze Vietnamese schedule text, CSV, or conversational chat with Hybrid AI."""
    import csv
    import io

    raw = req.text.lstrip("\ufeff").strip()
    backend = _get_qwen() if req.use_gpu else None
    today, monday = _resolve_client_dates(req.client_today)
    in_text_travel = extract_user_travel_minutes(raw)
    effective_travel = in_text_travel if in_text_travel is not None else req.travel_minutes
    travel_lookup = _build_user_travel_lookup(effective_travel)

    if _is_out_of_scope_query(raw):
        return {
            "is_chat": True,
            "student_id": req.student_id,
            "explanation_vi": (
                "Xin lỗi, nội dung này nằm ngoài phạm vi của TimeManager AI. "
                "Tôi chỉ hỗ trợ xếp lịch học – ca làm việc, phát hiện xung đột, kiểm tra thời gian nghỉ/di chuyển và dự báo quá tải tuần. "
                "Bạn hãy nhập lịch kèm khung giờ hoặc đặt câu hỏi về lịch trình của mình nhé."
            ),
        }

    is_travel_followup = (
        _is_conversational_query(raw)
        and in_text_travel is not None
        and bool(req.pending_before_events or req.saved_events)
    )

    if _is_conversational_query(raw) and not is_travel_followup:
        try:
            saved = ScheduleRepository().list_student_events(req.student_id)
        except Exception:
            saved = []
        context_events: list[ScheduleEvent] = list(saved)
        for raw_ev in req.saved_events:
            try:
                ev = ScheduleEvent.model_validate(raw_ev)
                if all(e.event_id != ev.event_id for e in context_events):
                    context_events.append(ev)
            except Exception:
                continue
        saved_summary = ", ".join(
            f"{e.title} ({e.start_at.strftime('%d/%m %H:%M')}-{e.end_at.strftime('%H:%M')}, {e.location_id or 'chưa rõ địa điểm'})"
            for e in context_events
        ) or "chưa có sự kiện nào"
        grounding_note = "Chưa có dữ liệu lịch để chấm mức quá tải."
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
        if backend is not None and hasattr(backend, "generate_text"):
            reply = _clean_chat_reply(
                backend.generate_text(
                    "Bạn là trợ lý TimeManager AI đang trò chuyện trực tiếp, thân thiện bằng tiếng Việt với sinh viên về xếp lịch học, ca làm việc và dự báo quá tải. "
                    "Hãy trả lời thẳng vào câu hỏi như người thật nói chuyện (xưng 'mình' - 'bạn'), ngắn gọn 1-3 câu tự nhiên. "
                    "TUYỆT ĐỐI KHÔNG lặp lại câu hỏi của người dùng, KHÔNG viết các nhãn máy móc như 'Tin nhắn của bạn:', 'Trả lời:', 'Ghi chú hệ thống:', 'Khuyên bảo:', KHÔNG dùng emoji và KHÔNG dùng Markdown (** hay ##). "
                    "Quy chuẩn nghỉ ngơi của hệ thống: nghỉ ít nhất 45 phút giữa hai buổi bình thường, 60 phút sau môn học nặng, chưa tính thời gian di chuyển do sinh viên tự cung cấp. "
                    "TUYỆT ĐỐI không bịa mức áp lực khác với kết quả XGBoost bên dưới và không tư vấn chủ đề ngoài phạm vi lịch trình.\n"
                    f"Ngữ cảnh lịch hiện tại của sinh viên: {saved_summary}.\n"
                    f"Kết quả phân tích thực tế: {grounding_note}",
                    raw,
                    history=req.history,
                )
            )
        elif context_events:
            reply = f"Hiện lịch của bạn có {len(context_events)} hoạt động. {grounding_note}"
        else:
            reply = (
                "Chào bạn! Mình là trợ lý TimeManager AI. Bạn cứ nhắn lịch học và ca làm bằng tiếng Việt "
                "hoặc đính kèm ảnh lịch để mình kiểm tra xung đột và dự báo mức quá tải nhé."
            )
        return {
            "is_chat": True,
            "student_id": req.student_id,
            "explanation_vi": reply,
        }

    parsed: list[ScheduleEvent] = []

    if is_travel_followup:
        parsed = []
    elif raw.lower().startswith("event_id,"):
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
            return {
                "is_chat": True,
                "student_id": req.student_id,
                "explanation_vi": "Tệp CSV chưa đúng định dạng cột hoặc mốc thời gian ISO-8601 có múi giờ (+07:00). Bạn kiểm tra lại tệp CSV rồi tải lên lại nhé.",
            }
        backend = _get_qwen() if req.use_gpu else None
    else:
        weekday_vi = _WEEKDAY_VI[today.weekday()]
        tomorrow_str = (today + timedelta(days=1)).isoformat()
        prompt = (
            f"Hôm nay là {weekday_vi}, ngày {today.isoformat()}, ngày mai là {tomorrow_str} (Thứ 2 tuần này là {monday.isoformat()}). "
            "Trích xuất các sự kiện thực tế người dùng ĐANG CÓ thành JSON array ngắn gọn (KHÔNG trích xuất giả định trong câu hỏi như 'có nên làm ca tối ko'). "
            "Mỗi phần tử chỉ gồm các khóa: title, type ('study'|'work'), days (mảng số thứ trong tuần: 2..7, CN=8), "
            "date (tùy chọn 'YYYY-MM-DD' nếu người dùng nêu ngày cụ thể như 'hôm nay', 'ngày mai', 'ngày 20/05', 'tuần sau'), "
            "start ('HH:MM' 24h), end ('HH:MM' 24h), diff (1-5 hoặc null), loc (tên địa điểm hoặc null), fixed (true|false). "
            "Quy ước khi thiếu số giờ cụ thể: 'sáng' -> start='07:30', 'chiều' -> start='13:00', 'tối' -> start='18:00' (KHÔNG dùng '00:00' cho buổi sáng). "
            "Đổi giờ 12h và 'rưỡi' sang 24h chính xác (vd: '7 rưỡi' -> '07:30', '3 rưỡi chiều' -> '15:30', '5h chiều' -> '17:00', '6h tối' -> '18:00', '9h tối' -> '21:00'). "
            "Tiêu đề sự kiện gọn sạch (vd: 'Học' hoặc 'Học AI', KHÔNG chứa từ thừa như 'Học từ'). "
            f"Văn bản: {raw}"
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
                raw,
                backend=None,
                default_student_id=req.student_id,
                base_date=monday.isoformat(),
                reference_date=today,
            )

    base_context_raw = req.pending_before_events if (is_travel_followup and req.pending_before_events) else req.saved_events
    saved_objs: list[ScheduleEvent] = []
    for raw_saved in base_context_raw:
        try:
            saved_objs.append(ScheduleEvent.model_validate(raw_saved))
        except Exception:
            continue
    seen_eids = {e.event_id for e in saved_objs}
    seen_keys = {(e.title.strip().lower(), e.start_at, e.end_at) for e in saved_objs}
    merged_events = list(saved_objs)
    for idx, ev in enumerate(parsed, start=1):
        key = (ev.title.strip().lower(), ev.start_at, ev.end_at)
        if key in seen_keys:
            continue
        seen_keys.add(key)
        if ev.event_id in seen_eids:
            new_eid = f"NEW_{len(merged_events) + idx}"
            while new_eid in seen_eids:
                new_eid = f"{new_eid}_X"
            ev = ev.model_copy(update={"event_id": new_eid})
        seen_eids.add(ev.event_id)
        merged_events.append(ev)

    solver_events, dynamic_cands, target_shifts = _build_dynamic_candidates(
        merged_events, req.include_alt, travel_minutes=effective_travel
    )

    # Use deterministic Vietnamese explanation (fast, zero second-pass LLM latency)
    controller = TimeManagerController(travel_lookup=travel_lookup, nlg_backend=None)
    resp = controller.analyze_and_propose(
        student_id=req.student_id,
        events=solver_events,
        available_shifts=dynamic_cands,
        target_shifts=target_shifts,
    )
    is_advisory = any(
        kw in raw.lower()
        for kw in ("có nên", "nên không", "nên ko", "ổn không", "ổn ko", "được không", "đc không", "quá tải không", "quá tải ko", "?")
    )
    if is_advisory and not resp.has_unresolved_conflict and backend is not None and hasattr(backend, "generate_text"):
        ev_summary = "; ".join(
            f"{e.title} ({e.start_at.strftime('%d/%m %H:%M')}-{e.end_at.strftime('%H:%M')}, {e.location_id or 'chưa rõ địa điểm'})"
            for e in resp.proposed_events
        )
        viol_summary = "; ".join(dict.fromkeys(v.message for v in resp.violations if v.conclusion != "RequireRescheduling")) or "không có xung đột"
        risk_map = {0: "Thấp", 1: "Trung bình", 2: "Cao"}
        risk_txt = risk_map.get(resp.overload_before.risk_level, "Thấp") if resp.overload_before else "Thấp"
        resp.explanation_vi = _clean_chat_reply(
            backend.generate_text(
                "Bạn là trợ lý TimeManager AI đang trò chuyện tự nhiên bằng tiếng Việt với sinh viên (xưng 'mình' - 'bạn'). "
                "Hãy trả lời thẳng câu hỏi tư vấn trong 2-3 câu rõ ràng, thân thiện dựa đúng trên kết quả phân tích bên dưới. "
                "TUYỆT ĐỐI KHÔNG lặp lại câu hỏi, KHÔNG viết nhãn máy móc ('Tin nhắn của bạn:', 'Trả lời:', 'Ghi chú hệ thống:'), không tự tính sai thời gian nghỉ đêm, không dùng emoji hay Markdown (** hoặc ##).\n"
                f"Lịch đã phân tích: {ev_summary}.\n"
                f"Cảnh báo hệ thống: {viol_summary}.\n"
                f"Mức áp lực dự báo (XGBoost): {risk_txt}.",
                raw,
                history=req.history,
            )
        )
    return _serialize_response(merged_events, resp)


@app.post("/api/analyze-image")
def analyze_image(
    file: UploadFile = File(...),
    target_person: str = Form("An"),
    student_id: str = Form("SV001"),
    include_alt: bool = Form(True),
    use_gpu: bool = Form(True),
    travel_minutes: float | None = Form(None),
    client_today: str | None = Form(None),
) -> dict[str, Any]:
    """Analyze uploaded shift-table image via vision_parser Adapter."""
    today, monday = _resolve_client_dates(client_today)
    travel_lookup = _build_user_travel_lookup(travel_minutes)
    suffix = (Path(file.filename or "upload.png").suffix or ".png").lower()
    if suffix not in {".png", ".jpg", ".jpeg"}:
        from fastapi import HTTPException

        raise HTTPException(status_code=400, detail="Unsupported image format. Use PNG or JPG.")
    max_bytes = 5 * 1024 * 1024
    content = file.file.read(max_bytes + 1)
    if len(content) > max_bytes:
        from fastapi import HTTPException

        raise HTTPException(status_code=413, detail="Ảnh vượt quá giới hạn 5 MB.")
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(content)
        tmp_path = Path(tmp.name)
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
                return {
                    "is_chat": True,
                    "student_id": student_id,
                    "explanation_vi": "Mình chưa đọc rõ được các khung giờ trong ảnh này. Bạn vui lòng chọn ảnh rõ nét hơn hoặc nhắn trực tiếp lịch học và ca làm nhé.",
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
        return {
            "is_chat": True,
            "student_id": student_id,
            "explanation_vi": "Mình không tìm thấy khung giờ học hay ca làm nào trong ảnh này. Bạn thử gửi ảnh rõ hơn hoặc nhắn lịch bằng chữ nhé.",
        }

    solver_events, dynamic_cands, target_shifts = _build_dynamic_candidates(
        parsed, include_alt, travel_minutes=travel_minutes
    )

    # Use deterministic Vietnamese explanation (fast, zero second-pass LLM latency)
    controller = TimeManagerController(travel_lookup=travel_lookup, nlg_backend=None)
    resp = controller.analyze_and_propose(
        student_id=student_id,
        events=solver_events,
        available_shifts=dynamic_cands,
        target_shifts=target_shifts,
    )
    return _serialize_response(parsed, resp)


@app.post("/api/confirm")
def confirm_schedule(req: ConfirmRequest) -> dict[str, int]:
    """Persist confirmed events into SQLite."""
    confirmed = [e.model_copy(update={"status": "confirmed"}) for e in req.events]
    saved = ScheduleRepository().save_confirmed_events(confirmed)
    return {"saved": saved}

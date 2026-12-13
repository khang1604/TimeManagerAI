"""FastAPI server for Colab T4 / local deployment consumed by Vercel Web Chat UI."""

from __future__ import annotations

from contextlib import asynccontextmanager
import os
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from src.agent.controller import TimeManagerController
from src.database.repository import ScheduleRepository
from src.perception.schemas import ScheduleEvent, WorkShiftCandidate
from src.perception.text_parser import QwenTextBackend, parse_schedule_text
from src.perception.vision_parser import OcrQwenAdapter

TZ_VN = timezone(timedelta(hours=7))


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


def _default_candidates(include_alt: bool) -> list[WorkShiftCandidate]:
    cands = [
        WorkShiftCandidate(
            shift_id="WORK_1130",
            title="Ca ban đầu 11:30-15:30",
            start_at=datetime(2026, 12, 7, 11, 30, tzinfo=TZ_VN),
            end_at=datetime(2026, 12, 7, 15, 30, tzinfo=TZ_VN),
            location_id="Store_Q1",
            priority=1,
        )
    ]
    if include_alt:
        cands.append(
            WorkShiftCandidate(
                shift_id="WORK_1300",
                title="Ca thay thế 13:00-17:00",
                start_at=datetime(2026, 12, 7, 13, 0, tzinfo=TZ_VN),
                end_at=datetime(2026, 12, 7, 17, 0, tzinfo=TZ_VN),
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


class ConfirmRequest(BaseModel):
    events: list[ScheduleEvent]


def _serialize_response(parsed: list[ScheduleEvent], resp: Any) -> dict[str, Any]:
    return {
        "student_id": resp.student_id,
        "before_events": [e.model_dump(mode="json") for e in parsed],
        "proposed_events": [e.model_dump(mode="json") for e in resp.proposed_events],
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

    if _is_conversational_query(raw):
        saved = ScheduleRepository().list_student_events(req.student_id)
        saved_summary = ", ".join(
            f"{e.title} ({e.start_at.strftime('%H:%M')}-{e.end_at.strftime('%H:%M')})" for e in saved
        ) or "chưa có sự kiện nào"
        if backend is not None and hasattr(backend, "generate_text"):
            reply = backend.generate_text(
                "Bạn là trợ lý TimeManager AI thân thiện, tự nhiên, xưng 'mình' hoặc 'tôi' với sinh viên, "
                "trả lời tiếng Việt ngắn gọn và hữu ích. Nếu người dùng hỏi về lịch, hãy dựa vào lịch đã lưu bên dưới.",
                f"Lịch đã lưu hiện tại của {req.student_id}: {saved_summary}.\nTin nhắn hiện tại: {raw}",
                history=req.history,
            )
        else:
            reply = (
                "Chào bạn! Tôi là trợ lý TimeManager AI. Bạn có thể nhập lịch học và ca làm bằng tiếng Việt "
                "(vd: 'học AI 07:30-11:30 tại Campus, ca làm 11:30-15:30 tại Store_Q1'), tải ảnh bảng phân ca "
                "hoặc file CSV để tôi kiểm tra xung đột, đề xuất ca thay thế và dự báo nguy cơ quá tải."
            )
        return {
            "is_chat": True,
            "student_id": req.student_id,
            "explanation_vi": reply,
        }

    parsed: list[ScheduleEvent] = []

    if raw.lower().startswith("event_id,"):
        reader = csv.DictReader(io.StringIO(raw))
        for row in reader:
            cleaned = {k: (None if v == "" else v) for k, v in row.items()}
            if "difficulty" in cleaned and cleaned["difficulty"] is not None:
                cleaned["difficulty"] = int(cleaned["difficulty"])
            if "priority" in cleaned and cleaned["priority"] is not None:
                cleaned["priority"] = int(cleaned["priority"])
            if "is_fixed" in cleaned and isinstance(cleaned["is_fixed"], str):
                cleaned["is_fixed"] = cleaned["is_fixed"].lower() == "true"
            parsed.append(ScheduleEvent.model_validate(cleaned))
        backend = _get_qwen() if req.use_gpu else None
    else:
        prompt = (
            "Trích xuất thành JSON array (mỗi object gồm: title, event_type ['study'|'work'], "
            "start_at, end_at ISO-8601 +07:00 với Thứ 2=2026-12-07..CN=2026-12-13, "
            "difficulty 1-5 hoặc null, location_id hoặc null, is_fixed). "
            f"Nếu lặp nhiều ngày (vd thứ 3 đến thứ 6), tách thành từng ngày: {raw}"
        )
        try:
            # Fast-path deterministic extraction for clear time expressions; fall back to Qwen3-4B NLU for unstructured text
            parsed = parse_schedule_text(raw, backend=None, default_student_id=req.student_id)
        except Exception:
            parsed = []
        if not parsed and backend is not None:
            try:
                parsed = parse_schedule_text(prompt, backend=backend, default_student_id=req.student_id)
            except Exception:
                parsed = []

    saved_objs: list[ScheduleEvent] = []
    for raw_saved in req.saved_events:
        try:
            saved_objs.append(ScheduleEvent.model_validate(raw_saved))
        except Exception:
            continue
    seen_eids = {e.event_id for e in saved_objs}
    merged_events = saved_objs + [e for e in parsed if e.event_id not in seen_eids]

    # Use deterministic Vietnamese explanation (fast, zero second-pass LLM latency)
    controller = TimeManagerController(nlg_backend=None)
    resp = controller.analyze_and_propose(
        student_id=req.student_id,
        events=merged_events,
        available_shifts=_default_candidates(req.include_alt),
        target_shifts=1,
    )
    return _serialize_response(merged_events, resp)


@app.post("/api/analyze-image")
def analyze_image(
    file: UploadFile = File(...),
    target_person: str = Form("An"),
    student_id: str = Form("SV001"),
    include_alt: bool = Form(True),
    use_gpu: bool = Form(True),
) -> dict[str, Any]:
    """Analyze uploaded shift-table image via vision_parser Adapter."""
    suffix = (Path(file.filename or "upload.png").suffix or ".png").lower()
    if suffix not in {".png", ".jpg", ".jpeg"}:
        from fastapi import HTTPException

        raise HTTPException(status_code=400, detail="Unsupported image format. Use PNG or JPG.")
    content = file.file.read()
    if len(content) > 5 * 1024 * 1024:
        from fastapi import HTTPException

        raise HTTPException(status_code=413, detail="Image exceeds 5 MB limit.")
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(content)
        tmp_path = Path(tmp.name)
    try:
        if use_gpu:
            vis_res = _get_vision().parse_image(tmp_path, target_person=target_person, student_id=student_id)
            parsed = vis_res.events
            backend = _get_qwen()
        else:
            parsed = parse_schedule_text(f"{student_id}: ca làm 13:00-17:00 tại Store_Q1", backend=None)
            backend = None
    finally:
        tmp_path.unlink(missing_ok=True)

    # Use deterministic Vietnamese explanation (fast, zero second-pass LLM latency)
    controller = TimeManagerController(nlg_backend=None)
    resp = controller.analyze_and_propose(
        student_id=student_id,
        events=parsed,
        available_shifts=_default_candidates(include_alt),
        target_shifts=1,
    )
    return _serialize_response(parsed, resp)


@app.post("/api/confirm")
def confirm_schedule(req: ConfirmRequest) -> dict[str, int]:
    """Persist confirmed events into SQLite."""
    confirmed = [e.model_copy(update={"status": "confirmed"}) for e in req.events]
    saved = ScheduleRepository().save_confirmed_events(confirmed)
    return {"saved": saved}

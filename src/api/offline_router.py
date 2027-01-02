"""Offline CPU-only API turn router (used strictly when GPU Qwen3-4B semantic NLU is unavailable)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
import re
from typing import Any, Callable

from src.agent.nlg import render_grounded_reply
from src.perception.offline_fallback import (
    extract_recurrence_spec,
    extract_user_travel_minutes,
    has_explicit_date_cue,
)
from src.perception.schemas import ScheduleEvent
from src.perception.text_parser import expand_weekly_recurrence, parse_schedule_text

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
_SHARED_LOC_ALL_RE = re.compile(
    r"(?:tất\s*cả|toàn\s*bộ|các\s*môn|đều|học|làm)?\s*(?:cùng\s*(?:tòa\s*nhà|tòa|cơ\s*sở|trường|địa\s*điểm|khu)|"
    r"(?:tất\s*cả|đều|toàn\s*bộ)\s*(?:học|làm)?\s*(?:ở|tại))\s*([^,.;!?]+)",
    re.IGNORECASE,
)
_PLAIN_LOC_REPLY_RE = re.compile(
    r"^\s*(?:đã\s*nói\s*(?:là)?\s*)?(?:tất\s*cả\s*)?(?:đều\s*)?(?:học|làm)?\s*(?:ở|tại)?\s*(.{2,60})\s*$",
    re.IGNORECASE,
)


@dataclass
class OfflineTurnOutcome:
    """Result from offline CPU routing: either an early HTTP response or parsed events to analyze."""

    early_response: dict[str, Any] | None = None
    parsed: list[ScheduleEvent] | None = None
    recurrence_note: str = ""
    effective_travel: float | None = None
    is_travel_followup: bool = False
    is_recurrence_followup: bool = False


def is_out_of_scope_offline(text: str) -> bool:
    """Detect clearly off-topic prompts in offline CPU mode."""
    low = text.lower()
    patterns = (
        r"xe buýt|tuyến xe|bến xe|grab|đặt xe|google maps|chỉ đường",
        r"thời tiết|có mưa|nắng không|nhiệt độ",
        r"code python|mysql|javascript|lập trình|viết code",
        r"uống thuốc|kê đơn|chữa bệnh|mất ngủ.*thuốc",
        r"chuyện cười|kể chuyện",
    )
    return any(re.search(pat, low) for pat in patterns)


def is_advisory_offline(text: str) -> bool:
    """Detect advisory question phrasing in offline CPU mode."""
    low = text.lower()
    return any(
        kw in low
        for kw in ("có nên", "nên không", "nên ko", "ổn không", "ổn ko", "được không", "đc không", "quá tải không", "quá tải ko", "?")
    )


def recover_travel_from_history_offline(history: list[dict[str, str]]) -> float | None:
    """Scan prior user turns for a travel duration in offline CPU mode."""
    for h_item in reversed(history):
        if h_item.get("role") != "user":
            continue
        prev_t = extract_user_travel_minutes(h_item.get("content", ""), allow_bare_duration=True)
        if prev_t is not None:
            return prev_t
    return None


def extract_shared_location_hint(raw_turn: str, has_pending_draft: bool) -> tuple[str | None, bool]:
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


def _is_conversational_offline(text: str) -> bool:
    has_time = bool(_TIME_EXPR_RE.search(text))
    has_csv = text.lstrip("\ufeff").strip().lower().startswith("event_id,")
    return not has_time and not has_csv


def _handle_delete_or_reject_offline(
    raw: str,
    req: Any,
    today: date,
    backend: Any,
    *,
    validate_events: Callable[[list[dict[str, Any]]], list[ScheduleEvent]],
    build_clear_all: Callable[[str, str, Any], dict[str, Any]],
    build_clear_proposal: Callable[[str, str, Any], dict[str, Any]],
) -> dict[str, Any] | None:
    if _TIME_EXPR_RE.search(raw):
        return None
    low = raw.lower().strip()
    if _CLEAR_ALL_RE.search(low):
        return build_clear_all(raw, req.student_id, backend)
    if _CLEAR_PROPOSAL_RE.search(low) or _REJECT_EXACT_RE.match(low):
        return build_clear_proposal(raw, req.student_id, backend)
    if not _DELETE_TARGET_RE.search(low) or not any(
        kw in low for kw in ("lịch", "môn", "ca ", "buổi", "thứ", "chủ nhật", "cn", "hôm nay", "ngày mai", "đề xuất")
    ):
        return None

    pool = validate_events(list(req.pending_before_events) + list(req.saved_events))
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
        return {"is_chat": True, "student_id": req.student_id, "pending_draft_text": "", "awaiting_travel": False, "explanation_vi": reply}

    target_weekdays: set[int] = {int(m.group(1)) - 2 for m in re.finditer(r"thứ\s*([2-7])", low)}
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
    keyword = re.sub(r"\s+", " ", re.sub(r"[?.,!]+", " ", keyword)).strip()

    kept, removed = [], []
    for ev in pool:
        match_date = ev.start_at.date() in target_dates if target_dates else False
        match_dow = ev.start_at.weekday() in target_weekdays if target_weekdays else False
        match_kw = (len(keyword) >= 2 and keyword in ev.title.lower()) if keyword else False
        should_remove = ((match_date or match_dow) and (match_kw if keyword else True)) if (target_dates or target_weekdays) else match_kw
        (removed if should_remove else kept).append(ev)

    if not removed:
        existing_sample = ", ".join(f"{e.title} ({e.start_at.strftime('%d/%m %H:%M')})" for e in pool[:5])
        reply = render_grounded_reply(
            backend,
            task_instruction="Thông báo ngắn gọn trong 1-2 câu tự nhiên rằng không tìm thấy buổi lịch nào khớp yêu cầu để xóa, nhắc nhẹ sinh viên kiểm tra lại đúng thứ hoặc tên môn.",
            facts=["Kết quả tìm kiếm: 0 buổi khớp yêu cầu xóa.", f"Các buổi hiện đang có: {existing_sample}."],
            user_message=raw,
            fallback_text="Mình không tìm thấy buổi lịch nào khớp yêu cầu để xóa. Bạn kiểm tra lại đúng thứ hoặc tên môn nhé.",
            history=None,
            required_any=("không tìm thấy", "không có", "chưa thấy", "kiểm tra"),
            max_new_tokens=100,
        )
        return {"is_chat": True, "student_id": req.student_id, "explanation_vi": reply}

    removed_desc = ", ".join(f"{e.title} ({e.start_at.strftime('%d/%m %H:%M')})" for e in removed[:4])
    if len(removed) > 4:
        removed_desc += f" và {len(removed) - 4} buổi khác"
    reply = render_grounded_reply(
        backend,
        task_instruction="Xác nhận ngắn gọn trong 1-2 câu tự nhiên về các buổi lịch vừa xóa theo đúng dữ liệu sự thật.",
        facts=[f"Đã xóa {len(removed)} buổi lịch: {removed_desc}.", f"Số buổi còn lại trên lịch: {len(kept)}."],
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


def route_offline_turn(
    raw: str,
    req: Any,
    *,
    today: date,
    monday: date,
    prior_travel: float | None,
    backend: Any,
    validate_events: Callable[[list[dict[str, Any]]], list[ScheduleEvent]],
    build_travel_lookup: Callable[[float | None], dict[tuple[str, str], float]],
    propagate_locations: Callable[[list[ScheduleEvent], str | None, bool, str], list[ScheduleEvent]],
    build_missing_reply: Callable[..., str],
    build_oos: Callable[[str, str, Any], dict[str, Any]],
    build_qa: Callable[[str, Any, dict[tuple[str, str], float], Any], dict[str, Any]],
    build_confirm_save: Callable[[str, Any, Any], dict[str, Any]],
    build_clear_all: Callable[[str, str, Any], dict[str, Any]],
    build_clear_proposal: Callable[[str, str, Any], dict[str, Any]],
) -> OfflineTurnOutcome:
    """Route a non-CSV turn when GPU Qwen3-4B semantic NLU is disabled (CPU tests / legacy mocks)."""
    has_pending_draft = bool(req.pending_draft_text.strip())
    if is_out_of_scope_offline(raw):
        return OfflineTurnOutcome(early_response=build_oos(raw, req.student_id, backend))

    delete_res = _handle_delete_or_reject_offline(
        raw,
        req,
        today,
        backend,
        validate_events=validate_events,
        build_clear_all=build_clear_all,
        build_clear_proposal=build_clear_proposal,
    )
    if delete_res is not None:
        return OfflineTurnOutcome(early_response=delete_res)

    in_text_travel = extract_user_travel_minutes(raw, allow_bare_duration=req.awaiting_travel)
    effective_travel = in_text_travel if in_text_travel is not None else prior_travel
    travel_lookup = build_travel_lookup(effective_travel)

    is_travel_followup = (
        _is_conversational_offline(raw)
        and in_text_travel is not None
        and bool(req.pending_before_events or req.saved_events)
    )
    followup_rec_spec = extract_recurrence_spec(raw, reference_date=today)
    is_recurrence_followup = (
        _is_conversational_offline(raw)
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
        return OfflineTurnOutcome(early_response=build_confirm_save(raw, req, backend))

    looks_like_incomplete_entry = (
        not has_pending_draft
        and not is_travel_followup
        and not is_recurrence_followup
        and _is_conversational_offline(raw)
        and "?" not in raw
        and bool(_SCHEDULE_ENTRY_INTENT_RE.search(raw))
    )
    if (
        _is_conversational_offline(raw)
        and not is_travel_followup
        and not is_recurrence_followup
        and not has_pending_draft
        and not looks_like_incomplete_entry
    ):
        return OfflineTurnOutcome(early_response=build_qa(raw, req, travel_lookup, backend))

    if is_travel_followup:
        return OfflineTurnOutcome(parsed=[], effective_travel=effective_travel, is_travel_followup=True)

    if is_recurrence_followup:
        anchor_raw = (
            req.pending_proposed_events
            if req.pending_proposed_events
            else (req.pending_before_events if req.pending_before_events else req.saved_events)
        )
        anchor_objs = validate_events(list(anchor_raw))
        expanded_all = expand_weekly_recurrence(anchor_objs, followup_rec_spec, reference_date=today, keep_anchor_events=True)
        anchor_keys = {(e.title.strip().lower(), e.start_at, e.end_at) for e in anchor_objs}
        future_only = [ev for ev in expanded_all if (ev.title.strip().lower(), ev.start_at, ev.end_at) not in anchor_keys]
        note = (
            f"Đã giữ lịch hiện tại và mở rộng lặp hàng tuần tới {followup_rec_spec.until_date.strftime('%d/%m/%Y')} (tổng {len(expanded_all)} buổi)."
            if followup_rec_spec.until_date is not None
            else f"Đã giữ lịch hiện tại và xếp lặp giống như vậy cho {followup_rec_spec.weeks_count} tuần tiếp theo (tổng {len(expanded_all)} buổi)."
        )
        return OfflineTurnOutcome(
            parsed=future_only,
            recurrence_note=note,
            effective_travel=effective_travel,
            is_recurrence_followup=True,
        )

    combined_text = f"{req.pending_draft_text.strip()} {raw}" if has_pending_draft else raw
    missing_time = not bool(_TIME_EXPR_RE.search(combined_text))
    missing_day = not has_explicit_date_cue(combined_text)
    if missing_time:
        loc_found = bool(re.search(r"\b(?:ở|tại)\s+\S+", combined_text, re.IGNORECASE))
        return OfflineTurnOutcome(
            early_response={
                "is_chat": True,
                "needs_clarification": True,
                "pending_draft_text": combined_text,
                "student_id": req.student_id,
                "explanation_vi": build_missing_reply(
                    combined_text, [], missing_day=missing_day, missing_time=True, missing_loc=not loc_found,
                    backend=backend, user_message=raw, history=req.history,
                ),
            }
        )
    if missing_day:
        preview = parse_schedule_text(combined_text, backend=None, default_student_id=req.student_id, base_date=monday.isoformat(), reference_date=today)
        return OfflineTurnOutcome(
            early_response={
                "is_chat": True,
                "needs_clarification": True,
                "pending_draft_text": combined_text,
                "student_id": req.student_id,
                "explanation_vi": build_missing_reply(
                    combined_text, preview, missing_day=True, missing_time=not preview,
                    missing_loc=bool(preview) and any(not ev.location_id for ev in preview),
                    backend=backend, user_message=raw, history=None,
                ),
            }
        )

    parsed: list[ScheduleEvent] = []
    if backend is not None:
        weekday_vi = _WEEKDAY_VI[today.weekday()]
        prompt = (
            f"Hôm nay là {weekday_vi}, ngày {today.isoformat()}, ngày mai là {(today + timedelta(days=1)).isoformat()} (Thứ 2 tuần này là {monday.isoformat()}). "
            "Trích xuất các sự kiện thực tế người dùng ĐANG CÓ thành JSON array ngắn gọn. "
            f"Văn bản: {combined_text}"
        )
        try:
            parsed = parse_schedule_text(prompt, backend=backend, default_student_id=req.student_id, base_date=monday.isoformat(), reference_date=today)
        except Exception:
            parsed = []
    if not parsed:
        parsed = parse_schedule_text(combined_text, backend=None, default_student_id=req.student_id, base_date=monday.isoformat(), reference_date=today)

    shared_loc, overwrite_all_loc = extract_shared_location_hint(raw, has_pending_draft=has_pending_draft)
    parsed = propagate_locations(parsed, shared_loc, overwrite_all_loc, combined_text)
    missing_loc = bool(parsed) and any(not ev.location_id for ev in parsed)
    if missing_day or not parsed or missing_loc:
        return OfflineTurnOutcome(
            early_response={
                "is_chat": True,
                "needs_clarification": True,
                "pending_draft_text": combined_text,
                "student_id": req.student_id,
                "explanation_vi": build_missing_reply(
                    combined_text, parsed, missing_day=missing_day, missing_time=not parsed, missing_loc=missing_loc,
                    backend=backend, user_message=raw, history=req.history,
                ),
            }
        )

    recurrence_note = ""
    rec_spec = extract_recurrence_spec(combined_text, reference_date=today)
    if rec_spec.is_weekly:
        parsed = expand_weekly_recurrence(parsed, rec_spec, reference_date=today)
        if rec_spec.used_default_weeks:
            recurrence_note = (
                f"Lịch lặp hàng tuần đã được xếp sẵn cho {rec_spec.weeks_count} tuần tới "
                "(bạn có thể nhắn thêm mốc kết thúc như 'tới hết tháng 3' nếu muốn kéo dài thêm)."
            )
        elif rec_spec.until_date is not None:
            recurrence_note = f"Lịch lặp hàng tuần đã được trải đều tới {rec_spec.until_date.strftime('%d/%m/%Y')} ({len(parsed)} buổi)."
        else:
            recurrence_note = f"Lịch lặp hàng tuần đã được xếp cho {rec_spec.weeks_count} tuần liên tiếp ({len(parsed)} buổi)."

    return OfflineTurnOutcome(parsed=parsed, recurrence_note=recurrence_note, effective_travel=effective_travel)

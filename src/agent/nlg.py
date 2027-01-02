"""Grounded Vietnamese NLG engine wrapping Qwen3-4B with strict fact-fidelity guardrails."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

from src.perception.schemas import OverloadPrediction, RuleViolation, ScheduleEvent, SolverResult


@dataclass(frozen=True)
class SavedConflictDetail:
    """Structured conflict between an event persisted in DB and a newly entered event."""

    saved_event: ScheduleEvent
    new_event: ScheduleEvent
    issue_kind: str  # "duplicate" | "fixed_overlap" | "overlap" | "tight_gap" | "missing_travel"
    issue_vi: str
    suggested_slots_vi: tuple[str, ...] = ()
    suggested_start_hhmm: str | None = None

RISK_LABELS_VI = {0: "Thấp", 1: "Trung bình", 2: "Cao"}

_NON_VI_SCRIPT_RE = re.compile(
    r"[\U0001F300-\U0001FAFF\u2600-\u27BF\u0400-\u04FF\u4E00-\u9FFF\u0E00-\u0E7F\u3040-\u30FF\uAC00-\uD7AF]"
)
_ECHO_USER_LINE_RE = re.compile(r"(?im)^\s*Tin\s+nhắn\s+của\s+(?:bạn|sinh\s+viên)\s*:[^\n]*\n?")
_ROBOTIC_PREFIX_RE = re.compile(
    r"(?im)^\s*(?:Trả\s+lời(?:\s+của\s+TimeManager\s+AI)?|TimeManager\s+AI|Phản\s+hồi|Ghi\s+chú(?:\s+hệ\s+thống)?|Khuyên\s+bảo|Tóm\s+tắt)\s*:\s*"
)
_MARKDOWN_BULLET_RE = re.compile(r"(?m)^\s*[*•]\s+")
_HHMM_RE = re.compile(r"^(\d{1,2}):(\d{2})$")

_BASE_PERSONA_RULES = (
    "Bạn là TimeManager AI, trợ lý xếp lịch học và ca làm việc cho sinh viên, trò chuyện trực tiếp bằng tiếng Việt tự nhiên (luôn xưng 'mình' - 'bạn', không xưng 'tôi'). "
    "Hãy viết câu trả lời ngắn gọn 2-3 câu, thân thiện, đi thẳng vào vấn đề và chỉ dựa 100% vào mục 'Dữ liệu sự thật từ hệ thống' bên dưới. "
    "TUYỆT ĐỐI KHÔNG lặp lại nguyên văn câu hỏi, KHÔNG viết các nhãn máy móc như 'Tin nhắn của bạn:', 'Trả lời:', 'Ghi chú hệ thống:', "
    "KHÔNG nhắc tên thuật toán nội bộ như 'CP-SAT', 'XGBoost', 'SHAP', 'R01' trong lời trò chuyện với sinh viên, "
    "KHÔNG dùng Markdown (** hay ##), KHÔNG emoji, KHÔNG ký tự tiếng Trung/Nhật/Hàn. "
    "TUYỆT ĐỐI KHÔNG bịa tính năng không có (KHÔNG nhắc email, nhắc nhở, Canva Calendar, Google Calendar, link truy cập, bữa ăn, thiếu ngủ hay giới hạn 1 tuần), "
    "KHÔNG nói 'đã lưu lịch' khi sinh viên chưa bấm nút Lưu lịch, KHÔNG bịa thêm hoạt động cũ, KHÔNG bịa khoảng cách km, KHÔNG gọi hoạt động cá nhân là đi làm, "
    "KHÔNG liệt kê dài dòng từng ngày lặp lẻ tẻ (chỉ nêu gọn theo thứ và khoảng ngày), và KHÔNG đổi kết quả tính toán từ hệ thống."
)

GLOBAL_FORBIDDEN_HALLUCINATIONS: tuple[str, ...] = (
    "canva",
    "email",
    "nhắc nhở",
    "google calendar",
    "15 phút nữa",
    "link truy cập",
    "bữa ăn",
    "thiếu ngủ",
    "phạm vi 1 tuần",
    "phạm vi một tuần",
    "chỉ hỗ trợ 1 tuần",
)


def clean_nlg_reply(text: str) -> str:
    """Strip markdown markers, emojis, stray CJK/foreign scripts, and robotic prefixes."""
    cleaned = text.replace("**", "").replace("##", "").replace("`", "")
    cleaned = _NON_VI_SCRIPT_RE.sub("", cleaned)
    cleaned = _ECHO_USER_LINE_RE.sub("", cleaned)
    cleaned = _ROBOTIC_PREFIX_RE.sub("", cleaned)
    cleaned = _MARKDOWN_BULLET_RE.sub("- ", cleaned)
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


def _anchor_present(text_lower: str, anchor: str) -> bool:
    """Match anchor substring; for HH:MM times also accept natural Vietnamese 24h and 12h forms."""
    target = anchor.strip().lower()
    if not target:
        return True
    if target in text_lower:
        return True
    tm = _HHMM_RE.match(target)
    if not tm:
        return False
    hh, mm = int(tm.group(1)), int(tm.group(2))
    hours = [hh]
    if 13 <= hh <= 23:
        hours.append(hh - 12)
    variants: list[str] = []
    for h_val in hours:
        h_pat = f"0?{h_val}"
        if mm == 0:
            variants.extend([rf"\b{h_pat}\s*[:hg]\s*00\b", rf"\b{h_pat}\s*(?:h|g|giờ)\b"])
        elif mm == 30:
            variants.extend([rf"\b{h_pat}\s*[:hg]\s*30\b", rf"\b{h_pat}\s*(?:h|g|giờ)?\s*rưỡi\b"])
        else:
            variants.append(rf"\b{h_pat}\s*[:hg]\s*{mm:02d}\b")
    return any(re.search(pat, text_lower) for pat in variants)


def diagnose_grounded_reply(
    reply: str,
    *,
    required_all: tuple[str, ...] = (),
    required_any: tuple[str, ...] = (),
    required_groups: tuple[tuple[str, ...], ...] = (),
    forbidden_substrings: tuple[str, ...] = (),
) -> list[str]:
    """Return concrete grounding/hallucination issues found in an LLM draft reply."""
    issues: list[str] = []
    if not reply or len(reply.strip()) < 10:
        return ["câu trả lời quá ngắn hoặc rỗng"]
    low = reply.lower()
    hit_bad = [bad for bad in forbidden_substrings if bad and bad.lower() in low]
    if hit_bad:
        issues.append(f"chứa nội dung bị cấm/bịa đặt ({', '.join(hit_bad[:3])})")
    missing_all = [a for a in required_all if not _anchor_present(low, a)]
    if missing_all:
        issues.append(f"thiếu dữ liệu bắt buộc ({', '.join(missing_all[:3])})")
    if required_any and not any(_anchor_present(low, a) for a in required_any):
        issues.append(f"chưa đề cập nội dung chính ({'/'.join(required_any[:3])})")
    for group in required_groups:
        if group and not any(_anchor_present(low, a) for a in group):
            issues.append(f"thiếu thông tin cần hỏi ({'/'.join(group[:2])})")
    return issues


def verify_grounded_reply(
    reply: str,
    *,
    required_all: tuple[str, ...] = (),
    required_any: tuple[str, ...] = (),
    required_groups: tuple[tuple[str, ...], ...] = (),
    forbidden_substrings: tuple[str, ...] = (),
) -> bool:
    """Check that LLM output is clean, non-empty, faithful to required facts, and free of forbidden claims."""
    return not diagnose_grounded_reply(
        reply,
        required_all=required_all,
        required_any=required_any,
        required_groups=required_groups,
        forbidden_substrings=forbidden_substrings,
    )


def _call_llm_text(
    nlg_backend: Any,
    system_prompt: str,
    user_prompt: str,
    *,
    history: list[dict[str, str]] | None,
    max_new_tokens: int,
    temperature: float | None = None,
    use_adapter: bool = True,
) -> str:
    """Invoke backend.generate_text with graceful kwargs compatibility for mocks and QwenTextBackend."""
    kwargs: dict[str, Any] = {"history": history, "max_new_tokens": max_new_tokens}
    if temperature is not None:
        kwargs["temperature"] = temperature
    if not use_adapter:
        kwargs["use_adapter"] = False
    try:
        return str(nlg_backend.generate_text(system_prompt, user_prompt, **kwargs) or "")
    except TypeError:
        try:
            return str(nlg_backend.generate_text(system_prompt, user_prompt, history=history, max_new_tokens=max_new_tokens) or "")
        except TypeError:
            try:
                return str(nlg_backend.generate_text(system_prompt, user_prompt, history=history) or "")
            except TypeError:
                return str(nlg_backend.generate_text(system_prompt, user_prompt) or "")


def render_grounded_reply(
    nlg_backend: Any,
    *,
    task_instruction: str,
    facts: list[str],
    user_message: str,
    history: list[dict[str, str]] | None = None,
    required_all: tuple[str, ...] = (),
    required_any: tuple[str, ...] = (),
    required_groups: tuple[tuple[str, ...], ...] = (),
    forbidden_substrings: tuple[str, ...] = (),
    max_new_tokens: int = 220,
) -> str:
    """Generate a 100% AI-authored Vietnamese reply with 1-step AI self-correction (zero hardcoded templates)."""
    if nlg_backend is None or not hasattr(nlg_backend, "generate_text"):
        return ""

    facts_block = "\n".join(f"- {fact}" for fact in facts if fact)
    system_prompt = (
        f"{_BASE_PERSONA_RULES}\n"
        f"Nhiệm vụ lượt này: {task_instruction}\n"
        f"Dữ liệu sự thật từ hệ thống:\n{facts_block}"
    )
    prompt_user = user_message.strip() or "Hãy tóm tắt kết quả phân tích lịch trình hiện tại giúp mình."
    try:
        raw = _call_llm_text(
            nlg_backend,
            system_prompt,
            prompt_user,
            history=history,
            max_new_tokens=max_new_tokens,
        )
    except Exception:
        return "Mô hình AI hiện chưa phản hồi, bạn vui lòng thử lại."

    cleaned = clean_nlg_reply(raw)
    issues = diagnose_grounded_reply(
        cleaned,
        required_all=required_all,
        required_any=required_any,
        required_groups=required_groups,
        forbidden_substrings=forbidden_substrings,
    )
    if _NON_VI_SCRIPT_RE.search(raw or ""):
        issues.append("chứa ký tự ngoại lai không phải tiếng Việt")
    if not issues:
        return cleaned

    # Pure AI self-correction retry (no automated template replacement)
    correction_sys = (
        f"{system_prompt}\n"
        f"CẢNH BÁO TỰ SỬA: Bản nháp trước bị lỗi ({'; '.join(issues)}). "
        "Hãy viết lại hoàn toàn câu trả lời bằng tiếng Việt tự nhiên trong 2-3 câu, "
        "khắc phục triệt để các lỗi trên và bám sát 100% dữ liệu sự thật."
    )
    try:
        retry_raw = _call_llm_text(
            nlg_backend,
            correction_sys,
            prompt_user,
            history=None,
            max_new_tokens=max_new_tokens,
            temperature=0.15,
            use_adapter=False,
        )
        retry_cleaned = clean_nlg_reply(retry_raw)
        if retry_cleaned:
            return retry_cleaned
    except Exception:
        pass
    return cleaned or "Mô hình AI hiện chưa phản hồi, bạn vui lòng thử lại."


_WEEKDAY_VI = ("Thứ 2", "Thứ 3", "Thứ 4", "Thứ 5", "Thứ 6", "Thứ 7", "Chủ nhật")
_EVENT_TYPE_VI = {"study": "Học", "work": "Làm việc", "personal": "Hoạt động cá nhân"}


def _summarize_events_for_nlg(events: list[ScheduleEvent]) -> str:
    """Group repeated weekly events concisely so 4-bit LLM never loops enumerating individual dates."""
    grouped: dict[tuple[str, str, int, str, str, str], list[ScheduleEvent]] = {}
    for ev in events:
        key = (
            ev.title.strip(),
            ev.event_type,
            ev.start_at.weekday(),
            ev.start_at.strftime("%H:%M"),
            ev.end_at.strftime("%H:%M"),
            ev.location_id or "chưa rõ địa điểm",
        )
        grouped.setdefault(key, []).append(ev)

    parts: list[str] = []
    for (title, ev_type, dow, s_hm, e_hm, loc), items in list(grouped.items())[:8]:
        tag = _EVENT_TYPE_VI.get(ev_type, "Sự kiện")
        items_sorted = sorted(items, key=lambda x: x.start_at)
        if len(items_sorted) > 1:
            d_first = items_sorted[0].start_at.strftime("%d/%m")
            d_last = items_sorted[-1].start_at.strftime("%d/%m")
            parts.append(
                f"[{tag}] {title}: lặp {len(items_sorted)} buổi vào {_WEEKDAY_VI[dow]} "
                f"(từ {d_first} đến {d_last}), {s_hm}–{e_hm}, tại {loc}"
            )
        else:
            d_only = items_sorted[0].start_at.strftime("%d/%m")
            parts.append(f"[{tag}] {title} ({_WEEKDAY_VI[dow]} {d_only}, {s_hm}–{e_hm}, tại {loc})")
    if len(grouped) > 8:
        parts.append(f"và {len(grouped) - 8} nhóm hoạt động khác")
    return "; ".join(parts)


def build_schedule_nlg_spec(
    *,
    events: list[ScheduleEvent],
    violations: list[RuleViolation],
    predicates: set[str],
    solver_result: SolverResult | None,
    proposed_events: list[ScheduleEvent],
    overload_before: OverloadPrediction | None,
    overload_after: OverloadPrediction | None,
    feature_labels_vi: dict[str, str],
    missing_travel_pair: tuple[str, str] | None = None,
    has_unresolved_conflict: bool = False,
    awaiting_travel: bool = False,
    recurrence_note: str = "",
    is_advisory: bool = False,
    saved_conflicts: list[SavedConflictDetail] | None = None,
) -> tuple[str, list[str], tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """Convert deterministic pipeline outputs into (task_instruction, facts, required_all, required_any, forbidden)."""
    facts: list[str] = []
    required_all: list[str] = []
    required_any: list[str] = []
    forbidden: list[str] = [
        "km",
        "cây số",
        *GLOBAL_FORBIDDEN_HALLUCINATIONS,
        "đã lưu lịch",
        "đã được lưu",
        "mình đã lưu",
    ]

    has_work_event = any(e.event_type == "work" for e in events)
    if not has_work_event:
        forbidden.extend(["đi làm", "ca làm"])

    if events:
        facts.append(f"Lịch hiện tại ({len(events)} buổi): {_summarize_events_for_nlg(events)}.")
    if recurrence_note:
        facts.append(recurrence_note)

    sc_list = list(saved_conflicts or [])
    if sc_list:
        for sc in sc_list[:3]:
            sv = sc.saved_event
            nw = sc.new_event
            sv_desc = (
                f"'{sv.title}' ({_WEEKDAY_VI[sv.start_at.weekday()]} {sv.start_at.strftime('%d/%m')}, "
                f"{sv.start_at.strftime('%H:%M')}–{sv.end_at.strftime('%H:%M')}"
                f"{', tại ' + sv.location_id if sv.location_id else ''})"
            )
            nw_desc = (
                f"'{nw.title}' ({_WEEKDAY_VI[nw.start_at.weekday()]} {nw.start_at.strftime('%d/%m')}, "
                f"{nw.start_at.strftime('%H:%M')}–{nw.end_at.strftime('%H:%M')}"
                f"{', tại ' + nw.location_id if nw.location_id else ''})"
            )
            slot_hint = (
                f" Khung giờ trống gợi ý: {', '.join(sc.suggested_slots_vi)}."
                if sc.suggested_slots_vi
                else ""
            )
            facts.append(
                f"XUNG ĐỘT VỚI LỊCH ĐANG LƯU TRONG CSDL: Lịch đang lưu {sv_desc} vs Lịch mới {nw_desc} "
                f"-> Vấn đề: {sc.issue_vi}.{slot_hint}"
            )
            if sc.suggested_start_hhmm:
                required_all.append(sc.suggested_start_hhmm)
        required_any.extend(["đang lưu", "đã lưu", "lịch cũ", "csdl"])

    if awaiting_travel:
        if missing_travel_pair is not None:
            loc_a, loc_b = missing_travel_pair
            facts.append(
                f"Thiếu thông tin thời gian di chuyển từ '{loc_a}' sang '{loc_b}'. "
                "Hệ thống tạm chưa đề xuất lịch mới cho tới khi sinh viên báo số phút đi lại."
            )
            saved_prefix = (
                "Nhắc rõ lịch đang lưu trong CSDL và lịch mới vừa nhập đang sát giờ nhau ở hai địa điểm khác nhau, rồi "
                if sc_list
                else ""
            )
            task = (
                f"{saved_prefix}nhắc gọn hai địa điểm '{loc_a}' và '{loc_b}' rồi hỏi sinh viên đi giữa hai nơi đó mất khoảng bao nhiêu phút "
                "trong 1-2 câu tự nhiên (gợi ý nhắn số phút, ví dụ 25 phút). Không đoán km, không hỏi lưu lịch."
            )
        else:
            facts.append(
                "Thiếu thông tin thời gian di chuyển giữa hai địa điểm sát giờ. "
                "Hệ thống tạm chưa đề xuất lịch mới cho tới khi sinh viên báo số phút đi lại."
            )
            task = (
                "Hỏi sinh viên mất khoảng bao nhiêu phút di chuyển giữa hai địa điểm trên trong 1-2 câu tự nhiên, "
                "nhắc rõ chỉ cần nhắn số phút (ví dụ 25 phút). Không đoán km, không hỏi lưu lịch."
            )
        required_any.extend(["phút", "di chuyển", "bao lâu", "đi lại", "mất"])
        forbidden.extend(["lưu lịch", "bấm lưu", "đã xếp lịch đề xuất"])
        return task, facts, tuple(required_all), tuple(required_any), tuple(forbidden)

    if "TimetableCheckRequired" in predicates:
        facts.append("Phát hiện hai buổi học cố định bị trùng khung giờ nhau nên hệ thống không thể tự dời lịch.")
        forbidden.extend(["lưu lịch", "khá ổn", "không bị trùng"])
        required_any.extend(["trùng", "kiểm tra", "thời khóa biểu"])

    shown_msgs: list[str] = []
    for v in violations:
        if (
            v.conclusion
            not in (
                "RequireRescheduling",
                "MissingTravelTimeClarification",
                "MissingLocationClarification",
                "TimetableCheckRequired",
            )
            and v.message not in shown_msgs
        ):
            shown_msgs.append(v.message)

    if shown_msgs:
        facts.append("Các cảnh báo từ bộ luật: " + "; ".join(shown_msgs[:4]))
    elif not has_unresolved_conflict:
        facts.append("Không phát hiện xung đột trùng giờ hay thiếu thời gian nghỉ.")

    if has_unresolved_conflict:
        facts.append("Chưa thể tạo lịch đề xuất hợp lệ không trùng giờ; cần sinh viên chọn đổi khung giờ hoặc xóa/thay lịch cũ.")
        forbidden.extend(["bạn có muốn lưu", "lưu lịch này không"])
        if sc_list:
            task = (
                "Nhắc rõ tên + khung giờ của lịch ĐANG LƯU và lịch MỚI vừa nhập, chỉ rõ vấn đề trùng giờ cố định giữa hai lịch, "
                "rồi đưa ra đề xuất cụ thể (nêu đúng khung giờ trống gợi ý từ hệ thống hoặc gợi ý xóa lịch đang lưu nếu muốn thay thế) "
                "trong 2-4 câu tự nhiên. Không hỏi lưu lịch."
            )
        else:
            task = (
                "Thông báo rõ nguyên nhân trùng lịch cố định hoặc chưa thể xếp lịch hợp lệ trong 2-3 câu tự nhiên, "
                "đề nghị sinh viên kiểm tra lại thời khóa biểu hoặc đổi khung giờ. Không hỏi lưu lịch."
            )
    elif solver_result is not None and solver_result.status in ("OPTIMAL", "FEASIBLE") and solver_result.selected_shift_ids:
        chosen_by_id = {ev.event_id: ev for ev in proposed_events}
        grouped_shifts: dict[tuple[str, int, str, str], list[ScheduleEvent]] = {}
        fallback_sids: list[str] = []
        for sid in solver_result.selected_shift_ids:
            if sid in chosen_by_id:
                ev = chosen_by_id[sid]
                s_hm, e_hm = ev.start_at.strftime("%H:%M"), ev.end_at.strftime("%H:%M")
                grouped_shifts.setdefault((ev.title.strip(), ev.start_at.weekday(), s_hm, e_hm), []).append(ev)
                if s_hm not in required_all:
                    required_all.append(s_hm)
            else:
                fallback_sids.append(sid)
        shift_descs: list[str] = []
        for (title, dow, s_hm, e_hm), items in grouped_shifts.items():
            if len(items) > 1:
                shift_descs.append(f"{title} ({len(items)} buổi {_WEEKDAY_VI[dow]} sang {s_hm}–{e_hm})")
            else:
                shift_descs.append(f"{title} ({items[0].start_at.strftime('%d/%m')} từ {s_hm} đến {e_hm})")
        shift_descs.extend(fallback_sids)
        facts.append("Đề xuất điều chỉnh khung giờ tối ưu: " + ", ".join(shift_descs[:6]) + ".")
        if sc_list:
            task = (
                "Nhắc rõ lịch ĐANG LƯU và lịch MỚI vừa nhập đang gặp vấn đề gì (trùng giờ / thiếu nghỉ / thiếu di chuyển), "
                "nêu rõ khung giờ đề xuất mới (giữ đúng mốc giờ bắt đầu–kết thúc, không nêu tên thuật toán nội bộ), "
                "cho biết mức áp lực tuần và hỏi nhẹ sinh viên có muốn lưu lịch này không trong 2-4 câu tự nhiên."
            )
        else:
            task = (
                "Giải thích ngắn gọn trong 2-3 câu tự nhiên lý do cần điều chỉnh (thiếu giờ nghỉ/di chuyển), "
                "nêu rõ khung giờ đề xuất mới (giữ đúng mốc giờ bắt đầu–kết thúc, không nêu tên thuật toán nội bộ), "
                "cho biết mức áp lực tuần và hỏi nhẹ sinh viên có muốn lưu lịch này không."
            )
    elif solver_result is not None:
        facts.append("Hệ thống chưa tìm thấy khung giờ thay thế khác không bị trùng lịch.")
        task = (
            "Thông báo ngắn gọn trong 2-3 câu tự nhiên về tình trạng lịch, nêu rõ chưa có khung giờ thay thế phù hợp và mức áp lực tuần."
        )
    elif sc_list and all(sc.issue_kind == "duplicate" for sc in sc_list):
        task = (
            "Nhắc rõ lịch mới sinh viên vừa nhập bị trùng y hệt với lịch ĐANG LƯU trong CSDL, "
            "đề xuất giữ nguyên lịch đã lưu hoặc chọn khung giờ/ngày khác trong 2-3 câu tự nhiên."
        )
    else:
        task = (
            "Trả lời thẳng câu hỏi tư vấn của sinh viên trong 2-3 câu tự nhiên dựa đúng trên cảnh báo và mức áp lực XGBoost."
            if is_advisory
            else (
                "Phản hồi tự nhiên trong 2-3 câu về lịch vừa nhập, nêu gọn thông tin lặp hàng tuần (nếu có, không liệt kê từng ngày lẻ), "
                "cho biết có xung đột hay không, mức áp lực XGBoost và hỏi nhẹ sinh viên có muốn lưu lịch này không."
            )
        )

    if overload_before is not None:
        b_lbl = RISK_LABELS_VI[overload_before.risk_level]
        top_names = [
            feature_labels_vi.get(f.feature, f.feature)
            for f in overload_before.top_shap_factors[:2]
        ]
        if overload_before.risk_level >= 1 and top_names:
            facts.append(f"Mức độ áp lực tuần hiện tại (XGBoost): {b_lbl}, yếu tố ảnh hưởng chính (SHAP): {', '.join(top_names)}.")
        else:
            facts.append(f"Mức độ áp lực tuần hiện tại (XGBoost): {b_lbl}.")
        if not has_unresolved_conflict:
            if overload_before.risk_level == 0:
                forbidden.extend(["áp lực cao", "mức cao", "nguy cơ cao", "áp lực trung bình", "mức trung bình"])
            elif overload_before.risk_level == 1:
                forbidden.extend(["áp lực thấp", "mức thấp", "áp lực cao", "mức cao"])
            else:
                forbidden.extend(["áp lực thấp", "mức thấp", "không quá tải", "khá nhẹ"])
                required_any.extend(["cao", "quá tải", "nặng", "áp lực"])

    if (
        overload_after is not None
        and overload_before is not None
        and overload_after.risk_level != overload_before.risk_level
    ):
        a_lbl = RISK_LABELS_VI[overload_after.risk_level]
        facts.append(f"Sau khi điều chỉnh theo đề xuất, mức áp lực thay đổi thành: {a_lbl}.")

    return task, facts, tuple(required_all), tuple(required_any), tuple(forbidden)

"""Text NLU parser using Qwen/Qwen3-4B-Instruct-2507 (Colab T4) with deterministic calendar math."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
import json
import os
from pathlib import Path
import re
from typing import Any, Protocol

from pydantic import ValidationError

from src.perception.schemas import ScheduleEvent

TZ_VN = timezone(timedelta(hours=7))
DEFAULT_MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"
DEFAULT_RECURRING_WEEKS = 4
MAX_RECURRING_WEEKS = 16
MAX_EXPANDED_EVENTS = 120

_PERSONAL_KEYWORDS = (
    "cầu lông",
    "đánh cầu",
    "gym",
    "thể thao",
    "đá bóng",
    "bóng đá",
    "bơi",
    "chạy bộ",
    "tập thể dục",
    "đi chơi",
    "gặp bạn",
    "câu lạc bộ",
    "clb",
    "xem phim",
)
_UNTIL_EXACT_DATE_RE = re.compile(
    r"(?:cho\s+)?(?:tới|đến)\s+(?:ngày\s+)?(\d{1,2})/(\d{1,2})(?:/(\d{4}))?",
    re.IGNORECASE,
)
_UNTIL_MONTH_PHASE_RE = re.compile(
    r"(?:cho\s+)?(?:tới|đến)\s+(?:(?P<phase>đầu|giữa|cuối|hết)\s+)?tháng\s*(?P<month>\d{1,2})(?:/(?P<year>\d{4}))?",
    re.IGNORECASE,
)
_BAD_TZ_RE = re.compile(r"(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\+07:)[^\"]+")
_CJK_RE = re.compile(r"[\u4E00-\u9FFF]+")
_TRAILING_PREP_RE = re.compile(r"(?:\s+(?:từ|lúc|đến|tới|ở|tại))+\s*$", re.IGNORECASE)
_EXPLICIT_END_AMPM_RE = re.compile(
    r"(?:đến|tới|-|–)\s*(?P<eh>\d{1,2})(?:[:hg](?P<em>\d{2})|[hg]|\s*rưỡi|\s*giờ)?\s*(?P<e_half>rưỡi)?\s*(?P<ampm>chiều|tối)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class RecurrenceSpec:
    """Weekly recurrence parameters produced by AI Semantic NLU."""

    is_weekly: bool
    until_date: date | None = None
    weeks_count: int = DEFAULT_RECURRING_WEEKS
    used_default_weeks: bool = False


def current_week_monday(reference_date: date | None = None) -> date:
    """Return Monday of the week containing reference_date (defaults to today in UTC+7)."""
    ref = reference_date or datetime.now(TZ_VN).date()
    return ref - timedelta(days=ref.weekday())


def expand_weekly_recurrence(
    events: list[ScheduleEvent],
    spec: RecurrenceSpec,
    reference_date: date | None = None,
    keep_anchor_events: bool = False,
) -> list[ScheduleEvent]:
    """Expand weekly recurring events across future weeks (>= reference_date) with unique IDs."""
    if not spec.is_weekly or not events:
        return events
    ref = reference_date or datetime.now(TZ_VN).date()
    expanded: list[ScheduleEvent] = []
    seen_keys: set[tuple[str, str]] = set()

    if keep_anchor_events:
        for ev in events:
            key = (ev.title.strip().lower(), ev.start_at.isoformat())
            if key not in seen_keys:
                seen_keys.add(key)
                expanded.append(ev)

    template_events: list[ScheduleEvent] = []
    seen_templates: set[tuple[str, int, str, str]] = set()
    for ev in sorted(events, key=lambda item: item.start_at):
        tpl_key = (
            ev.title.strip().lower(),
            ev.start_at.weekday(),
            ev.start_at.strftime("%H:%M"),
            ev.end_at.strftime("%H:%M"),
        )
        if tpl_key not in seen_templates:
            seen_templates.add(tpl_key)
            template_events.append(ev)

    for ev in template_events:
        delta = ev.end_at - ev.start_at
        d0 = ev.start_at.date() + timedelta(days=7) if keep_anchor_events else ev.start_at.date()
        while d0 < ref:
            d0 += timedelta(days=7)

        target_dates: list[date] = []
        if spec.until_date is not None:
            cur = d0
            while cur <= spec.until_date and len(target_dates) < MAX_RECURRING_WEEKS:
                target_dates.append(cur)
                cur += timedelta(days=7)
            if not target_dates:
                target_dates.append(d0)
        else:
            for k in range(spec.weeks_count):
                target_dates.append(d0 + timedelta(days=7 * k))

        base_id = re.sub(r"_\d{8}$", "", ev.event_id)
        for cur_d in target_dates:
            if len(expanded) >= MAX_EXPANDED_EVENTS:
                return expanded
            new_start = ev.start_at.replace(year=cur_d.year, month=cur_d.month, day=cur_d.day)
            new_end = new_start + delta
            key = (ev.title.strip().lower(), new_start.isoformat())
            if key in seen_keys:
                continue
            seen_keys.add(key)
            expanded.append(
                ev.model_copy(
                    update={
                        "event_id": f"{base_id}_{cur_d.strftime('%Y%m%d')}",
                        "start_at": new_start,
                        "end_at": new_end,
                    }
                )
            )
    return expanded


class TextLLMBackend(Protocol):
    """Protocol for text-to-JSON extraction backends."""

    def generate_json(self, prompt: str) -> str:
        """Return raw JSON string extracted from user text."""
        ...


class QwenTextBackend:
    """Lazy-loaded HuggingFace backend for Qwen/Qwen3-4B-Instruct-2507 (non-thinking)."""

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        load_in_4bit: bool = True,
        lora_path: str | Path | None = None,
    ) -> None:
        self.model_id = model_id
        self.load_in_4bit = load_in_4bit
        raw_lora_path = (
            lora_path
            if lora_path is not None
            else os.getenv("TIMEMANAGER_LORA_PATH", "models/qwen3_4b_timemanager_lora_best")
        )
        self.lora_path = Path(raw_lora_path) if raw_lora_path else None
        self._model: Any = None
        self._tokenizer: Any = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        kwargs: dict[str, Any] = {"device_map": "auto"}
        if self.load_in_4bit:
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            )
        model = AutoModelForCausalLM.from_pretrained(self.model_id, **kwargs)
        if self.lora_path and (self.lora_path / "adapter_config.json").exists():
            try:
                from peft import PeftModel

                model = PeftModel.from_pretrained(model, str(self.lora_path))
            except ImportError:
                pass
        self._model = model

    def generate_json(self, prompt: str) -> str:
        """Run non-thinking QLoRA JSON-array extraction and return assistant text."""
        self._ensure_loaded()
        messages = [
            {
                "role": "system",
                "content": (
                    "Bạn là bộ trích xuất lịch sang JSON chuẩn. Chỉ trả về JSON array nhỏ gọn trên 1 dòng, "
                    "không xuống dòng thừa, không markdown hay giải thích."
                ),
            },
            {"role": "user", "content": prompt},
        ]
        text = self._tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inputs = self._tokenizer([text], return_tensors="pt").to(self._model.device)
        import torch

        with torch.inference_mode():
            output_ids = self._model.generate(**inputs, max_new_tokens=256, do_sample=False, use_cache=True)
        generated = output_ids[0][inputs.input_ids.shape[1] :]
        return self._tokenizer.decode(generated, skip_special_tokens=True).strip()

    def generate_structured_json(
        self,
        system_prompt: str,
        user_prompt: str,
        history: list[dict[str, str]] | None = None,
        max_new_tokens: int = 900,
    ) -> str:
        """Run deterministic greedy JSON generation on base Qwen3-4B (temporarily disabling LoRA if loaded)."""
        self._ensure_loaded()
        messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
        if history:
            for msg in history[-4:]:
                role, content = msg.get("role"), msg.get("content")
                if role in ("user", "assistant") and content:
                    messages.append({"role": role, "content": content})
        messages.append({"role": "user", "content": user_prompt})
        text = self._tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inputs = self._tokenizer([text], return_tensors="pt").to(self._model.device)
        import torch

        adapter_ctx = self._model.disable_adapter() if hasattr(self._model, "disable_adapter") else nullcontext()
        with torch.inference_mode(), adapter_ctx:
            output_ids = self._model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True)
        generated = output_ids[0][inputs.input_ids.shape[1] :]
        return self._tokenizer.decode(generated, skip_special_tokens=True).strip()

    def generate_text(
        self,
        system_prompt: str,
        user_prompt: str,
        history: list[dict[str, str]] | None = None,
        max_new_tokens: int = 200,
        temperature: float = 0.35,
        use_adapter: bool = False,
    ) -> str:
        """Run non-thinking inference for natural multi-turn Vietnamese NLG/chat."""
        self._ensure_loaded()
        messages = [{"role": "system", "content": system_prompt}]
        if history:
            for msg in history[-6:]:
                role, content = msg.get("role"), msg.get("content")
                if role in ("user", "assistant") and content:
                    messages.append({"role": role, "content": content})
        messages.append({"role": "user", "content": user_prompt})
        text = self._tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inputs = self._tokenizer([text], return_tensors="pt").to(self._model.device)
        import torch

        adapter_ctx = (
            self._model.disable_adapter()
            if (not use_adapter and hasattr(self._model, "disable_adapter"))
            else nullcontext()
        )
        with torch.inference_mode(), adapter_ctx:
            output_ids = self._model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=temperature > 0.0,
                temperature=temperature if temperature > 0.0 else None,
                top_p=0.85 if temperature > 0.0 else None,
                repetition_penalty=1.1,
                use_cache=True,
            )
        generated = output_ids[0][inputs.input_ids.shape[1] :]
        return self._tokenizer.decode(generated, skip_special_tokens=True).strip()


def _strip_code_fences(raw: str) -> str:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    cleaned = cleaned.strip()
    arr_match = re.search(r"\[.*\]", cleaned, re.DOTALL)
    if arr_match:
        return arr_match.group(0)
    if cleaned.startswith("["):
        objs = re.findall(r"\{[^{}]*\}", cleaned)
        if objs:
            return "[" + ",".join(objs) + "]"
    return cleaned


def _clean_title(raw: Any) -> str:
    cleaned = _TRAILING_PREP_RE.sub("", _CJK_RE.sub("", str(raw or "")).strip()).strip()
    return cleaned or "Sự kiện"


def _snap_single_explicit_end_time(raw_text: str, events: list[ScheduleEvent]) -> list[ScheduleEvent]:
    """Correct 4-bit LLM 12h->24h off-by-one and dropped ':30' end-time glitches."""
    if not events:
        return events
    body = raw_text.rsplit("Văn bản:", 1)[-1]
    matches = list(_EXPLICIT_END_AMPM_RE.finditer(body))
    if not matches:
        return events
    updated = list(events)
    if len(updated) == 1 and len(matches) == 1:
        m = matches[0]
        eh = int(m.group("eh"))
        if eh < 12:
            eh += 12
        em = 30 if (m.group("e_half") or "rưỡi" in m.group(0).lower()) else int(m.group("em") or 0)
        ev = updated[0]
        target_end = ev.start_at.replace(hour=eh % 24, minute=em)
        if target_end <= ev.start_at:
            target_end += timedelta(days=1)
        if ev.end_at != target_end:
            updated[0] = ev.model_copy(update={"end_at": target_end})
        return updated
    for m in matches:
        if not (m.group("e_half") or "rưỡi" in m.group(0).lower()):
            continue
        eh = int(m.group("eh"))
        if eh < 12:
            eh += 12
        for idx in range(len(updated) - 1, -1, -1):
            ev = updated[idx]
            if ev.end_at.hour == eh % 24 and ev.end_at.minute == 0:
                updated[idx] = ev.model_copy(update={"end_at": ev.end_at.replace(minute=30)})
                break
    return updated


def _sanitize_extracted_item(
    item: dict[str, Any],
    default_student_id: str = "SV001",
    default_event_type: str = "study",
) -> dict[str, Any]:
    """Repair minor 4-bit LLM glitches (tz suffix, overnight end_at, stray CJK tokens, omitted defaults)."""
    fixed = dict(item)
    fixed.setdefault("student_id", default_student_id)
    fixed.setdefault("event_type", default_event_type)
    fixed["title"] = _clean_title(fixed.get("title"))
    if fixed.get("event_type") == "study" and any(kw in fixed["title"].lower() for kw in _PERSONAL_KEYWORDS):
        fixed["event_type"] = "personal"
        fixed["is_fixed"] = False
    loc_val = fixed.get("location_id")
    if isinstance(loc_val, str):
        fixed["location_id"] = _CJK_RE.sub("", loc_val).strip()
    if str(fixed.get("location_id") or "").strip().lower() in ("null", "none", ""):
        fixed["location_id"] = None
    for key in ("start_at", "end_at"):
        val = fixed.get(key)
        if isinstance(val, str):
            fixed[key] = _BAD_TZ_RE.sub(r"\g<1>00", val)
    start_val, end_val = fixed.get("start_at"), fixed.get("end_at")
    if isinstance(start_val, str) and isinstance(end_val, str):
        try:
            s_dt, e_dt = datetime.fromisoformat(start_val), datetime.fromisoformat(end_val)
            if e_dt <= s_dt:
                fixed["end_at"] = (e_dt + timedelta(days=1)).isoformat()
        except ValueError:
            pass
    return fixed


def _parse_hhmm(raw: Any, fallback: tuple[int, int]) -> tuple[int, int]:
    """Parse flexible LLM time strings ('07:30', '7h30', '7g30', '7h', '07:30:00') safely."""
    text = str(raw or "").strip().lower()
    m = re.search(r"(\d{1,2})\s*[:hg]\s*(\d{1,2})?", text)
    if m:
        return (int(m.group(1)) % 24, max(0, min(59, int(m.group(2) or 0))))
    m_num = re.fullmatch(r"(\d{1,2})", text)
    if m_num:
        return (int(m_num.group(1)) % 24, 0)
    return fallback


def _parse_weekday_offset(raw_day: Any) -> int:
    """Map Vietnamese/English weekday label or number (2..7, CN=8/1) to 0..6 offset from Monday."""
    if isinstance(raw_day, int):
        return 6 if raw_day in (1, 8) else max(0, min(6, raw_day - 2))
    txt = str(raw_day or "").strip().lower()
    if txt.isdigit():
        d_num = int(txt)
        return 6 if d_num in (1, 8) else max(0, min(6, d_num - 2))
    label_map = {
        "thứ 2": 0, "thu 2": 0, "thư 2": 0, "thứ hai": 0, "t2": 0, "mon": 0, "monday": 0,
        "thứ 3": 1, "thu 3": 1, "thư 3": 1, "thứ ba": 1, "t3": 1, "tue": 1, "tuesday": 1,
        "thứ 4": 2, "thu 4": 2, "thư 4": 2, "thứ tư": 2, "t4": 2, "wed": 2, "wednesday": 2,
        "thứ 5": 3, "thu 5": 3, "thư 5": 3, "thứ năm": 3, "t5": 3, "thu": 3, "thursday": 3,
        "thứ 6": 4, "thu 6": 4, "thư 6": 4, "thứ sáu": 4, "t6": 4, "fri": 4, "friday": 4,
        "thứ 7": 5, "thu 7": 5, "thư 7": 5, "thứ bảy": 5, "t7": 5, "sat": 5, "saturday": 5,
        "chủ nhật": 6, "chu nhat": 6, "cn": 6, "sun": 6, "sunday": 6,
    }
    if txt in label_map:
        return label_map[txt]
    m_num = re.search(r"([2-7])", txt)
    if m_num:
        return int(m_num.group(1)) - 2
    return 0


def _expand_compact_items(
    payload: list[dict[str, Any]],
    base_date: str | None = None,
) -> list[dict[str, Any]]:
    """Expand compact LLM items using `date` or `days` ('Thứ 2'..'Chủ nhật' or 2..8) and `start`/`end`."""
    resolved_base = base_date or current_week_monday().isoformat()
    base_day = datetime.strptime(resolved_base, "%Y-%m-%d").replace(tzinfo=TZ_VN)
    expanded: list[dict[str, Any]] = []
    for item in payload:
        if "start_at" in item and "end_at" in item:
            expanded.append(item)
            continue
        sh, sm = _parse_hhmm(item.get("start"), (8, 0))
        eh, em = _parse_hhmm(item.get("end"), (12, 0))
        if sh == 0 and sm == 0 and 8 <= eh <= 20:
            sh, sm = 7, 30
        target_days: list[datetime] = []
        explicit_date = item.get("date")
        if isinstance(explicit_date, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", explicit_date.strip()):
            try:
                target_days.append(datetime.strptime(explicit_date.strip(), "%Y-%m-%d").replace(tzinfo=TZ_VN))
            except ValueError:
                pass
        if not target_days:
            days = item.get("days") or ["Thứ 2"]
            if not isinstance(days, list):
                days = [days]
            for d in days:
                target_days.append(base_day + timedelta(days=_parse_weekday_offset(d)))
        for day_dt in target_days:
            s_dt = day_dt.replace(hour=sh % 24, minute=sm)
            e_dt = day_dt.replace(hour=eh % 24, minute=em)
            if e_dt <= s_dt:
                e_dt += timedelta(days=1)
            raw_type = item.get("type") or item.get("event_type") or "study"
            raw_fixed = item.get("fixed") if "fixed" in item else item.get("is_fixed", raw_type == "study")
            expanded.append(
                {
                    "title": item.get("title") or "Sự kiện",
                    "event_type": raw_type,
                    "start_at": s_dt.isoformat(),
                    "end_at": e_dt.isoformat(),
                    "difficulty": item.get("diff") if "diff" in item else item.get("difficulty"),
                    "location_id": item.get("loc") if "loc" in item else item.get("location_id"),
                    "is_fixed": bool(raw_fixed),
                    "source": "qwen3_4b",
                }
            )
    return expanded


def _align_explicit_relative_dates(
    raw_text: str,
    events: list[ScheduleEvent],
    reference_date: date,
    base_date: str | None = None,
) -> list[ScheduleEvent]:
    """Deterministically anchor dates when text specifies a single date or single weekday cue."""
    if not events:
        return events
    body = _UNTIL_MONTH_PHASE_RE.sub("", _UNTIL_EXACT_DATE_RE.sub("", raw_text.rsplit("Văn bản:", 1)[-1].lower()))
    base_day = date.fromisoformat(base_date) if base_date else current_week_monday(reference_date)
    week_shift = 7 if ("tuần sau" in body or "tuần tới" in body) else 0

    cues: list[date] = []
    for m in re.finditer(r"(?:ngày\s*)?(\d{1,2})/(\d{1,2})(?:/(\d{4}))?", body):
        try:
            cues.append(date(int(m.group(3)) if m.group(3) else reference_date.year, int(m.group(2)), int(m.group(1))))
        except ValueError:
            pass
    if "ngày mốt" in body or "ngày kia" in body:
        cues.append(reference_date + timedelta(days=2))
    if "ngày mai" in body or re.search(r"\bmai\b", body):
        cues.append(reference_date + timedelta(days=1))
    if "hôm nay" in body:
        cues.append(reference_date)
    for m in re.finditer(r"th[ứư]\s*([2-7])", body):
        cues.append(base_day + timedelta(days=(int(m.group(1)) - 2) + week_shift))
    if "chủ nhật" in body or re.search(r"\bcn\b", body):
        cues.append(base_day + timedelta(days=6 + week_shift))

    if len(set(cues)) != 1:
        return events
    target_date = cues[0]
    return [
        ev.model_copy(
            update={
                "start_at": ev.start_at.replace(year=target_date.year, month=target_date.month, day=target_date.day),
                "end_at": ev.start_at.replace(year=target_date.year, month=target_date.month, day=target_date.day)
                + (ev.end_at - ev.start_at),
            }
        )
        for ev in events
    ]


def parse_schedule_text(
    text: str,
    backend: TextLLMBackend | None = None,
    default_student_id: str = "SV001",
    default_event_type: str = "study",
    base_date: str | None = None,
    reference_date: date | None = None,
) -> list[ScheduleEvent]:
    """Parse natural-language schedule text via Qwen3-4B backend into validated ScheduleEvent objects."""
    if not text.strip():
        return []
    ref_date = reference_date or datetime.now(TZ_VN).date()
    resolved_base = base_date or current_week_monday(ref_date).isoformat()
    active_backend = backend or QwenTextBackend()
    raw_json = _strip_code_fences(active_backend.generate_json(text))
    payload = json.loads(raw_json)
    if isinstance(payload, dict):
        payload = [payload]
    payload = _expand_compact_items(payload, base_date=resolved_base)
    events: list[ScheduleEvent] = []
    seen_ids: dict[str, int] = {}
    for item in payload:
        cleaned = _sanitize_extracted_item(
            item,
            default_student_id=default_student_id,
            default_event_type=default_event_type,
        )
        raw_id = str(cleaned.get("event_id") or "EVT").strip()
        count = seen_ids.get(raw_id, 0) + 1
        seen_ids[raw_id] = count
        cleaned["event_id"] = raw_id if count == 1 else f"{raw_id}_{count}"
        try:
            events.append(ScheduleEvent.model_validate(cleaned))
        except ValidationError as exc:
            raise ValueError(f"Invalid extracted schedule event: {exc}") from exc
    events = _snap_single_explicit_end_time(text, events)
    return _align_explicit_relative_dates(text, events, ref_date, base_date=resolved_base)

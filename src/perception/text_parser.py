"""Text NLU parser using Qwen/Qwen3-4B-Instruct-2507 (Colab T4) with offline regex fallback."""

from __future__ import annotations

import calendar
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
MAX_EXPANDED_EVENTS = 80

_TRAVEL_BEFORE_RE = re.compile(
    r"(?:thời\s*gian\s*)?(?:di\s*chuyển|đi\s*lại|chạy\s*qua|đi\s*xe|đi\s*mất|cách(?:\s*nhau)?)"
    r"[^\d\n]{0,20}?"
    r"(?:(?P<h>\d{1,2})\s*(?:tiếng|giờ|h|g)\s*(?:(?P<hm>\d{1,2})\s*(?:phút|p)?|(?P<half>rưỡi))?|(?P<m>\d{1,3})\s*(?:phút|p\b))",
    re.IGNORECASE,
)
_TRAVEL_AFTER_RE = re.compile(
    r"(?:mất|tốn|khoảng|tầm|cần)\s*"
    r"(?:(?P<h>\d{1,2})\s*(?:tiếng|giờ|h|g)\s*(?:(?P<hm>\d{1,2})\s*(?:phút|p)?|(?P<half>rưỡi))?|(?P<m>\d{1,3})\s*(?:phút|p\b))"
    r"\s*(?:để\s*)?(?:di\s*chuyển|đi\s*lại|đi\s*xe|chạy\s*qua|đi\s*đường)",
    re.IGNORECASE,
)
_BARE_DURATION_RE = re.compile(
    r"^\s*(?:khoảng|tầm|chừng|mất|tốn|cỡ|độ|đi\s*mất|chỉ)?\s*"
    r"(?:(?P<half_only>nửa\s*(?:tiếng|giờ))|"
    r"(?P<h>\d{1,2})\s*(?:tiếng|giờ|h|g)\s*(?:(?P<hm>\d{1,2})\s*(?:phút|p)?|(?P<half>rưỡi))?|"
    r"(?P<m>\d{1,3})\s*(?:phút|p)?)"
    r"(?:\s*(?:thôi|á|nha|nhé|nhỉ|ạ|đi\s*lại|di\s*chuyển))?\s*[.!?]?\s*$",
    re.IGNORECASE,
)
_TIME_RANGE_CHECK_RE = re.compile(
    r"\d{1,2}\s*(?:[:hg]\d{0,2}|\s*rưỡi|\s*giờ)\s*[-–đếntới]+\s*\d{1,2}",
    re.IGNORECASE,
)

_EXPLICIT_DATE_CUE_RE = re.compile(
    r"(?:th[ứư]\s*[2-7]|\bt[2-7]\b|chủ\s*nhật|\bcn\b|hôm\s+nay|ngày\s+mai|\bmai\b|ngày\s+mốt|ngày\s+kia|"
    r"(?:ngày\s*)?\d{1,2}/\d{1,2}(?:/\d{2,4})?|tuần\s+(?:này|sau|tới)|hàng\s+tuần|hằng\s+tuần|"
    r"mỗi\s+(?:tuần|ngày|th[ứư]\s*[2-7]|chủ\s*nhật|cn))",
    re.IGNORECASE,
)
_RECURRENCE_CUE_RE = re.compile(
    r"(?:hàng\s+tuần|hằng\s+tuần|mỗi\s+tuần|tuần\s+nào\s+cũng|các\s+tuần\s+(?:tới|tiếp\s*theo|sau)|"
    r"mỗi\s+(?:thứ\s*[2-7]|chủ\s*nhật|cn)|tất\s+cả\s+các\s+(?:thứ\s*[2-7]|chủ\s*nhật))",
    re.IGNORECASE,
)
_UNTIL_EXACT_DATE_RE = re.compile(
    r"(?:cho\s+)?(?:tới|đến)\s+(?:ngày\s+)?(\d{1,2})/(\d{1,2})(?:/(\d{4}))?",
    re.IGNORECASE,
)
_UNTIL_MONTH_PHASE_RE = re.compile(
    r"(?:cho\s+)?(?:tới|đến)\s+(?:(?P<phase>đầu|giữa|cuối|hết)\s+)?tháng\s*(?P<month>\d{1,2})(?:/(?P<year>\d{4}))?",
    re.IGNORECASE,
)
_REPEAT_WEEKS_RE = re.compile(
    r"(?:trong|lặp(?:\s+lại)?(?:\s+trong|\s+cho)?|cho|vào|qua|xếp(?:\s+cho)?)\s*(\d{1,2})\s*tuần(?:\s*(?:tới|tiếp\s*theo|liên\s*tiếp|sau|nữa))?|"
    r"(?<!thứ\s)(?<!thư\s)\b(\d{1,2})\s*tuần\s*(?:tới|liên\s*tiếp|tiếp\s*theo|nữa)",
    re.IGNORECASE,
)

_WORK_KEYWORDS = ("làm", "ca ", "ca tối", "ca sáng", "ca chiều", "ca đêm", "shift", "part-time", "bán hàng", "phục vụ", "gia sư")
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


@dataclass(frozen=True)
class RecurrenceSpec:
    """Parsed weekly recurrence specification from Vietnamese text."""

    is_weekly: bool
    until_date: date | None = None
    weeks_count: int = DEFAULT_RECURRING_WEEKS
    used_default_weeks: bool = False


def current_week_monday(reference_date: date | None = None) -> date:
    """Return Monday of the week containing reference_date (defaults to today in UTC+7)."""
    ref = reference_date or datetime.now(TZ_VN).date()
    return ref - timedelta(days=ref.weekday())


def has_explicit_date_cue(text: str) -> bool:
    """Return True if text explicitly states a weekday, date, or recurrence cue."""
    return bool(_EXPLICIT_DATE_CUE_RE.search(text or ""))


def extract_recurrence_spec(text: str, reference_date: date | None = None) -> RecurrenceSpec:
    """Detect weekly recurrence and optional end date / week count from Vietnamese text."""
    body = text or ""
    has_cue = bool(_RECURRENCE_CUE_RE.search(body))
    wks_m = _REPEAT_WEEKS_RE.search(body)
    if not has_cue and not wks_m:
        return RecurrenceSpec(is_weekly=False)
    ref = reference_date or datetime.now(TZ_VN).date()

    exact_m = _UNTIL_EXACT_DATE_RE.search(body)
    if exact_m:
        dd, mm = int(exact_m.group(1)), int(exact_m.group(2))
        yy = int(exact_m.group(3)) if exact_m.group(3) else (ref.year + 1 if mm < ref.month else ref.year)
        try:
            return RecurrenceSpec(is_weekly=True, until_date=date(yy, mm, dd), used_default_weeks=False)
        except ValueError:
            pass

    month_m = _UNTIL_MONTH_PHASE_RE.search(body)
    if month_m:
        mm = int(month_m.group("month"))
        if 1 <= mm <= 12:
            yy = int(month_m.group("year")) if month_m.group("year") else (ref.year + 1 if mm < ref.month else ref.year)
            phase = (month_m.group("phase") or "đầu").lower()
            if phase == "đầu":
                day_num = 7
            elif phase == "giữa":
                day_num = 15
            else:
                day_num = calendar.monthrange(yy, mm)[1]
            return RecurrenceSpec(is_weekly=True, until_date=date(yy, mm, day_num), used_default_weeks=False)

    if wks_m:
        n_wks = int(wks_m.group(1) or wks_m.group(2))
        return RecurrenceSpec(
            is_weekly=True,
            weeks_count=max(1, min(MAX_RECURRING_WEEKS, n_wks)),
            used_default_weeks=False,
        )

    return RecurrenceSpec(is_weekly=True, weeks_count=DEFAULT_RECURRING_WEEKS, used_default_weeks=True)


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

    # Deduplicate weekly templates so repeated follow-up expansions remain idempotent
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
        d0 = ev.start_at.date()
        if keep_anchor_events:
            d0 = d0 + timedelta(days=7)
            while d0 < ref:
                d0 += timedelta(days=7)
        else:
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


def extract_user_travel_minutes(text: str, allow_bare_duration: bool = False) -> float | None:
    """Extract user-supplied travel duration in minutes from Vietnamese text, or None."""
    for pattern in (_TRAVEL_BEFORE_RE, _TRAVEL_AFTER_RE):
        match = pattern.search(text)
        if not match:
            continue
        if match.group("h"):
            mins = int(match.group("h")) * 60
            if match.group("hm"):
                mins += int(match.group("hm"))
            elif match.group("half"):
                mins += 30
        elif match.group("m"):
            mins = int(match.group("m"))
        else:
            continue
        if 0 <= mins <= 240:
            return float(mins)

    if allow_bare_duration and not _TIME_RANGE_CHECK_RE.search(text):
        bare = _BARE_DURATION_RE.match(text)
        if bare:
            if bare.group("half_only"):
                return 30.0
            if bare.group("h"):
                mins = int(bare.group("h")) * 60
                if bare.group("hm"):
                    mins += int(bare.group("hm"))
                elif bare.group("half"):
                    mins += 30
            elif bare.group("m"):
                mins = int(bare.group("m"))
            else:
                return None
            if 0 <= mins <= 240:
                return float(mins)
    return None


def classify_event_type(text: str, default_type: str = "study") -> tuple[str, bool]:
    """Classify Vietnamese activity text into (event_type, is_fixed)."""
    low = text.lower()
    if any(kw in low for kw in _WORK_KEYWORDS):
        return "work", False
    if any(kw in low for kw in _PERSONAL_KEYWORDS):
        return "personal", False
    if default_type == "work":
        return "work", False
    return "study", True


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
        raw_lora_path = lora_path if lora_path is not None else os.getenv("TIMEMANAGER_LORA_PATH", "models/qwen3_4b_timemanager_lora_best")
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
        """Run non-thinking inference and return assistant text."""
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
        output_ids = self._model.generate(**inputs, max_new_tokens=256, do_sample=False)
        generated = output_ids[0][inputs.input_ids.shape[1] :]
        return self._tokenizer.decode(generated, skip_special_tokens=True).strip()

    def generate_structured_json(
        self,
        system_prompt: str,
        user_prompt: str,
        history: list[dict[str, str]] | None = None,
        max_new_tokens: int = 384,
    ) -> str:
        """Run deterministic greedy JSON generation on base Qwen3-4B (temporarily disabling LoRA if loaded)."""
        self._ensure_loaded()
        messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
        if history:
            for msg in history[-4:]:
                role = msg.get("role")
                content = msg.get("content")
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
        adapter_ctx = self._model.disable_adapter() if hasattr(self._model, "disable_adapter") else nullcontext()
        with adapter_ctx:
            output_ids = self._model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        generated = output_ids[0][inputs.input_ids.shape[1] :]
        return self._tokenizer.decode(generated, skip_special_tokens=True).strip()

    def generate_text(
        self,
        system_prompt: str,
        user_prompt: str,
        history: list[dict[str, str]] | None = None,
        max_new_tokens: int = 160,
        temperature: float = 0.35,
    ) -> str:
        """Run non-thinking inference for natural multi-turn Vietnamese NLG/chat."""
        self._ensure_loaded()
        messages = [{"role": "system", "content": system_prompt}]
        if history:
            for msg in history[-6:]:
                role = msg.get("role")
                content = msg.get("content")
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
        output_ids = self._model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=0.85,
            repetition_penalty=1.1,
        )
        generated = output_ids[0][inputs.input_ids.shape[1] :]
        return self._tokenizer.decode(generated, skip_special_tokens=True).strip()


class RuleFallbackTextBackend:
    """Deterministic offline parser for Vietnamese schedule snippets (used in CPU tests)."""

    _TIME_RANGE_RE = re.compile(
        r"(?P<sh>\d{1,2})(?:[:hg](?P<sm>\d{2})|[hg]|\s*rưỡi|\s*giờ)?\s*(?P<s_half>rưỡi)?\s*[-–đếntới]+\s*(?P<eh>\d{1,2})(?:[:hg](?P<em>\d{2})|[hg]|\s*rưỡi|\s*giờ)?\s*(?P<e_half>rưỡi)?(?:\s*(?P<ampm>chiều|tối|đêm|sáng))?",
        re.IGNORECASE,
    )
    _PERIOD_TO_TIME_RE = re.compile(
        r"(?:từ\s+)?(?P<period>sáng|trưa|chiều|tối)\s*(?:đến|tới|-|–)\s*(?P<eh>\d{1,2})(?:[:hg](?P<em>\d{2})|[hg]|\s*rưỡi|\s*giờ)?\s*(?P<e_half>rưỡi)?(?:\s*(?P<ampm>chiều|tối|đêm|sáng))?",
        re.IGNORECASE,
    )
    _PERIOD_START = {"sáng": (7, 30), "trưa": (12, 0), "chiều": (13, 0), "tối": (18, 0)}

    def __init__(self, default_date: str | None = None, reference_date: date | None = None) -> None:
        self.reference_date = reference_date or datetime.now(TZ_VN).date()
        self.default_date = default_date or current_week_monday(self.reference_date).isoformat()

    def _detect_target_dates(self, segment: str, base_day: datetime) -> list[datetime]:
        lower = segment.lower()
        # Strip end-of-recurrence phrases so 'đến 15/02' isn't treated as the start date
        cleaned_lower = _UNTIL_EXACT_DATE_RE.sub("", lower)
        cleaned_lower = _UNTIL_MONTH_PHASE_RE.sub("", cleaned_lower)

        explicit_m = re.search(r"(?:ngày\s*)?(\d{1,2})/(\d{1,2})(?:/(\d{4}))?", cleaned_lower)
        if explicit_m:
            dd, mm = int(explicit_m.group(1)), int(explicit_m.group(2))
            yy = int(explicit_m.group(3)) if explicit_m.group(3) else self.reference_date.year
            try:
                return [datetime(yy, mm, dd, tzinfo=TZ_VN)]
            except ValueError:
                pass
        if "ngày mốt" in cleaned_lower or "ngày kia" in cleaned_lower:
            d = self.reference_date + timedelta(days=2)
            return [datetime(d.year, d.month, d.day, tzinfo=TZ_VN)]
        if "ngày mai" in cleaned_lower or re.search(r"\bmai\b", cleaned_lower):
            d = self.reference_date + timedelta(days=1)
            return [datetime(d.year, d.month, d.day, tzinfo=TZ_VN)]
        if "hôm nay" in cleaned_lower:
            d = self.reference_date
            return [datetime(d.year, d.month, d.day, tzinfo=TZ_VN)]
        week_shift = 7 if ("tuần sau" in cleaned_lower or "tuần tới" in cleaned_lower) else 0
        range_m = re.search(r"th[ứư]\s*([2-7])\s*(?:đến|tới|-)\s*th[ứư]\s*([2-7])", cleaned_lower)
        if range_m:
            d1, d2 = int(range_m.group(1)), int(range_m.group(2))
            if d1 <= d2:
                return [base_day + timedelta(days=(d - 2) + week_shift) for d in range(d1, d2 + 1)]
        if "chủ nhật" in cleaned_lower or re.search(r"\bcn\b", cleaned_lower):
            return [base_day + timedelta(days=6 + week_shift)]
        single_m = re.search(r"th[ứư]\s*([2-7])", cleaned_lower)
        if single_m:
            return [base_day + timedelta(days=(int(single_m.group(1)) - 2) + week_shift)]
        return [base_day + timedelta(days=week_shift)]

    def _extract_session_time_map(self, prompt: str) -> dict[str, tuple[int, int, int, int]]:
        """Extract shared session clock ranges like 'sáng 7h30-11h30 chiều 12h30-4h30'."""
        session_map: dict[str, tuple[int, int, int, int]] = {}
        pat = re.compile(
            r"\b(?P<sess>sáng|trưa|chiều|tối)\s+(?:từ\s+|lúc\s+)?"
            r"(?P<sh>\d{1,2})(?:[:hg](?P<sm>\d{2})|[hg]|\s*giờ)?\s*(?P<s_half>rưỡi)?"
            r"\s*[-–đếntới]+\s*"
            r"(?P<eh>\d{1,2})(?:[:hg](?P<em>\d{2})|[hg]|\s*giờ)?\s*(?P<e_half>rưỡi)?",
            re.IGNORECASE,
        )
        for m in pat.finditer(prompt):
            sess = m.group("sess").lower()
            sh = int(m.group("sh"))
            sm = 30 if m.group("s_half") else int(m.group("sm") or 0)
            eh = int(m.group("eh"))
            em = 30 if m.group("e_half") else int(m.group("em") or 0)
            if sess in ("chiều", "tối"):
                if 1 <= sh <= 11:
                    sh += 12
                if 1 <= eh <= 11:
                    eh += 12
            session_map[sess] = (sh % 24, sm, eh % 24, em)
        return session_map

    def generate_json(self, prompt: str) -> str:
        """Extract time ranges (including 8h-12h, 7g30, 7 rưỡi, explicit dates, multi-day) into JSON list."""
        student_match = re.search(r"(SV\d{3,})", prompt, re.IGNORECASE)
        student_id = student_match.group(1).upper() if student_match else "SV001"
        base_day = datetime.strptime(self.default_date, "%Y-%m-%d").replace(tzinfo=TZ_VN)

        events: list[dict[str, Any]] = []
        idx = 0
        raw_segments = [s.strip() for s in re.split(r",(?![^()]*\))|[;\n]+", prompt) if s.strip()]
        session_times = self._extract_session_time_map(prompt)
        shared_loc: str | None = None
        shared_dates: list[datetime] | None = None
        for seg in raw_segments:
            if not self._TIME_RANGE_RE.search(seg) and not self._PERIOD_TO_TIME_RE.search(seg):
                if has_explicit_date_cue(seg) and shared_dates is None:
                    shared_dates = self._detect_target_dates(seg, base_day)
                lm = re.search(
                    r"(?:tại|ở)\s+([^\n,;]+?)(?=\s+(?:từ|lúc|rồi|và|xong|thì|vào\s+(?:mỗi|th[ứư])|mỗi\s+th[ứư]|hàng\s+tuần|có\s+nên|\d{1,2}[:hg])|$)",
                    seg,
                    re.IGNORECASE,
                )
                if lm and shared_loc is None:
                    shared_loc = lm.group(1).strip(" .")

        # Handle multi-clause inputs where subjects list 'sáng thứ 2 ...' and a trailing turn gives 'sáng 7h30-11h30 chiều 12h30-4h30'
        timeless_session_segs = [
            seg
            for seg in raw_segments
            if not self._TIME_RANGE_RE.search(seg)
            and not self._PERIOD_TO_TIME_RE.search(seg)
            and has_explicit_date_cue(seg)
            and re.search(r"\b(sáng|trưa|chiều|tối)\b", seg, re.IGNORECASE)
        ]
        if session_times and timeless_session_segs:
            for seg in timeless_session_segs:
                sess_m = re.search(r"\b(sáng|trưa|chiều|tối)\b", seg, re.IGNORECASE)
                if not sess_m:
                    continue
                sess_key = sess_m.group(1).lower()
                if sess_key not in session_times:
                    continue
                sh, sm, eh, em = session_times[sess_key]
                target_dates = self._detect_target_dates(seg, base_day)
                event_type, is_fixed = classify_event_type(seg)
                title_txt = re.sub(
                    r"^(?:sáng|trưa|chiều|tối)\s+(?:th[ứư]\s*[2-7]|chủ\s*nhật|cn)\s*",
                    "",
                    seg,
                    flags=re.IGNORECASE,
                ).strip(" ,.-:")
                title_txt = re.sub(r"\s+(?:ở|tại)\s+[^\n,;]+$", "", title_txt, flags=re.IGNORECASE).strip(" ,.-:")
                title = (title_txt[0].upper() + title_txt[1:]) if title_txt else "Môn học"
                for d_dt in target_dates:
                    idx += 1
                    s_dt = d_dt.replace(hour=sh, minute=sm)
                    e_dt = d_dt.replace(hour=eh, minute=em)
                    if e_dt <= s_dt:
                        e_dt += timedelta(days=1)
                    events.append(
                        {
                            "event_id": f"EVT_{d_dt.strftime('%Y%m%d')}_{idx}",
                            "student_id": student_id,
                            "title": title[:60],
                            "event_type": event_type,
                            "start_at": s_dt.isoformat(),
                            "end_at": e_dt.isoformat(),
                            "difficulty": 4 if any(k in title.lower() for k in ("bảo mật", "ai", "trí tuệ", "csdl", "thực hành")) else None,
                            "location_id": shared_loc,
                            "is_fixed": is_fixed,
                            "priority": 1 if is_fixed else 2,
                            "source": "rule_fallback",
                            "status": "draft",
                        }
                    )
            if events:
                return json.dumps(events, ensure_ascii=False)

        for segment in raw_segments:
            if not self._TIME_RANGE_RE.search(segment) and not self._PERIOD_TO_TIME_RE.search(segment):
                continue
            target_dates = (
                self._detect_target_dates(segment, base_day)
                if has_explicit_date_cue(segment)
                else (shared_dates or self._detect_target_dates(segment, base_day))
            )
            seg_lower = segment.lower()
            seg_period = "chiều" if re.search(r"\bchiều\b", seg_lower) else ("tối" if re.search(r"\btối\b", seg_lower) else "")
            loc_match = re.search(
                r"(?:tại|ở)\s+([^\n,;]+?)(?=\s+(?:từ|lúc|rồi|và|xong|thì|vào\s+(?:mỗi|thứ)|mỗi\s+thứ|hàng\s+tuần|có\s+nên|\d{1,2}[:hg])|$)",
                segment,
                re.IGNORECASE,
            )
            seg_loc = loc_match.group(1).strip(" .") if loc_match else shared_loc
            sub_parts = re.split(r"\s+(?:rồi|và|xong)\s+", segment)
            for part in sub_parts:
                match = self._TIME_RANGE_RE.search(part)
                if match:
                    sh = int(match.group("sh"))
                    sm = 30 if (match.group("s_half") or "rưỡi" in part[: match.start("eh")]) else int(match.group("sm") or 0)
                    eh = int(match.group("eh"))
                    em = 30 if (match.group("e_half") or "rưỡi" in part[match.start("eh") :]) else int(match.group("em") or 0)
                    ampm = (match.group("ampm") or "").lower()
                    if not ampm and seg_period and 1 <= sh <= 6 and 1 <= eh <= 11:
                        ampm = seg_period
                    if ampm in ("chiều", "tối") and eh < 12:
                        eh += 12
                    if sh <= 6 and ampm in ("chiều", "tối"):
                        sh += 12
                    if eh < sh and eh < 12 and ampm == "chiều":
                        eh += 12
                else:
                    pmatch = self._PERIOD_TO_TIME_RE.search(part)
                    if not pmatch:
                        continue
                    sh, sm = self._PERIOD_START[pmatch.group("period").lower()]
                    eh = int(pmatch.group("eh"))
                    em = 30 if (pmatch.group("e_half") or "rưỡi" in part[pmatch.start("eh") : pmatch.end()]) else int(pmatch.group("em") or 0)
                    ampm = (pmatch.group("ampm") or "").lower()
                    if ampm in ("chiều", "tối") and eh < 12:
                        eh += 12

                clean_part = re.sub(
                    r"\s*(?:thì\s+)?(?:có\s+nên|nên\s+không|nên\s+ko|ổn\s+không|ổn\s+ko|được\s+không|đc\s+không).*$",
                    "",
                    part,
                    flags=re.IGNORECASE,
                ).strip()
                part_loc_m = re.search(
                    r"(?:tại|ở)\s+([^\n,;]+?)(?=\s+(?:từ|lúc|rồi|và|xong|thì|vào\s+(?:mỗi|thứ)|mỗi\s+thứ|hàng\s+tuần|có\s+nên|\d{1,2}[:hg])|$)",
                    clean_part,
                    re.IGNORECASE,
                )
                location_id = part_loc_m.group(1).strip(" .") if part_loc_m else seg_loc
                lower = clean_part.lower()
                event_type, is_fixed = classify_event_type(clean_part)
                difficulty = 5 if ("nặng" in lower or "khó" in lower) else None

                title_txt = clean_part
                title_txt = _UNTIL_EXACT_DATE_RE.sub("", title_txt)
                title_txt = _UNTIL_MONTH_PHASE_RE.sub("", title_txt)
                title_txt = _RECURRENCE_CUE_RE.sub("", title_txt)
                title_txt = re.sub(
                    r"^(?:SV\d{3,}\s*:?\s*)?(?:cùng\s+)?(?:(?:sáng|trưa|chiều|tối)\s+)?(?:(?:vào\s+)?(?:mỗi\s+)?(?:thứ\s*[2-7]|chủ\s*nhật|cn|hôm\s+nay|ngày\s+mai|ngày\s+mốt)(?:\s+tuần\s+(?:này|sau|tới))?\s*)?(?:tôi|mình|em)?\s*(?:có\s+lịch\s+)?",
                    "",
                    title_txt,
                    flags=re.IGNORECASE,
                )
                title_txt = self._TIME_RANGE_RE.sub("", title_txt)
                title_txt = self._PERIOD_TO_TIME_RE.sub("", title_txt)
                title_txt = re.sub(r"(?:tại|ở)\s+[^\n,;]+$", "", title_txt, flags=re.IGNORECASE)
                title_txt = re.sub(r"\b(?:vào\s+mỗi|từ\s+bây\s+giờ|tôi\s+có\s+lịch|mình\s+có\s+lịch)\b", "", title_txt, flags=re.IGNORECASE)
                title_txt = re.sub(r"^(?:(?:lúc|từ|vào|đi)\s+)+", "", title_txt, flags=re.IGNORECASE)
                title_txt = re.sub(r"\b(?:từ|lúc|đến|tới|vào|đi)\b\s*$", "", title_txt, flags=re.IGNORECASE)
                title_txt = re.sub(r"^(?:tôi|mình|em)\s+(?:có\s+lịch\s+)?(?:đi\s+)?", "", title_txt, flags=re.IGNORECASE)
                title_txt = re.sub(r"^(?:(?:lúc|từ|vào|đi)\s+)+", "", title_txt, flags=re.IGNORECASE)
                title_txt = re.sub(r"\s{2,}", " ", title_txt).strip(" ,.-:")
                if title_txt:
                    title_txt = title_txt[0].upper() + title_txt[1:]
                fallback_title = title_txt[:60] or ("Ca làm" if event_type == "work" else "Môn học")

                for day_dt in target_dates:
                    idx += 1
                    start_dt = day_dt.replace(hour=sh % 24, minute=sm)
                    end_dt = day_dt.replace(hour=eh % 24, minute=em)
                    if end_dt <= start_dt:
                        end_dt += timedelta(days=1)
                    events.append(
                        {
                            "event_id": f"TXT_{idx:03d}",
                            "student_id": student_id,
                            "title": fallback_title,
                            "event_type": event_type,
                            "start_at": start_dt.isoformat(),
                            "end_at": end_dt.isoformat(),
                            "difficulty": difficulty,
                            "location_id": location_id,
                            "is_fixed": is_fixed,
                            "priority": 1 if is_fixed else 3,
                            "source": "text_parser",
                            "status": "draft" if not is_fixed else "confirmed",
                        }
                    )
        return json.dumps(events, ensure_ascii=False)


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


_BAD_TZ_RE = re.compile(r"(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\+07:)[^\"]+")
_CJK_RE = re.compile(r"[\u4E00-\u9FFF]+")
_TRAILING_PREP_RE = re.compile(r"(?:\s+(?:từ|lúc|đến|tới|ở|tại))+\s*$", re.IGNORECASE)
_EXPLICIT_END_AMPM_RE = re.compile(
    r"(?:đến|tới|-|–)\s*(?P<eh>\d{1,2})(?:[:hg](?P<em>\d{2})|[hg]|\s*rưỡi|\s*giờ)?\s*(?P<e_half>rưỡi)?\s*(?P<ampm>chiều|tối)",
    re.IGNORECASE,
)


def _clean_title(raw: Any) -> str:
    cleaned = _CJK_RE.sub("", str(raw or "")).strip()
    cleaned = _TRAILING_PREP_RE.sub("", cleaned).strip()
    return cleaned or "Sự kiện"


def _snap_single_explicit_end_time(raw_text: str, events: list[ScheduleEvent]) -> list[ScheduleEvent]:
    """Correct 4-bit LLM 12h->24h off-by-one and dropped ':30' ('rưỡi') end-time glitches."""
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
        loc_val = _CJK_RE.sub("", loc_val).strip()
        fixed["location_id"] = loc_val
    if str(fixed.get("location_id") or "").strip().lower() in ("null", "none", ""):
        fixed["location_id"] = None
    for key in ("start_at", "end_at"):
        val = fixed.get(key)
        if isinstance(val, str):
            fixed[key] = _BAD_TZ_RE.sub(r"\g<1>00", val)
    start_val, end_val = fixed.get("start_at"), fixed.get("end_at")
    if isinstance(start_val, str) and isinstance(end_val, str):
        try:
            s_dt = datetime.fromisoformat(start_val)
            e_dt = datetime.fromisoformat(end_val)
            if e_dt <= s_dt:
                fixed["end_at"] = (e_dt + timedelta(days=1)).isoformat()
        except ValueError:
            pass
    return fixed


def _parse_hhmm(raw: Any, fallback: tuple[int, int]) -> tuple[int, int]:
    """Parse flexible LLM time strings ('07:30', '7h30', '7g30', '7h', '07:30:00', '24:00') safely."""
    text = str(raw or "").strip().lower()
    m = re.search(r"(\d{1,2})\s*[:hg]\s*(\d{1,2})?", text)
    if m:
        hh = int(m.group(1))
        mm = int(m.group(2) or 0)
        return (hh % 24, max(0, min(59, mm)))
    m_num = re.fullmatch(r"(\d{1,2})", text)
    if m_num:
        return (int(m_num.group(1)) % 24, 0)
    return fallback


def _expand_compact_items(
    payload: list[dict[str, Any]],
    base_date: str | None = None,
) -> list[dict[str, Any]]:
    """Expand compact LLM items using `date` or `days: [2..8]` and `start`/`end` into full ScheduleEvent dicts."""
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
            days = item.get("days") or [2]
            if not isinstance(days, list):
                days = [days]
            for d in days:
                d_num = int(d)
                d_offset = 6 if d_num in (1, 8) else max(0, d_num - 2)
                target_days.append(base_day + timedelta(days=d_offset))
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
    body = raw_text.rsplit("Văn bản:", 1)[-1].lower()
    # Ignore end-date clauses ('tới ngày 15/02', 'đến đầu tháng 2') when anchoring start date
    body = _UNTIL_EXACT_DATE_RE.sub("", body)
    body = _UNTIL_MONTH_PHASE_RE.sub("", body)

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
    aligned: list[ScheduleEvent] = []
    for ev in events:
        delta = ev.end_at - ev.start_at
        new_start = ev.start_at.replace(year=target_date.year, month=target_date.month, day=target_date.day)
        aligned.append(ev.model_copy(update={"start_at": new_start, "end_at": new_start + delta}))
    return aligned


def parse_schedule_text(
    text: str,
    backend: TextLLMBackend | None = None,
    default_student_id: str = "SV001",
    default_event_type: str = "study",
    base_date: str | None = None,
    reference_date: date | None = None,
) -> list[ScheduleEvent]:
    """Parse natural-language schedule text into validated ScheduleEvent objects."""
    if not text.strip():
        return []
    ref_date = reference_date or datetime.now(TZ_VN).date()
    resolved_base = base_date or current_week_monday(ref_date).isoformat()
    active_backend = backend or RuleFallbackTextBackend(default_date=resolved_base, reference_date=ref_date)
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

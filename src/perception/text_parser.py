"""Text NLU parser using Qwen/Qwen3-4B-Instruct-2507 (Colab T4) with offline regex fallback."""

from __future__ import annotations

import json
import os
import re
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Protocol

from pydantic import ValidationError

from src.perception.schemas import ScheduleEvent

TZ_VN = timezone(timedelta(hours=7))
DEFAULT_MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"

_TRAVEL_BEFORE_RE = re.compile(
    r"(?:thời\s*gian\s*)?(?:di\s*chuyển|đi\s*lại|chạy\s*qua|đi\s*xe|đi\s*mất|cách(?:\s*nhau)?)"
    r"[^\d\n]{0,20}?"
    r"(?:(?P<h>\d{1,2})\s*(?:tiếng|giờ|h)\s*(?:(?P<hm>\d{1,2})\s*(?:phút|p)?|(?P<half>rưỡi))?|(?P<m>\d{1,3})\s*(?:phút|p\b))",
    re.IGNORECASE,
)
_TRAVEL_AFTER_RE = re.compile(
    r"(?:mất|tốn|khoảng|tầm|cần)\s*"
    r"(?:(?P<h>\d{1,2})\s*(?:tiếng|giờ|h)\s*(?:(?P<hm>\d{1,2})\s*(?:phút|p)?|(?P<half>rưỡi))?|(?P<m>\d{1,3})\s*(?:phút|p\b))"
    r"\s*(?:để\s*)?(?:di\s*chuyển|đi\s*lại|đi\s*xe|chạy\s*qua|đi\s*đường)",
    re.IGNORECASE,
)


def current_week_monday(reference_date: date | None = None) -> date:
    """Return Monday of the week containing reference_date (defaults to today in UTC+7)."""
    ref = reference_date or datetime.now(TZ_VN).date()
    return ref - timedelta(days=ref.weekday())


def extract_user_travel_minutes(text: str) -> float | None:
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
    return None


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
                bnb_4bit_compute_dtype=torch.float16,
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
        output_ids = self._model.generate(**inputs, max_new_tokens=600, do_sample=False)
        generated = output_ids[0][inputs.input_ids.shape[1] :]
        return self._tokenizer.decode(generated, skip_special_tokens=True).strip()

    def generate_text(
        self,
        system_prompt: str,
        user_prompt: str,
        history: list[dict[str, str]] | None = None,
    ) -> str:
        """Run non-thinking inference for natural multi-turn Vietnamese NLG/chat."""
        self._ensure_loaded()
        messages = [{"role": "system", "content": system_prompt}]
        if history:
            for msg in history[-8:]:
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
            max_new_tokens=256,
            do_sample=True,
            temperature=0.6,
            top_p=0.9,
        )
        generated = output_ids[0][inputs.input_ids.shape[1] :]
        return self._tokenizer.decode(generated, skip_special_tokens=True).strip()


class RuleFallbackTextBackend:
    """Deterministic offline parser for Vietnamese schedule snippets (used in CPU tests)."""

    _TIME_RANGE_RE = re.compile(
        r"(?P<sh>\d{1,2})(?:[:h](?P<sm>\d{2})|h|\s*rưỡi|\s*giờ)?\s*(?P<s_half>rưỡi)?\s*[-–đếntới]+\s*(?P<eh>\d{1,2})(?:[:h](?P<em>\d{2})|h|\s*rưỡi|\s*giờ)?\s*(?P<e_half>rưỡi)?(?:\s*(?P<ampm>chiều|tối|đêm|sáng))?"
    )
    _PERIOD_TO_TIME_RE = re.compile(
        r"(?:từ\s+)?(?P<period>sáng|trưa|chiều|tối)\s*(?:đến|tới|-|–)\s*(?P<eh>\d{1,2})(?:[:h](?P<em>\d{2})|h|\s*rưỡi|\s*giờ)?\s*(?P<e_half>rưỡi)?(?:\s*(?P<ampm>chiều|tối|đêm|sáng))?",
        re.IGNORECASE,
    )
    _PERIOD_START = {"sáng": (7, 30), "trưa": (12, 0), "chiều": (13, 0), "tối": (18, 0)}

    def __init__(self, default_date: str | None = None, reference_date: date | None = None) -> None:
        self.reference_date = reference_date or datetime.now(TZ_VN).date()
        self.default_date = default_date or current_week_monday(self.reference_date).isoformat()

    def _detect_target_dates(self, segment: str, base_day: datetime) -> list[datetime]:
        lower = segment.lower()
        explicit_m = re.search(r"(?:ngày\s*)?(\d{1,2})/(\d{1,2})(?:/(\d{4}))?", lower)
        if explicit_m:
            dd, mm = int(explicit_m.group(1)), int(explicit_m.group(2))
            yy = int(explicit_m.group(3)) if explicit_m.group(3) else self.reference_date.year
            try:
                return [datetime(yy, mm, dd, tzinfo=TZ_VN)]
            except ValueError:
                pass
        if "ngày mai" in lower or re.search(r"\bmai\b", lower):
            d = self.reference_date + timedelta(days=1)
            return [datetime(d.year, d.month, d.day, tzinfo=TZ_VN)]
        if "hôm nay" in lower:
            d = self.reference_date
            return [datetime(d.year, d.month, d.day, tzinfo=TZ_VN)]
        week_shift = 7 if "tuần sau" in lower else 0
        range_m = re.search(r"thứ\s*([2-7])\s*(?:đến|tới|-)\s*thứ\s*([2-7])", lower)
        if range_m:
            d1, d2 = int(range_m.group(1)), int(range_m.group(2))
            if d1 <= d2:
                return [base_day + timedelta(days=(d - 2) + week_shift) for d in range(d1, d2 + 1)]
        if "chủ nhật" in lower or re.search(r"\bcn\b", lower):
            return [base_day + timedelta(days=6 + week_shift)]
        single_m = re.search(r"thứ\s*([2-7])", lower)
        if single_m:
            return [base_day + timedelta(days=(int(single_m.group(1)) - 2) + week_shift)]
        return [base_day + timedelta(days=week_shift)]

    def generate_json(self, prompt: str) -> str:
        """Extract time ranges (including 8h-12h, 7 rưỡi, explicit dates, multi-day) into JSON list."""
        student_match = re.search(r"(SV\d{3,})", prompt, re.IGNORECASE)
        student_id = student_match.group(1).upper() if student_match else "SV001"
        base_day = datetime.strptime(self.default_date, "%Y-%m-%d").replace(tzinfo=TZ_VN)

        events: list[dict[str, Any]] = []
        idx = 0
        for segment in re.split(r",(?![^()]*\))|[;\n]+", prompt):
            target_dates = self._detect_target_dates(segment, base_day)
            loc_match = re.search(
                r"(?:tại|ở)\s+([^\n,;]+?)(?=\s+(?:từ|lúc|rồi|và|xong|thì|có\s+nên|\d{1,2}[:h])|$)",
                segment,
                re.IGNORECASE,
            )
            seg_loc = loc_match.group(1).strip(" .") if loc_match else None
            sub_parts = re.split(r"\s+(?:rồi|và|xong)\s+", segment)
            for part in sub_parts:
                match = self._TIME_RANGE_RE.search(part)
                if match:
                    sh = int(match.group("sh"))
                    sm = 30 if (match.group("s_half") or "rưỡi" in part[: match.start("eh")]) else int(match.group("sm") or 0)
                    eh = int(match.group("eh"))
                    em = 30 if (match.group("e_half") or "rưỡi" in part[match.start("eh") :]) else int(match.group("em") or 0)
                    ampm = (match.group("ampm") or "").lower()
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
                    r"(?:tại|ở)\s+([^\n,;]+?)(?=\s+(?:từ|lúc|rồi|và|xong|thì|có\s+nên|\d{1,2}[:h])|$)",
                    clean_part,
                    re.IGNORECASE,
                )
                location_id = part_loc_m.group(1).strip(" .") if part_loc_m else seg_loc
                lower = clean_part.lower()
                is_work = any(kw in lower for kw in ("làm", "ca ", "shift", "part-time"))
                event_type = "work" if is_work else "study"
                difficulty = 5 if ("nặng" in lower or "khó" in lower) else None

                title_txt = clean_part
                title_txt = re.sub(
                    r"^(?:SV\d{3,}\s*:?\s*)?(?:cùng\s+)?(?:(?:thứ\s*[2-7]|chủ\s*nhật|cn|hôm\s+nay|ngày\s+mai|ngày\s+mốt)(?:\s+tuần\s+(?:này|sau))?\s*)?(?:tôi|mình|em)?\s*",
                    "",
                    title_txt,
                    flags=re.IGNORECASE,
                )
                title_txt = self._TIME_RANGE_RE.sub("", title_txt)
                title_txt = self._PERIOD_TO_TIME_RE.sub("", title_txt)
                title_txt = re.sub(r"(?:tại|ở)\s+[^\n,;]+$", "", title_txt, flags=re.IGNORECASE)
                title_txt = re.sub(r"\b(?:từ|lúc|đến|tới)\b\s*$", "", title_txt, flags=re.IGNORECASE)
                title_txt = re.sub(r"\s{2,}", " ", title_txt).strip(" ,.-:")
                if title_txt:
                    title_txt = title_txt[0].upper() + title_txt[1:]
                fallback_title = title_txt[:60] or ("Ca làm" if is_work else "Môn học")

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
                            "is_fixed": not is_work,
                            "priority": 1 if not is_work else 3,
                            "source": "text_parser",
                            "status": "draft" if is_work else "confirmed",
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
        # Recover complete JSON objects if LLM output was truncated mid-array
        objs = re.findall(r"\{[^{}]*\}", cleaned)
        if objs:
            return "[" + ",".join(objs) + "]"
    return cleaned


_BAD_TZ_RE = re.compile(r"(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\+07:)[^\"]+")
_CJK_RE = re.compile(r"[\u4E00-\u9FFF]+")
_TRAILING_PREP_RE = re.compile(r"(?:\s+(?:từ|lúc|đến|tới|ở|tại))+\s*$", re.IGNORECASE)
_EXPLICIT_END_AMPM_RE = re.compile(
    r"(?:đến|tới|-|–)\s*(?P<eh>\d{1,2})(?:[:h](?P<em>\d{2})|h|\s*rưỡi|\s*giờ)?\s*(?P<e_half>rưỡi)?\s*(?P<ampm>chiều|tối)",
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
    # Multi-event guard: repair dropped ':30' on explicit '<h> rưỡi chiều/tối'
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
    """Parse flexible LLM time strings ('07:30', '7h30', '7h', '07:30:00', '24:00') safely."""
    text = str(raw or "").strip().lower()
    m = re.search(r"(\d{1,2})\s*[:h]\s*(\d{1,2})?", text)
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
        # Guard against LLM outputting 00:00 for vague "từ sáng" when ending in daytime/afternoon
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
            expanded.append(
                {
                    "title": item.get("title") or "Sự kiện",
                    "event_type": item.get("type") or item.get("event_type") or "study",
                    "start_at": s_dt.isoformat(),
                    "end_at": e_dt.isoformat(),
                    "difficulty": item.get("diff") if "diff" in item else item.get("difficulty"),
                    "location_id": item.get("loc") if "loc" in item else item.get("location_id"),
                    "is_fixed": item.get("fixed") if "fixed" in item else item.get("is_fixed", False),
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
    base_day = date.fromisoformat(base_date) if base_date else current_week_monday(reference_date)
    week_shift = 7 if "tuần sau" in body else 0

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
    for m in re.finditer(r"thứ\s*([2-7])", body):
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

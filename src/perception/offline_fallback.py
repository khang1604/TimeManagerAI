"""Offline CPU-only rule fallback for Vietnamese schedule parsing (used when GPU LLM is inactive).

On GPU deployments (Colab T4), semantic intent classification and slot extraction
run directly through Qwen3-4B in ``src/perception/semantic_nlu.py``.
"""

from __future__ import annotations

import calendar
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
import json
import re
from typing import Any

TZ_VN = timezone(timedelta(hours=7))
DEFAULT_RECURRING_WEEKS = 4
MAX_RECURRING_WEEKS = 16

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

_WORK_KEYWORDS = (
    "làm",
    "ca ",
    "ca tối",
    "ca sáng",
    "ca chiều",
    "ca đêm",
    "shift",
    "part-time",
    "bán hàng",
    "phục vụ",
    "gia sư",
)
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
    """Parsed weekly recurrence specification."""

    is_weekly: bool
    until_date: date | None = None
    weeks_count: int = DEFAULT_RECURRING_WEEKS
    used_default_weeks: bool = False


def current_week_monday(reference_date: date | None = None) -> date:
    """Return Monday of the week containing reference_date (defaults to today in UTC+7)."""
    ref = reference_date or datetime.now(TZ_VN).date()
    return ref - timedelta(days=ref.weekday())


def has_explicit_date_cue(text: str) -> bool:
    """Return True if text explicitly states a weekday, date, or recurrence cue (offline fallback)."""
    return bool(_EXPLICIT_DATE_CUE_RE.search(text or ""))


def extract_recurrence_spec(text: str, reference_date: date | None = None) -> RecurrenceSpec:
    """Detect weekly recurrence and optional end date / week count (offline fallback)."""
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
            day_num = 7 if phase == "đầu" else (15 if phase == "giữa" else calendar.monthrange(yy, mm)[1])
            return RecurrenceSpec(is_weekly=True, until_date=date(yy, mm, day_num), used_default_weeks=False)

    if wks_m:
        n_wks = int(wks_m.group(1) or wks_m.group(2))
        return RecurrenceSpec(
            is_weekly=True,
            weeks_count=max(1, min(MAX_RECURRING_WEEKS, n_wks)),
            used_default_weeks=False,
        )

    return RecurrenceSpec(is_weekly=True, weeks_count=DEFAULT_RECURRING_WEEKS, used_default_weeks=True)


def extract_user_travel_minutes(text: str, allow_bare_duration: bool = False) -> float | None:
    """Extract user-supplied travel duration in minutes from Vietnamese text (offline fallback)."""
    for pattern in (_TRAVEL_BEFORE_RE, _TRAVEL_AFTER_RE):
        match = pattern.search(text)
        if not match:
            continue
        if match.group("h"):
            mins = int(match.group("h")) * 60 + (int(match.group("hm")) if match.group("hm") else (30 if match.group("half") else 0))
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
                mins = int(bare.group("h")) * 60 + (int(bare.group("hm")) if bare.group("hm") else (30 if bare.group("half") else 0))
            elif bare.group("m"):
                mins = int(bare.group("m"))
            else:
                return None
            if 0 <= mins <= 240:
                return float(mins)
    return None


def classify_event_type(text: str, default_type: str = "study") -> tuple[str, bool]:
    """Classify Vietnamese activity text into (event_type, is_fixed) for offline fallback."""
    low = text.lower()
    if any(kw in low for kw in _WORK_KEYWORDS):
        return "work", False
    if any(kw in low for kw in _PERSONAL_KEYWORDS):
        return "personal", False
    if default_type == "work":
        return "work", False
    return "study", True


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
        cleaned_lower = _UNTIL_MONTH_PHASE_RE.sub("", _UNTIL_EXACT_DATE_RE.sub("", lower))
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
        """Extract schedule time ranges into a compact JSON event array (offline CPU fallback)."""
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
                if not sess_m or sess_m.group(1).lower() not in session_times:
                    continue
                sh, sm, eh, em = session_times[sess_m.group(1).lower()]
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
            for part in re.split(r"\s+(?:rồi|và|xong)\s+", segment):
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

                title_txt = _RECURRENCE_CUE_RE.sub("", _UNTIL_MONTH_PHASE_RE.sub("", _UNTIL_EXACT_DATE_RE.sub("", clean_part)))
                title_txt = re.sub(
                    r"^(?:SV\d{3,}\s*:?\s*)?(?:cùng\s+)?(?:(?:sáng|trưa|chiều|tối)\s+)?(?:(?:vào\s+)?(?:mỗi\s+)?(?:thứ\s*[2-7]|chủ\s*nhật|cn|hôm\s+nay|ngày\s+mai|ngày\s+mốt)(?:\s+tuần\s+(?:này|sau|tới))?\s*)?(?:tôi|mình|em)?\s*(?:có\s+lịch\s+)?",
                    "",
                    title_txt,
                    flags=re.IGNORECASE,
                )
                title_txt = self._PERIOD_TO_TIME_RE.sub("", self._TIME_RANGE_RE.sub("", title_txt))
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

"""Vision schedule parser using an Adapter pattern (OCR+Qwen3-4B default, VLM optional for RQ6)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
import tempfile
from typing import Any, Protocol

from src.perception.schemas import ScheduleEvent
from src.perception.text_parser import (
    QwenTextBackend,
    TextLLMBackend,
    _strip_code_fences,
    current_week_monday,
    parse_schedule_text,
)

TZ_VN = timezone(timedelta(hours=7))

# Standard Vietnamese university (HUTECH) period start/end clock times
_PERIOD_START: dict[int, tuple[int, int]] = {
    1: (6, 40),
    2: (7, 30),
    3: (8, 20),
    4: (9, 10),
    5: (10, 0),
    6: (10, 50),
    7: (12, 30),
    8: (13, 20),
    9: (14, 10),
    10: (15, 0),
    11: (15, 50),
    12: (16, 40),
    13: (18, 0),
    14: (18, 45),
    15: (19, 30),
}
_PERIOD_END: dict[int, tuple[int, int]] = {
    1: (7, 30),
    2: (8, 20),
    3: (9, 10),
    4: (10, 0),
    5: (10, 50),
    6: (11, 40),
    7: (13, 20),
    8: (14, 10),
    9: (15, 0),
    10: (15, 50),
    11: (16, 40),
    12: (17, 30),
    13: (18, 45),
    14: (19, 30),
    15: (20, 15),
}

_WEEKDAY_WORD_MAP: dict[str, int] = {
    "2": 2,
    "hai": 2,
    "3": 3,
    "ba": 3,
    "4": 4,
    "tư": 4,
    "tu": 4,
    "bốn": 4,
    "bon": 4,
    "5": 5,
    "năm": 5,
    "nam": 5,
    "6": 6,
    "sáu": 6,
    "sau": 6,
    "7": 7,
    "bảy": 7,
    "bay": 7,
    "bẩy": 7,
}
_WEEKDAY_HEADER_RE = re.compile(
    r"^(?:th[ứủưừửu]\s*([2-7]|hai|ba|tư|tu|bốn|bon|năm|nam|sáu|sau|bảy|bay|bẩy)|(chủ\s*nhật|chu\s*nhat|cn))\b(?:\s*[,:-]?\s*(\d{1,2}/\d{1,2}))?",
    re.IGNORECASE,
)
_SHORT_DATE_RE = re.compile(r"^(\d{1,2})/(\d{1,2})(?:/\d{2,4})?$")
_GRID_LINE_RE = re.compile(
    r"^\[(Thứ\s*([2-7])|Chủ\s*nhật)(?:\|(\d{1,2}/\d{1,2}))?\]\s*(.+)$",
    re.IGNORECASE,
)
_EXPLICIT_HHMM_RANGE_RE = re.compile(
    r"(\d{1,2})[:hg.](\d{2})(?:[:.]\d{2})?\s*[-–—~]\s*(\d{1,2})[:hg.](\d{2})(?:[:.]\d{2})?",
    re.IGNORECASE,
)
_PERIOD_RANGE_RE = re.compile(r"tiết\s*[:.]?\s*(\d{1,2})\s*[-–—~]\s*(\d{1,2})", re.IGNORECASE)
_ROOM_RE = re.compile(r"phòng\s*[:.]?\s*([A-Za-z0-9][A-Za-z0-9._/\-\s]{1,22})", re.IGNORECASE)
_STANDALONE_ROOM_RE = re.compile(r"\b([A-Z]\d?\s*-\s*\d{1,2}[.,]\d{2}(?:/\d+)?)\b")
_AXIS_NOISE_RE = re.compile(r"^(?:tiết\s*\d{1,2}|06:40\s*[-–]\s*07:30)$", re.IGNORECASE)


@dataclass(frozen=True)
class VisionParseResult:
    """Structured output and metadata from a vision parser adapter."""

    backend_name: str
    target_person: str
    events: list[ScheduleEvent]
    raw_ocr_text: str = ""
    valid_json: bool = True


class BaseVisionParser(Protocol):
    """Adapter interface for extracting a target person's shifts from a schedule image."""

    backend_name: str

    def parse_image(
        self,
        image_path: str | Path,
        target_person: str,
        student_id: str,
    ) -> VisionParseResult:
        """Extract shifts belonging to target_person from a multi-person schedule image."""
        ...


class OcrEngine(Protocol):
    """Minimal OCR engine protocol for table text extraction."""

    def extract_lines(self, image_path: Path) -> list[str]:
        """Return ordered text lines/cells extracted from an image."""
        ...


def _parse_weekday_header(text: str) -> tuple[int, str, str | None] | None:
    """Return (day_num 2..8, canonical label, optional DD/MM) if text is a timetable weekday header."""
    cleaned = re.sub(r"\s+", " ", text.strip())
    if len(cleaned) > 26:
        return None
    m = _WEEKDAY_HEADER_RE.match(cleaned)
    if not m:
        return None
    dm = m.group(3)
    if m.group(1):
        d = _WEEKDAY_WORD_MAP.get(m.group(1).lower())
        if d is None:
            return None
        return d, f"Thứ {d}", dm
    return 8, "Chủ nhật", dm


def _format_vertical_card_list_lines(
    boxes: list[dict[str, Any]],
    raw_headers: list[dict[str, Any]],
    median_h: float,
) -> list[str]:
    """Reconstruct '[Thứ N|DD/MM] Title | ...' blocks from vertical mobile/app timetable cards."""
    sorted_headers = sorted(raw_headers, key=lambda h: h["y0"])
    header_ids = {id(h["_orig"]) for h in sorted_headers}
    row_tol = max(12.0, median_h * 0.8)

    # Attach standalone adjacent 'DD/MM' box on the same horizontal row as each weekday header
    used_date_ids: set[int] = set()
    for h in sorted_headers:
        if h.get("date_dm"):
            continue
        for b in boxes:
            if id(b) in header_ids or id(b) in used_date_ids:
                continue
            if abs(b["cy"] - h["cy"]) <= row_tol and b["x0"] >= h["x0"]:
                dm_m = _SHORT_DATE_RE.match(b["text"].strip())
                if dm_m:
                    h["date_dm"] = f"{int(dm_m.group(1)):02d}/{int(dm_m.group(2)):02d}"
                    used_date_ids.add(id(b))
                    break

    formatted: list[str] = []
    for idx, h in enumerate(sorted_headers):
        y_start = h["y1"]
        y_end = sorted_headers[idx + 1]["y0"] if idx + 1 < len(sorted_headers) else float("inf")
        sec_boxes = [
            b
            for b in boxes
            if id(b) not in header_ids
            and id(b) not in used_date_ids
            and y_start - 2.0 <= b["cy"] < y_end - 2.0
            and not (len(b["text"].strip()) <= 1 and (b["x1"] - b["x0"]) <= median_h * 1.4)
        ]
        if not sec_boxes:
            continue

        # Merge OCR detections sitting on the same horizontal line (left -> right)
        sec_boxes.sort(key=lambda b: (b["cy"], b["x0"]))
        rows: list[list[dict[str, Any]]] = []
        for b in sec_boxes:
            if rows and abs(b["cy"] - rows[-1][0]["cy"]) <= max(10.0, median_h * 0.65):
                rows[-1].append(b)
            else:
                rows.append([b])
        row_texts = [" | ".join(item["text"] for item in sorted(r, key=lambda it: it["x0"])) for r in rows]

        # Split cards at each card's time/period line while keeping staggered room/time rows glued to the same card
        cards: list[list[str]] = []
        cur_card: list[str] = []
        for rtxt in row_texts:
            stripped_r = rtxt.strip()
            is_standalone_room = bool(_STANDALONE_ROOM_RE.search(stripped_r)) and len(stripped_r) <= 26 and not _EXPLICIT_HHMM_RANGE_RE.search(stripped_r)
            is_time_only = bool(_EXPLICIT_HHMM_RANGE_RE.search(stripped_r)) and len(re.sub(r"[\d:.\-–—~\s·•|]+", "", stripped_r)) <= 6
            if not cur_card and cards:
                prev_joined = " | ".join(cards[-1])
                if is_standalone_room and not _STANDALONE_ROOM_RE.search(prev_joined):
                    cards[-1].append(rtxt)
                    continue
                if is_time_only and not _EXPLICIT_HHMM_RANGE_RE.search(prev_joined):
                    cards[-1].append(rtxt)
                    continue
            cur_card.append(rtxt)
            if _EXPLICIT_HHMM_RANGE_RE.search(rtxt) or _PERIOD_RANGE_RE.search(rtxt):
                cards.append(cur_card)
                cur_card = []
        if cur_card:
            if cards and not (_EXPLICIT_HHMM_RANGE_RE.search(" ".join(cur_card)) or _PERIOD_RANGE_RE.search(" ".join(cur_card))):
                cards[-1].extend(cur_card)
            else:
                cards.append(cur_card)

        tag = f"{h['day_label']}|{h['date_dm']}" if h.get("date_dm") else h["day_label"]
        for card in cards:
            formatted.append(f"[{tag}] " + " | ".join(card))
    return formatted


def format_ocr_grid_lines(detections: list[tuple[Any, str, float]]) -> list[str]:
    """Reconstruct column-aware '[Thứ N] ...' lines from EasyOCR detail=1 bounding boxes.

    For university timetable grids (>= 2 weekday headers), strips the left period axis
    ('Tiết 1 06:40-07:30') and groups cells strictly under their weekday column.
    Falls back to flat reading order for non-grid shift lists.
    """
    boxes: list[dict[str, Any]] = []
    for bbox, text, conf in detections:
        clean = str(text or "").strip()
        if not clean or float(conf) < 0.12:
            continue
        xs = [float(pt[0]) for pt in bbox]
        ys = [float(pt[1]) for pt in bbox]
        boxes.append(
            {
                "text": clean,
                "x0": min(xs),
                "x1": max(xs),
                "y0": min(ys),
                "y1": max(ys),
                "cx": (min(xs) + max(xs)) / 2.0,
                "cy": (min(ys) + max(ys)) / 2.0,
                "h": max(1.0, max(ys) - min(ys)),
            }
        )
    if not boxes:
        return []

    raw_headers: list[dict[str, Any]] = []
    for b in boxes:
        parsed = _parse_weekday_header(b["text"])
        if parsed is not None:
            raw_headers.append(
                {**b, "_orig": b, "day_num": parsed[0], "day_label": parsed[1], "date_dm": parsed[2]}
            )

    heights = sorted(b["h"] for b in boxes)
    median_h = heights[len(heights) // 2]

    headers: list[dict[str, Any]] = []
    if raw_headers:
        min_hy = min(h["y0"] for h in raw_headers)
        max_hh = max(h["h"] for h in raw_headers)
        top_band = [h for h in raw_headers if h["y0"] <= min_hy + max(45.0, max_hh * 2.5)]
        seen_days: set[int] = set()
        for h in sorted(top_band, key=lambda item: item["cx"]):
            if h["day_num"] not in seen_days:
                seen_days.add(h["day_num"])
                headers.append(h)

    if len(headers) < 2:
        if raw_headers:
            vertical_lines = _format_vertical_card_list_lines(boxes, raw_headers, median_h)
            if vertical_lines:
                return vertical_lines
        ordered = sorted(boxes, key=lambda b: (round(b["y0"] / max(10.0, median_h * 0.55)), b["x0"]))
        return [b["text"] for b in ordered]

    header_bottom = max(h["y1"] for h in headers)
    col_gaps = [headers[i + 1]["cx"] - headers[i]["cx"] for i in range(len(headers) - 1)]
    col_width = max(60.0, sorted(col_gaps)[len(col_gaps) // 2])
    left_axis_cut = headers[0]["cx"] - col_width * 0.50

    by_col: dict[int, list[dict[str, Any]]] = {h["day_num"]: [] for h in headers}
    for b in boxes:
        if b["cy"] <= header_bottom + 2.0 or b["cx"] < left_axis_cut:
            continue
        nearest = min(headers, key=lambda h: abs(b["cx"] - h["cx"]))
        if abs(b["cx"] - nearest["cx"]) <= col_width * 0.58:
            by_col[nearest["day_num"]].append(b)

    row_bucket = max(8.0, median_h * 0.45)
    formatted: list[str] = []
    for h in headers:
        col_boxes = sorted(by_col[h["day_num"]], key=lambda b: (round(b["y0"] / row_bucket), b["x0"]))
        if not col_boxes:
            continue
        blocks: list[list[dict[str, Any]]] = [[col_boxes[0]]]
        for b in col_boxes[1:]:
            prev = blocks[-1][-1]
            v_gap = b["y0"] - prev["y1"]
            prev_ends_card = bool(re.search(r"điểm\s*danh", prev["text"], re.IGNORECASE))
            if v_gap > max(26.0, median_h * 2.2) or (prev_ends_card and v_gap > median_h * 0.4):
                blocks.append([b])
            else:
                blocks[-1].append(b)
        for blk in blocks:
            parts = [item["text"] for item in blk if not _AXIS_NOISE_RE.match(item["text"])]
            if parts:
                formatted.append(f"[{h['day_label']}] " + " | ".join(parts))
    return formatted


def parse_ocr_grid_events(
    lines: list[str],
    student_id: str = "SV001",
    base_date: str | None = None,
) -> list[ScheduleEvent]:
    """Fast deterministic parser (<5 ms) for structured '[Thứ N] ...' timetable grid blocks."""
    resolved_base = base_date or current_week_monday().isoformat()
    base_day = datetime.strptime(resolved_base, "%Y-%m-%d").replace(tzinfo=TZ_VN)
    events: list[ScheduleEvent] = []

    for idx, line in enumerate(lines, start=1):
        m = _GRID_LINE_RE.match(line.strip())
        if not m:
            continue
        day_num = int(m.group(2)) if m.group(2) else 8
        explicit_dm = m.group(3)
        body = m.group(4).strip()

        sh = sm = eh = em = None
        tm = _EXPLICIT_HHMM_RANGE_RE.search(body)
        if tm:
            sh, sm, eh, em = int(tm.group(1)), int(tm.group(2)), int(tm.group(3)), int(tm.group(4))
        else:
            pm = _PERIOD_RANGE_RE.search(body)
            if pm:
                p_start, p_end = int(pm.group(1)), int(pm.group(2))
                if p_start in _PERIOD_START and p_end in _PERIOD_END:
                    sh, sm = _PERIOD_START[p_start]
                    eh, em = _PERIOD_END[p_end]
        if sh is None or eh is None:
            continue

        room_m = _ROOM_RE.search(body) or _STANDALONE_ROOM_RE.search(body)
        location_id = re.sub(r"\s+", "", room_m.group(1)).replace(",", ".").strip(" .,;") if room_m else None

        segments = [seg.strip() for seg in body.split("|") if seg.strip()]
        title_parts: list[str] = []
        for seg in segments:
            if re.match(
                r"^(?:nhóm|phòng|tiết|hk\d|điểm\s*danh|thay\s*giảng\s*viên|\d{1,2}[:hg]\d{2}|[A-Z]\d?-\d{2}\.\d{2})",
                seg,
                re.IGNORECASE,
            ):
                break
            # In mobile card lists, segment 0 is the full course title and segment 1 is lecturer name (Title Case)
            if title_parts and len(title_parts[0]) >= 8 and len(title_parts[0].split()) >= 2:
                words = [w for w in seg.split() if w]
                if 2 <= len(words) <= 5 and all(w[0].isupper() for w in words):
                    break
            title_parts.append(seg)
            if len(title_parts) >= 2:
                break
        raw_title = " ".join(title_parts) if title_parts else segments[0]
        raw_title = re.sub(r"\s*[-–]\s*[A-Z]{2,5}\d{2,4}\b.*$", "", raw_title).strip(" -|:,.")
        title = raw_title[:65] or "Môn học"

        if explicit_dm:
            dd_str, mm_str = explicit_dm.split("/")
            dd_i, mm_i = int(dd_str), int(mm_str)
            yy_i = base_day.year + 1 if (base_day.month >= 11 and mm_i <= 2) else base_day.year
            try:
                day_dt = datetime(yy_i, mm_i, dd_i, tzinfo=TZ_VN)
            except ValueError:
                d_offset = 6 if day_num in (1, 8) else max(0, day_num - 2)
                day_dt = base_day + timedelta(days=d_offset)
        else:
            d_offset = 6 if day_num in (1, 8) else max(0, day_num - 2)
            day_dt = base_day + timedelta(days=d_offset)
        start_dt = day_dt.replace(hour=sh % 24, minute=sm)
        end_dt = day_dt.replace(hour=eh % 24, minute=em)
        if end_dt <= start_dt:
            end_dt += timedelta(days=1)

        events.append(
            ScheduleEvent(
                event_id=f"IMG_{day_dt.strftime('%Y%m%d')}_{idx}",
                student_id=student_id,
                title=title,
                event_type="study",
                start_at=start_dt,
                end_at=end_dt,
                difficulty=4 if any(k in title.lower() for k in ("bảo mật", "trí tuệ", "thực hành", "ctdl")) else 3,
                location_id=location_id,
                is_fixed=True,
                priority=1,
                source="vision_parser",
                status="draft",
            )
        )
    return events


def _preprocess_image_for_ocr(image_path: Path) -> tuple[str, Path | None]:
    """Resize huge screenshots and invert dark-mode timetables for faster, sharper EasyOCR."""
    try:
        from PIL import Image, ImageOps, ImageStat

        with Image.open(image_path) as raw_img:
            img = raw_img.convert("RGB")
            max_side = 1400
            if max(img.size) > max_side:
                ratio = max_side / float(max(img.size))
                new_size = (max(1, int(img.width * ratio)), max(1, int(img.height * ratio)))
                img = img.resize(new_size, Image.Resampling.LANCZOS)
            gray_mean = ImageStat.Stat(img.convert("L")).mean[0]
            if gray_mean < 95.0:
                img = ImageOps.invert(img)
            img = ImageOps.autocontrast(img, cutoff=1)
            with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp:
                tmp_path = Path(tmp.name)
            img.save(tmp_path, format="PNG")
            return str(tmp_path), tmp_path
    except Exception:
        return str(image_path), None


class EasyOcrEngine:
    """Lazy-loaded EasyOCR wrapper with spatial grid reconstruction and dark-mode preprocessing."""

    def __init__(self, languages: tuple[str, ...] = ("vi", "en")) -> None:
        self.languages = languages
        self._reader: Any = None

    def ensure_loaded(self) -> None:
        """Preload EasyOCR reader weights onto GPU/CPU."""
        if self._reader is None:
            import easyocr

            self._reader = easyocr.Reader(list(self.languages), gpu=True)

    def extract_lines(self, image_path: Path) -> list[str]:
        """Extract column-aware text lines from image using EasyOCR detail=1."""
        self.ensure_loaded()
        ocr_input, tmp_path = _preprocess_image_for_ocr(image_path)
        try:
            detections = self._reader.readtext(
                ocr_input,
                detail=1,
                paragraph=False,
                canvas_size=1280,
                mag_ratio=1.0,
                batch_size=16,
            )
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)
        return format_ocr_grid_lines(detections)


class OcrQwenAdapter:
    """Default Colab T4 adapter: spatial OCR + deterministic grid fast-path + Qwen3-4B fallback."""

    backend_name = "ocr_qwen3_4b"

    def __init__(
        self,
        ocr_engine: OcrEngine | None = None,
        text_llm: TextLLMBackend | None = None,
    ) -> None:
        self.ocr_engine = ocr_engine or EasyOcrEngine()
        self.text_llm = text_llm or QwenTextBackend()

    def parse_image(
        self,
        image_path: str | Path,
        target_person: str,
        student_id: str,
        base_date: str | None = None,
    ) -> VisionParseResult:
        """Run OCR on image_path, use fast deterministic grid parsing when possible, else Qwen3-4B."""
        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(f"Schedule image not found: {path}")

        lines = self.ocr_engine.extract_lines(path)
        ocr_text = "\n".join(lines)

        fast_events = parse_ocr_grid_events(lines, student_id=student_id, base_date=base_date)
        if fast_events:
            return VisionParseResult(
                backend_name=self.backend_name,
                target_person=target_person,
                events=fast_events,
                raw_ocr_text=ocr_text,
                valid_json=True,
            )

        prompt = (
            f"Từ nội dung OCR bảng lịch học / thời khóa biểu / phân ca sau, hãy trích xuất TẤT CẢ các buổi học ('study') và ca làm ('work') "
            f"(bỏ qua 'OFF' và bỏ qua hoàn toàn cột trục tiết học bên trái như 'Tiết 1 06:40-07:30', 'Tiết 2 07:30-08:20'). "
            f"Nếu là bảng nhiều nhân viên thì chỉ lấy của '{target_person}', nếu là thời khóa biểu cá nhân thì lấy toàn bộ các môn. "
            f"Chỉ lấy khung giờ thật ghi trong từng ô môn học (vd '07:30-11:40', '12:30-16:40') hoặc quy đổi Tiết 2-6 -> 07:30-11:40, Tiết 7-11 -> 12:30-16:40. "
            f"Gắn đúng days theo thẻ [Thứ N] của từng dòng, KHÔNG gộp các thứ trống vào cùng 1 môn. "
            f"Trả về JSON array ngắn gọn gồm các khóa: title, type ('study'|'work'), days (mảng 2..7, CN=8), "
            f"start ('HH:MM'), end ('HH:MM'), diff (1-5 hoặc null), loc (mã phòng/địa điểm thật hoặc null), fixed (true nếu học, false nếu làm).\n\nOCR:\n{ocr_text}"
        )
        events = parse_schedule_text(
            prompt,
            backend=self.text_llm,
            default_student_id=student_id,
            default_event_type="work",
            base_date=base_date,
        )
        return VisionParseResult(
            backend_name=self.backend_name,
            target_person=target_person,
            events=events,
            raw_ocr_text=ocr_text,
            valid_json=True,
        )


class VlmQwenAdapter:
    """Optional VLM adapter (Qwen/Qwen2.5-VL-3B-Instruct 4-bit) for RQ6 benchmarking."""

    backend_name = "vlm_qwen2_5_vl_3b"

    def __init__(self, model_id: str = "Qwen/Qwen2.5-VL-3B-Instruct") -> None:
        self.model_id = model_id
        self._model: Any = None
        self._processor: Any = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

        self._processor = AutoProcessor.from_pretrained(self.model_id)
        self._model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            self.model_id,
            device_map="auto",
            quantization_config=BitsAndBytesConfig(load_in_4bit=True),
        )

    def parse_image(
        self,
        image_path: str | Path,
        target_person: str,
        student_id: str,
    ) -> VisionParseResult:
        """Extract target_person shifts directly from schedule image using VLM."""
        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(f"Schedule image not found: {path}")

        self._ensure_loaded()
        from qwen_vl_utils import process_vision_info

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": str(path)},
                    {
                        "type": "text",
                        "text": (
                            f"Trích xuất các ca làm của '{target_person}' (student_id='{student_id}') "
                            "thành JSON array hợp lệ theo schema ScheduleEvent (timezone +07:00)."
                        ),
                    },
                ],
            }
        ]
        text = self._processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self._processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        ).to(self._model.device)
        output_ids = self._model.generate(**inputs, max_new_tokens=1024, do_sample=False)
        generated = output_ids[0][inputs.input_ids.shape[1] :]
        raw_json = _strip_code_fences(
            self._processor.batch_decode([generated], skip_special_tokens=True)[0]
        )
        payload = json.loads(raw_json)
        if isinstance(payload, dict):
            payload = [payload]
        events = [ScheduleEvent.model_validate(item) for item in payload]
        return VisionParseResult(
            backend_name=self.backend_name,
            target_person=target_person,
            events=events,
            valid_json=True,
        )

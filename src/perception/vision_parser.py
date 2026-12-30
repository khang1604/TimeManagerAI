"""Vision schedule parser using an Adapter pattern (OCR+Qwen3-4B default, VLM optional for RQ6)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from src.perception.schemas import ScheduleEvent
from src.perception.text_parser import QwenTextBackend, TextLLMBackend, _strip_code_fences, parse_schedule_text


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


class EasyOcrEngine:
    """Lazy-loaded EasyOCR wrapper for Vietnamese/English shift tables."""

    def __init__(self, languages: tuple[str, ...] = ("vi", "en")) -> None:
        self.languages = languages
        self._reader: Any = None

    def extract_lines(self, image_path: Path) -> list[str]:
        """Extract text lines from image using EasyOCR."""
        if self._reader is None:
            import easyocr

            self._reader = easyocr.Reader(list(self.languages), gpu=True)
        results = self._reader.readtext(str(image_path), detail=0, paragraph=False)
        return [str(line).strip() for line in results if str(line).strip()]


class OcrQwenAdapter:
    """Default Colab T4 adapter: OCR table extraction + Qwen3-4B-Instruct-2507 normalization."""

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
        """Run OCR on image_path, filter for target_person via Qwen3-4B, and validate JSON."""
        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(f"Schedule image not found: {path}")

        lines = self.ocr_engine.extract_lines(path)
        ocr_text = "\n".join(lines)
        prompt = (
            f"Từ nội dung OCR bảng lịch học / phân ca sau, hãy trích xuất TẤT CẢ các buổi học ('study') và ca làm ('work') "
            f"(bỏ qua 'OFF'; nếu là bảng nhiều nhân viên thì chỉ lấy của '{target_person}', nếu là lịch cá nhân thì lấy toàn bộ các dòng). "
            f"Trả về JSON array ngắn gọn, mỗi phần tử chỉ gồm các khóa: "
            f"title, type ('study'|'work'), days (mảng số thứ trong tuần: 2..7, CN=8), "
            f"start ('HH:MM' 24h), end ('HH:MM' 24h), diff (1-5 hoặc null), loc (địa điểm thật đọc được trong bảng hoặc null), fixed (true nếu là học, false nếu là ca làm).\n\nOCR:\n{ocr_text}"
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

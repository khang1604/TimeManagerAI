"""Tests for event_id deduplication, multimodal image generation, and FastAPI endpoints."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.generate_multimodal_cases import generate_multimodal_cases
from src.api.server import AnalyzeTextRequest, analyze_text, health
from src.perception.text_parser import parse_schedule_text


def test_event_id_deduplication() -> None:
    """Duplicate event_ids from LLM output are automatically made unique."""

    class _DupBackend:
        def generate_json(self, prompt: str) -> str:
            return json.dumps(
                [
                    {
                        "event_id": "SV001",
                        "student_id": "SV001",
                        "title": "AI",
                        "event_type": "study",
                        "start_at": "2026-12-07T07:30:00+07:00",
                        "end_at": "2026-12-07T11:30:00+07:00",
                    },
                    {
                        "event_id": "SV001",
                        "student_id": "SV001",
                        "title": "Shift",
                        "event_type": "work",
                        "start_at": "2026-12-07T11:30:00+07:00",
                        "end_at": "2026-12-07T15:30:00+07:00",
                    },
                ]
            )

    events = parse_schedule_text("dummy", backend=_DupBackend())
    assert [e.event_id for e in events] == ["SV001", "SV001_2"]


def test_generate_multimodal_cases_creates_20_images() -> None:
    """Verify 20 shift-table PNGs and ground_truth.json are generated."""
    gt_path = generate_multimodal_cases(20)
    assert gt_path.exists()
    data = json.loads(gt_path.read_text(encoding="utf-8"))
    assert len(data) == 20
    assert (Path(gt_path).parent / data[0]["image_file"]).exists()


def test_fastapi_health_and_analyze_text_offline() -> None:
    """FastAPI endpoint handlers work cleanly in offline mode."""
    h = health()
    assert h["status"] == "ok"

    body = analyze_text(
        AnalyzeTextRequest(
            text="SV001: Môn nặng 07:30-11:30, ca làm 11:30-15:30",
            student_id="SV001",
            include_alt=True,
            use_gpu=False,
        )
    )
    assert body["solver_result"]["selected_shift_ids"] == ["WORK_1300"]

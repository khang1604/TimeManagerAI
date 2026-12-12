"""RQ6 Benchmark: Evaluate vision_parser Adapter on 20 multi-person shift table images."""

from __future__ import annotations

import json
from pathlib import Path

from src.perception.text_parser import QwenTextBackend
from src.perception.vision_parser import OcrQwenAdapter

ROOT_DIR = Path(__file__).resolve().parent.parent
CASE_DIR = ROOT_DIR / "data" / "benchmarks" / "multimodal_cases"
OUT_PATH = ROOT_DIR / "data" / "processed" / "vision_benchmark.json"


def run_vision_benchmark(limit: int | None = None) -> dict[str, object]:
    """Run OcrQwenAdapter on multimodal_cases/ground_truth.json and compute RQ6 metrics."""
    gt_path = CASE_DIR / "ground_truth.json"
    cases = json.loads(gt_path.read_text(encoding="utf-8"))
    if limit is not None:
        cases = cases[:limit]

    adapter = OcrQwenAdapter(text_llm=QwenTextBackend(load_in_4bit=True))

    total = len(cases)
    valid_json_count = 0
    person_match_count = 0
    shift_count_match = 0
    errors: list[str] = []

    for item in cases:
        img_path = CASE_DIR / item["image_file"]
        try:
            res = adapter.parse_image(
                image_path=img_path,
                target_person=item["target_person"],
                student_id=item["student_id"],
            )
            if res.valid_json:
                valid_json_count += 1
            if any(ev.student_id == item["student_id"] for ev in res.events):
                person_match_count += 1
            if len(res.events) == len(item["expected_shifts"]):
                shift_count_match += 1
        except Exception as exc:
            if len(errors) < 3:
                errors.append(f"{item['case_id']}: {type(exc).__name__}: {exc}")
            continue

    summary = {
        "backend": adapter.backend_name,
        "total_cases": total,
        "valid_json_rate": round(valid_json_count / max(1, total), 4),
        "person_match_rate": round(person_match_count / max(1, total), 4),
        "shift_count_match_rate": round(shift_count_match / max(1, total), 4),
        "sample_errors": errors,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    print(json.dumps(run_vision_benchmark(), indent=2))

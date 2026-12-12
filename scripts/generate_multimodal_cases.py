"""Generate 20 synthetic multi-person shift schedule images for RQ6 benchmarking."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT_DIR / "data" / "benchmarks" / "multimodal_cases"

STAFF_NAMES = [
    ("An (SV001)", "SV001"),
    ("An Nguyen (SV009)", "SV009"),
    ("Binh (SV002)", "SV002"),
    ("Chi (SV003)", "SV003"),
]

SHIFT_SETS = [
    ["13:00-17:00", "OFF", "08:00-12:00", "17:30-21:30", "OFF"],
    ["11:30-15:30", "13:00-17:00", "OFF", "22:00-02:00", "08:00-12:00"],
    ["07:30-11:30", "OFF", "13:00-17:00", "13:00-17:00", "OFF"],
    ["OFF", "08:00-12:00", "17:30-21:30", "OFF", "13:00-17:00"],
]


def _render_table_image(
    out_path: Path,
    rows: list[tuple[str, list[str]]],
    blur: bool = False,
    merged_note: str = "",
) -> None:
    width, height = 1160, 380
    img = Image.new("RGB", (width, height), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.load_default(size=20)
    except TypeError:
        font = ImageFont.load_default()

    headers = ["Nhan vien", "Thu 2", "Thu 3", "Thu 4", "Thu 5", "Thu 6"]
    col_w = [260, 170, 170, 170, 170, 170]
    row_h = 56
    x0, y0 = 25, 30

    # Header row
    cx = x0
    for h_txt, w in zip(headers, col_w):
        draw.rectangle([cx, y0, cx + w, y0 + row_h], fill=(230, 240, 255), outline=(60, 80, 120))
        draw.text((cx + 8, y0 + 16), h_txt, fill=(15, 23, 42), font=font)
        cx += w

    for r_idx, (name, shifts) in enumerate(rows, start=1):
        cy = y0 + r_idx * row_h
        cx = x0
        cells = [name] + shifts
        for c_idx, (txt, w) in enumerate(zip(cells, col_w)):
            bg = (248, 250, 252) if r_idx % 2 == 0 else (255, 255, 255)
            draw.rectangle([cx, cy, cx + w, cy + row_h], fill=bg, outline=(120, 130, 150))
            draw.text((cx + 8, cy + 16), txt, fill=(15, 23, 42), font=font)
            cx += w

    if merged_note:
        draw.text((x0, y0 + (len(rows) + 1) * row_h + 10), merged_note, fill=(180, 30, 30), font=font)

    if blur:
        img = img.filter(ImageFilter.GaussianBlur(radius=0.9))

    img.save(out_path)


def generate_multimodal_cases(num_cases: int = 20) -> Path:
    """Generate 20 shift-table PNGs and ground_truth.json in data/benchmarks/multimodal_cases/."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ground_truth = []

    for idx in range(1, num_cases + 1):
        target_idx = (idx - 1) % len(STAFF_NAMES)
        target_name, target_sid = STAFF_NAMES[target_idx]
        rows = []
        target_shifts: list[str] = []

        for s_idx, (s_name, _) in enumerate(STAFF_NAMES):
            shift_row = SHIFT_SETS[(s_idx + idx) % len(SHIFT_SETS)]
            rows.append((s_name, shift_row))
            if s_idx == target_idx:
                target_shifts = [s for s in shift_row if s != "OFF"]

        is_blur = idx % 4 == 0
        has_note = "Gop ca cuoi tuan theo nhu cau cua hang" if idx % 3 == 0 else ""
        img_name = f"case_{idx:02d}.png"
        _render_table_image(OUT_DIR / img_name, rows, blur=is_blur, merged_note=has_note)

        ground_truth.append(
            {
                "case_id": f"IMG_{idx:02d}",
                "image_file": img_name,
                "target_person": target_name.split(" (")[0],
                "student_id": target_sid,
                "expected_shifts": target_shifts,
                "is_blurred": is_blur,
                "has_duplicate_prefix_name": True,
            }
        )

    gt_path = OUT_DIR / "ground_truth.json"
    gt_path.write_text(json.dumps(ground_truth, indent=2, ensure_ascii=False), encoding="utf-8")
    return gt_path


if __name__ == "__main__":
    path = generate_multimodal_cases()
    print(f"Generated 20 multimodal shift images and {path}")

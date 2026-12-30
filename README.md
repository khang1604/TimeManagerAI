# TimeManager AI

Đồ án môn **Trí tuệ Nhân tạo** — Trợ lý cá nhân thông minh hỗ trợ **xếp lịch học – ca làm việc** và **dự báo nguy cơ quá tải** theo kiến trúc **Hybrid AI**:

- **Tầng Nhận thức (Perception — LLM / VLM / OCR):** `Qwen/Qwen3-4B-Instruct-2507` (kèm QLoRA adapter) và EasyOCR/VLM chuyển đổi hội thoại tiếng Việt và ảnh bảng phân ca thành JSON có cấu trúc; tự động fallback về bộ phân tích regex offline khi chạy local.
- **Tầng Đồ thị & Suy diễn (Graph & Knowledge):**
  - **Graph Coloring / Time-Slot Graph (`src/graph/`):** Phát hiện xung đột thời gian và tính khoảng đệm di chuyển giữa các địa điểm.
  - **Forward Chaining (`src/knowledge/`):** Suy diễn các quy tắc cứng và cảnh báo (thiếu thời gian nghỉ, quá tải giờ học–làm, trùng lịch).
- **Tầng Tối ưu (Optimization):**
  - **OR-Tools CP-SAT & Hill Climbing (`src/optimization/`):** Tìm phương án xếp/đổi ca hợp lệ, giảm xung đột và tối ưu thời gian nghỉ.
- **Tầng Học máy & Giải thích (ML & XAI):**
  - **XGBoost + SHAP (`src/machine_learning/`):** Dự báo mức độ áp lực/quá tải (`Thấp` / `Trung bình` / `Cao`) và trích xuất các yếu tố ảnh hưởng chính.

## Cấu trúc mã nguồn

- `src/perception/`: Bộ trích xuất lịch từ văn bản (`text_parser.py`), ảnh bảng phân ca (`vision_parser.py`), và schema dữ liệu (`schemas.py`).
- `src/graph/`: Mô hình đồ thị xung đột thời gian và ma trận di chuyển.
- `src/knowledge/`: Luật suy diễn tiến (Forward Chaining) kiểm tra ràng buộc lịch trình.
- `src/optimization/`: Bộ giải lập trình ràng buộc CP-SAT và tối ưu cục bộ Hill Climbing.
- `src/machine_learning/`: Huấn luyện và suy luận mô hình XGBoost + SHAP.
- `src/agent/`: Điều phối luồng Hybrid AI và sinh phản hồi tiếng Việt.
- `src/api/` & `api/`: Backend FastAPI phục vụ API phân tích lịch, tối ưu và lưu trữ.
- `src/database/`: Kết nối và thao tác cơ sở dữ liệu lịch đã lưu.
- `public/`: Giao diện web (lịch tuần dạng lưới thời gian, hỗ trợ Light/Dark mode, tải tệp ảnh/lịch, chat tương tác và biểu đồ SHAP), cấu hình deploy trên Vercel (`vercel.json`).
- `scripts/`: Các script tiền xử lý dữ liệu và tạo tập benchmark/SFT (`preprocess_data.py`, `generate_dataset.py`, `build_sft_dataset.py`, `generate_multimodal_cases.py`).
- `tests/`: Bộ kiểm thử tự động (`pytest`).

> Lưu ý: Bộ dữ liệu (`data/`), notebook Colab (`notebooks/`) và tài liệu báo cáo (`docs/`) được quản lý riêng ngoài Git để giữ repository mã nguồn gọn nhẹ.

## Cài đặt & Chạy kiểm thử (Local)

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pytest tests/ -v
```

Cấu hình biến môi trường theo mẫu `.env.example` (tạo file `.env`, không commit lên Git).

## Chạy Inference Server trên Google Colab (GPU T4)

```bash
pip install -r requirements-colab.txt
```

Nếu sử dụng QLoRA adapter đã huấn luyện, đặt trọng số tại `models/qwen3_4b_timemanager_lora_best` hoặc thiết lập biến môi trường `TIMEMANAGER_LORA_PATH`. Khi không có adapter, hệ thống tự động dùng mô hình gốc `Qwen/Qwen3-4B-Instruct-2507`.

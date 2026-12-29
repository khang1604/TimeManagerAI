# TÀI LIỆU PHÂN CÔNG & HƯỚNG DẪN LÀM VIỆC NHÓM 3 THÀNH VIÊN — TimeManager AI

Tài liệu này giúp 3 thành viên làm việc độc lập nhưng khớp nối chuẩn xác qua các hợp đồng dữ liệu (*interface contracts*), đồng thời dùng chung bộ tài liệu chuẩn của dự án.

---

## 1. Bộ tài liệu nền tảng dùng chung cho cả 3 thành viên

1. **Đề cương tổng thể & RQ1–RQ6:** `docs/DE_CUONG_CHI_TIET.md`
2. **Bài báo cáo đồ án chuẩn cấu trúc giảng viên:** `docs/BAO_CAO_CHUYEN_NGHIEP.md`
3. **Chi tiết thuật toán & công thức:** `docs/CHI_TIET_THUAT_TOAN_AI.md`
4. **Kế hoạch kiểm thử prompt, Train QLoRA & Validation:** `docs/KE_HOACH_TRAIN_VA_VALIDATION.md`
5. **Tổng hợp kiểm thử & Câu hỏi vấn đáp:** `docs/BAO_CAO_KIEM_THU_VA_VAN_DAP.md`

### Lệnh thiết lập môi trường chung (Windows PowerShell)
```powershell
git clone https://github.com/khang1604/TimeManagerAI.git
cd TimeManagerAI
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest tests/ -v
```

---

## 2. Hợp đồng dữ liệu giữa 3 thành viên (Interface Contracts)

Để 3 phần ghép lại chạy trơn tru mà không giẫm chân nhau, mọi giao tiếp giữa các tầng đều đi qua `ScheduleEvent` (`src/perception/schemas.py`):
- **Thành viên 1 (Nhận thức & Web)** xuất ra `list[ScheduleEvent]` (chuẩn JSON/Pydantic có `event_id`, `title`, `event_type`, `start_at`, `end_at`, `difficulty`, `location_id`, `is_fixed`, `status`).
- **Thành viên 2 (Đồ thị, Tri thức, Tối ưu)** nhận `list[ScheduleEvent]` $\rightarrow$ trả về `ConflictEdge`, `RuleViolation` (`R01–R07`), `SolverResult` & `proposed_events`.
- **Thành viên 3 (Dữ liệu & Học máy)** nhận `list[ScheduleEvent]` $\rightarrow$ trích `20` đặc trưng tuần (`extract_weekly_features`) $\rightarrow$ trả về `OverloadPrediction` (`risk_level` `0/1/2` + `top_shap_factors`).

---

## 3. Phần việc chi tiết của từng thành viên

### Thành viên 1 (Bạn — 34%): Tầng Nhận thức (NLU/OCR) & Hệ thống Web/DB
- **Mã nguồn phụ trách:**
  - `src/perception/schemas.py` — Schema Pydantic `ScheduleEvent`, `WorkShiftCandidate`, `VisionParseResult`.
  - `src/perception/text_parser.py` — `QwenTextBackend`, `_expand_compact_items`, `RuleFallbackTextBackend` (cho unit test offline).
  - `src/perception/vision_parser.py` — `OcrQwenAdapter` (`EasyOCR` + `Qwen3-4B`), `VlmQwenAdapter` (`Qwen2.5-VL-3B`).
  - `src/api/server.py` — FastAPI (`/health`, `/api/analyze-text`, `/api/analyze-image`, `/api/confirm`), Intent Guardrail (`_is_out_of_scope_query`), `_build_dynamic_candidates`.
  - `public/index.html`, `api/schedule.js`, `src/database/repository.py`, `notebooks/colab_t4_serve.ipynb` — Giao diện Vercel, Neon Postgres, Colab T4 Ngrok.
- **Script kiểm thử & Thực nghiệm cần nắm:**
  - `.\.venv\Scripts\python.exe -m pytest tests/test_perception_schemas.py tests/test_perception_parsers.py tests/test_multimodal_gen.py -v`
  - `.\.venv\Scripts\python.exe -m experiments.prompt_eval --mode offline` (và `--mode live` khi bật Colab)
  - `.\.venv\Scripts\python.exe -m experiments.vision_benchmark` (RQ6 trên `data/benchmarks/multimodal_cases/`)
- **Trọng tâm bảo vệ khi vấn đáp:**
  1. Tại sao tách LLM (`Qwen3-4B`) chỉ làm NLU/NLG mà không cho tự tính giờ/xếp lịch? *(Tránh ảo giác số học, đảm bảo kiểm soát đầu ra qua Pydantic).*
  2. Kiến trúc Adapter của `vision_parser` (`EasyOCR + Qwen3-4B` vs `Qwen2.5-VL-3B`) tiết kiệm VRAM T4 (`~5.86 GB / 15.36 GB`) như thế nào?
  3. Cơ chế chống lệch trọng tâm (`_is_out_of_scope_query`, `_clean_chat_reply`) và quy trình thu thập lỗi `prompt_eval.py` $\rightarrow$ train QLoRA SFT.

---

### Thành viên 2 (33%): Tầng Đồ thị, Suy diễn Tri thức & Tối ưu hóa Lịch
- **Mã nguồn phụ trách:**
  - `src/graph/conflict_graph.py`, `src/graph/greedy_coloring.py` — Đồ thị $G=(V, E_h \cup E_s)$, `estimate_travel_minutes()`, tô màu tự nhiên vs Welsh-Powell.
  - `src/knowledge/semantic_network.py`, `src/knowledge/knowledge_base.py`, `src/knowledge/forward_chaining.py`, `src/knowledge/rules.json` — Mạng ngữ nghĩa và 7 luật `R01–R07`.
  - `src/optimization/greedy.py`, `src/optimization/hill_climbing.py`, `src/optimization/cp_sat_solver.py` — So sánh 3 bộ giải tối ưu.
- **Script kiểm thử & Thực nghiệm cần nắm:**
  - `.\.venv\Scripts\python.exe -m pytest tests/test_graph.py tests/test_knowledge.py tests/test_optimization.py -v`
  - `.\.venv\Scripts\python.exe -m experiments.graph_benchmark` (RQ1: `18` đỉnh, `126` cạnh, `12` màu)
  - `.\.venv\Scripts\python.exe -m experiments.solver_benchmark` (RQ3: `50` kịch bản `15 tuning / 35 test`)
- **Trọng tâm bảo vệ khi vấn đáp:**
  1. Giải thích kịch bản `11:30` (`TC02`): không trùng giờ nửa mở nhưng vi phạm `R03` (thiếu di chuyển `20p`) và `R02/R04` (thiếu nghỉ sau môn nặng `60p`).
  2. Vì sao `CP-SAT` giảm `53.7%` chi phí phạt so với `Greedy` và `41.5%` so với `Hill Climbing`?
  3. Cách `estimate_travel_minutes()` xử lý phòng cùng tòa nhà (`E1-08.16` $\leftrightarrow$ `E1-08.14` = `0p`) và hướng mở rộng tích hợp Google Maps API.

---

### Thành viên 3 (33%): Dữ liệu, Học máy Dự báo Quá tải & Giải thích XAI
- **Mã nguồn phụ trách:**
  - `scripts/generate_dataset.py`, `scripts/preprocess_data.py` — Sinh `3.000` mẫu tuần (`200` SV $\times$ `15` tuần) và chia tập chống *data leakage*.
  - `src/machine_learning/features.py` — Trích xuất `20` đặc trưng tuần (gồm tích lũy trượt 3/7 ngày).
  - `src/machine_learning/naive_bayes.py`, `src/machine_learning/kmeans.py` — Tự cài đặt bằng NumPy.
  - `src/machine_learning/xgboost_model.py`, `src/machine_learning/train.py`, `src/machine_learning/explain.py` — `XGBoost` + ngưỡng `P(2) >= 0.30` + `SHAP TreeExplainer`.
  - `src/agent/controller.py` — Điều phối toàn bộ pipeline & tích hợp dự báo Trước/Sau.
- **Script kiểm thử & Thực nghiệm cần nắm:**
  - `.\.venv\Scripts\python.exe -m pytest tests/test_data_pipeline.py tests/test_ml.py tests/test_end_to_end.py -v`
  - `.\.venv\Scripts\python.exe -m experiments.ml_benchmark` (RQ4: 5 mô hình trên `test.csv`)
  - `.\.venv\Scripts\python.exe -m experiments.ablation_study` (RQ5: `EXP01–EXP05`)
- **Trọng tâm bảo vệ khi vấn đáp:**
  1. Cách chống rò rỉ dữ liệu (`Group Split theo student_id 70/15/15` + `Time Split` + `KMeansScaler` chỉ fit trên `Train`).
  2. Vì sao tinh chỉnh ngưỡng `P(2) >= 0.30` trên `Validation` để đạt `Recall lớp Cao = 87.70%`, `Macro F1 = 81.87%` và `0` lỗi chéo cực (`0 <-> 2`)?
  3. Ý nghĩa của `SHAP TreeExplainer` (lượng hóa đóng góp dự báo cục bộ, không phải chứng minh nhân quả y khoa).

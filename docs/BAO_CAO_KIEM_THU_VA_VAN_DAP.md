# BÁO CÁO KIỂM THỬ TOÀN DIỆN & CHUẨN BỊ VẤN ĐÁP — TimeManager AI (Nhóm 2)

> **Ngày cập nhật:** 13/12/2026 | **Môi trường:** Local CPU (`pytest 30/30 passed`) + Google Colab Tesla T4 (`Qwen/Qwen3-4B-Instruct-2507` qua Ngrok) + Vercel (`https://timemanagerai.vercel.app/`) + Neon Postgres.

---

## 1. Tổng quan Kiểm thử Hệ thống & Trạng thái Chức năng

| Thành phần | Trạng thái | Ghi chú kiểm chứng |
|---|---|---|
| **Unit & Integration Tests (`pytest`)** | **30/30 PASS** | Chạy offline CPU (`5.56s`), bao gồm `schemas`, `text_parser`, `vision_parser` Adapter, `data_pipeline`, `multimodal_gen`, `graph`, `TC01`–`TC08`, `CP-SAT`, `NB/K-Means/XGBoost+SHAP`, End-to-End `11:30`. |
| **Colab T4 (`Qwen3-4B-Instruct-2507`)** | **ĐÃ CHẠY THẬT** | Chiếm `5.857 MiB / 15.360 MiB` VRAM ở 4-bit FP16, trích xuất JSON nhiều ngày, hỏi đáp ngữ cảnh nhiều lượt, có sanitizer sửa lỗi token `+07:XX` và khử trùng `event_id`. |
| **Web Chat Demo (`https://timemanagerai.vercel.app/`)** | **LIVE & VERIFIED** | Giao diện production sạch sẽ (không còn script fallback giả lập), kết nối trực tiếp FastAPI Colab qua Ngrok (`debatable-jawline-undivided.ngrok-free.dev`) và Neon Postgres (`/api/schedule`). |
| **Browser End-to-End Test (13/12/2026)** | **PASS 100%** | Kiểm thử tự động trên `https://timemanagerai.vercel.app/`: HTTP 200, 0 lỗi console, phân tích kịch bản `11:30` tạo bảng 4 cột Trước/Đề xuất, biểu đồ SHAP 3 yếu tố, hỏi đáp nối tiếp, và lưu/tải lại từ Neon Postgres thành công. |

---

## 2. Kết quả Thực nghiệm theo 6 Câu hỏi Nghiên cứu (RQ1–RQ6)

### RQ1 — Đồ thị xung đột & Tô màu (`data/processed/graph_benchmark.json`)
- Đồ thị 18 đỉnh, 126 cạnh (cạnh cứng: chồng lấn $\max(s_i, s_j) < \min(e_i, e_j)$ hoặc thiếu di chuyển; cạnh mềm: thiếu đệm nghỉ $45$–$60$ phút).
- Cả **Greedy tự nhiên** (`0.072 ms`) và **Greedy bậc giảm dần / Welsh-Powell** (`0.069 ms`) đều cho tô màu hợp lệ với `12` màu.

### RQ2 — Suy diễn tri thức & 8 Test case bắt buộc (`TC01`–`TC08`)
- Forward Chaining lặp tới điểm cố định trên tập luật `R01`–`R07` (`src/knowledge/rules.json`) + Semantic Network (`src/knowledge/semantic_network.py`).
- **8/8 test cases bắt buộc (`tests/test_knowledge.py`) đều PASS:**
  - `TC01`: Trùng giờ học & làm $\rightarrow$ `HardConflict`, `RequireRescheduling`
  - `TC02` (Demo `11:30`): Tan `11:30`, làm `11:30` $\rightarrow$ `TravelConflict`, `ShortGapWarning`, `HighFatigueWarning`, `RequireRescheduling`
  - `TC03`: Môn nặng sát ca (đệm 40p) $\rightarrow$ `HighFatigueWarning`, `ShortGapWarning`
  - `TC04`: Đệm 10p < di chuyển 20p $\rightarrow$ `TravelConflict`
  - `TC05`: Đệm 90p (`13:00–17:00`) $\rightarrow$ Không cảnh báo xung đột
  - `TC06`: 6+ ngày liên tục & tải tuần cao $\rightarrow$ `AccumulatedLoadWarning`
  - `TC07`: Thiếu địa điểm $\rightarrow$ `MissingLocationClarification` (hỏi bổ sung, không tự đoán)
  - `TC08`: Ca qua nửa đêm (`22:00–02:00`) $\rightarrow$ `ValidOvernightShift`

### RQ3 — So sánh Solver trên 50 kịch bản (`data/processed/solver_benchmark.csv`)
| Tập | Solver | Số kịch bản | Feasible Rate | Avg Objective (thấp hơn tốt hơn) | Avg Time (ms) |
|---|---|---:|---:|---:|---:|
| `tuning` | `cp_sat` | 15 | **1.000** | **35.333** | 55.473 |
| `tuning` | `greedy` | 15 | 1.000 | 78.667 | 0.145 |
| `tuning` | `hill_climbing` | 15 | 0.933 | 106.667 | 35.885 |
| `test` | `cp_sat` | 35 | **0.943** | **99.143** | 49.051 |
| `test` | `hill_climbing` | 35 | 0.914 | 169.429 | 32.545 |
| `test` | `greedy` | 35 | 0.914 | 214.286 | 0.129 |

- **Kết luận RQ3:** CP-SAT vượt trội rõ rệt về chất lượng nghiệm (objective trung bình trên tập `test` thấp hơn **2.16×** so với Greedy và **1.71×** so với Hill Climbing) trong thời gian chỉ `~49 ms`.

### RQ4 — So sánh 5 mô hình Học máy (`data/processed/ml_benchmark.csv`, `n = 450` trên `test.csv`)
| Mô hình | Accuracy | Macro F1 | Recall lớp Cao (`2`) | Train Time (s) |
|---|---:|---:|---:|---:|
| **XGBoost (Threshold `P(2)>=0.30`)** | 0.8133 | **0.8187** | **0.8770** | 0.406 |
| LogisticRegression | **0.8222** | 0.8259 | 0.8197 | 0.032 |
| RandomForest | 0.7956 | 0.8027 | 0.7787 | 0.328 |
| DecisionTree | 0.7756 | 0.7827 | 0.7377 | 0.013 |
| NaiveBayesScratch (tự cài NumPy) | 0.7422 | 0.7498 | 0.7377 | 0.001 |

- **Có cần train thêm không?** **KHÔNG cần train lại LLM/VLM và không cần sinh lại dataset.** Trước khi tinh chỉnh ngưỡng, `XGBoost` có `Recall lớp Cao = 0.8197`; sau khi tinh chỉnh ngưỡng quyết định trên tập `validation` (`P(class 2) >= 0.30`), `XGBoost` đạt đồng thời **Macro F1 = `0.8187` ($\ge 0.80$)** và **Recall lớp Cao = `0.8770` ($\ge 0.85$)** — hoàn thành cả 2 chỉ tiêu đề cương!

### RQ5 — Ablation Study `EXP01`–`EXP05` (`data/processed/ablation_study.csv`)
| Thí nghiệm | Số features | Accuracy | Macro F1 | Recall lớp Cao (`2`) |
|---|---:|---:|---:|---:|
| `EXP01_Hours` | 3 | 0.7267 | 0.7316 | 0.6311 |
| `EXP02_Difficulty` | 5 | 0.7311 | 0.7370 | 0.6557 |
| `EXP03_RestTravel` | 14 | 0.8111 | 0.8165 | 0.8115 |
| `EXP04_Deadlines` | 16 | 0.8089 | 0.8143 | 0.7951 |
| `EXP05_RollingTemporal` | 20 | **0.8222** | **0.8282** | **0.8197** |

- **Kết luận RQ5:** Bổ sung nhóm đặc trưng tích lũy trượt 3/7 ngày (`EXP05`) giúp tăng Macro F1 và Recall lớp Cao rõ rệt so với chỉ dùng giờ đơn thuần (`+0.097` Macro F1 so với `EXP01`).

### RQ6 — Multimodal `vision_parser` (Cần chạy nốt Cell 4 trên Colab)
- Đã sinh sẵn 20 ảnh bảng phân ca nhiều người + `ground_truth.json` trong `data/benchmarks/multimodal_cases/`.
- File kết quả `data/processed/vision_benchmark.json` **chưa có** vì Cell 4 trên Colab chưa được chạy — chỉ cần chạy Cell 4 (`!python -m experiments.vision_benchmark`) trên Colab T4 là có đủ số liệu RQ6.

---

## 3. Kịch bản Demo Trực tiếp Ngày mai (5 Bước)

1. **Khởi động backend GPU (trước giờ demo 3 phút):** Mở `notebooks/colab_t4_serve.ipynb` trên Google Colab (GPU T4) và chạy 1 lần để nạp `Qwen/Qwen3-4B-Instruct-2507` và mở tunnel Ngrok.
2. **Mở web demo:** Truy cập `https://timemanagerai.vercel.app/` (kiểm tra bảng *Lịch đã lưu* đồng bộ từ Neon Postgres).
3. **Demo kịch bản bắt buộc `11:30`:** Nhập tự nhiên *"Thứ 2 mình học AI từ 7 rưỡi đến 11 rưỡi ở Campus, rồi chạy qua Store_Q1 làm 11 rưỡi tới 3 rưỡi chiều"* $\rightarrow$ chỉ ra hệ thống tách sự kiện, phát hiện thiếu di chuyển/nghỉ (`R03`, `R02`/`R04`), đề xuất ca thay thế `13:00–17:00` qua CP-SAT và hiển thị biểu đồ SHAP.
4. **Demo hỏi đáp ngữ cảnh & đa phương thức:** Hỏi tiếp *"Vậy mình nên dời ca làm sang giờ nào cho hợp lý?"* hoặc tải tệp ảnh bảng ca / CSV qua nút **Đính kèm tệp**.
5. **Demo lưu trữ bền vững:** Bấm **Lưu lịch**, tải lại trang để chứng minh dữ liệu được lưu trong Neon Postgres và tự động đối chiếu khi nhập lịch mới.

---

## 4. Bộ Câu hỏi Vấn đáp Trọng tâm (Theo Đề cương 17 trang)

1. **Tại sao dùng Hybrid AI mà không giao hết cho LLM (Qwen3-4B) xếp lịch và dự báo quá tải?**
   - *Trả lời:* LLM giỏi trích xuất ngôn ngữ tự nhiên (NLU) và diễn giải tiếng Việt (NLG), nhưng dễ ảo giác số học và không đảm bảo ràng buộc cứng. Do đó LLM chỉ làm Tầng Nhận thức & Phản hồi; toàn bộ xung đột, suy diễn, tối ưu và dự báo do Graph Coloring, Forward Chaining, OR-Tools CP-SAT và XGBoost + SHAP đảm nhiệm để đảm bảo tính xác định và kiểm chứng được.
2. **Kịch bản bắt buộc `11:30`: Môn học `07:30–11:30` và ca làm `11:30–15:30` có trùng giờ không? Tại sao vẫn bị từ chối?**
   - *Trả lời:* Hai khoảng nửa mở `[07:30, 11:30)` và `[11:30, 15:30)` không giao nhau, nhưng khoảng đệm `0 phút` nhỏ hơn thời gian di chuyển `20 phút` (vi phạm ràng buộc cứng `R03 - TravelConflict`) và nhỏ hơn tổng đệm yêu cầu `80 phút` (`20p` di chuyển + `60p` nghỉ sau môn nặng, vi phạm `R04 - HighFatigueWarning`). Hệ thống chỉ đề xuất ca `13:00–17:00` (`90 phút` đệm) nếu có trong `available_shifts` và luôn hỏi xác nhận trước khi lưu.
3. **Làm sao chống rò rỉ dữ liệu (data leakage) khi chia tập ML?**
   - *Trả lời:* Dùng Group Split theo `student_id` (140 SV train / 30 SV val / 30 SV test — không sinh viên nào xuất hiện ở cả 2 tập), đồng thời chuẩn hóa (`KMeansScratch`) chỉ fit trên `train`, và không đưa biến tiềm ẩn $z, u$ vào tập đặc trưng của XGBoost.
4. **Tại sao ưu tiên Recall lớp Cao (`2`) hơn Accuracy thuần túy?**
   - *Trả lời:* Trong bài toán cảnh báo quá tải, bỏ sót sinh viên đang ở mức nguy cơ Cao (False Negative) nguy hiểm hơn cảnh báo nhầm nhẹ (False Positive). Tinh chỉnh ngưỡng `P(class 2) >= 0.30` trên tập `validation` giúp XGBoost đạt `Recall lớp Cao = 0.8770` trong khi vẫn giữ `Macro F1 = 0.8187`.
5. **SHAP có chứng minh quan hệ nhân quả không?**
   - *Trả lời:* Không. SHAP `TreeExplainer` chỉ lượng hóa mức đóng góp cục bộ của từng đặc trưng vào xác suất dự báo của mô hình cho từng sinh viên/tuần cụ thể, không phải chứng minh nhân quả y khoa.
6. **Tại sao tách riêng `vision_parser` qua Adapter thay vì dùng thẳng `Qwen3-4B` đọc ảnh?**
   - *Trả lời:* `Qwen/Qwen3-4B-Instruct-2507` là mô hình text-only. Kiến trúc Adapter cho phép mặc định dùng `EasyOCR` đọc bảng + `Qwen3-4B` chuẩn hóa JSON (tiết kiệm VRAM trên Colab T4, tổng `~5.86 GB`) và dễ dàng cắm thêm `VLM` (`Qwen2.5-VL-3B`) để benchmark RQ6.

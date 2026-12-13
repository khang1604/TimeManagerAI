# ĐỀ CƯƠNG CHI TIẾT — TimeManager AI (Nhóm 2)

> **Nguồn:** Bản đề cương 17 trang (Tháng 12/2026) — Đồ án môn Trí tuệ Nhân tạo.
> **Tên đề tài:** Xây dựng ứng dụng trợ lý cá nhân thông minh tự động xếp lịch học – ca làm việc và dự báo nguy cơ quá tải bằng thuật toán đồ thị, suy diễn tri thức, lập trình ràng buộc CP-SAT và học máy XGBoost.
> **Ghi chú môi trường thực tế (cập nhật 13/12/2026):** Chạy thực nghiệm & demo trên Google Colab (GPU T4, Ngrok domain cố định) với `Qwen/Qwen3-4B-Instruct-2507` (text-only, non-thinking) cho NLU/NLG tiếng Việt; tách riêng nhánh `vision_parser` qua kiến trúc Adapter (OCR bảng + Qwen3-4B mặc định, hỗ trợ VLM `Qwen2.5-VL-3B` cho RQ6); frontend Vercel kết nối Neon Postgres lưu lịch bền vững.

---

## I. Tổng quan đề tài

### 1. Kịch bản bắt buộc (Demo 11:30)
| Sự kiện | Thời gian | Nhận xét |
|---|---|---|
| Môn học nặng | `07:30–11:30` | Cố định |
| Ca làm ban đầu | `11:30–15:30` | Không trùng giờ; thiếu đệm |
| Ca thay thế | `13:00–17:00` | `90 phút` đệm, nếu ca khả dụng |

- Giả định: di chuyển `20 phút` + nghỉ sau môn nặng `60 phút` = cần `80 phút` đệm.
- Ca ban đầu không đáp ứng di chuyển (ràng buộc cứng) và nghỉ ngơi (ràng buộc mềm). Không được tự ý đổi ca nếu nơi làm việc chưa cung cấp ca thay thế.

### 2. Câu hỏi nghiên cứu (RQ1–RQ6)
- **RQ1:** Đồ thị biểu diễn xung đột lịch như thế nào?
- **RQ2:** Suy diễn tri thức phát hiện xung đột ngầm ra sao?
- **RQ3:** CP-SAT cải thiện lịch so với Greedy và Hill Climbing không?
- **RQ4:** XGBoost có vượt Baseline về dự báo không?
- **RQ5:** Đặc trưng tích lũy 3/7 ngày có cải thiện dự báo không?
- **RQ6:** VLM trích xuất đúng lịch của một người trong bảng nhiều người không?

### 3. Phạm vi
- Sinh viên vừa học vừa làm; 15 tuần học kỳ; đơn vị dự báo chính là **sinh viên-tuần**, bổ sung **sinh viên-ngày**.
- Đầu vào: text, ảnh, CSV; sự kiện học, làm, cá nhân; **3 mức nguy cơ (`0/1/2` — thấp/trung bình/cao)**.
- Không chẩn đoán bệnh, không tự thay đổi lịch tại doanh nghiệp, không huấn luyện LLM từ đầu.

---

## II. Cơ sở lý thuyết & Ánh xạ môn học

| Bài | Thuật toán | Vai trò |
|---|---|---|
| 1. Tổng quan AI | Hybrid AI Agent (PEAS) | Nhận thức, suy luận, quyết định |
| 2. Đồ thị | Greedy Graph Coloring | Biểu diễn và phân nhóm xung đột |
| 3. Tìm kiếm | Hill Climbing, CP-SAT | Tìm kiếm và tối ưu lịch |
| 4. Tri thức | Horn, Forward Chaining, Semantic Network | Giải thích xung đột ngữ cảnh |
| 5. Học máy | Naive Bayes (tự cài), K-means (tự cài), XGBoost + SHAP | Phân cụm và dự báo |

### Chi tiết thuật toán
1. **Đồ thị xung đột:** $G = (V, E)$, $E = E_h \cup E_s$ (cạnh cứng & mềm). Hai khoảng nửa mở trùng nhau khi $\max(s_i, s_j) < \min(e_i, e_j)$. Cạnh còn biểu diễn thiếu di chuyển hoặc nghỉ. So sánh Greedy Coloring **thứ tự tự nhiên** và **thứ tự bậc giảm dần**.
2. **Hill Climbing:** Trạng thái là tập ca được chọn cùng lịch học cố định. Lân cận: đổi ca, đổi ngày, thay ca bằng ca khả dụng. Hàm đánh giá $F(S) = w_1 P_h + w_2 C_s + w_3 P_f + w_4 P_c$ (có random restart).
3. **CP-SAT:** Biến nhị phân $x(i, s) \in \{0, 1\}$.
   - Ràng buộc cứng: lịch học/thi cố định, không chồng lấn, đủ di chuyển, ca khả dụng, đủ số ca/giờ làm theo yêu cầu.
   - Ràng buộc mềm: thiếu nghỉ, môn nặng sát ca, ngày kéo dài, ca muộn, tải ngày cao, thay đổi lịch ưu tiên.
   - Hàm mục tiêu: $\min Z = \alpha P_{\text{gap}} + \beta P_{\text{load}} + \gamma P_{\text{change}} + \delta P_{\text{late}}$.
   - Trạng thái trả về: `OPTIMAL`, `FEASIBLE`, `INFEASIBLE`, `UNKNOWN`.
4. **Suy diễn tri thức (Forward Chaining + Semantic Network):**
   - `R01`: Chồng lấn $\rightarrow$ `HardConflict`
   - `R02`: Thiếu đệm nghỉ $\rightarrow$ `ShortGapWarning`
   - `R03`: Đệm dưới thời gian di chuyển $\rightarrow$ `TravelConflict`
   - `R04`: Môn nặng $\land$ làm liền sau $\land$ thiếu nghỉ $\rightarrow$ `HighFatigueWarning`
   - `R05`: Nhiều ngày liên tục $\land$ tải lớn $\rightarrow$ `AccumulatedLoadWarning`
   - `R06`: Xung đột cứng $\rightarrow$ `RequireRescheduling`
   - Mạng ngữ nghĩa: `Sinh viên → tham gia → Môn học (độ nặng, giờ tan, địa điểm)`, `Sinh viên → đăng ký → Ca làm (giờ bắt đầu, địa điểm)`, `hai địa điểm → thời gian di chuyển`.
5. **Học máy:**
   - **Gaussian Naive Bayes tự cài đặt:** $\arg\max_c [\log P(c) + \sum \log P(x_j \mid c)]$ với ổn định phương sai.
   - **K-means tự cài đặt:** tối thiểu hóa SSE, chuẩn hóa trên train, diễn giải cụm sau huấn luyện.
   - **XGBoost (3 lớp `0/1/2`):** Đối chứng với Naive Bayes, Logistic Regression, Decision Tree, Random Forest. Giải thích toàn cục bằng Feature Importance, cục bộ bằng SHAP `TreeExplainer`.

---

## III. Mô hình dữ liệu sự kiện & Cấu trúc mã nguồn

### Mô hình dữ liệu sự kiện
`event_id`, `student_id`, `title`, `event_type` (`study` | `work` | `personal`), `start_at` (ISO-8601 có timezone, vd `2026-12-07T07:30:00+07:00`), `end_at`, `difficulty` (`1–5`, không suy đoán nếu thiếu), `location_id`, `is_fixed`, `priority` (`1` cao nhất), `source`, `status` (`confirmed` | `draft`).

### Cấu trúc mã nguồn dự kiến
- `public/index.html`, `api/schedule.js`, `src/api/server.py`, `requirements.txt`, `package.json`, `vercel.json`, `README.md`, `.env.example`
- `src/agent/controller.py`
- `src/perception/`: `vision_parser.py`, `text_parser.py`, `schemas.py`
- `src/graph/`: `conflict_graph.py`, `greedy_coloring.py`
- `src/knowledge/`: `semantic_network.py`, `knowledge_base.py`, `forward_chaining.py`, `rules.json`
- `src/optimization/`: `greedy.py`, `hill_climbing.py`, `cp_sat_solver.py`
- `src/machine_learning/`: `features.py`, `naive_bayes.py`, `kmeans.py`, `xgboost_model.py`, `train.py`, `explain.py`
- `src/database/repository.py` (SQLite / Neon Postgres)
- `scripts/`: `generate_dataset.py`, `preprocess_data.py`, `generate_multimodal_cases.py`
- `experiments/`: `graph_benchmark.py`, `solver_benchmark.py`, `ml_benchmark.py`, `ablation_study.py`, `vision_benchmark.py`

---

## IV. Dataset, Feature Engineering & Thực nghiệm

### Feature Engineering (20 đặc trưng tuần)
`study_hours_week`, `work_hours_week`, `total_active_hours`, `heavy_study_ratio`, `heavy_course_count`, `short_gap_count`, `min_gap_minutes`, `rest_deficit_minutes`, `travel_minutes_week`, `late_shift_count` (sau 21h), `long_day_count`, `max_daily_hours`, `consecutive_active_days`, `rest_days`, `deadline_count`, `deadlines_next_48h`, `rolling_3d_hours`, `rolling_7d_hours`, `prev_week_hours`, `weekly_load_change`.

- Công thức đệm: $r = g - T_{\text{move}}$, $D = \max(0, B - r)$ ($B \in [45, 60]$ phút).
- Chia tập: Group Split theo `student_id`: 140 SV train (`2.100` mẫu tuần) / 30 SV val (`450`) / 30 SV test (`450`). Kèm thí nghiệm chia thời gian: tuần 1–10 train, 11–12 val, 13–15 test.

### Thực nghiệm bắt buộc
- **8 Test case suy diễn (`TC01`–`TC08`):** Trùng giờ, tan 11:30 làm 11:30, môn nặng & ca sát giờ, thiếu di chuyển, đủ nghỉ & di chuyển, hoạt động nhiều ngày liên tục, thiếu địa điểm (yêu cầu bổ sung), ca qua nửa đêm. Tối thiểu 30 kịch bản suy diễn độc lập.
- **Tối ưu hóa:** 50 kịch bản (`15` tuning, `35` test độc lập) so sánh Greedy, Hill Climbing, CP-SAT.
- **Ablation Study:** `EXP01` (giờ học & làm) → `EXP02` (+ độ nặng) → `EXP03` (+ đệm/di chuyển) → `EXP04` (+ deadline) → `EXP05` (+ đặc trưng thời gian trượt 3/7 ngày).
- **Multimodal (RQ6):** ~50 ảnh bảng ca nhiều người (tên trùng, ô gộp, ký hiệu ca, ảnh mờ, nhiều tuần).
- **Mục tiêu tham khảo (không cam kết cứng):** Macro F1 $\ge 0.80$, Recall lớp Cao $\ge 0.85$.

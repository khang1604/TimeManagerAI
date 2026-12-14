# CHI TIẾT CÁC THUẬT TOÁN & MÔ HÌNH AI — TimeManager AI

Tài liệu này tổng hợp chi tiết kỹ thuật các thuật toán và mô hình Trí tuệ Nhân tạo được cài đặt trong dự án **TimeManager AI** (kiến trúc **Hybrid AI** 5 tầng), phục vụ đối chiếu mã nguồn và trả lời vấn đáp.

---

## 1. Tầng Nhận thức Ngôn ngữ & Hình ảnh (`src/perception/`)

### 1.1. Nhận thức văn bản NLU & Giao tiếp NLG (`text_parser.py`)
- **Mô hình:** `Qwen/Qwen3-4B-Instruct-2507` (text-only, chế độ *non-thinking*), nạp lượng tử hóa **4-bit FP16** trên Google Colab GPU Tesla T4 (chiếm `5.857 MiB / 15.360 MiB` VRAM).
- **Cơ chế NLU (`parse_schedule_text`):**
  - LLM chỉ đảm nhận việc trích xuất câu tiếng Việt tự nhiên sang mảng JSON gọn gồm các khóa: `title`, `type` (`'study' | 'work'`), `days` (mảng thứ trong tuần `2..7`, Chủ nhật `= 8`), `start` (`HH:MM`), `end` (`HH:MM`), `diff` (`1–5` hoặc `null`), `loc`, `fixed`.
  - Hàm `_expand_compact_items()` mở rộng JSON gọn thành danh sách đối tượng `ScheduleEvent` chuẩn múi giờ `+07:00`, áp dụng quy ước mặc định cho từ khóa mơ hồ (`"sáng"` $\rightarrow$ `07:30`, `"chiều"` $\rightarrow$ `13:00`, `"tối"` $\rightarrow$ `18:00`) và kiểm tra ràng buộc chặt bằng **Pydantic** (`end_at > start_at`).
- **Cơ chế NLG & Hỏi đáp (`generate_text`):**
  - Khi người dùng đặt câu hỏi tư vấn (*"có nên làm ca tối ko"*, *"ổn không?"*) hoặc nhập thiếu khung giờ, `Qwen3-4B` dựa trực tiếp vào kết quả định lượng từ CP-SAT, Forward Chaining và XGBoost để trả lời bằng tiếng Việt tự nhiên, không tự bịa giờ giấc và không vượt ngoài phạm vi xếp lịch – quá tải.

### 1.2. Nhận thức hình ảnh bảng phân ca (`vision_parser.py`)
- **Kiến trúc Adapter:** Tách riêng nhánh đọc ảnh để linh hoạt hoán đổi backend:
  - **Mặc định khi chạy demo:** `EasyOCR` đọc văn bản và cấu trúc bảng phân ca nhiều người $\rightarrow$ chuyển qua `Qwen3-4B` chuẩn hóa thành JSON lịch riêng của một cá nhân mục tiêu (giúp tiết kiệm VRAM trên T4).
  - **Nhánh đối chứng nghiên cứu (RQ6):** Hỗ trợ cắm trực tiếp VLM `Qwen/Qwen2.5-VL-3B-Instruct`.

---

## 2. Đồ thị Xung đột & Tô màu (`src/graph/`)

- **Biểu diễn đồ thị (`conflict_graph.py`):**
  - Mô hình hóa tập sự kiện thành đồ thị vô hướng $G = (V, E)$, trong đó mỗi đỉnh $v_i \in V$ là một sự kiện.
  - **Cạnh cứng ($E_h$):** Nối hai sự kiện trùng khoảng thời gian nửa mở khi $\max(s_i, s_j) < \min(e_i, e_j)$, hoặc khoảng đệm $g = s_j - e_i < T_{\text{move}}$.
  - **Cạnh mềm ($E_s$):** Nối hai sự kiện khi khoảng nghỉ hiệu dụng $r = g - T_{\text{move}} < B$ (với $B = 45$ phút cho buổi thường và $B = 60$ phút sau môn học nặng).
- **Thuật toán tô màu (`greedy_coloring.py`):**
  - Cài đặt **Greedy Graph Coloring** và đối chứng 2 chiến lược thứ tự duyệt đỉnh:
    - **Thứ tự tự nhiên:** `0.072 ms` $\rightarrow$ `12` màu hợp lệ.
    - **Thứ tự bậc giảm dần (Welsh-Powell):** `0.069 ms` $\rightarrow$ `12` màu hợp lệ (trên đồ thị chuẩn `18` đỉnh, `126` cạnh).

---

## 3. Mạng Ngữ nghĩa & Suy diễn tiến (`src/knowledge/`)

- **Mạng ngữ nghĩa (`semantic_network.py`):**
  - Biểu diễn tri thức ngữ cảnh dưới dạng các mối quan hệ:
    - `Sinh viên → tham gia → Môn học (độ nặng, giờ tan, địa điểm)`
    - `Sinh viên → đăng ký → Ca làm (giờ bắt đầu, địa điểm)`
    - `Hai địa điểm → thời gian di chuyển` ($20$ phút nếu khác địa điểm, $0$ phút nếu cùng địa điểm).
- **Động cơ Suy diễn tiến (`forward_chaining.py`, `rules.json`):**
  - Chạy thuật toán **Forward Chaining** lặp tới điểm cố định (*fixed-point*) trên 7 luật Horn `R01–R07`:
    - `R01`: Trùng giờ $\rightarrow$ `HardConflict`
    - `R02`: Đệm hiệu dụng nhỏ hơn ngưỡng nghỉ ($r < B$) $\rightarrow$ `ShortGapWarning`
    - `R03`: Đệm nhỏ hơn thời gian di chuyển ($g < T_{\text{move}}$) $\rightarrow$ `TravelConflict`
    - `R04`: Môn nặng ($\text{difficulty} \ge 4$) $\land$ làm liền sau $\land$ thiếu nghỉ $\rightarrow$ `HighFatigueWarning`
    - `R05`: Hoạt động nhiều ngày liên tục / tổng giờ ngày cao $\rightarrow$ `AccumulatedLoadWarning`
    - `R06`: Tồn tại `R01` hoặc `R03` $\rightarrow$ `RequireRescheduling`
    - `R07`: Thiếu địa điểm $\rightarrow$ `MissingLocationClarification` (hỏi bổ sung, tuyệt đối không tự suy đoán).
  - **Kiểm chứng (RQ2):** Đạt **8/8 kịch bản bắt buộc (`TC01`–`TC08`)**.

---

## 4. Tìm kiếm & Tối ưu hóa Lịch trình (`src/optimization/`)

So sánh 3 phương pháp trên `50` kịch bản xung đột (`15` tuning, `35` test độc lập):

1. **Greedy Heuristic (`greedy.py`):**
   - Chọn ca nhanh theo thứ tự ưu tiên cục bộ (`0.13 ms`), nhưng chi phí phạt trung bình trên tập test cao (`214.29`, `Feasible = 91.4%`).
2. **Hill Climbing với Random Restart (`hill_climbing.py`):**
   - Duyệt không gian lân cận (đổi ca, đổi ngày, thay bằng ca khả dụng) theo hàm đánh giá:
     $$F(S) = w_1 P_h + w_2 C_s + w_3 P_f + w_4 P_c$$
   - Kết quả trên tập test: `Feasible = 91.4%`, chi phí phạt TB `169.43`, thời gian `32.55 ms`.
3. **OR-Tools CP-SAT (`cp_sat_solver.py` — Bộ giải chính):**
   - Biến quyết định nhị phân $x(i, s) \in \{0, 1\}$.
   - **Ràng buộc cứng:** giữ nguyên lịch học/thi cố định, không chồng lấn giờ, đảm bảo đủ thời gian di chuyển $T_{\text{move}}$, chỉ chọn ca làm nằm trong danh sách khả dụng.
   - **Hàm mục tiêu mềm:**
     $$\min Z = \alpha P_{\text{gap}} + \beta P_{\text{load}} + \gamma P_{\text{change}} + \delta P_{\text{late}}$$
   - **Kết quả trên tập test (`n = 35`):** `Feasible = 94.3%`, chi phí phạt TB **`99.14`** trong `49.05 ms` — giảm **`53.7%`** chi phí phạt so với Greedy và **`41.5%`** so với Hill Climbing.

---

## 5. Học máy & Giải thích Cục bộ (`src/machine_learning/`)

Tất cả mô hình phân loại đều huấn luyện trên **20 đặc trưng theo tuần** và chia tập theo **Group Split theo `student_id`** (`Train 70% = 2.100`, `Val 15% = 450`, `Test 15% = 450`) để chống *data leakage*:

1. **Gaussian Naive Bayes tự cài đặt (`naive_bayes.py`):**
   - Cài đặt thuần NumPy theo công thức $\arg\max_c \left[\log P(c) + \sum_j \log P(x_j \mid c)\right]$ có ổn định phương sai.
   - Kết quả trên `test.csv`: `Accuracy = 74.22%`, `Macro F1 = 74.98%`, `Recall lớp Cao = 73.77%` (`0.001s`).
2. **K-Means tự cài đặt (`kmeans.py`):**
   - Cài đặt thuần NumPy tối thiểu hóa tổng bình phương khoảng cách (SSE); bộ chuẩn hóa chỉ *fit* trên tập `Train`, dùng để phân cụm hành vi tuần và diễn giải cụm.
3. **XGBoost + SHAP (`xgboost_model.py`, `explain.py` — Mô hình chính):**
   - Cấu hình `XGBClassifier`: `n_estimators=180`, `max_depth=4`, `learning_rate=0.06`, `subsample=0.85`, `colsample_bytree=0.85`, `objective="multi:softprob"`, `num_class=3`.
   - **Tinh chỉnh ngưỡng trên `Validation`:** Áp dụng ngưỡng `P(class 2) >= 0.30` để ưu tiên không bỏ sót sinh viên quá tải nặng.
   - **Kết quả trên `test.csv` (`n = 450`):**
     - `Accuracy = 81.33%`, **`Macro F1 = 81.87%`** ($\ge 80\%$), **`Recall lớp Cao = 87.70%`** ($\ge 85\%$).
     - Ma trận nhầm lẫn: `[[126, 34, 0], [14, 133, 21], [0, 15, 107]]` — **0** lỗi nhầm lẫn chéo cực giữa lớp Thấp (`0`) và lớp Cao (`2`).
     - Vượt trội về Recall lớp Cao so với `LogisticRegression` (`81.97%`, **+5.73 điểm %**), `RandomForest` (`77.87%`, **+9.83 điểm %**), `DecisionTree` (`73.77%`, **+13.93 điểm %**) và `NaiveBayesScratch` (`73.77%`, **+13.93 điểm %**).
   - **Giải thích cục bộ (`SHAP TreeExplainer`):** Lượng hóa đóng góp của từng đặc trưng cho từng dự báo cụ thể và trích Top-3 yếu tố ảnh hưởng cao nhất (ví dụ: thời gian nghỉ bị thiếu, tổng giờ học và làm, khối lượng tích lũy 3 ngày).

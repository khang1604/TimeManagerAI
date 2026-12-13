# BÁO CÁO ĐỒ ÁN MÔN TRÍ TUỆ NHÂN TẠO — TimeManager AI

> **Định hướng trình bày:** Chuẩn cấu trúc báo cáo giữa kỳ / đồ án **9 phút** (9 Slide), tập trung vào kiến trúc, dữ liệu, lưu đồ giải thuật và đánh giá thực nghiệm (không đi sâu vào chi tiết mã nguồn).

---

## Slide 1 — Tên đề tài & Nhóm thực hiện

- **Tên đề tài:** **TimeManager AI** — Xây dựng trợ lý cá nhân thông minh tự động xếp lịch học – ca làm việc và dự báo nguy cơ quá tải cho sinh viên bằng kiến trúc Hybrid AI.
- **Nhóm thực hiện:** Nhóm 2 — Đồ án môn Trí tuệ Nhân tạo.
- **Sản phẩm triển khai:**
  - Web Demo: `https://tmai-alpha.vercel.app/`
  - Backend AI: Google Colab Tesla T4 (`Qwen/Qwen3-4B-Instruct-2507`) + Neon Postgres.

---

## Slide 2 — Mục tiêu & Lý do chọn đề tài

### 1. Lý do thực tiễn
- Sinh viên vừa học vừa làm thường gặp **xung đột lịch ẩn**: hai sự kiện không trùng giờ tuyệt đối nhưng không đủ thời gian di chuyển hoặc nghỉ ngơi (ví dụ: tan học `11:30` ở Campus và làm ca `11:30` tại `Store_Q1`).
- Lịch học/làm kéo dài nhiều ngày liên tục dễ dẫn đến **quá tải tích lũy** mà sinh viên khó tự nhận biết sớm.

### 2. Lý do kỹ thuật
- Nếu dùng **LLM thuần** để tính giờ, xếp lịch và dự báo, mô hình dễ bị *ảo giác số học* và không đảm bảo ràng buộc cứng.
- Giải pháp **Hybrid AI**: LLM chỉ đảm nhận **NLU** (trích xuất lịch từ tiếng Việt/ảnh) và **NLG** (giải thích thân thiện); toàn bộ kiểm tra xung đột, suy diễn, tối ưu và dự báo do các thuật toán AI kinh điển & Học máy đảm nhiệm.

### 3. Mục tiêu đề tài
1. Trích xuất chuẩn xác sự kiện từ văn bản tiếng Việt, CSV và ảnh bảng phân ca.
2. Phát hiện 100% xung đột cứng/mềm và đề xuất lịch tối ưu bằng **Graph Coloring + Forward Chaining + OR-Tools CP-SAT**.
3. Dự báo **3 mức nguy cơ quá tải (`0`: Thấp, `1`: Trung bình, `2`: Cao)** bằng **XGBoost + SHAP**, hướng tới mục tiêu **Macro F1 $\ge 0.80$** và **Recall lớp Cao $\ge 0.85$**.

---

## Slide 3 — Pipeline mô hình tổng quan, Kiến trúc & Dataset

### 1. Kiến trúc Hybrid AI 5 tầng

```mermaid
flowchart LR
    U["Người dùng<br/>(Text / Ảnh / CSV)"] --> P["1. Tầng Nhận thức<br/>Qwen3-4B & EasyOCR<br/>Pydantic Schema"]
    P --> G["2. Đồ thị & Tri thức<br/>Graph Coloring<br/>Forward Chaining (R01–R07)"]
    G --> O["3. Tối ưu hóa<br/>OR-Tools CP-SAT<br/>(đối chứng Greedy, Hill Climbing)"]
    O --> M["4. Học máy & XAI<br/>XGBoost (3 lớp)<br/>SHAP TreeExplainer"]
    M --> R["5. Giao tiếp & Lưu trữ<br/>NLG Tiếng Việt<br/>Neon Postgres / SQLite"]
```

### 2. Ánh xạ thuật toán theo môn học
| Thành phần | Thuật toán sử dụng | Vai trò trong hệ thống |
|---|---|---|
| **Nhận thức** | `Qwen3-4B-Instruct-2507`, `EasyOCR` | Trích xuất sự kiện đa phương thức sang JSON chuẩn |
| **Biểu diễn** | Greedy Graph Coloring (Tự nhiên & Welsh-Powell) | Biểu diễn cạnh cứng/mềm và phân nhóm xung đột |
| **Suy diễn** | Mạng ngữ nghĩa + Forward Chaining (`R01–R07`) | Phát hiện thiếu di chuyển, thiếu nghỉ, quá tải tích lũy |
| **Tìm kiếm & Tối ưu** | Greedy, Hill Climbing, OR-Tools CP-SAT | Sắp xếp lại ca làm hợp lệ, giảm thiểu hình phạt |
| **Học máy** | Naive Bayes (tự cài), K-Means (tự cài), XGBoost + SHAP | Phân cụm hành vi, dự báo quá tải & giải thích cục bộ |

### 3. Dataset & Tỉ lệ chia dữ liệu (Chống Data Leakage)
- **Dữ liệu sinh viên-tuần (20 đặc trưng, 200 sinh viên $\times$ 15 tuần = 3.000 mẫu):**
  - Chia theo **Group Split theo `student_id`** (không sinh viên nào xuất hiện ở cả 2 tập):
    - **Train (`70%`):** `2.100` mẫu (`140` SV) — Nhãn `0: 858 | 1: 714 | 2: 528`
    - **Validation (`15%`):** `450` mẫu (`30` SV) — Nhãn `0: 182 | 1: 168 | 2: 100`
    - **Test (`15%`):** `450` mẫu (`30` SV) — Nhãn `0: 160 | 1: 168 | 2: 122`
  - Bổ sung kiểm chứng **Time Split**: Tuần 1–10 Train (`2.000`), Tuần 11–12 Val (`400`), Tuần 13–15 Test (`600`).
- **Dữ liệu tối ưu hóa (RQ3):** `50` kịch bản xung đột (`15` Tuning, `35` Test độc lập).
- **Dữ liệu đa phương thức (RQ6):** `20` ảnh bảng phân ca nhiều người kèm `ground_truth.json`.

---

## Slide 4 — Lưu đồ giải thuật tổng quan

```mermaid
flowchart TD
    A["Bắt đầu: Nhận đầu vào<br/>(Văn bản / Ảnh / CSV)"] --> B{"Đầu vào là ảnh?"}
    B -- Có --> C["EasyOCR đọc bảng + Qwen3-4B<br/>trích xuất JSON"]
    B -- Không --> D["Qwen3-4B NLU trích xuất JSON<br/>theo Pydantic Schema"]
    C --> E["Gộp với lịch đã lưu<br/>trong Neon Postgres"]
    D --> E
    E --> F["Dựng Đồ thị xung đột &<br/>Suy diễn tiến (R01–R07)"]
    F --> G{"Có xung đột cần đổi ca<br/>& có ca thay thế?"}
    G -- Có --> H["Chạy OR-Tools CP-SAT<br/>tìm lịch tối ưu"]
    G -- Không --> I["Giữ nguyên lịch hợp lệ"]
    H --> J["Tính 20 đặc trưng tuần<br/>& dự báo XGBoost + SHAP"]
    I --> J
    J --> K["Qwen3-4B sinh giải thích<br/>tiếng Việt tự nhiên"]
    K --> L["Hiển thị bảng Trước/Sau + SHAP<br/>& chờ xác nhận lưu DB"]
```

---

## Slide 5 — Lưu đồ giải thuật chi tiết

### 1. Luồng Suy diễn tri thức & Tối ưu hóa lịch (Forward Chaining + CP-SAT)

```mermaid
flowchart TD
    S1["Tập sự kiện E + Lịch đã lưu"] --> S2["Xây dựng Mạng ngữ nghĩa<br/>(Môn học, Ca làm, Di chuyển)"]
    S2 --> S3["Forward Chaining lặp tới điểm cố định<br/>R01: Trùng giờ | R02: Thiếu nghỉ<br/>R03: Thiếu di chuyển | R04: Môn nặng sát ca<br/>R05: Quá tải tuần | R07: Thiếu địa điểm"]
    S3 --> S4{"Vi phạm cứng<br/>(R01 hoặc R03)?"}
    S4 -- Không --> S5["Trả về lịch + danh sách cảnh báo"]
    S4 -- Có --> S6["Khởi tạo biến CP-SAT x(i, s) ∈ {0, 1}<br/>Ràng buộc cứng: Không trùng, đủ T_move<br/>Hàm mục tiêu: min Z = αP_gap + βP_load + γP_change + δP_late"]
    S6 --> S7{"Trạng thái<br/>OPTIMAL / FEASIBLE?"}
    S7 -- Có --> S8["Cập nhật lịch đề xuất mới"]
    S7 -- Không --> S9["Báo không có ca thay thế hợp lệ (R06)"]
```

### 2. Luồng Dự báo quá tải & Giải thích SHAP

```mermaid
flowchart LR
    M1["Lịch tuần hoàn chỉnh"] --> M2["Trích xuất 20 đặc trưng<br/>(Giờ học/làm, Độ nặng,<br/>Đệm nghỉ, Trượt 3/7 ngày)"]
    M2 --> M3["XGBoost Classifier<br/>(3 lớp: 0 / 1 / 2)"]
    M3 --> M4{"Kiểm tra ngưỡng<br/>P(lớp 2) >= 0.30?"}
    M4 -- Có --> M5["Gán nhãn: Nguy cơ CAO (2)"]
    M4 -- Không --> M6["Gán nhãn theo argmax(P0, P1)"]
    M5 --> M7["SHAP TreeExplainer<br/>Trích Top-3 yếu tố ảnh hưởng"]
    M6 --> M7
```

---

## Slide 6 — Kết quả & Đánh giá

### 1. Biểu đồ cột so sánh các mô hình Học máy (`test.csv`, `n = 450`)

```mermaid
xychart-beta
    title "So sánh Macro F1 và Recall lớp Cao (%) giữa 5 mô hình"
    x-axis ["XGBoost (Tuned)", "LogisticReg", "RandomForest", "DecisionTree", "NaiveBayes"]
    y-axis "Tỉ lệ (%)" 60 --> 95
    bar [81.87, 82.59, 80.27, 78.27, 74.98]
    bar [87.70, 81.97, 77.87, 73.77, 73.77]
```
*(Cột 1: **Macro F1 (%)** — Cột 2: **Recall lớp Cao (%)**)*

### 2. Ma trận nhầm lẫn (Confusion Matrix — XGBoost với ngưỡng `P(2) >= 0.30`, `n = 450`)

| Thực tế \ Dự đoán | Lớp `0` (Thấp) | Lớp `1` (Trung bình) | Lớp `2` (Cao) | Tổng thực tế | Recall từng lớp |
|---|---:|---:|---:|---:|---:|
| **Lớp `0` (Thấp)** | **126** | 34 | 0 | 160 | `78.75%` |
| **Lớp `1` (Trung bình)** | 14 | **133** | 21 | 168 | `79.17%` |
| **Lớp `2` (Cao)** | **0** | 15 | **107** | 122 | **`87.70%`** |
| **Tổng dự đoán** | 140 | 182 | 128 | **450** | **Acc: `81.33%`** |

- **Nhận xét quan trọng:** Không có bất kỳ trường hợp nào nhầm lẫn chéo cực giữa `Thấp (0)` và `Cao (2)` (`0` ca), giúp hệ thống an toàn tuyệt đối khi cảnh báo sinh viên nguy cơ cao.

### 3. Bảng so sánh Phương pháp đề xuất vs. Phương pháp tham khảo / Baseline

#### A. Dự báo quá tải (RQ4, `n = 450`)
| Mô hình | Accuracy | Macro F1 | Recall lớp Cao (`2`) | Mức vượt trội của XGBoost ở Recall lớp Cao |
|---|---:|---:|---:|---|
| **XGBoost (Đề xuất, `P(2)>=0.30`)** | `81.33%` | `81.87%` | **`87.70%`** | **Mục tiêu chuẩn ($\ge 85\%$)** |
| Logistic Regression (Baseline tuyến tính) | `82.22%` | `82.59%` | `81.97%` | XGBoost cao hơn **+5.73 điểm %** (+7.0% tương đối) |
| Random Forest (Baseline cây tổ hợp) | `79.56%` | `80.27%` | `77.87%` | XGBoost cao hơn **+9.83 điểm %** (+12.6% tương đối) |
| Decision Tree (Baseline cây đơn) | `77.56%` | `78.27%` | `73.77%` | XGBoost cao hơn **+13.93 điểm %** (+18.9% tương đối) |
| Naive Bayes tự cài (Baseline xác suất) | `74.22%` | `74.98%` | `73.77%` | XGBoost cao hơn **+13.93 điểm %** (+18.9% tương đối) |

#### B. Đánh giá đóng góp đặc trưng — Ablation Study (RQ5, `n = 450`)
| Cấu hình đặc trưng | Số features | Macro F1 | Recall lớp Cao (`2`) | Cải thiện so với `EXP01` |
|---|---:|---:|---:|---|
| `EXP01_Hours` (Chỉ giờ học & làm) | 3 | `73.16%` | `63.11%` | Baseline |
| `EXP03_RestTravel` (+ Đệm nghỉ & Di chuyển) | 14 | `81.65%` | `81.15%` | +8.49 điểm % F1 / +18.04 điểm % Recall |
| **`EXP05_RollingTemporal` (Đề xuất, 20 features)** | **20** | **`82.82%`** | **`81.97%`** | **+9.66 điểm % F1 / +18.86 điểm % Recall** |

#### C. Tối ưu hóa lịch — So sánh Solver (RQ3, tập Test độc lập `n = 35` kịch bản)
| Thuật toán | Feasible Rate | Avg Objective (thấp hơn tốt hơn) | Avg Time (ms) | So sánh mức giảm hình phạt của CP-SAT |
|---|---:|---:|---:|---|
| **OR-Tools CP-SAT (Đề xuất)** | **`94.3%`** | **`99.14`** | `49.05 ms` | **Tốt nhất** |
| Hill Climbing (Local Search) | `91.4%` | `169.43` | `32.55 ms` | CP-SAT giảm **`41.5%`** chi phí phạt |
| Greedy Heuristic | `91.4%` | `214.29` | `0.13 ms` | CP-SAT giảm **`53.7%`** chi phí phạt |

- **Đồ thị xung đột (RQ1):** `18` đỉnh, `126` cạnh; cả Greedy tự nhiên (`0.072 ms`) và Greedy bậc giảm dần (`0.069 ms`) tô màu hợp lệ với `12` màu.
- **Suy diễn tri thức (RQ2):** Đạt **8/8 test cases bắt buộc (`TC01`–`TC08`)** và **30/30 unit/integration tests PASS**.

---

## Slide 7 — Nguồn tham khảo

1. **Dữ liệu tham khảo:**
   - *Student Lifestyle Dataset* (Kaggle) — phân phối giờ học, giờ làm và căng thẳng sinh viên.
   - *Open University Learning Analytics Dataset (OULAD)* — hành vi học tập và hạn nộp bài theo tuần.
2. **Mô hình & Thư viện nền tảng:**
   - `Qwen/Qwen3-4B-Instruct-2507` (Alibaba Qwen Team) & `Qwen/Qwen2.5-VL-3B-Instruct`.
   - *Google OR-Tools CP-SAT Solver* — Lập trình ràng buộc tuyến tính số nguyên.
   - *XGBoost* (Chen & Guestrin, 2016) & *SHAP TreeExplainer* (Lundberg et al., 2020).
   - *EasyOCR* — Trích xuất văn bản bảng phân ca tiếng Việt/Anh.
3. **Tài liệu học thuật:** Giáo trình & Đề cương môn Trí tuệ Nhân tạo (Đồ thị xung đột, Suy diễn tiến, Tìm kiếm cục bộ, Học máy có giám sát và không giám sát).

---

## Slide 8 — Kết luận

1. Xây dựng thành công hệ thống **Hybrid AI** kết hợp chặt chẽ giữa LLM hiện đại (`Qwen3-4B`) và các thuật toán AI cốt lõi (Graph Coloring, Forward Chaining, CP-SAT, XGBoost + SHAP), loại bỏ hoàn toàn tình trạng ảo giác số học khi xếp lịch.
2. Mô hình dự báo **XGBoost** (tinh chỉnh ngưỡng `P(2) >= 0.30`) đạt đồng thời **Macro F1 = `81.87%`** ($\ge 80\%$) và **Recall lớp Cao = `87.70%`** ($\ge 85\%$), không có lỗi nhầm chéo cực (`0 <-> 2`).
3. Bộ giải **CP-SAT** giảm **`53.7%`** chi phí phạt so với Greedy và **`41.5%`** so với Hill Climbing trong thời gian chỉ `~49 ms`.
4. Hệ thống đã triển khai thực tế trên **Vercel + Neon Postgres + Google Colab T4**, vượt qua **30/30 bài kiểm thử tự động** và kiểm thử đầu cuối trên trình duyệt.

---

## Slide 9 — Hạn chế & Hướng phát triển tương lai

### 1. Hạn chế hiện tại
- Bộ dữ liệu huấn luyện ML vẫn là dữ liệu tổng hợp mô phỏng theo phân phối tham khảo (OULAD & Student Lifestyle), chưa thu thập trực tiếp từ log sử dụng thật của sinh viên tại trường.
- Nhánh NLU/NLG dùng `Qwen3-4B` phụ thuộc GPU T4 (Google Colab), thời gian phản hồi phụ thuộc đường truyền tunnel.
- Chưa hoàn tất chạy thực nghiệm RQ6 trên đủ 50 ảnh chụp thực tế bị mờ/nghiêng góc ngoài thực địa.

### 2. Hướng phát triển tương lai
- **Đồng bộ hệ sinh thái:** Tích hợp đồng bộ 2 chiều với Google Calendar và hệ thống thời khóa biểu/LMS của trường.
- **Tối ưu triển khai:** Lượng tử hóa sâu hoặc chưng cất (distillation) mô hình ngôn ngữ nhỏ hơn để chạy ổn định trên server riêng không phụ thuộc Colab.
- **Mở rộng dữ liệu thực tế:** Thu thập phản hồi ẩn danh từ người dùng thật để tinh chỉnh cá nhân hóa ngưỡng mệt mỏi và trọng số CP-SAT theo từng sinh viên.

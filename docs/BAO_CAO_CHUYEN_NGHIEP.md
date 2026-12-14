# BÁO CÁO ĐỒ ÁN MÔN HỌC: TRÍ TUỆ NHÂN TẠO

**Đề tài:** Xây dựng ứng dụng trợ lý cá nhân thông minh tự động xếp lịch học – ca làm việc và dự báo nguy cơ quá tải bằng kiến trúc Hybrid AI (**TimeManager AI**)

**Nhóm thực hiện:** Nhóm 2  
**Hệ thống triển khai:** `https://timemanagerai.vercel.app/` (Frontend Vercel + Neon Postgres + Backend Google Colab GPU T4)

---

## Tóm tắt báo cáo

Bài báo cáo trình bày quá trình phân tích, thiết kế, cài đặt và đánh giá thực nghiệm hệ thống **TimeManager AI** — trợ lý cá nhân thông minh hỗ trợ sinh viên vừa học vừa làm quản lý thời khóa biểu, phát hiện xung đột lịch trình và cảnh báo sớm nguy cơ quá tải theo tuần. Thay vì giao toàn bộ bài toán suy luận và tính toán cho mô hình ngôn ngữ lớn (LLM) vốn dễ phát sinh ảo giác số học, hệ thống áp dụng kiến trúc **Hybrid AI** gồm 5 tầng: mô hình `Qwen/Qwen3-4B-Instruct-2507` kết hợp `EasyOCR` đảm nhận nhận thức đa phương thức và sinh lời giải thích tiếng Việt; các thuật toán **Graph Coloring**, **Forward Chaining** trên mạng ngữ nghĩa, và **OR-Tools CP-SAT** đảm nhận kiểm tra ràng buộc và tối ưu hóa lịch; mô hình **XGBoost** kết hợp **SHAP TreeExplainer** thực hiện phân loại 3 mức nguy cơ quá tải và giải thích cục bộ. Thực nghiệm trên tập kiểm thử độc lập (`n = 450` mẫu sinh viên-tuần) cho thấy mô hình đạt **Macro F1 = 81.87%** và **Recall lớp Cao = 87.70%**, vượt trội so với các mô hình cơ sở từ **+5.73** đến **+13.93 điểm phần trăm** về Recall lớp Cao; đồng thời bộ giải **CP-SAT** giảm **53.7%** chi phí phạt so với Greedy và **41.5%** so với Hill Climbing trên `35` kịch bản kiểm thử độc lập.

---

## 1. Lý do chọn đề tài và Mục tiêu nghiên cứu

### 1.1. Lý do chọn đề tài
Trong bối cảnh sinh viên đại học ngày càng phổ biến việc vừa học vừa làm bán thời gian, việc tự sắp xếp thủ công giữa lịch học cố định tại trường, các ca làm việc linh hoạt và thời gian di chuyển – nghỉ ngơi thường xuyên phát sinh những xung đột ngầm khó nhận biết. Một kịch bản điển hình là sinh viên kết thúc môn học nặng lúc `11:30` tại cơ sở đào tạo nhưng lại nhận ca làm bắt đầu ngay lúc `11:30` tại cửa hàng ở địa điểm khác. Dù hai khoảng thời gian nửa mở `[07:30, 11:30)` và `[11:30, 15:30)` không giao nhau về mặt toán học, lịch trình này vẫn bất khả thi do thiếu thời gian di chuyển (`20 phút`) và không đảm bảo thời gian phục hồi tối thiểu (`60 phút` sau môn học có độ khó cao). Bên cạnh đó, việc duy trì cường độ học và làm liên tục nhiều ngày liền dễ dẫn đến tình trạng quá tải tích lũy mà sinh viên chỉ nhận ra khi đã suy giảm sức khỏe hoặc kết quả học tập.

Về mặt kỹ thuật, xu hướng sử dụng các mô hình ngôn ngữ lớn (LLM) đơn lẻ để xử lý toàn bộ quy trình xếp lịch bộc lộ hai hạn chế lớn: khả năng tính toán số học và kiểm tra ràng buộc thời gian thiếu tính xác định (dễ ảo giác), đồng thời không thể giải thích định lượng mức độ đóng góp của từng yếu tố gây quá tải. Vì vậy, việc kết hợp năng lực hiểu ngôn ngữ tự nhiên của LLM với các thuật toán AI kinh điển (Đồ thị, Suy diễn tri thức, Lập trình ràng buộc, Học máy giải thích được) là hướng tiếp cận cần thiết để xây dựng một trợ lý thông minh vừa thân thiện khi giao tiếp, vừa chính xác và kiểm chứng được khi ra quyết định.

### 1.2. Mục tiêu và Phạm vi nghiên cứu
Đề tài tập trung giải quyết các mục tiêu cụ thể sau:
1. **Nhận thức đa phương thức:** Trích xuất chuẩn xác danh sách sự kiện từ văn bản tiếng Việt tự nhiên, tệp CSV và ảnh chụp bảng phân ca nhiều người theo chuẩn schema thống nhất.
2. **Phát hiện xung đột và Tối ưu lịch trình:** Biểu diễn xung đột cứng/mềm bằng đồ thị, áp dụng suy diễn tiến trên tập luật chuyên gia (`R01–R07`) để phát hiện xung đột ngầm, và sử dụng bộ giải CP-SAT đề xuất phương án đổi ca hợp lệ khi nơi làm việc có ca thay thế khả dụng.
3. **Dự báo và Giải thích nguy cơ quá tải:** Phân loại nguy cơ quá tải theo tuần thành 3 mức (`0` — Thấp, `1` — Trung bình, `2` — Cao) trên 20 đặc trưng hành vi, hướng tới ngưỡng đánh giá **Macro F1 $\ge 0.80$** và **Recall lớp Cao $\ge 0.85$**, đi kèm giải thích trực quan bằng SHAP.
4. **Phạm vi giới hạn:** Hệ thống đóng vai trò hỗ trợ ra quyết định và cảnh báo sớm cho sinh viên-tuần (15 tuần học kỳ); không chẩn đoán y khoa, không tự ý thay đổi lịch doanh nghiệp khi chưa có xác nhận và không huấn luyện lại LLM từ đầu.

---

## 2. Pipeline mô hình tổng quan, Kiến trúc và Dữ liệu

### 2.1. Kiến trúc hệ thống 5 tầng
Hệ thống **TimeManager AI** được thiết kế theo kiến trúc **Hybrid AI** phân tách rõ trách nhiệm giữa tầng nhận thức/giao tiếp và tầng tính toán xác định:

```mermaid
flowchart LR
    U["Đầu vào người dùng<br/>(Văn bản / Ảnh / CSV)"] --> P["Tầng 1: Nhận thức<br/>Qwen3-4B NLU & EasyOCR<br/>Chuẩn hóa Pydantic Schema"]
    P --> G["Tầng 2: Đồ thị & Tri thức<br/>Graph Coloring<br/>Forward Chaining (R01–R07)"]
    G --> O["Tầng 3: Tối ưu hóa<br/>OR-Tools CP-SAT<br/>(đối chứng Greedy, Hill Climbing)"]
    O --> M["Tầng 4: Học máy & XAI<br/>XGBoost (3 lớp)<br/>SHAP TreeExplainer"]
    M --> R["Tầng 5: Giao tiếp & Lưu trữ<br/>NLG Tiếng Việt (Qwen3-4B)<br/>Neon Postgres / SQLite"]
```

Bảng dưới đây ánh xạ các thành phần kỹ thuật của hệ thống với các nội dung lý thuyết cốt lõi trong môn Trí tuệ Nhân tạo:

| Thành phần kiến trúc | Thuật toán / Mô hình | Vai trò trong bài toán |
|---|---|---|
| **Tác tử điều phối** | Hybrid AI Agent (mô hình PEAS) | Điều phối tuần tự từ nhận thức, suy luận đến đề xuất và ghi nhớ |
| **Tầng Nhận thức** | `Qwen/Qwen3-4B-Instruct-2507`, `EasyOCR` | Trích xuất cấu trúc sự kiện đa phương thức sang JSON hợp lệ |
| **Tầng Đồ thị** | Greedy Graph Coloring (Tự nhiên & Welsh-Powell) | Biểu diễn cạnh xung đột cứng/mềm và phân nhóm sự kiện xung đột |
| **Tầng Tri thức** | Mạng ngữ nghĩa + Suy diễn tiến (Horn Clauses) | Suy luận xung đột di chuyển, thiếu nghỉ, quá tải tích lũy (`R01–R07`) |
| **Tầng Tìm kiếm & Tối ưu** | Greedy, Hill Climbing (Random Restart), OR-Tools CP-SAT | Chọn ca làm thay thế thỏa mãn ràng buộc cứng và tối thiểu hóa hình phạt |
| **Tầng Học máy** | Gaussian Naive Bayes (tự cài), K-Means (tự cài), XGBoost + SHAP | Phân cụm hành vi, dự báo 3 mức quá tải và giải thích yếu tố ảnh hưởng |

### 2.2. Dữ liệu và Tỉ lệ chia tập (Chống rò rỉ dữ liệu)
Để đảm bảo tính khách quan và tránh rò rỉ dữ liệu (*data leakage*) trong đánh giá mô hình Học máy, hệ thống sử dụng 3 bộ dữ liệu chuyên biệt:

1. **Bộ dữ liệu dự báo quá tải theo tuần (`3.000` mẫu từ `200` sinh viên $\times$ `15` tuần):**
   Dữ liệu được xây dựng dựa trên phân phối tham khảo từ *Student Lifestyle Dataset* và *OULAD*, trích xuất thành **20 đặc trưng theo tuần** (giờ học, giờ làm, tổng giờ hoạt động, tỷ trọng môn nặng, số khoảng nghỉ ngắn, thời gian đệm nhỏ nhất, tổng thiếu hụt nghỉ ngơi, thời gian di chuyển, số ca muộn sau 21h, số ngày liên tục, hạn nộp bài trong 48h, và các đặc trưng tích lũy trượt 3 ngày / 7 ngày).  
   Hệ thống áp dụng chiến lược **Group Split theo `student_id`** (đảm bảo không có sinh viên nào xuất hiện đồng thời ở hai tập) với tỉ lệ **70% / 15% / 15%**:
   - **Tập Huấn luyện (`Train` — 70%):** `2.100` mẫu (`140` sinh viên) — Phân bố nhãn `0: 858 | 1: 714 | 2: 528`.
   - **Tập Kiểm định (`Validation` — 15%):** `450` mẫu (`30` sinh viên) — Phân bố nhãn `0: 182 | 1: 168 | 2: 100`.
   - **Tập Kiểm thử (`Test` — 15%):** `450` mẫu (`30` sinh viên) — Phân bố nhãn `0: 160 | 1: 168 | 2: 122`.  
   Ngoài ra, bộ dữ liệu còn được kiểm chứng chéo theo **Time Split** (Tuần 1–10 Train: `2.000` mẫu; Tuần 11–12 Val: `400` mẫu; Tuần 13–15 Test: `600` mẫu), đồng thời bộ chuẩn hóa của `KMeansScratch` chỉ được khớp (*fit*) trên tập `Train`.

2. **Bộ kịch bản tối ưu hóa lịch (`50` kịch bản xung đột):** Chia thành `15` kịch bản tinh chỉnh tham số (*tuning*) và `35` kịch bản kiểm thử độc lập (*test*).
3. **Bộ kiểm thử đa phương thức (`20` ảnh bảng phân ca nhiều người):** Kèm tệp nhãn chuẩn `ground_truth.json` để đánh giá khả năng trích xuất đúng lịch của một cá nhân mục tiêu.

---

## 3. Lưu đồ giải thuật tổng quan

Luồng xử lý tổng thể của một phiên tương tác trên hệ thống diễn ra theo trình tự khép kín như sơ đồ dưới đây:

```mermaid
flowchart TD
    A["Bắt đầu: Nhận đầu vào<br/>(Văn bản tiếng Việt / Ảnh bảng ca / CSV)"] --> B{"Đầu vào là hình ảnh?"}
    B -- Có --> C["EasyOCR trích xuất văn bản bảng<br/>+ Qwen3-4B chuẩn hóa JSON"]
    B -- Không --> D["Qwen3-4B NLU trích xuất danh sách sự kiện<br/>và kiểm tra hợp lệ bằng Pydantic"]
    C --> E["Truy vấn lịch đã lưu trong Neon Postgres<br/>và hợp nhất thành lịch tổng thể"]
    D --> E
    E --> F["Dựng Đồ thị xung đột<br/>& Chạy Suy diễn tiến (R01–R07)"]
    F --> G{"Phát hiện xung đột cần đổi ca<br/>và có ca thay thế khả dụng?"}
    G -- Có --> H["Chạy bộ giải OR-Tools CP-SAT<br/>tìm phương án xếp lịch tối ưu"]
    G -- Không --> I["Giữ nguyên lịch hợp lệ hiện tại"]
    H --> J["Tính toán 20 đặc trưng tuần<br/>Dự báo XGBoost + Tính SHAP"]
    I --> J
    J --> K["Qwen3-4B tổng hợp kết quả định lượng<br/>sinh câu trả lời tiếng Việt tự nhiên"]
    K --> L["Hiển thị bảng Trước/Sau, cảnh báo, SHAP<br/>& Lưu Neon Postgres khi người dùng xác nhận"]
```

Khi người dùng gửi một câu hỏi nối tiếp (ví dụ: *"Vậy mình nên dời ca làm sang giờ nào?"*) thay vì nhập lịch mới, bộ điều phối giữ nguyên ngữ cảnh lịch hiện tại và chuyển trực tiếp qua nhánh hỏi đáp chuyên sâu của `Qwen3-4B` dựa trên dữ kiện lịch và cảnh báo đã tính toán trước đó.

---

## 4. Lưu đồ giải thuật chi tiết

### 4.1. Đồ thị xung đột và Suy diễn tiến trên Mạng ngữ nghĩa
Trong mô hình đồ thị $G = (V, E)$, mỗi sự kiện là một đỉnh $v_i \in V$. Tập cạnh $E = E_h \cup E_s$ phân biệt rõ hai loại ràng buộc:
- **Cạnh cứng ($E_h$):** Tồn tại khi hai khoảng thời gian nửa mở $[s_i, e_i)$ và $[s_j, e_j)$ thỏa mãn điều kiện giao nhau $\max(s_i, s_j) < \min(e_i, e_j)$, hoặc khi khoảng đệm $g = s_j - e_i$ giữa hai sự kiện liên tiếp nhỏ hơn thời gian di chuyển $T_{\text{move}}(loc_i, loc_j)$.
- **Cạnh mềm ($E_s$):** Tồn tại khi khoảng nghỉ hiệu dụng $r = g - T_{\text{move}}$ nhỏ hơn ngưỡng nghỉ tối thiểu $B$ ($45$ phút với buổi thường, $60$ phút sau môn học nặng có độ khó $\ge 4$).

Thuật toán **Forward Chaining** suy diễn lặp tới điểm cố định trên tập luật `R01–R07` kết hợp Mạng ngữ nghĩa (`Sinh viên → tham gia → Môn học`, `Sinh viên → đăng ký → Ca làm`, `Địa điểm → di chuyển → Thời gian`):

```mermaid
flowchart TD
    S1["Nhận tập sự kiện E + Lịch đã lưu"] --> S2["Xây dựng Mạng ngữ nghĩa<br/>(Độ nặng môn, Giờ tan/vào, Địa điểm)"]
    S2 --> S3["Khởi chạy Forward Chaining (lặp tới điểm cố định)<br/>R01: Trùng giờ -> HardConflict<br/>R02: r < B -> ShortGapWarning<br/>R03: g < T_move -> TravelConflict<br/>R04: Môn nặng + làm liền sau -> HighFatigueWarning<br/>R05: Quá tải nhiều ngày liên tục -> AccumulatedLoadWarning<br/>R07: Thiếu địa điểm -> Yêu cầu bổ sung (không tự suy đoán)"]
    S3 --> S4{"Tồn tại R01 hoặc R03<br/>(RequireRescheduling R06)?"}
    S4 -- Không --> S5["Trả về lịch hiện tại + danh sách cảnh báo"]
    S4 -- Có --> S6["Kích hoạt bộ giải tối ưu CP-SAT"]
```

### 4.2. Thuật toán tối ưu hóa lịch (Hill Climbing & OR-Tools CP-SAT)
Khi có yêu cầu sắp xếp lại ca làm, hệ thống đối chứng hai hướng tiếp cận:
- **Hill Climbing:** Bắt đầu từ lịch ban đầu, duyệt các trạng thái lân cận (đổi ca, đổi ngày, thay bằng ca khả dụng) theo hàm đánh giá $F(S) = w_1 P_h + w_2 C_s + w_3 P_f + w_4 P_c$ kết hợp *random restart* để hạn chế kẹt tại cực trị địa phương.
- **CP-SAT (Phương pháp đề xuất chính):** Biểu diễn mỗi lựa chọn ca bằng biến nhị phân $x(i, s) \in \{0, 1\}$, áp đặt các **ràng buộc cứng** (giữ nguyên lịch học cố định, không chồng lấn giờ, đảm bảo đủ thời gian di chuyển $T_{\text{move}}$, chỉ chọn ca khả dụng) và tối thiểu hóa **hàm mục tiêu mềm**:
  $$\min Z = \alpha P_{\text{gap}} + \beta P_{\text{load}} + \gamma P_{\text{change}} + \delta P_{\text{late}}$$

### 4.3. Thuật toán dự báo quá tải và Giải thích cục bộ (XGBoost + SHAP)
Quy trình đánh giá nguy cơ quá tải sử dụng `XGBoost` kết hợp tinh chỉnh ngưỡng quyết định trên tập `Validation` nhằm ưu tiên không bỏ sót các trường hợp nguy cơ cao:

```mermaid
flowchart LR
    M1["Lịch trình tuần hoàn chỉnh"] --> M2["Trích xuất vector 20 đặc trưng tuần<br/>(giờ hoạt động, độ nặng, thiếu nghỉ,<br/>rolling 3d/7d)"]
    M2 --> M3["XGBoost Classifier (3 lớp)<br/>Tính xác suất P(0), P(1), P(2)"]
    M3 --> M4{"Kiểm tra ngưỡng<br/>P(2) >= 0.30?"}
    M4 -- Có --> M5["Phân loại: Nguy cơ CAO (2)"]
    M4 -- Không --> M6["Phân loại theo argmax(P(0), P(1))"]
    M5 --> M7["SHAP TreeExplainer<br/>Trích xuất Top-3 đặc trưng đóng góp cao nhất"]
    M6 --> M7
```

---

## 5. Kết quả thực nghiệm và Đánh giá

### 5.1. Đánh giá hiệu năng các mô hình Học máy (RQ4) và Biểu đồ cột so sánh
Thí nghiệm được thực hiện trên tập kiểm thử độc lập `test.csv` (`n = 450` mẫu từ `30` sinh viên chưa từng xuất hiện trong lúc huấn luyện). Biểu đồ cột dưới đây so sánh hai chỉ số cốt lõi là **Macro F1** và **Recall lớp Cao (`2`)** giữa mô hình đề xuất (**XGBoost tinh chỉnh ngưỡng `P(2) >= 0.30`**) với 4 mô hình cơ sở (Logistic Regression, Random Forest, Decision Tree và Gaussian Naive Bayes tự cài đặt bằng NumPy):

```mermaid
xychart-beta
    title "So sánh Macro F1 và Recall lớp Cao (%) trên tập Test (n = 450)"
    x-axis ["XGBoost (Tuned)", "LogisticReg", "RandomForest", "DecisionTree", "NaiveBayesScratch"]
    y-axis "Tỉ lệ (%)" 60 --> 95
    bar [81.87, 82.59, 80.27, 78.27, 74.98]
    bar [87.70, 81.97, 77.87, 73.77, 73.77]
```
*(Cột thứ nhất biểu diễn **Macro F1 (%)**; cột thứ hai biểu diễn **Recall lớp Cao (%)**).*

### 5.2. Ma trận nhầm lẫn (Confusion Matrix) của XGBoost
Bảng dưới đây thống kê chi tiết ma trận nhầm lẫn của mô hình **XGBoost (`P(2) >= 0.30`)** trên `450` mẫu kiểm thử:

| Thực tế \ Dự đoán | Lớp `0` (Thấp) | Lớp `1` (Trung bình) | Lớp `2` (Cao) | Tổng thực tế | Recall từng lớp |
|---|---:|---:|---:|---:|---:|
| **Lớp `0` (Thấp)** | **126** | 34 | 0 | 160 | `78.75%` |
| **Lớp `1` (Trung bình)** | 14 | **133** | 21 | 168 | `79.17%` |
| **Lớp `2` (Cao)** | **0** | 15 | **107** | 122 | **`87.70%`** |
| **Tổng dự đoán** | 140 | 182 | 128 | **450** | **Accuracy: `81.33%`** |

Từ ma trận nhầm lẫn có thể rút ra hai nhận xét quan trọng:
1. Mô hình đạt **Recall lớp Cao = `87.70%`** (`107/122` ca nguy cơ cao được phát hiện đúng) cùng **Macro F1 = `81.87%`**, hoàn thành đồng thời cả hai mục tiêu đề ra ban đầu ($\ge 85\%$ và $\ge 80\%$).
2. Không xảy ra bất kỳ lỗi nhầm lẫn nghiêm trọng chéo cực nào giữa lớp `Thấp (0)` và lớp `Cao (2)` (`0` trường hợp `0 -> 2` và `0` trường hợp `2 -> 0`), đảm bảo độ an toàn thực tiễn khi cảnh báo sinh viên.

### 5.3. Bảng so sánh phương pháp đề xuất với các phương pháp tham khảo (% vượt trội)

#### Bảng 1 — So sánh hiệu quả phân loại nguy cơ quá tải (RQ4, `n = 450`)
| Phương pháp | Accuracy | Macro F1 | Recall lớp Cao (`2`) | Thời gian train (s) | Mức cải thiện của XGBoost (Recall lớp Cao) |
|---|---:|---:|---:|---:|---|
| **XGBoost (Đề xuất, `P(2) >= 0.30`)** | `81.33%` | `81.87%` | **`87.70%`** | `0.406` | **Đạt chuẩn mục tiêu ($\ge 85\%$)** |
| Logistic Regression (Baseline tuyến tính) | **`82.22%`** | **`82.59%`** | `81.97%` | `0.032` | XGBoost cao hơn **+5.73 điểm %** (+6.99% tương đối) |
| Random Forest (Baseline cây tổ hợp) | `79.56%` | `80.27%` | `77.87%` | `0.328` | XGBoost cao hơn **+9.83 điểm %** (+12.62% tương đối) |
| Decision Tree (Baseline cây đơn) | `77.56%` | `78.27%` | `73.77%` | `0.013` | XGBoost cao hơn **+13.93 điểm %** (+18.88% tương đối) |
| Naive Bayes tự cài (Baseline xác suất) | `74.22%` | `74.98%` | `73.77%` | `0.001` | XGBoost cao hơn **+13.93 điểm %** (+18.88% tương đối) |

#### Bảng 2 — Đánh giá đóng góp của nhóm đặc trưng qua Ablation Study (RQ5, `n = 450`)
| Cấu hình thực nghiệm | Số đặc trưng | Accuracy | Macro F1 | Recall lớp Cao (`2`) | Mức tăng so với `EXP01` |
|---|---:|---:|---:|---:|---|
| `EXP01_Hours` (Chỉ giờ học & giờ làm) | 3 | `72.67%` | `73.16%` | `63.11%` | Mô hình tham chiếu cơ sở |
| `EXP02_Difficulty` (+ Độ nặng môn học) | 5 | `73.11%` | `73.70%` | `65.57%` | +0.54 điểm % F1 / +2.46 điểm % Recall |
| `EXP03_RestTravel` (+ Đệm nghỉ & Di chuyển) | 14 | `81.11%` | `81.65%` | `81.15%` | +8.49 điểm % F1 / +18.04 điểm % Recall |
| `EXP04_Deadlines` (+ Hạn nộp bài) | 16 | `80.89%` | `81.43%` | `79.51%` | +8.27 điểm % F1 / +16.40 điểm % Recall |
| **`EXP05_RollingTemporal` (+ Trượt 3/7 ngày — Đề xuất)** | **20** | **`82.22%`** | **`82.82%`** | **`81.97%`** | **+9.66 điểm % F1 / +18.86 điểm % Recall** |

#### Bảng 3 — So sánh các bộ giải tối ưu hóa lịch trình (RQ3, `n = 35` kịch bản Test độc lập)
| Thuật toán | Tỉ lệ khả thi (Feasible Rate) | Chi phí phạt trung bình (Objective) | Thời gian giải TB (ms) | Mức tối ưu của CP-SAT |
|---|---:|---:|---:|---|
| **OR-Tools CP-SAT (Đề xuất)** | **`94.3%`** | **`99.14`** | `49.05 ms` | **Tối ưu nhất** |
| Hill Climbing (Tìm kiếm cục bộ) | `91.4%` | `169.43` | `32.55 ms` | CP-SAT giảm **`41.5%`** chi phí phạt |
| Greedy Heuristic (Tham lam) | `91.4%` | `214.29` | `0.13 ms` | CP-SAT giảm **`53.7%`** chi phí phạt |

### 5.4. Kết quả Đồ thị, Suy diễn tri thức và Kiểm thử hệ thống thực tế
- **Đồ thị xung đột (RQ1):** Trên đồ thị kiểm thử gồm `18` đỉnh và `126` cạnh, cả hai chiến lược tô màu **Greedy tự nhiên** (`0.072 ms`) và **Greedy bậc giảm dần / Welsh-Powell** (`0.069 ms`) đều cho kết quả tô màu hợp lệ với `12` màu.
- **Suy diễn tri thức (RQ2):** Hệ thống vượt qua **8/8 kịch bản kiểm thử bắt buộc (`TC01`–`TC08`)**, xử lý chính xác kịch bản mẫu `11:30`, phát hiện thiếu thời gian di chuyển (`R03`), thiếu đệm nghỉ sau môn nặng (`R02`, `R04`), quá tải nhiều ngày liên tục (`R05`), ca qua nửa đêm (`TC08`) và yêu cầu bổ sung khi thiếu địa điểm (`R07`).
- **Kiểm thử phần mềm & triển khai thực tế:** Toàn bộ `30/30` bài kiểm thử đơn vị và tích hợp (`pytest`) đạt **100% PASS** (`5.32s`). Hệ thống web triển khai thực tế tại `https://timemanagerai.vercel.app/` kết nối thành công tới `Qwen3-4B` trên Colab T4 và cơ sở dữ liệu **Neon Postgres**, vượt qua kiểm thử đầu cuối trên trình duyệt (trích xuất lịch tiếng Việt tự nhiên, lập bảng 4 cột Trước/Đề xuất, vẽ biểu đồ SHAP 3 yếu tố, hỏi đáp ngữ cảnh nhiều lượt và lưu/tải lại lịch bền vững).

---

## 6. Nguồn tham khảo

1. **Bộ dữ liệu tham khảo:**
   - *Student Lifestyle Dataset* (Kaggle) — phân phối thời lượng học tập, làm việc và mức độ căng thẳng của sinh viên.
   - *Open University Learning Analytics Dataset (OULAD)* — dữ liệu hành vi học tập và phân bố hạn nộp bài theo tuần học kỳ.
2. **Mô hình ngôn ngữ và Thư viện mã nguồn mở:**
   - Alibaba Qwen Team — *Qwen3-4B-Instruct-2507* & *Qwen2.5-VL-3B-Instruct* (Hugging Face).
   - Google OR-Tools — *CP-SAT Constraint Programming Solver*.
   - Chen, T., & Guestrin, C. (2016) — *XGBoost: A Scalable Tree Boosting System*.
   - Lundberg, S. M., et al. (2020) — *From local explanations to global understanding with explainable AI for trees* (SHAP TreeExplainer).
   - JaidedAI — *EasyOCR* (nhận dạng văn bản bảng phân ca tiếng Việt/Anh).
3. **Tài liệu học phần:** Giáo trình và Đề cương môn *Trí tuệ Nhân tạo* (Biểu diễn tri thức bằng đồ thị, Suy diễn tiến với mệnh đề Horn, Tìm kiếm cục bộ Hill Climbing, Lập trình ràng buộc và Học máy có giám sát / không giám sát).

---

## 7. Kết luận

Đồ án đã thiết kế và hiện thực hóa thành công hệ thống trợ lý xếp lịch thông minh **TimeManager AI** theo kiến trúc **Hybrid AI**. Việc kết hợp mô hình ngôn ngữ `Qwen3-4B` cho tầng nhận thức – giao tiếp với các thuật toán xác định gồm **Graph Coloring**, **Forward Chaining**, **OR-Tools CP-SAT** và **XGBoost + SHAP** đã giải quyết triệt để nhược điểm ảo giác số học của LLM thuần, đồng thời đảm bảo tính giải thích minh bạch cho người dùng cuối. Kết quả thực nghiệm khẳng định phương pháp đề xuất đạt **Macro F1 = 81.87%**, **Recall lớp Cao = 87.70%** (vượt `+5.73` đến `+13.93` điểm % so với các mô hình cơ sở), giảm **53.7%** chi phí phạt xếp lịch so với thuật toán tham lam, và đã vận hành ổn định trên môi trường web thực tế.

---

## 8. Hạn chế và Hướng phát triển tương lai

### 8.1. Hạn chế hiện tại
- **Tính chất dữ liệu:** Bộ dữ liệu huấn luyện mô hình dự báo quá tải hiện vẫn được tổng hợp mô phỏng theo phân phối tham khảo (OULAD và Student Lifestyle), chưa được thu thập trực tiếp từ nhật ký sử dụng dài hạn của sinh viên tại trường.
- **Phụ thuộc hạ tầng GPU:** Nhánh hiểu ngôn ngữ tự nhiên `Qwen3-4B` hiện đang chạy trên Google Colab GPU T4 thông qua đường truyền tunnel, do đó độ trễ phản hồi phụ thuộc vào băng thông mạng và phiên hoạt động của Colab.
- **Đánh giá đa phương thức thực địa:** Thực nghiệm RQ6 mới hoàn thiện bộ sinh 20 ảnh mẫu kiểm chuẩn; cần mở rộng đánh giá định lượng trên tập ảnh chụp thực tế bị nghiêng góc, thiếu sáng hoặc có nhiều ô gộp phức tạp hơn.

### 8.2. Hướng phát triển tương lai
- **Tích hợp hệ sinh thái lịch:** Đồng bộ hóa hai chiều với *Google Calendar* và cổng thông tin đào tạo của nhà trường để tự động cập nhật thời khóa biểu và lịch thi.
- **Tối ưu hóa triển khai mô hình:** Áp dụng lượng tử hóa sâu hơn (GGUF/AWQ) hoặc chưng cất tri thức sang mô hình nhỏ gọn hơn để triển khai trực tiếp trên máy chủ riêng ổn định 24/7.
- **Cá nhân hóa theo phản hồi thực tế:** Thu thập dữ liệu phản hồi ẩn danh từ sinh viên sau mỗi tuần sử dụng để tự động điều chỉnh ngưỡng mệt mỏi và trọng số hàm mục tiêu CP-SAT phù hợp với thể trạng từng cá nhân.

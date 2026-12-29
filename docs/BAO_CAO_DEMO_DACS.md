# BÁO CÁO ĐỒ ÁN CƠ SỞ: TRÍ TUỆ NHÂN TẠO

**Đề tài:** Xây dựng ứng dụng trợ lý cá nhân thông minh tự động xếp lịch học – ca làm việc và dự báo nguy cơ quá tải bằng kiến trúc Hybrid AI (**TimeManager AI**)

**Nhóm thực hiện:** Nhóm 2 (3 thành viên)  
**Hệ thống triển khai:** `https://timemanagerai.vercel.app/`

---

## MỤC LỤC

- Danh mục các ký hiệu, chữ viết tắt
- Danh mục các bảng
- Danh mục các hình vẽ, đồ thị
- Chương 1. TỔNG QUAN
  - 1.1. Đặt vấn đề và Lý do chọn đề tài
  - 1.2. Các hướng tiếp cận liên quan
  - 1.3. Nhiệm vụ đồ án
  - 1.4. Cấu trúc đồ án
- Chương 2. CƠ SỞ LÝ THUYẾT
  - 2.1. Kiến trúc tổng quan hệ thống Hybrid AI
  - 2.2. Tầng Nhận thức ngôn ngữ và hình ảnh
  - 2.3. Biểu diễn đồ thị xung đột và Tô màu đồ thị
  - 2.4. Mạng ngữ nghĩa và Suy diễn tiến
  - 2.5. Thuật toán tìm kiếm và tối ưu hóa lịch trình
  - 2.6. Học máy dự báo quá tải và Giải thích cục bộ
- Chương 3. KẾT QUẢ THỰC NGHIỆM
  - 3.1. Dữ liệu thực nghiệm và Chiến lược chống rò rỉ dữ liệu
  - 3.2. Kết quả Đồ thị, Suy diễn tri thức và Tối ưu hóa lịch
  - 3.3. Kết quả Dự báo quá tải và Ablation Study
  - 3.4. Triển khai hệ thống Web và Kiểm thử đầu cuối
- Chương 4. KẾT LUẬN VÀ KIẾN NGHỊ
  - 4.1. Kết luận chung
  - 4.2. Hạn chế và Hướng phát triển
- TÀI LIỆU THAM KHẢO

---

## DANH MỤC CÁC KÝ HIỆU, CHỮ VIẾT TẮT

| Ký hiệu / Viết tắt | Ý nghĩa đầy đủ |
|---|---|
| AI | Artificial Intelligence (Trí tuệ nhân tạo) |
| CP-SAT | Constraint Programming – Boolean Satisfiability (Bộ giải lập trình ràng buộc) |
| CSV | Comma-Separated Values (Định dạng dữ liệu dạng bảng) |
| LLM | Large Language Model (Mô hình ngôn ngữ lớn) |
| ML | Machine Learning (Học máy) |
| NLG | Natural Language Generation (Sinh ngôn ngữ tự nhiên) |
| NLU | Natural Language Understanding (Hiểu ngôn ngữ tự nhiên) |
| OCR | Optical Character Recognition (Nhận dạng ký tự quang học) |
| OULAD | Open University Learning Analytics Dataset |
| SHAP | SHapley Additive exPlanations |
| XAI | Explainable AI (Trí tuệ nhân tạo giải thích được) |

---

## DANH MỤC CÁC BẢNG

- Bảng 2.1. Ánh xạ các thuật toán trong môn học vào hệ thống TimeManager AI
- Bảng 2.2. Tập luật suy diễn tiến `R01–R07` phát hiện xung đột và quá tải
- Bảng 3.1. Phân bố dữ liệu và tỉ lệ chia tập theo `student_id`
- Bảng 3.2. Kết quả kiểm thử 8 kịch bản suy diễn bắt buộc (`TC01–TC08`)
- Bảng 3.3. So sánh hiệu năng 3 bộ giải tối ưu hóa trên `35` kịch bản kiểm thử độc lập
- Bảng 3.4. Ma trận nhầm lẫn của mô hình XGBoost (`P(2) >= 0.30`, `n = 450`)
- Bảng 3.5. So sánh hiệu năng 5 mô hình Học máy trên tập kiểm thử (`n = 450`)
- Bảng 3.6. Kết quả Ablation Study đánh giá đóng góp 20 đặc trưng (`n = 450`)

---

## DANH MỤC CÁC HÌNH VẼ, ĐỒ THỊ

- Hình 2.1. Kiến trúc hệ thống Hybrid AI 5 tầng của TimeManager AI
- Hình 2.2. Lưu đồ giải thuật tổng quan luồng xử lý từ đầu vào đến lưu trữ
- Hình 3.1. Biểu đồ cột so sánh Macro F1 và Recall lớp Cao giữa 5 mô hình Học máy
- Hình 3.2. Giao diện hệ thống TimeManager AI chạy thực tế trên `timemanagerai.vercel.app`

---

## Chương 1. TỔNG QUAN

### 1.1. Đặt vấn đề và Lý do chọn đề tài

Sinh viên đại học vừa học vừa làm bán thời gian thường xuyên đối mặt với bài toán sắp xếp giữa lịch học cố định tại trường và các ca làm việc linh hoạt bên ngoài. Trên thực tế, nhiều xung đột không biểu hiện dưới dạng trùng giờ trực tiếp mà nằm ở **xung đột ngầm**: khoảng đệm giữa hai buổi quá ngắn, không đủ thời gian di chuyển giữa các địa điểm hoặc không đủ thời gian phục hồi sau môn học có độ khó cao. Một tình huống điển hình là sinh viên kết thúc môn học nặng lúc `11:30` tại trường nhưng nhận ca làm bắt đầu ngay lúc `11:30` tại cửa hàng cách đó `20 phút` di chuyển; dù hai khoảng thời gian nửa mở `[07:30, 11:30)` và `[11:30, 15:30)` không giao nhau, lịch trình này vẫn bất khả thi về mặt vận hành và gây mệt mỏi tích lũy.

Bên cạnh đó, việc lạm dụng các mô hình ngôn ngữ lớn (LLM) đơn lẻ để trực tiếp tính toán giờ giấc, xếp lịch và dự báo sức khỏe dễ dẫn đến sai sót số học (*ảo giác*) và thiếu tính kiểm chứng. Do đó, đề tài lựa chọn hướng tiếp cận **Hybrid AI**: tận dụng LLM để hiểu tiếng Việt tự nhiên và sinh lời giải thích thân thiện, đồng thời giao toàn bộ khâu kiểm tra xung đột, suy diễn tri thức, tối ưu hóa lịch và dự báo quá tải cho các thuật toán AI xác định và Học máy giải thích được.

### 1.2. Các hướng tiếp cận liên quan

Các hệ thống quản lý thời gian phổ biến hiện nay thường đi theo hai hướng tách rời: (1) ứng dụng lịch thuần túy chỉ kiểm tra trùng giờ cơ bản theo khoảng thời gian giao nhau, thiếu suy diễn ngữ cảnh về độ nặng môn học và thời gian di chuyển; hoặc (2) chatbot sử dụng LLM thuần để gợi ý lịch bằng văn bản tự do, không đảm bảo thỏa mãn các ràng buộc cứng khi có nhiều ca làm việc đan xen. Trong các nghiên cứu học tập và phân tích dữ liệu sinh viên như *Student Lifestyle Dataset* và *OULAD* [3], [5], cường độ học tập, thiếu ngủ và áp lực hạn nộp bài được chứng minh có tương quan mạnh với mức độ căng thẳng, cho thấy sự cần thiết của các đặc trưng tích lũy theo tuần thay vì chỉ xét từng ngày đơn lẻ.

### 1.3. Nhiệm vụ đồ án

#### 1.3.1. Mục tiêu nghiên cứu
1. Xây dựng bộ nhận thức đa phương thức trích xuất chuẩn xác sự kiện từ văn bản tiếng Việt, tệp CSV và ảnh chụp bảng lịch/phân ca.
2. Cài đặt mô hình **Đồ thị xung đột**, **Mạng ngữ nghĩa + Suy diễn tiến (`R01–R07`)** và bộ giải **OR-Tools CP-SAT** để phát hiện xung đột ẩn và đề xuất ca thay thế hợp lệ.
3. Huấn luyện mô hình **XGBoost** phân loại 3 mức nguy cơ quá tải (`0` Thấp, `1` Trung bình, `2` Cao) trên 20 đặc trưng tuần, hướng tới mục tiêu tham khảo **Macro F1 $\ge 0.80$** và **Recall lớp Cao $\ge 0.85$**, đi kèm giải thích **SHAP**.
4. Triển khai hoàn chỉnh hệ thống web thực tế kết nối cơ sở dữ liệu bền vững.

#### 1.3.2. Đối tượng và Phạm vi giới hạn
- **Đối tượng:** Sinh viên vừa học vừa làm theo tuần học kỳ (15 tuần); đơn vị dự báo chính là sinh viên-tuần.
- **Phạm vi giới hạn:** Hỗ trợ ra quyết định và cảnh báo sớm quá tải; hệ thống không chẩn đoán bệnh lý y khoa, không tự ý thay đổi lịch làm việc tại doanh nghiệp khi chưa có sự xác nhận của người dùng và không huấn luyện lại LLM từ đầu.

### 1.4. Cấu trúc đồ án

Báo cáo được tổ chức thành 4 chương: **Chương 1** trình bày tổng quan bài toán, lý do chọn đề tài và mục tiêu phạm vi; **Chương 2** trình bày cơ sở lý thuyết, kiến trúc Hybrid AI 5 tầng và lưu đồ các thuật toán cốt lõi; **Chương 3** tổng hợp kết quả thực nghiệm, ma trận nhầm lẫn, bảng so sánh đối chứng và kiểm thử hệ thống web; **Chương 4** rút ra kết luận, hạn chế hiện tại và hướng phát triển tiếp theo.

---

## Chương 2. CƠ SỞ LÝ THUYẾT

### 2.1. Kiến trúc tổng quan hệ thống Hybrid AI

Hệ thống **TimeManager AI** được xây dựng theo kiến trúc **Hybrid AI** 5 tầng tuần tự như thể hiện ở Hình 2.1 và ánh xạ tương ứng với các thuật toán môn học trong Bảng 2.1.

```mermaid
flowchart LR
    U["Đầu vào<br/>(Text / Ảnh / CSV)"] --> P["1. Nhận thức<br/>Qwen3-4B & EasyOCR<br/>Pydantic Schema"]
    P --> G["2. Đồ thị & Tri thức<br/>Graph Coloring<br/>Forward Chaining (R01–R07)"]
    G --> O["3. Tối ưu hóa<br/>OR-Tools CP-SAT<br/>(Greedy, Hill Climbing)"]
    O --> M["4. Học máy & XAI<br/>XGBoost (3 lớp)<br/>SHAP TreeExplainer"]
    M --> R["5. Giao tiếp & Lưu trữ<br/>NLG Tiếng Việt<br/>Neon Postgres / SQLite"]
```

*Hình 2.1. Kiến trúc hệ thống Hybrid AI 5 tầng của TimeManager AI*

**Bảng 2.1.** Ánh xạ các thuật toán trong môn học vào hệ thống TimeManager AI

| Thành phần | Thuật toán / Công nghệ | Vai trò chính |
|---|---|---|
| Tác tử điều phối | Hybrid AI Agent (PEAS) | Điều phối tuần tự nhận thức, suy luận, tối ưu và lưu trữ |
| Tầng Nhận thức | `Qwen/Qwen3-4B-Instruct-2507`, `EasyOCR` | Trích xuất sự kiện đa phương thức sang JSON chuẩn `Pydantic` |
| Tầng Đồ thị | Greedy Graph Coloring | Biểu diễn cạnh cứng/mềm và phân nhóm sự kiện xung đột |
| Tầng Tri thức | Mạng ngữ nghĩa, Forward Chaining | Suy diễn lặp trên 7 luật Horn (`R01–R07`) |
| Tầng Tối ưu | Greedy, Hill Climbing, OR-Tools CP-SAT | Chọn ca làm thay thế thỏa mãn ràng buộc cứng |
| Tầng Học máy | Naive Bayes, K-Means, XGBoost + SHAP | Phân cụm, dự báo 3 mức quá tải và giải thích cục bộ |

Luồng xử lý tổng quát của một yêu cầu phân tích lịch từ người dùng được mô tả trong Hình 2.2.

```mermaid
flowchart TD
    A["Nhận đầu vào (Văn bản / Ảnh / CSV)"] --> B{"Đầu vào là ảnh?"}
    B -- Có --> C["EasyOCR đọc bảng + Qwen3-4B trích xuất JSON"]
    B -- Không --> D["Qwen3-4B NLU trích xuất JSON + Pydantic"]
    C --> E["Hợp nhất với lịch đã lưu trong DB"]
    D --> E
    E --> F["Dựng Đồ thị xung đột & Suy diễn tiến (R01–R07)"]
    F --> G{"Có xung đột cần đổi ca?"}
    G -- Có --> H["Chạy OR-Tools CP-SAT đề xuất ca tối ưu"]
    G -- Không --> I["Giữ nguyên lịch hợp lệ"]
    H --> J["Tính 20 đặc trưng -> XGBoost + SHAP"]
    I --> J
    J --> K["Hiển thị bảng Trước/Sau, cảnh báo & lưu DB khi xác nhận"]
```

*Hình 2.2. Lưu đồ giải thuật tổng quan luồng xử lý từ đầu vào đến lưu trữ*

### 2.2. Tầng Nhận thức ngôn ngữ và hình ảnh

#### 2.2.1. Trích xuất văn bản tự nhiên (NLU) và Giao tiếp (NLG)
Mô hình `Qwen/Qwen3-4B-Instruct-2507` được nạp lượng tử hóa **4-bit FP16** trên GPU Tesla T4 (chiếm `5.857 MiB / 15.360 MiB` VRAM). Trong khâu NLU, LLM chỉ trích xuất cấu trúc gọn gồm `title`, `type`, `days`, `start`, `end`, `diff`, `loc`, `fixed`; sau đó bộ mở rộng chuyển đổi sang đối tượng `ScheduleEvent` (múi giờ `+07:00`) và kiểm tra tính hợp lệ (`end_at > start_at`) bằng **Pydantic**. Đối với các câu hỏi ngoài phạm vi xếp lịch, hệ thống áp dụng tầng kiểm soát (*Intent Guardrail*) và bộ lọc định dạng để đảm bảo câu trả lời luôn bám sát dữ liệu thật.

#### 2.2.2. Trích xuất bảng lịch từ hình ảnh (OCR + LLM Adapter)
Nhánh thị giác tách biệt bộ đọc chữ `EasyOCR` để nhận dạng văn bản trên ảnh bảng lịch/phân ca nhiều người, sau đó chuyển văn bản thô qua `Qwen3-4B` để chuẩn hóa thành danh sách `ScheduleEvent` theo đúng địa điểm và khung giờ thực tế trong bảng.

### 2.3. Biểu diễn đồ thị xung đột và Tô màu đồ thị

#### 2.3.1. Mô hình đồ thị xung đột
Lịch trình được biểu diễn dưới dạng đồ thị vô hướng $G = (V, E)$, với mỗi sự kiện là một đỉnh $v_i \in V$ và tập cạnh $E = E_h \cup E_s$:
- **Cạnh cứng ($E_h$):** Nối hai sự kiện có khoảng thời gian nửa mở $[s_i, e_i)$ và $[s_j, e_j)$ giao nhau theo điều kiện $\max(s_i, s_j) < \min(e_i, e_j)$, hoặc khoảng đệm $g = s_j - e_i$ nhỏ hơn thời gian di chuyển $T_{\text{move}}$.
- **Cạnh mềm ($E_s$):** Nối hai sự kiện khi khoảng nghỉ hiệu dụng $r = g - T_{\text{move}}$ nhỏ hơn ngưỡng nghỉ tối thiểu $B$ ($45$ phút với buổi thường và $60$ phút sau môn học nặng có độ khó $\ge 4$).

#### 2.3.2. Thuật toán tô màu và ước lượng thời gian di chuyển
Hệ thống cài đặt **Greedy Graph Coloring** đối chứng hai chiến lược sắp xếp đỉnh: **thứ tự tự nhiên** và **thứ tự bậc giảm dần (Welsh-Powell)**. Thời gian di chuyển được tính qua hàm `estimate_travel_minutes()` theo bảng tra cứu `travel_lookup`: các phòng cùng tòa nhà (như `E1-08.16` và `E1-08.14`) hoặc cùng địa điểm được tính `0` phút; các cặp địa điểm khác nhau chưa có trong bảng tra cứu áp dụng mặc định `20` phút.

### 2.4. Mạng ngữ nghĩa và Suy diễn tiến

#### 2.4.1. Mạng ngữ nghĩa ngữ cảnh
Tri thức miền được biểu diễn bằng mạng ngữ nghĩa gồm các nút thực thể (`Sinh viên`, `Môn học`, `Ca làm`, `Địa điểm`) và các cạnh quan hệ (`tham gia`, `đăng ký`, `di chuyển`) nhằm truy xuất nhanh độ nặng môn học và thời gian di chuyển giữa hai địa điểm.

#### 2.4.2. Động cơ suy diễn tiến trên tập luật Horn
Động cơ suy diễn tiến (*Forward Chaining*) chạy lặp tới điểm cố định (*fixed-point*) trên 7 luật Horn (`R01–R07`) được tổng hợp trong Bảng 2.2.

**Bảng 2.2.** Tập luật suy diễn tiến `R01–R07` phát hiện xung đột và quá tải

| Mã luật | Tiền đề | Kết luận | Mức độ |
|---|---|---|---|
| `R01` | `TimeOverlap` | `HardConflict` (Trùng lịch) | Nghiêm trọng |
| `R02` | `ShortGap` ($r < B$) | `ShortGapWarning` (Thiếu nghỉ) | Cảnh báo |
| `R03` | `InsufficientTravel` ($g < T_{\text{move}}$) | `TravelConflict` (Thiếu di chuyển) | Nghiêm trọng |
| `R04` | `HeavyCourse` $\land$ `ConsecutiveWork` $\land$ `ShortGap` | `HighFatigueWarning` (Mệt mỏi cao) | Cảnh báo |
| `R05` | `LongStreakDays` $\land$ `HighWeeklyLoad` | `AccumulatedLoadWarning` (Quá tải tích lũy) | Cảnh báo |
| `R06` | `HardConflict` $\lor$ `TravelConflict` | `RequireRescheduling` (Cần đổi ca) | Nghiêm trọng |
| `R07` | `MissingLocation` | `MissingLocationClarification` (Hỏi bổ sung) | Thông tin |

### 2.5. Thuật toán tìm kiếm và tối ưu hóa lịch trình

#### 2.5.1. Thuật toán Greedy và Hill Climbing
- **Greedy Heuristic:** Chọn nhanh ca làm theo thứ tự ưu tiên cục bộ, chi phí tính toán thấp nhưng dễ rơi vào nghiệm kém tối ưu.
- **Hill Climbing (Random Restart):** Duyệt không gian lân cận (đổi ca, đổi ngày, thay ca khả dụng) theo hàm đánh giá $F(S) = w_1 P_h + w_2 C_s + w_3 P_f + w_4 P_c$ có khởi động lại ngẫu nhiên.

#### 2.5.2. Lập trình ràng buộc OR-Tools CP-SAT
Bộ giải chính **CP-SAT** sử dụng biến quyết định nhị phân $x(i, s) \in \{0, 1\}$, áp đặt các ràng buộc cứng (cố định lịch học/thi, không chồng lấn, đủ $T_{\text{move}}$, chỉ chọn ca khả dụng) và tối thiểu hóa hàm mục tiêu mềm (2.1):

$$\min Z = \alpha P_{\text{gap}} + \beta P_{\text{load}} + \gamma P_{\text{change}} + \delta P_{\text{late}} \qquad (2.1)$$

Trong đó $P_{\text{gap}}$, $P_{\text{load}}$, $P_{\text{change}}$ và $P_{\text{late}}$ lần lượt là các đại lượng phạt do thiếu thời gian nghỉ, tổng tải ngày cao, thay đổi lịch ưu tiên và làm ca muộn.

### 2.6. Học máy dự báo quá tải và Giải thích cục bộ

#### 2.6.1. Các mô hình tự cài đặt và mô hình chính XGBoost
Hệ thống cài đặt từ đầu bằng NumPy hai thuật toán **Gaussian Naive Bayes** (tính $\arg\max_c [\log P(c) + \sum_j \log P(x_j \mid c)]$ có ổn định phương sai) và **K-Means** (tối thiểu hóa SSE, bộ chuẩn hóa chỉ khớp trên tập huấn luyện). Mô hình dự báo chính sử dụng **XGBoost** (`n_estimators=180`, `max_depth=4`, `learning_rate=0.06`, `subsample=0.85`, `colsample_bytree=0.85`) phân loại 3 lớp nguy cơ quá tải, áp dụng tinh chỉnh ngưỡng `P(lớp 2) >= 0.30` trên tập kiểm định để ưu tiên Recall lớp Cao.

#### 2.6.2. Giải thích cục bộ bằng SHAP TreeExplainer
Để giải thích minh bạch cho sinh viên, hệ thống sử dụng **SHAP `TreeExplainer`** [4] tính giá trị đóng góp của từng đặc trưng trong vector 20 đặc trưng tuần và hiển thị Top-3 yếu tố ảnh hưởng lớn nhất lên giao diện.

---

## Chương 3. KẾT QUẢ THỰC NGHIỆM

### 3.1. Dữ liệu thực nghiệm và Chiến lược chống rò rỉ dữ liệu

#### 3.1.1. Bộ dữ liệu dự báo quá tải theo tuần
Bộ dữ liệu gồm `3.000` mẫu sinh viên-tuần (`200` sinh viên $\times$ `15` tuần) mô phỏng theo phân phối tham khảo từ *Student Lifestyle Dataset* và *OULAD*, trích xuất thành **20 đặc trưng tuần** (giờ học/làm, tỷ trọng môn nặng, số khoảng nghỉ ngắn, thiếu hụt nghỉ ngơi, thời gian di chuyển, số ca sau 21h, hạn nộp bài 48h, và tải tích lũy trượt 3/7 ngày). Để chống rò rỉ dữ liệu (*data leakage*), dữ liệu được chia theo **Group Split theo `student_id`** (`70% / 15% / 15%`, không sinh viên nào xuất hiện ở cả 2 tập) như Bảng 3.1, kèm kiểm chứng chéo **Time Split** (Tuần 1–10 Train: `2.000`, Tuần 11–12 Val: `400`, Tuần 13–15 Test: `600`).

**Bảng 3.1.** Phân bố dữ liệu và tỉ lệ chia tập theo `student_id`

| Tập dữ liệu | Tỉ lệ | Số sinh viên | Số mẫu | Nhãn `0` (Thấp) | Nhãn `1` (Trung bình) | Nhãn `2` (Cao) |
|---|---:|---:|---:|---:|---:|---:|
| Train | 70% | 140 | 2.100 | 858 | 714 | 528 |
| Validation | 15% | 30 | 450 | 182 | 168 | 100 |
| Test | 15% | 30 | 450 | 160 | 168 | 122 |

#### 3.1.2. Bộ kịch bản kiểm thử suy diễn và tối ưu
Hệ thống sử dụng `8` kịch bản suy diễn bắt buộc (`TC01–TC08`) và `50` kịch bản xung đột (`15` tuning, `35` test độc lập) để đánh giá các bộ giải tối ưu.

### 3.2. Kết quả Đồ thị, Suy diễn tri thức và Tối ưu hóa lịch

#### 3.2.1. Đồ thị xung đột và Suy diễn tiến
Trên đồ thị kiểm thử gồm `18` đỉnh và `126` cạnh, cả hai chiến lược tô màu **Greedy thứ tự tự nhiên** (`0.072 ms`) và **Greedy bậc giảm dần** (`0.069 ms`) đều tô màu hợp lệ với `12` màu. Về suy diễn tri thức, hệ thống vượt qua **8/8 kịch bản bắt buộc (`TC01–TC08`)** như tổng hợp ở Bảng 3.2.

**Bảng 3.2.** Kết quả kiểm thử 8 kịch bản suy diễn bắt buộc (`TC01–TC08`)

| Mã kịch bản | Tình huống kiểm thử | Kết quả suy diễn | Trạng thái |
|---|---|---|---|
| `TC01` | Trùng giờ học và ca làm | `HardConflict`, `RequireRescheduling` | Đạt |
| `TC02` | Tan `11:30`, làm `11:30` (Demo) | `TravelConflict`, `ShortGapWarning`, `HighFatigueWarning` | Đạt |
| `TC03` | Môn nặng sát ca (đệm 40 phút) | `HighFatigueWarning`, `ShortGapWarning` | Đạt |
| `TC04` | Đệm 10 phút < di chuyển 20 phút | `TravelConflict`, `RequireRescheduling` | Đạt |
| `TC05` | Đệm 90 phút (`13:00–17:00`) | Không cảnh báo xung đột | Đạt |
| `TC06` | Hoạt động 6+ ngày liên tục | `AccumulatedLoadWarning` | Đạt |
| `TC07` | Thiếu địa điểm | `MissingLocationClarification` | Đạt |
| `TC08` | Ca qua nửa đêm (`22:00–02:00`) | Hợp lệ (`ValidOvernightShift`) | Đạt |

#### 3.2.2. So sánh hiệu năng các bộ giải tối ưu
Kết quả chạy trên `35` kịch bản kiểm thử độc lập ở Bảng 3.3 cho thấy **OR-Tools CP-SAT** đạt tỉ lệ khả thi cao nhất (`94.3%`) và giảm **`53.7%`** chi phí phạt so với `Greedy`, giảm **`41.5%`** so với `Hill Climbing` trong thời gian trung bình chỉ `49.05 ms`.

**Bảng 3.3.** So sánh hiệu năng 3 bộ giải tối ưu hóa trên `35` kịch bản kiểm thử độc lập

| Bộ giải | Feasible Rate | Chi phí phạt TB (Objective) | Thời gian giải TB (ms) | Mức giảm phạt của CP-SAT |
|---|---:|---:|---:|---|
| **OR-Tools CP-SAT** | **94.3%** | **99.14** | 49.05 | Tối ưu nhất |
| Hill Climbing | 91.4% | 169.43 | 32.55 | Giảm **41.5%** |
| Greedy Heuristic | 91.4% | 214.29 | 0.13 | Giảm **53.7%** |

### 3.3. Kết quả Dự báo quá tải và Ablation Study

#### 3.3.1. Ma trận nhầm lẫn và So sánh 5 mô hình Học máy
Trên tập `Test` độc lập (`n = 450`), mô hình **XGBoost (`P(2) >= 0.30`)** đạt **Macro F1 = `81.87%`** ($\ge 80\%$) và **Recall lớp Cao = `87.70%`** ($\ge 85\%$), đặc biệt **không có bất kỳ lỗi nhầm chéo cực nào giữa lớp Thấp (`0`) và lớp Cao (`2`)** (Bảng 3.4).

**Bảng 3.4.** Ma trận nhầm lẫn của mô hình XGBoost (`P(2) >= 0.30`, `n = 450`)

| Thực tế \ Dự đoán | Lớp `0` (Thấp) | Lớp `1` (Trung bình) | Lớp `2` (Cao) | Tổng thực tế | Recall |
|---|---:|---:|---:|---:|---:|
| Lớp `0` (Thấp) | **126** | 34 | 0 | 160 | 78.75% |
| Lớp `1` (Trung bình) | 14 | **133** | 21 | 168 | 79.17% |
| Lớp `2` (Cao) | **0** | 15 | **107** | 122 | **87.70%** |
| Tổng dự đoán | 140 | 182 | 128 | 450 | Acc: 81.33% |

So sánh trực tiếp với 4 mô hình đối chứng (Hình 3.1 và Bảng 3.5), **XGBoost** đạt Recall lớp Cao vượt trội từ **+5.73** đến **+13.93 điểm phần trăm**, đáp ứng tốt nhất yêu cầu không bỏ sót sinh viên quá tải nặng.

```mermaid
xychart-beta
    title "So sánh Macro F1 và Recall lớp Cao (%) trên tập Test (n = 450)"
    x-axis ["XGBoost (Tuned)", "LogisticReg", "RandomForest", "DecisionTree", "NaiveBayes"]
    y-axis "Tỉ lệ (%)" 60 --> 95
    bar [81.87, 82.59, 80.27, 78.27, 74.98]
    bar [87.70, 81.97, 77.87, 73.77, 73.77]
```

*Hình 3.1. Biểu đồ cột so sánh Macro F1 (cột 1) và Recall lớp Cao (cột 2) giữa 5 mô hình Học máy*

**Bảng 3.5.** So sánh hiệu năng 5 mô hình Học máy trên tập kiểm thử (`n = 450`)

| Mô hình | Accuracy | Macro F1 | Recall lớp Cao (`2`) | Thời gian train (s) |
|---|---:|---:|---:|---:|
| **XGBoost (Đề xuất, `P(2)>=0.30`)** | 81.33% | 81.87% | **87.70%** | 0.406 |
| Logistic Regression | **82.22%** | **82.59%** | 81.97% | 0.032 |
| Random Forest | 79.56% | 80.27% | 77.87% | 0.328 |
| Decision Tree | 77.56% | 78.27% | 73.77% | 0.013 |
| Naive Bayes tự cài (NumPy) | 74.22% | 74.98% | 73.77% | 0.001 |

#### 3.3.2. Kết quả Ablation Study (`EXP01–EXP05`)
Kết quả Bảng 3.6 chứng minh việc bổ sung nhóm đặc trưng đệm nghỉ, di chuyển và tích lũy trượt 3/7 ngày (`EXP05`) giúp tăng **+9.66 điểm % Macro F1** và **+18.86 điểm % Recall lớp Cao** so với chỉ dùng giờ học/làm (`EXP01`).

**Bảng 3.6.** Kết quả Ablation Study đánh giá đóng góp 20 đặc trưng (`n = 450`)

| Thí nghiệm | Số đặc trưng | Accuracy | Macro F1 | Recall lớp Cao (`2`) |
|---|---:|---:|---:|---:|
| `EXP01_Hours` | 3 | 72.67% | 73.16% | 63.11% |
| `EXP02_Difficulty` | 5 | 73.11% | 73.70% | 65.57% |
| `EXP03_RestTravel` | 14 | 81.11% | 81.65% | 81.15% |
| `EXP04_Deadlines` | 16 | 80.89% | 81.43% | 79.51% |
| **`EXP05_RollingTemporal`** | **20** | **82.22%** | **82.82%** | **81.97%** |

### 3.4. Triển khai hệ thống Web và Kiểm thử đầu cuối

#### 3.4.1. Kiến trúc triển khai thực tế
Giao diện người dùng được triển khai trên **Vercel** (`https://timemanagerai.vercel.app/`) kết nối **Neon Postgres** lưu trữ lịch xác nhận; tầng xử lý AI chạy qua **FastAPI** trên **Google Colab GPU T4** (`Qwen/Qwen3-4B-Instruct-2507` + `EasyOCR` + `CP-SAT` + `XGBoost`).

#### 3.4.2. Kết quả kiểm thử phần mềm và giao diện
Toàn bộ **`30/30`** bài kiểm thử đơn vị và tích hợp (`pytest`) đạt **100% PASS**. Trên giao diện web thực tế, hệ thống xử lý thành công nhập liệu tiếng Việt tự nhiên, tải ảnh bảng lịch, hiển thị bảng 4 cột *Lịch hiện tại* / *Lịch đề xuất*, cảnh báo xung đột, biểu đồ SHAP và lưu/tải lại lịch bền vững qua Neon Postgres.

*(Lưu ý khi xuất ra Word/Docs: chèn ảnh chụp màn hình giao diện web thực tế vào vị trí Hình 3.2 dưới đây.)*

*Hình 3.2. Giao diện hệ thống TimeManager AI chạy thực tế trên `timemanagerai.vercel.app`*

---

## Chương 4. KẾT LUẬN VÀ KIẾN NGHỊ

### 4.1. Kết luận chung

Đồ án đã thiết kế và triển khai thành công trợ lý xếp lịch thông minh **TimeManager AI** theo kiến trúc **Hybrid AI**. Sự kết hợp giữa `Qwen3-4B` cho tầng nhận thức và các thuật toán xác định (**Graph Coloring**, **Forward Chaining**, **OR-Tools CP-SAT**, **XGBoost + SHAP**) đã loại bỏ hoàn toàn tình trạng ảo giác số học khi xếp lịch. Thực nghiệm chứng minh mô hình dự báo đạt **Macro F1 = 81.87%**, **Recall lớp Cao = 87.70%**, không mắc lỗi nhầm chéo cực (`0 <-> 2`), và bộ giải **CP-SAT** giảm **53.7%** chi phí phạt so với thuật toán tham lam.

### 4.2. Hạn chế và Hướng phát triển

#### 4.2.1. Hạn chế hiện tại
- Bộ dữ liệu huấn luyện Học máy vẫn được tổng hợp mô phỏng theo phân phối tham khảo, chưa thu thập trực tiếp từ nhật ký sử dụng dài hạn của sinh viên tại trường.
- Nhánh đọc hiểu ngôn ngữ `Qwen3-4B` phụ thuộc hạ tầng GPU T4 trên Google Colab; hàm ước lượng thời gian di chuyển `estimate_travel_minutes()` hiện tra theo bảng tĩnh và mặc định `20 phút` khi khác địa điểm.

#### 4.2.2. Hướng phát triển tương lai
- Tích hợp hàm `estimate_travel_minutes()` với **API bản đồ** (Google Maps Distance Matrix) để tính thời gian di chuyển thực tế theo khoảng cách và khung giờ giao thông.
- Đồng bộ hai chiều với **Google Calendar** và cổng đào tạo của nhà trường; tinh chỉnh (QLoRA) và lượng tử hóa mô hình nhẹ hơn để vận hành độc lập 24/7 trên máy chủ riêng.

---

## TÀI LIỆU THAM KHẢO

[1] Alibaba Qwen Team (2025). *Qwen3 Technical Report & Qwen3-4B-Instruct-2507*. https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507  
[2] Chen, T., & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. *In Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, pp. 785–794.  
[3] Kuzilek, J., Hlosta, M., & Zdrahal, Z. (2017). Open University Learning Analytics Dataset. *Scientific Data*, 4, 170171.  
[4] Lundberg, S. M., et al. (2020). From local explanations to global understanding with explainable AI for trees. *Nature Machine Intelligence*, 2(1), 56–67.  
[5] Kaggle Student Lifestyle Dataset. https://www.kaggle.com/datasets/steve1215rogg/student-lifestyle-dataset  
[6] Google OR-Tools CP-SAT Solver Documentation. https://developers.google.com/optimization/cp/cp_solver  
[7] JaidedAI EasyOCR Documentation. https://github.com/JaidedAI/EasyOCR

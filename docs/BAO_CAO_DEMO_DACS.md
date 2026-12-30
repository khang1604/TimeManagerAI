# BÁO CÁO ĐỒ ÁN CƠ SỞ: TRÍ TUỆ NHÂN TẠO

**Đề tài:** Xây dựng ứng dụng trợ lý cá nhân thông minh tự động xếp lịch học – ca làm việc và dự báo nguy cơ quá tải bằng kiến trúc Hybrid AI (**TimeManager AI**)

**Nhóm thực hiện:** Nhóm 2 (3 thành viên)  
**Hệ thống triển khai:** `https://timemanagerai.vercel.app/`

---

## LỜI CAM ĐOAN

Nhóm thực hiện xin cam đoan toàn bộ nội dung, mã nguồn cài đặt và kết quả thực nghiệm trong báo cáo đồ án cơ sở này là sản phẩm nghiên cứu, xây dựng nghiêm túc của nhóm. Mọi số liệu, tài liệu tham khảo và bộ dữ liệu đối chứng được trích dẫn đều ghi rõ nguồn gốc theo đúng quy định của Khoa Công nghệ Thông tin, Trường Đại học Công nghệ TP.HCM (HUTECH).

---

## MỤC LỤC

- Lời cam đoan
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
  - 3.1. Thiết kế hệ thống phần mềm và Cơ sở dữ liệu
  - 3.2. Dữ liệu thực nghiệm và Chiến lược chống rò rỉ dữ liệu
  - 3.3. Kết quả Đồ thị, Suy diễn tri thức và Tối ưu hóa lịch
  - 3.4. Kết quả Dự báo quá tải và Ablation Study
  - 3.5. Triển khai hệ thống Web và Kiểm thử đầu cuối
- Chương 4. KẾT LUẬN VÀ KIẾN NGHỊ
  - 4.1. Kết luận chung
  - 4.2. Hạn chế và Hướng phát triển
- TÀI LIỆU THAM KHẢO

---

## DANH MỤC CÁC KÝ HIỆU, CHỮ VIẾT TẮT

| Ký hiệu / Viết tắt | Ý nghĩa đầy đủ |
|---|---|
| AI | Artificial Intelligence (Trí tuệ nhân tạo) |
| BPE | Byte-Pair Encoding (Thuật toán tách từ thành token) |
| CP-SAT | Constraint Programming – Boolean Satisfiability (Bộ giải lập trình ràng buộc) |
| CSV | Comma-Separated Values (Định dạng dữ liệu dạng bảng) |
| LLM | Large Language Model (Mô hình ngôn ngữ lớn) |
| ML | Machine Learning (Học máy) |
| NLG | Natural Language Generation (Sinh ngôn ngữ tự nhiên) |
| NLU | Natural Language Understanding (Hiểu ngôn ngữ tự nhiên) |
| OCR | Optical Character Recognition (Nhận dạng ký tự quang học) |
| OULAD | Open University Learning Analytics Dataset |
| SHAP | SHapley Additive exPlanations |
| SSE | Sum of Squared Errors (Tổng bình phương sai số) |
| UML | Unified Modeling Language (Ngôn ngữ mô hình hóa thống nhất) |
| XAI | Explainable AI (Trí tuệ nhân tạo giải thích được) |

---

## DANH MỤC CÁC BẢNG

- Bảng 2.1. Ánh xạ các thuật toán trong môn học vào hệ thống TimeManager AI
- Bảng 2.2. Tập luật suy diễn tiến `R01–R07` phát hiện xung đột và quá tải
- Bảng 2.3. Danh sách 20 đặc trưng theo tuần phân nhóm cho mô hình Học máy
- Bảng 3.1. Cấu trúc bảng dữ liệu `schedule_events` trong Neon Postgres / SQLite
- Bảng 3.2. Phân bố dữ liệu và tỉ lệ chia tập theo `student_id`
- Bảng 3.3. Kết quả kiểm thử 8 kịch bản suy diễn bắt buộc (`TC01–TC08`)
- Bảng 3.4. So sánh hiệu năng 3 bộ giải tối ưu hóa trên `35` kịch bản kiểm thử độc lập
- Bảng 3.5. Ma trận nhầm lẫn của mô hình XGBoost (`P(2) >= 0.30`, `n = 450`)
- Bảng 3.6. So sánh hiệu năng 5 mô hình Học máy trên tập kiểm thử (`n = 450`)
- Bảng 3.7. Kết quả Ablation Study đánh giá đóng góp 20 đặc trưng (`n = 450`)

---

## DANH MỤC CÁC HÌNH VẼ, ĐỒ THỊ

- Hình 2.1. Kiến trúc hệ thống Hybrid AI 5 tầng của TimeManager AI
- Hình 2.2. Lưu đồ giải thuật tổng quan luồng xử lý từ đầu vào đến lưu trữ
- Hình 3.1. Biểu đồ Use Case tổng quát của hệ thống TimeManager AI
- Hình 3.2. Biểu đồ Tuần tự (Sequence Diagram) luồng phân tích và lưu lịch trình
- Hình 3.3. Biểu đồ cột so sánh Macro F1 và Recall lớp Cao giữa 5 mô hình Học máy
- Hình 3.4. Giao diện lịch tuần kiểu Google Calendar chạy thực tế trên `timemanagerai.vercel.app`

---

## Chương 1. TỔNG QUAN

### 1.1. Đặt vấn đề và Lý do chọn đề tài

Sinh viên đại học vừa học vừa làm bán thời gian thường xuyên đối mặt với bài toán sắp xếp giữa lịch học cố định tại trường và các ca làm việc linh hoạt bên ngoài. Trên thực tế, phần lớn rủi ro không chỉ nằm ở việc trùng giờ trực tiếp mà phát sinh từ **xung đột ngầm**: khoảng đệm giữa hai buổi quá ngắn, không đủ thời gian di chuyển giữa các địa điểm hoặc không đủ thời gian phục hồi sau môn học có độ khó cao. Một tình huống điển hình là sinh viên kết thúc môn học nặng lúc `11:30` tại trường nhưng nhận ca làm bắt đầu ngay lúc `11:30` tại cửa hàng cách đó `20 phút` di chuyển; dù hai khoảng thời gian nửa mở $[07:30, 11:30)$ và $[11:30, 15:30)$ không giao nhau về mặt toán học, lịch trình này vẫn bất khả thi về mặt vận hành và dễ gây kiệt sức tích lũy nếu lặp lại nhiều ngày.

Về mặt kỹ thuật, việc sử dụng các mô hình ngôn ngữ lớn (LLM) đơn lẻ để trực tiếp tính toán giờ giấc, kiểm tra ràng buộc và dự báo quá tải bộc lộ nhược điểm cố hữu là dễ phát sinh *ảo giác số học* và thiếu tính giải thích định lượng. Vì vậy, về **ý nghĩa khoa học và thực tiễn**, đề tài lựa chọn kiến trúc **Hybrid AI**: tận dụng LLM để hiểu tiếng Việt tự nhiên và sinh lời giải thích thân thiện, đồng thời giao toàn bộ khâu kiểm tra xung đột, suy diễn tri thức, tối ưu hóa lịch và dự báo quá tải cho các thuật toán AI xác định và Học máy giải thích được.

### 1.2. Các hướng tiếp cận liên quan

Các giải pháp hỗ trợ quản lý thời gian hiện nay chủ yếu chia thành hai hướng tách rời. Hướng thứ nhất là các ứng dụng lịch điện tử truyền thống (như Google Calendar), cho phép quản lý trực quan theo khung giờ nhưng chỉ kiểm tra trùng giờ cơ bản, chưa tự động suy diễn ngữ cảnh về độ nặng môn học hay thời gian di chuyển giữa các cơ sở. Hướng thứ hai là các trợ lý hội thoại dựa trên LLM thuần [1], tuy giao tiếp linh hoạt bằng ngôn ngữ tự nhiên nhưng không đảm bảo thỏa mãn 100% các ràng buộc cứng khi có nhiều ca làm đan xen. Trong lĩnh vực phân tích dữ liệu học tập (*Learning Analytics*), các nghiên cứu trên *Open University Learning Analytics Dataset (OULAD)* [6] và *Student Lifestyle Dataset* [5] cho thấy cường độ học tập, thiếu ngủ và mật độ hạn nộp bài có tương quan chặt chẽ với nguy cơ căng thẳng, khẳng định vai trò thiết yếu của các đặc trưng tích lũy theo tuần trong dự báo sớm quá tải.

### 1.3. Nhiệm vụ đồ án

#### 1.3.1. Mục tiêu nghiên cứu
1. Xây dựng bộ nhận thức đa phương thức trích xuất chuẩn xác sự kiện từ văn bản tiếng Việt, tệp CSV và ảnh chụp bảng lịch/phân ca.
2. Cài đặt mô hình **Đồ thị xung đột**, **Mạng ngữ nghĩa + Suy diễn tiến (`R01–R07`)** và bộ giải **OR-Tools CP-SAT** [3] để phát hiện xung đột ẩn và đề xuất ca thay thế hợp lệ.
3. Huấn luyện mô hình **XGBoost** [2] phân loại 3 mức nguy cơ quá tải (`0` Thấp, `1` Trung bình, `2` Cao) trên 20 đặc trưng tuần, hướng tới mục tiêu tham khảo **Macro F1 $\ge 0.80$** và **Recall lớp Cao $\ge 0.85$**, đi kèm giải thích cục bộ bằng **SHAP** [7].
4. Thiết kế và triển khai hoàn chỉnh hệ thống web thực tế kết nối cơ sở dữ liệu bền vững.

#### 1.3.2. Đối tượng và Phạm vi giới hạn
- **Đối tượng nghiên cứu:** Lịch học, ca làm việc và trạng thái tải theo tuần của sinh viên đại học vừa học vừa làm (chu kỳ 15 tuần học kỳ); đơn vị dự báo chính là sinh viên-tuần.
- **Phạm vi giới hạn:** Hệ thống đóng vai trò hỗ trợ ra quyết định và cảnh báo sớm nguy cơ quá tải; không chẩn đoán bệnh lý y khoa, không tự ý thay đổi lịch làm việc tại doanh nghiệp khi chưa có sự xác nhận của người dùng và không huấn luyện lại LLM từ đầu.

### 1.4. Cấu trúc đồ án

Báo cáo được tổ chức thành 4 chương:
- **Chương 1. TỔNG QUAN:** Trình bày tính cấp thiết, các hướng tiếp cận liên quan, mục tiêu, đối tượng, phạm vi giới hạn và cấu trúc đồ án.
- **Chương 2. CƠ SỞ LÝ THUYẾT:** Trình bày kiến trúc Hybrid AI 5 tầng, cơ chế chia token và trích xuất NLU/OCR, mô hình toán học của Đồ thị xung đột, Suy diễn tiến, tìm kiếm tối ưu CP-SAT và các mô hình Học máy dự báo quá tải.
- **Chương 3. KẾT QUẢ THỰC NGHIỆM:** Trình bày hồ sơ thiết kế phần mềm theo chuẩn UML, thiết kế cơ sở dữ liệu, quy trình dữ liệu chống rò rỉ, kết quả thực nghiệm chi tiết (RQ1–RQ5) và kiểm thử hệ thống web thực tế.
- **Chương 4. KẾT LUẬN VÀ KIẾN NGHỊ:** Tổng kết các kết quả đạt được, chỉ ra hạn chế hiện tại và đề xuất hướng phát triển tiếp theo.

---

## Chương 2. CƠ SỞ LÝ THUYẾT

### 2.1. Kiến trúc tổng quan hệ thống Hybrid AI

Hệ thống **TimeManager AI** áp dụng kiến trúc tác tử **Hybrid AI** gồm 5 tầng xử lý tuần tự như Hình 2.1, tách biệt rõ ràng giữa tầng nhận thức/giao tiếp bằng ngôn ngữ tự nhiên và tầng tính toán/suy luận xác định (Bảng 2.1).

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
| Tác tử điều phối | Hybrid AI Agent (mô hình PEAS) | Điều phối tuần tự nhận thức, suy luận, tối ưu và lưu trữ |
| Tầng Nhận thức | `Qwen/Qwen3-4B-Instruct-2507`, `EasyOCR` | Trích xuất sự kiện đa phương thức sang JSON chuẩn `Pydantic` |
| Tầng Đồ thị | Greedy Graph Coloring | Biểu diễn cạnh cứng/mềm và phân nhóm sự kiện xung đột |
| Tầng Tri thức | Mạng ngữ nghĩa, Forward Chaining | Suy diễn lặp tới điểm cố định trên 7 luật Horn (`R01–R07`) |
| Tầng Tối ưu | Greedy, Hill Climbing, OR-Tools CP-SAT | Chọn ca làm thay thế thỏa mãn ràng buộc cứng |
| Tầng Học máy | Naive Bayes, K-Means, XGBoost + SHAP | Phân cụm, dự báo 3 mức quá tải và giải thích cục bộ |

Luồng xử lý tổng quát của một phiên tương tác từ lúc tiếp nhận đầu vào đến khi cập nhật cơ sở dữ liệu được minh họa qua Hình 2.2.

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
    J --> K["Hiển thị lịch tuần, cảnh báo & lưu DB khi xác nhận"]
```

*Hình 2.2. Lưu đồ giải thuật tổng quan luồng xử lý từ đầu vào đến lưu trữ*

### 2.2. Tầng Nhận thức ngôn ngữ và hình ảnh

#### 2.2.1. Chia token và trích xuất văn bản tự nhiên (NLU / NLG)
Mô hình ngôn ngữ lớn `Qwen/Qwen3-4B-Instruct-2507` [1] (kiến trúc Transformer Decoder-only) được nạp lượng tử hóa **4-bit FP16** trên GPU Tesla T4, chiếm `5.857 MiB / 15.360 MiB` VRAM. Trước khi đưa câu nhập tiếng Việt vào mô hình, hệ thống không cắt chuỗi thủ công mà sử dụng **`AutoTokenizer`** (thuật toán **Byte-level BPE**) kết hợp hàm `apply_chat_template(..., enable_thinking=False)` để đóng gói ngữ cảnh gồm: thông điệp `system` (vai trò và quy tắc), tối đa `8` lượt hội thoại gần nhất (`history[-8:]`) và thông điệp `user` hiện tại thành tensor `input_ids`.

Trong khâu trích xuất NLU, tham số sinh được cố định ở `do_sample=False`, `max_new_tokens=600` nhằm buộc LLM trả về mảng JSON gọn (`title`, `type`, `days`, `start`, `end`, `diff`, `loc`, `fixed`). Sau đó hàm mở rộng chuyển đổi sang đối tượng `ScheduleEvent` (múi giờ `+07:00`) và kiểm tra tính hợp lệ (`end_at > start_at`) bằng **Pydantic**. Đối với nhánh hội thoại (`max_new_tokens=256`, `temperature=0.6`, `top_p=0.9`), hệ thống áp dụng tầng kiểm soát phạm vi (`_is_out_of_scope_query`) để chặn các câu hỏi ngoài lề và bộ lọc loại bỏ ký tự nhiễu.

#### 2.2.2. Trích xuất bảng lịch từ hình ảnh (OCR + LLM Adapter)
Nhánh thị giác sử dụng kiến trúc Adapter tách biệt công cụ nhận dạng chữ `EasyOCR` [4] để trích xuất văn bản thô từ ảnh bảng lịch/phân ca nhiều người, sau đó chuyển văn bản OCR qua `Qwen3-4B` để chuẩn hóa thành danh sách sự kiện `ScheduleEvent` kèm địa điểm và khung giờ thực tế. Thiết kế này giúp tận dụng chung một mô hình LLM trong bộ nhớ GPU T4 mà không cần nạp thêm mô hình thị giác nặng trong lúc vận hành web.

### 2.3. Biểu diễn đồ thị xung đột và Tô màu đồ thị

#### 2.3.1. Mô hình toán học đồ thị xung đột
Lịch trình trong tuần được biểu diễn dưới dạng đồ thị vô hướng $G = (V, E)$, với mỗi sự kiện là một đỉnh $v_i \in V$ mang khoảng thời gian nửa mở $[s_i, e_i)$ và tập cạnh $E = E_h \cup E_s$. Điều kiện tồn tại cạnh cứng ($E_h$) và khoảng đệm hiệu dụng ($r$) giữa hai sự kiện liên tiếp được xác định theo các phương trình (2.1) và (2.2):

$$\text{Overlap}(v_i, v_j) \iff \max(s_i, s_j) < \min(e_i, e_j) \qquad (2.1)$$

$$r = g - T_{\text{move}}(loc_i, loc_j), \qquad D = \max(0, B - r) \qquad (2.2)$$

Trong đó $g = s_j - e_i$ (phút) là khoảng trống thời gian giữa hai sự kiện liên tiếp, $T_{\text{move}}$ (phút) là thời gian di chuyển giữa hai địa điểm, $B$ (phút) là ngưỡng nghỉ tối thiểu ($B = 45$ phút đối với buổi thường và $B = 60$ phút sau môn học nặng có độ khó $\ge 4$), và $D$ (phút) là thời gian nghỉ bị thiếu hụt. Cạnh cứng nối hai đỉnh khi $\text{Overlap}(v_i, v_j)$ đúng hoặc $g < T_{\text{move}}$; cạnh mềm ($E_s$) nối hai đỉnh khi $g \ge T_{\text{move}}$ nhưng $D > 0$.

#### 2.3.2. Thuật toán tô màu và ước lượng thời gian di chuyển
Hệ thống cài đặt thuật toán **Greedy Graph Coloring** để phân nhóm các sự kiện xung đột và đối chứng hai chiến lược duyệt đỉnh: **thứ tự tự nhiên** và **thứ tự bậc giảm dần (Welsh-Powell)**. Thời gian di chuyển $T_{\text{move}}$ được tính thống nhất qua hàm `estimate_travel_minutes()` theo thứ tự ưu tiên: trả về `0` phút nếu hai sự kiện cùng địa điểm hoặc cùng mã tòa nhà (ví dụ `E1-08.16` và `E1-08.14`); tra theo bảng `travel_lookup` nếu có khai báo sẵn; và áp dụng ngưỡng an toàn mặc định `20` phút đối với các cặp địa điểm khác nhau còn lại.

### 2.4. Mạng ngữ nghĩa và Suy diễn tiến

#### 2.4.1. Mạng ngữ nghĩa ngữ cảnh
Tri thức miền được tổ chức bằng mạng ngữ nghĩa gồm các nút thực thể (`Sinh viên`, `Môn học`, `Ca làm`, `Địa điểm`) và các cung quan hệ (`tham gia`, `đăng ký`, `di chuyển`) nhằm truy xuất thuộc tính độ nặng của môn học và thời gian di chuyển giữa các địa điểm.

#### 2.4.2. Động cơ suy diễn tiến trên tập luật Horn
Động cơ suy diễn tiến (*Forward Chaining*) duyệt lặp các sự kiện tới điểm cố định (*fixed-point*) trên 7 luật Horn (`R01–R07`) được trình bày ở Bảng 2.2.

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
- **Greedy Heuristic:** Sắp xếp ứng viên ca làm theo độ ưu tiên và chọn lần lượt theo tham lam, tốc độ thực thi rất nhanh nhưng không quay lui khi gặp xung đột dây chuyền.
- **Hill Climbing (Random Restart):** Xuất phát từ nghiệm ban đầu, duyệt các lân cận (đổi ca, đổi ngày, thay bằng ca khả dụng) nhằm cực tiểu hóa hàm đánh giá $F(S)$ theo phương trình (2.3), kết hợp khởi động lại ngẫu nhiên để tránh cực trị địa phương:

$$F(S) = w_1 P_h + w_2 C_s + w_3 P_f + w_4 P_c \qquad (2.3)$$

Trong đó $P_h$ là số vi phạm ràng buộc cứng, $C_s$ là số vi phạm mềm, $P_f$ là mức phạt thiếu nghỉ và $P_c$ là độ sai lệch so với ca mong muốn; $w_1, w_2, w_3, w_4$ là các trọng số phạt tương ứng.

#### 2.5.2. Lập trình ràng buộc OR-Tools CP-SAT
Bộ giải tối ưu chính sử dụng **OR-Tools CP-SAT** [3] với biến quyết định nhị phân $x(i, s) \in \{0, 1\}$ (chọn hoặc không chọn ca làm $s$ cho vị trí $i$). Hệ thống áp đặt các ràng buộc cứng (giữ nguyên lịch học cố định, không chồng lấn thời gian, đảm bảo đủ $T_{\text{move}}$, chỉ chọn ca khả dụng) và tối thiểu hóa hàm mục tiêu mềm (2.4):

$$\min Z = \alpha P_{\text{gap}} + \beta P_{\text{load}} + \gamma P_{\text{change}} + \delta P_{\text{late}} \qquad (2.4)$$

Trong đó $P_{\text{gap}}$, $P_{\text{load}}$, $P_{\text{change}}$ và $P_{\text{late}}$ lần lượt biểu thị hình phạt cho khoảng nghỉ thiếu, tải ngày vượt ngưỡng, số lần thay đổi ca và số ca làm muộn sau 21 giờ; $\alpha, \beta, \gamma, \delta$ là các hệ số trọng số.

### 2.6. Học máy dự báo quá tải và Giải thích cục bộ

#### 2.6.1. Kỹ thuật trích xuất 20 đặc trưng theo tuần
Từ tập sự kiện `ScheduleEvent` trong một tuần của sinh viên, hàm `extract_weekly_features()` tính toán thành **vector 20 đặc trưng số** chia làm 5 nhóm như Bảng 2.3.

**Bảng 2.3.** Danh sách 20 đặc trưng theo tuần phân nhóm cho mô hình Học máy

| Nhóm đặc trưng | Số lượng | Tên đặc trưng và ý nghĩa |
|---|---:|---|
| Thời lượng hoạt động | 3 | `study_hours_week` (giờ học), `work_hours_week` (giờ làm), `total_active_hours` (tổng giờ) |
| Độ nặng học tập | 2 | `heavy_study_ratio` (tỷ lệ giờ môn nặng), `heavy_course_count` (số buổi học nặng) |
| Đệm nghỉ & Di chuyển | 4 | `short_gap_count` (số lần nghỉ ngắn), `min_gap_minutes` (đệm nhỏ nhất), `rest_deficit_minutes` (tổng phút nghỉ thiếu), `travel_minutes_week` (tổng phút di chuyển) |
| Cường độ ngày & Mật độ | 5 | `late_shift_count` (số ca sau 21h), `long_day_count` (ngày $\ge 10$h), `max_daily_hours` (ngày bận nhất), `consecutive_active_days` (ngày liên tiếp), `rest_days` (số ngày nghỉ) |
| Hạn nộp & Tích lũy trượt | 6 | `deadline_count` (hạn nộp tuần), `deadlines_next_48h` (hạn nộp 48h tới), `rolling_3d_hours` (giờ trượt 3 ngày), `rolling_7d_hours` (giờ trượt 7 ngày), `prev_week_hours` (giờ tuần trước), `weekly_load_change` (biến động tải tuần) |

#### 2.6.2. Các mô hình Học máy và Giải thích SHAP
Hệ thống cài đặt từ đầu bằng NumPy hai thuật toán **Gaussian Naive Bayes** theo công thức phân loại (2.5) (có cộng hằng số ổn định phương sai) và **K-Means** tối thiểu hóa tổng bình phương sai số (2.6) với bộ chuẩn hóa chỉ khớp trên tập huấn luyện:

$$\hat{y} = \arg\max_{c \in \{0,1,2\}} \left[ \log P(c) + \sum_{j=1}^{20} \log P(x_j \mid c) \right] \qquad (2.5)$$

$$\min \text{SSE} = \sum_{k=1}^{K} \sum_{x_i \in C_k} \| x_i - \mu_k \|_2^2 \qquad (2.6)$$

Mô hình dự báo chính sử dụng **XGBoost** [2] (kiến trúc *Gradient Boosted Decision Trees*: `n_estimators=180`, `max_depth=4`, `learning_rate=0.06`, `subsample=0.85`, `colsample_bytree=0.85`, hàm mục tiêu `multi:softprob` 3 lớp), kết hợp tinh chỉnh ngưỡng `P(lớp 2) >= 0.30` trên tập kiểm định để ưu tiên Recall lớp Cao. Để minh bạch quyết định dự báo, **SHAP `TreeExplainer`** [7] phân rã xác suất đầu ra thành đóng góp cộng tính của từng đặc trưng và trích xuất Top-3 yếu tố ảnh hưởng lớn nhất hiển thị lên giao diện.

---

## Chương 3. KẾT QUẢ THỰC NGHIỆM

### 3.1. Thiết kế hệ thống phần mềm và Cơ sở dữ liệu

#### 3.1.1. Mô hình hóa chức năng và tuần tự xử lý (UML)
Hệ thống hỗ trợ sinh viên tương tác qua 4 ca sử dụng chính được thể hiện ở Hình 3.1, và luồng phối hợp chi tiết giữa giao diện web, máy chủ AI và cơ sở dữ liệu được minh họa qua Biểu đồ Tuần tự ở Hình 3.2.

```mermaid
flowchart LR
    SV(["Sinh viên"])
    UC1(["Nhập lịch tiếng Việt / CSV"])
    UC2(["Tải ảnh bảng lịch"])
    UC3(["Xem xung đột, lịch đề xuất & SHAP"])
    UC4(["Xác nhận lưu & đối chiếu lịch"])
    SV --> UC1
    SV --> UC2
    SV --> UC3
    SV --> UC4
```

*Hình 3.1. Biểu đồ Use Case tổng quát của hệ thống TimeManager AI*

```mermaid
sequenceDiagram
    actor SV as Sinh viên
    participant Web as Web Vercel (index.html)
    participant API as FastAPI Colab (server.py)
    participant AI as Hybrid AI (Qwen3 + CP-SAT + XGBoost)
    participant DB as Neon Postgres (/api/schedule)

    SV->>Web: Nhập lịch hoặc tải ảnh bảng ca
    Web->>DB: GET lịch đã lưu (sv_id)
    Web->>API: POST /api/analyze-text (hoặc /analyze-image)
    API->>AI: Trích xuất NLU/OCR + Graph + Rules + CP-SAT + SHAP
    AI-->>API: Kết quả lịch đề xuất, cảnh báo, giải thích
    API-->>Web: Trả JSON phản hồi
    Web-->>SV: Hiển thị lịch tuần Google Calendar & biểu đồ SHAP
    SV->>Web: Bấm "Lưu lịch"
    Web->>DB: POST lưu các sự kiện đã xác nhận
    DB-->>Web: Xác nhận lưu thành công
```

*Hình 3.2. Biểu đồ Tuần tự (Sequence Diagram) luồng phân tích và lưu lịch trình*

#### 3.1.2. Thiết kế cơ sở dữ liệu
Các sự kiện sau khi người dùng xác nhận được lưu trữ bền vững trong bảng `schedule_events` (hỗ trợ đồng thời **Neon Postgres** trên môi trường Vercel và **SQLite** ở môi trường cục bộ) với cấu trúc như Bảng 3.1.

**Bảng 3.1.** Cấu trúc bảng dữ liệu `schedule_events` trong Neon Postgres / SQLite

| Tên cột | Kiểu dữ liệu | Ràng buộc | Mô tả |
|---|---|---|---|
| `event_id` | `TEXT` | `PRIMARY KEY` | Mã định danh duy nhất của sự kiện |
| `student_id` | `TEXT` | `NOT NULL` | Mã sinh viên (mặc định `SV001`) |
| `title` | `TEXT` | `NOT NULL` | Tên môn học hoặc ca làm việc |
| `event_type` | `TEXT` | `NOT NULL` | Phân loại (`study`, `work`, `personal`) |
| `start_at` | `TEXT` | `NOT NULL` | Thời điểm bắt đầu (ISO-8601 `+07:00`) |
| `end_at` | `TEXT` | `NOT NULL` | Thời điểm kết thúc (ISO-8601 `+07:00`) |
| `difficulty` | `INTEGER` | `NULL` | Độ nặng môn học (`1–5`) |
| `location_id` | `TEXT` | `NULL` | Địa điểm học hoặc làm việc |
| `is_fixed` | `INTEGER` | `DEFAULT 0` | Cờ cố định (`1`: không được dời, `0`: linh hoạt) |
| `priority` | `INTEGER` | `DEFAULT 3` | Mức độ ưu tiên (`1` cao nhất) |
| `source` | `TEXT` | `DEFAULT 'web'` | Nguồn tạo (`qwen3_4b`, `vision_parser`, `solver`, `web`) |
| `status` | `TEXT` | `DEFAULT 'confirmed'` | Trạng thái xác nhận (`confirmed` / `draft`) |

### 3.2. Dữ liệu thực nghiệm và Chiến lược chống rò rỉ dữ liệu

#### 3.2.1. Bộ dữ liệu dự báo quá tải theo tuần
Bộ dữ liệu gồm `3.000` mẫu sinh viên-tuần (`200` sinh viên $\times$ `15` tuần) được xây dựng bằng cách lấy mẫu trực tiếp từ phân phối tham khảo của *Student Lifestyle Dataset* [5] và *OULAD* [6], kết hợp ma trận di chuyển `travel_matrix.csv`. Để chống rò rỉ dữ liệu (*data leakage*), dữ liệu được chia theo **Group Split theo `student_id`** (`70% / 15% / 15%`, không có sinh viên nào xuất hiện ở cả 2 tập) như Bảng 3.2, đồng thời kiểm chứng chéo theo **Time Split** (Tuần 1–10 Train: `2.000`, Tuần 11–12 Val: `400`, Tuần 13–15 Test: `600`).

**Bảng 3.2.** Phân bố dữ liệu và tỉ lệ chia tập theo `student_id`

| Tập dữ liệu | Tỉ lệ | Số sinh viên | Số mẫu | Nhãn `0` (Thấp) | Nhãn `1` (Trung bình) | Nhãn `2` (Cao) |
|---|---:|---:|---:|---:|---:|---:|
| Train | 70% | 140 | 2.100 | 858 | 714 | 528 |
| Validation | 15% | 30 | 450 | 182 | 168 | 100 |
| Test | 15% | 30 | 450 | 160 | 168 | 122 |

#### 3.2.2. Bộ kịch bản kiểm thử suy diễn và tối ưu
Hệ thống sử dụng `8` kịch bản suy diễn bắt buộc (`TC01–TC08`) và `50` kịch bản xung đột (`15` tuning, `35` test độc lập) sinh từ `cpsat_50_conflict_scenarios.csv` để đánh giá các bộ giải tối ưu hóa lịch.

### 3.3. Kết quả Đồ thị, Suy diễn tri thức và Tối ưu hóa lịch

#### 3.3.1. Đồ thị xung đột và Suy diễn tiến
Trên đồ thị kiểm thử gồm `18` đỉnh và `126` cạnh, cả hai chiến lược tô màu **Greedy thứ tự tự nhiên** (`0.072 ms`) và **Greedy bậc giảm dần** (`0.069 ms`) đều tô màu hợp lệ với `12` màu. Về suy diễn tri thức, hệ thống vượt qua **8/8 kịch bản bắt buộc (`TC01–TC08`)** như tổng hợp ở Bảng 3.3.

**Bảng 3.3.** Kết quả kiểm thử 8 kịch bản suy diễn bắt buộc (`TC01–TC08`)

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

#### 3.3.2. So sánh hiệu năng các bộ giải tối ưu
Kết quả thực nghiệm trên `35` kịch bản kiểm thử độc lập ở Bảng 3.4 cho thấy **OR-Tools CP-SAT** đạt tỉ lệ khả thi cao nhất (`94.3%`) và giảm **`53.7%`** chi phí phạt so với `Greedy`, giảm **`41.5%`** so với `Hill Climbing` trong thời gian trung bình chỉ `49.05 ms`.

**Bảng 3.4.** So sánh hiệu năng 3 bộ giải tối ưu hóa trên `35` kịch bản kiểm thử độc lập

| Bộ giải | Feasible Rate | Chi phí phạt TB (Objective) | Thời gian giải TB (ms) | Mức giảm phạt của CP-SAT |
|---|---:|---:|---:|---|
| **OR-Tools CP-SAT** | **94.3%** | **99.14** | 49.05 | Tối ưu nhất |
| Hill Climbing | 91.4% | 169.43 | 32.55 | Giảm **41.5%** |
| Greedy Heuristic | 91.4% | 214.29 | 0.13 | Giảm **53.7%** |

### 3.4. Kết quả Dự báo quá tải và Ablation Study

#### 3.4.1. Ma trận nhầm lẫn và So sánh 5 mô hình Học máy
Trên tập `Test` độc lập (`n = 450`), mô hình **XGBoost (`P(2) >= 0.30`)** đạt **Macro F1 = `81.87%`** ($\ge 80\%$) và **Recall lớp Cao = `87.70%`** ($\ge 85\%$), đặc biệt **không có bất kỳ lỗi nhầm chéo cực nào giữa lớp Thấp (`0`) và lớp Cao (`2`)** (Bảng 3.5).

**Bảng 3.5.** Ma trận nhầm lẫn của mô hình XGBoost (`P(2) >= 0.30`, `n = 450`)

| Thực tế \ Dự đoán | Lớp `0` (Thấp) | Lớp `1` (Trung bình) | Lớp `2` (Cao) | Tổng thực tế | Recall |
|---|---:|---:|---:|---:|---:|
| Lớp `0` (Thấp) | **126** | 34 | 0 | 160 | 78.75% |
| Lớp `1` (Trung bình) | 14 | **133** | 21 | 168 | 79.17% |
| Lớp `2` (Cao) | **0** | 15 | **107** | 122 | **87.70%** |
| Tổng dự đoán | 140 | 182 | 128 | 450 | Acc: 81.33% |

So sánh trực tiếp với 4 mô hình đối chứng (Hình 3.3 và Bảng 3.6), **XGBoost** đạt Recall lớp Cao vượt trội từ **+5.73** đến **+13.93 điểm phần trăm**, đáp ứng tốt nhất yêu cầu không bỏ sót sinh viên quá tải nặng.

```mermaid
xychart-beta
    title "So sánh Macro F1 và Recall lớp Cao (%) trên tập Test (n = 450)"
    x-axis ["XGBoost (Tuned)", "LogisticReg", "RandomForest", "DecisionTree", "NaiveBayes"]
    y-axis "Tỉ lệ (%)" 60 --> 95
    bar [81.87, 82.59, 80.27, 78.27, 74.98]
    bar [87.70, 81.97, 77.87, 73.77, 73.77]
```

*Hình 3.3. Biểu đồ cột so sánh Macro F1 (cột 1) và Recall lớp Cao (cột 2) giữa 5 mô hình Học máy*

**Bảng 3.6.** So sánh hiệu năng 5 mô hình Học máy trên tập kiểm thử (`n = 450`)

| Mô hình | Accuracy | Macro F1 | Recall lớp Cao (`2`) | Thời gian train (s) |
|---|---:|---:|---:|---:|
| **XGBoost (Đề xuất, `P(2)>=0.30`)** | 81.33% | 81.87% | **87.70%** | 0.406 |
| Logistic Regression | **82.22%** | **82.59%** | 81.97% | 0.032 |
| Random Forest | 79.56% | 80.27% | 77.87% | 0.328 |
| Decision Tree | 77.56% | 78.27% | 73.77% | 0.013 |
| Naive Bayes tự cài (NumPy) | 74.22% | 74.98% | 73.77% | 0.001 |

#### 3.4.2. Kết quả Ablation Study (`EXP01–EXP05`)
Kết quả Bảng 3.7 chứng minh việc bổ sung nhóm đặc trưng đệm nghỉ, di chuyển và tích lũy trượt 3/7 ngày (`EXP05`) giúp tăng **+9.66 điểm % Macro F1** và **+18.86 điểm % Recall lớp Cao** so với chỉ dùng giờ học/làm (`EXP01`).

**Bảng 3.7.** Kết quả Ablation Study đánh giá đóng góp 20 đặc trưng (`n = 450`)

| Thí nghiệm | Số đặc trưng | Accuracy | Macro F1 | Recall lớp Cao (`2`) |
|---|---:|---:|---:|---:|
| `EXP01_Hours` | 3 | 72.67% | 73.16% | 63.11% |
| `EXP02_Difficulty` | 5 | 73.11% | 73.70% | 65.57% |
| `EXP03_RestTravel` | 14 | 81.11% | 81.65% | 81.15% |
| `EXP04_Deadlines` | 16 | 80.89% | 81.43% | 79.51% |
| **`EXP05_RollingTemporal`** | **20** | **82.22%** | **82.82%** | **81.97%** |

### 3.5. Triển khai hệ thống Web và Kiểm thử đầu cuối

#### 3.5.1. Kiến trúc triển khai thực tế
Giao diện người dùng được triển khai trên **Vercel** (`https://timemanagerai.vercel.app/`) kết nối **Neon Postgres** lưu trữ lịch xác nhận; tầng xử lý AI chạy qua **FastAPI** trên **Google Colab GPU T4** (`Qwen/Qwen3-4B-Instruct-2507` + `EasyOCR` + `CP-SAT` + `XGBoost`). Giao diện lịch tuần được thiết kế theo dạng **Google Calendar** (trục giờ liên tục `06:00–23:00` cho 7 ngày trong tuần với 3 tab chuyển nhanh *Lịch đề xuất* / *Lịch hiện tại* / *Lịch đã lưu* và hỗ trợ cả Light Mode / Dark Mode).

#### 3.5.2. Kết quả kiểm thử phần mềm và giao diện
Toàn bộ **`30/30`** bài kiểm thử đơn vị và tích hợp (`pytest`) đạt **100% PASS**. Kiểm thử trực tiếp trên giao diện web thực tế xác nhận hệ thống trích xuất chuẩn xác lịch học/làm tiếng Việt, nhận diện đúng phòng học cùng tòa nhà (`E1-08.16` và `E1-08.14` có thời gian di chuyển `0` phút), tự động đề xuất ca thay thế hiển thị trực quan trên trục thời gian, vẽ biểu đồ SHAP 3 yếu tố và lưu trữ bền vững trên Neon Postgres.

*(Lưu ý khi xuất ra Word/Docs: chèn ảnh chụp màn hình giao diện Google Calendar thực tế trên `timemanagerai.vercel.app` vào vị trí Hình 3.4 dưới đây.)*

*Hình 3.4. Giao diện lịch tuần kiểu Google Calendar chạy thực tế trên `timemanagerai.vercel.app`*

---

## Chương 4. KẾT LUẬN VÀ KIẾN NGHỊ

### 4.1. Kết luận chung

Đồ án đã hoàn thành toàn bộ các mục tiêu đề ra khi xây dựng và triển khai thành công trợ lý xếp lịch thông minh **TimeManager AI** theo kiến trúc **Hybrid AI**. Việc kết hợp `Qwen3-4B` cho tầng nhận thức – giao tiếp với các thuật toán AI xác định (**Graph Coloring**, **Forward Chaining**, **OR-Tools CP-SAT**, **XGBoost + SHAP**) đã giải quyết triệt để tình trạng ảo giác số học của LLM thuần. Kết quả thực nghiệm khẳng định mô hình dự báo đạt **Macro F1 = 81.87%**, **Recall lớp Cao = 87.70%**, không mắc lỗi nhầm chéo cực (`0 <-> 2`), bộ giải **CP-SAT** giảm **53.7%** chi phí phạt so với thuật toán tham lam, và sản phẩm web đã vận hành ổn định trong kiểm thử đầu cuối.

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
[3] Google OR-Tools CP-SAT Solver Documentation. https://developers.google.com/optimization/cp/cp_solver  
[4] JaidedAI EasyOCR Documentation. https://github.com/JaidedAI/EasyOCR  
[5] Kaggle Student Lifestyle Dataset. https://www.kaggle.com/datasets/steve1215rogg/student-lifestyle-dataset  
[6] Kuzilek, J., Hlosta, M., & Zdrahal, Z. (2017). Open University Learning Analytics Dataset. *Scientific Data*, 4, 170171.  
[7] Lundberg, S. M., et al. (2020). From local explanations to global understanding with explainable AI for trees. *Nature Machine Intelligence*, 2(1), 56–67.

# Tài liệu khởi tạo & Ghi chú Kiến trúc — TimeManager AI

## 1. Quyết định mô hình trên Google Colab
- **LLM chính (Text/NLU/NLG):** `Qwen/Qwen3-4B-Instruct-2507`
  - Chế độ non-thinking, context window 256K, phù hợp chạy trên Colab T4 (15GB VRAM) ở 4-bit/BF16.
  - Vai trò: Trích xuất text sang JSON (Pydantic/JSON Schema), hỏi đáp chatbox tiếng Việt, diễn giải kết quả từ Rule Engine & SHAP.
  - **Lưu ý quan trọng:** Đây là mô hình **text-only**, không đọc được ảnh. Nhánh `vision_parser` (RQ6 — đọc ảnh bảng phân ca nhiều người) cần tách riêng VLM (vd. `Qwen2.5-VL` / `Qwen3-VL` / `Gemini Vision`) hoặc OCR bảng rồi chuyển text sang `Qwen3-4B-Instruct-2507`.

## 2. Nguồn Dataset & Trạng thái tải về (`data/raw/` & Google Drive `raw/`)
1. **Toronto Exam Timetabling (`data/raw/toronto/`):** `Toronto.zip`, `Nott.zip`, `ExamTimetableEvaluation.zip` từ `people.cs.nott.ac.uk/pszrq/`. Đã đẩy lên Drive (`1UNU2E86QSrN-oTq93C_6Jc9l5gCsZUn7`).
2. **INRC-II (`data/raw/inrc2/`):** `DynamicNurseScheduler-master.zip` (16.07 MB) từ GitHub (`jiaodaxiaozi/DynamicNurseScheduler`). Đã đẩy lên Drive (`1Z6-Al7ry4qcHSTmS-Z42Om3Lf7W0A-dv`).
3. **StudentLife – Dartmouth (`data/raw/studentlife/`):** `dataset_rds.zip` (230.47 MB) từ Zenodo record `3529253` (domain gốc `studentlife.cs.dartmouth.edu` hiện lỗi DNS). Đã đẩy lên Drive (`1QjjvOnSVq4duZg26wkr5H7Sh5P0njqSo`).
4. **Student Lifestyle (`data/raw/student_lifestyle/`):** `bronze.parquet`, `gold.parquet`, `README.md` từ Hugging Face `Carson-Shively/student-lifestyle`. Đã đẩy lên Drive (`1loKTAQAcJG_yNfgjWd7E-MdrZq2YiT0F`).
5. **OULAD (`data/raw/oulad/`):** `anonymisedData.zip` (46.75 MB) từ Figshare (`ndownloader.figshare.com/files/8606371`). Đã đẩy lên Drive (`1cSm0PO6wXpXo-kMEjyIjFvKdW0QiB87u`).
6. **ATUS (`data/raw/atus/`):** `bls.gov` trả về `403 Forbidden` khi truy cập tự động (chưa tải được qua CLI; cần tải thủ công qua trình duyệt nếu cần).

## 3. Lưu ý đối chiếu Drive (`data/drive_reference/`)
- `training_dataset_3000.csv` hiện có **3.150 dòng mẫu ngày** (30 sinh viên × 15 tuần × 7 ngày), trong đó `1.519` dòng gắn nhãn `split=unused_buffer`. Cần chốt lại với nhóm xem giữ mẫu ngày hay sinh lại **3.000 mẫu tuần** (200 sinh viên × 15 tuần) như đề cương thiết kế.

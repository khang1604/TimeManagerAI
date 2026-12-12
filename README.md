# TimeManager AI

Đồ án môn Trí tuệ Nhân tạo — Nhóm 2.
Ứng dụng trợ lý cá nhân thông minh tự động xếp lịch học – ca làm việc và dự báo nguy cơ quá tải bằng thuật toán đồ thị, suy diễn tri thức, lập trình ràng buộc CP-SAT và học máy XGBoost.

## Cấu trúc thư mục hiện tại (Giai đoạn khởi tạo dữ liệu & tài liệu)
- `docs/`: Tài liệu đề cương, ghi chú kiến trúc, đối chiếu dataset.
- `data/raw/`: Dữ liệu gốc tải từ các nguồn công khai (`toronto`, `inrc2`, `studentlife`, `student_lifestyle`, `oulad`, `atus`).
- `data/drive_reference/`: Bản sao 5 file CSV từ thư mục Google Drive `Dataset_DoAn_AI_CPSAT_XGBoost`.
- `data/local/`, `data/synthetic/`, `data/processed/`, `data/benchmarks/`: Thư mục dữ liệu phục vụ xử lý và đánh giá.
- `models/`, `tests/`: Thư mục lưu mô hình và kiểm thử (chưa triển khai code).

## Môi trường mục tiêu
- **Google Colab (GPU T4)** cho phần LLM/VLM (`Qwen/Qwen3-4B-Instruct-2507` cho NLU/NLG text & chuẩn hóa JSON; tách riêng VLM/OCR cho nhánh ảnh bảng phân ca).
- **Python**: OR-Tools (CP-SAT), XGBoost, SHAP, Scikit-learn, Pydantic.

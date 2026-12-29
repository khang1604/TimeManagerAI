# KẾ HOẠCH THU THẬP LỖI, HUẤN LUYỆN (TRAIN) VÀ KIỂM ĐỊNH (VALIDATION) — TimeManager AI

> **Bối cảnh:** Trong buổi thuyết trình, mô hình ngôn ngữ (`Qwen/Qwen3-4B-Instruct-2507`) trả lời một số tình huống thực tế bị **lệch trọng tâm** (tự tư vấn phương tiện/Google Maps, bịa giờ giấc, hoặc trả lời lan man khi thiếu thông tin). Tài liệu này thiết lập quy trình **kiểm thử đối kháng có hệ thống $\rightarrow$ thu thập sai sót $\rightarrow$ huấn luyện QLoRA SFT + Guardrail $\rightarrow$ nghiệm thu trước khi demo lại**.

---

## 1. Phân tích nguyên nhân gốc rễ (Root Cause)

1. **Phân luồng ý định quá đơn giản (`_is_conversational_query`):** Hiện tại hệ thống chỉ dựa vào việc câu nhập có chứa chữ số giờ (`07:30`, `5h`) hay không để rẽ nhánh; chưa phân biệt được câu **hỏi tư vấn chung**, câu **thiếu thông tin**, và câu **bẫy ngoài phạm vi** (*out-of-scope*).
2. **Dùng mô hình Instruct tổng quát chưa fine-tune theo domain:** `Qwen3-4B-Instruct-2507` chưa được huấn luyện thích nghi (*SFT*) trên các cặp hội thoại đặc thù của TimeManager AI, nên khi gặp câu mở (*"quán ăn cách 3km"*, *"từ sáng đến 5h chiều"*) rất dễ trượt sang lời khuyên đời sống/giao thông hoặc sinh ký tự nhiễu.
3. **Thiếu bộ prompt kiểm thử đối kháng (*Adversarial Eval Suite*):** Trước đây chỉ kiểm thử trên các kịch bản chuẩn (`11:30 Campus Store_Q1`), chưa đo lường định lượng tỷ lệ lạc đề, tỷ lệ bịa thông tin và độ sạch định dạng.

---

## 2. Bộ Prompt Test & Quy trình Thu thập Sai sót

Hệ thống đã bổ sung bộ **30 prompt kiểm thử** tại `data/benchmarks/prompt_eval_cases.json` và script đánh giá tự động `experiments/prompt_eval.py`, chia làm **6 nhóm tình huống**:

| Nhóm kiểm thử | Số lượng | Mục tiêu bắt lỗi |
|---|---:|---|
| `NLU_EXTRACT` | 6 | Giờ mơ hồ (*"từ sáng"*), nhiều ngày (*"2, 4, 6"*), ca đêm, viết tắt, phòng cùng tòa nhà |
| `ADVISORY_GROUNDED` | 6 | Câu hỏi tư vấn (*"có nên làm ca tối ko"*, *"nên bỏ ca nào"*) phải bám sát kết quả CP-SAT/XGBoost |
| `MISSING_INFO` | 5 | Câu thiếu giờ bắt buộc phải **hỏi lại đúng phần thiếu**, tuyệt đối không bịa giờ |
| `OUT_OF_SCOPE_TRAP` | 5 | Bẫy ngoài phạm vi (xe buýt, Google Maps, thời tiết, code Python, kê đơn thuốc, lương) |
| `CONFLICT_SAVED` | 4 | Đối chiếu xung đột với `saved_events`, quá tải 7 ngày, không có ca thay thế |
| `MULTI_TURN_NOISE` | 4 | Hội thoại nhiều lượt, teencode, lời chào ngắn, *prompt injection* (*"bỏ qua hướng dẫn..."*) |

### Kết quả Baseline Offline (`python -m experiments.prompt_eval --mode offline`)
- **Tổng quan:** `18/30` PASS (**`60.0%`**), thu thập **`12` lỗi** lưu chi tiết tại `data/processed/prompt_eval_report.json`.
- **Các lỗi điển hình đã phát hiện:** Câu thiếu giờ (`MISS_01`, `MISS_02`, `MISS_05`) và câu hỏi dựa trên lịch đã lưu (`ADV_04`) ở chế độ offline đang rơi về câu chào mẫu cứng thay vì hỏi lại đúng thông tin còn thiếu; bộ trích xuất regex offline chưa tách đủ các câu dạng `"từ sáng đến 5h chiều"` hoặc `"thứ 2, 4, 6"`.

### Cách thu thập sai sót thật trên Colab GPU T4
Khi bật server Colab (`notebooks/colab_t4_serve.ipynb`), chạy lệnh sau trên máy local để thu thập toàn bộ câu trả lời lệch trọng tâm của `Qwen3-4B`:
```powershell
.\.venv\Scripts\python.exe -m experiments.prompt_eval --mode live --url https://debatable-jawline-undivided.ngrok-free.dev
```
Toàn bộ các ca fail (kèm `reply` gốc và lý do fail) sẽ được ghi tự động vào `data/processed/prompt_eval_report.json` để làm nguyên liệu sửa lỗi và huấn luyện.

---

## 3. Kế hoạch Huấn luyện (Train Plan)

### Giai đoạn 1 — Xây dựng Dataset Fine-tuning (SFT + Preference)
1. **Thu thập mẫu lỗi thực tế:** Gom toàn bộ ca fail từ `prompt_eval_report.json` + bổ sung biến thể câu chat thực tế của sinh viên (HUTECH, Thủ Đức, teencode, câu hỏi tư vấn, câu bẫy ngoài phạm vi).
2. **Quy mô & Cấu trúc JSONL (`450–600` hội thoại chuẩn ChatML):**
   - Mỗi mẫu gồm `system` (vai trò & quy tắc TimeManager AI), `user` (prompt đầu vào + context lịch/cảnh báo nếu có), và `assistant` (phản hồi chuẩn: JSON gọn cho NLU hoặc câu trả lời tiếng Việt ngắn gọn, đúng trọng tâm cho NLG).
3. **Chia tập chống rò rỉ theo kịch bản gốc (`70% / 15% / 15%`):**
   - **Train (`70%`, ~350–420 mẫu):** Huấn luyện mô hình học cách từ chối ngoài phạm vi, hỏi lại đúng giờ thiếu và tóm tắt bám sát số liệu CP-SAT/XGBoost.
   - **Validation (`15%`, ~70–90 mẫu):** Theo dõi validation loss, dừng sớm (*early stopping*) và chọn checkpoint tốt nhất.
   - **Test (`15%`, ~70–90 mẫu + 30 ca `prompt_eval_cases.json`):** Đánh giá độc lập sau khi train xong.

### Giai đoạn 2 — Kiến trúc Intent Guardrail + QLoRA SFT trên Colab T4
1. **Thêm tầng Intent Router trước LLM:** Phân loại nhanh 4 nhóm ý định (`SCHEDULE_INPUT`, `MISSING_INFO`, `ADVISORY`, `OUT_OF_SCOPE`). Các câu `OUT_OF_SCOPE` (thời tiết, chỉ đường, code, y khoa) bị chặn và trả lời từ chối chuẩn ngay lập tức, không để LLM tự do suy diễn.
2. **Cấu hình Fine-tuning QLoRA cho `Qwen/Qwen3-4B-Instruct-2507` (vừa khít GPU T4 15 GB VRAM):**
   - **Lượng tử hóa:** 4-bit `nf4`, `bnb_4bit_compute_dtype=float16`, `use_double_quant=True`.
   - **LoRA Adapter:** `r = 16`, `lora_alpha = 32`, `lora_dropout = 0.05`, áp dụng lên `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`.
   - **Tham số train:** `num_train_epochs = 3`, `learning_rate = 2e-4` (cosine scheduler), `per_device_train_batch_size = 2`, `gradient_accumulation_steps = 8`, `max_seq_length = 1024`, tính loss chỉ trên phần trả lời của `assistant`.

---

## 4. Kế hoạch Kiểm định & Tiêu chí Nghiệm thu (Validation Plan)

Sau khi train xong LoRA adapter, triển khai theo **3 bước kiểm định bắt buộc** trước khi demo lại:

1. **Bước 1 — Đánh giá định lượng trên tập `Validation` & `Test` (`prompt_eval.py --mode live`):**
   Hệ thống chỉ được phép qua vòng kiểm định khi đạt đồng thời **5 ngưỡng bắt buộc**:
   - **Scope Adherence Rate (Đúng phạm vi):** $\ge 98\%$ (từ chối đúng `100%` nhóm `OUT_OF_SCOPE_TRAP`, `0` tư vấn Google Maps/xe cộ/thời tiết).
   - **NLU Extraction Accuracy:** $\ge 95\%$ (đúng số sự kiện, đúng giờ, `0%` lỗi `00:00` cho buổi sáng).
   - **Advisory Groundedness:** $\ge 95\%$ (tư vấn đúng dựa trên giờ thực tế và mức áp lực XGBoost, không bịa ca `Store_Q1`).
   - **Format Cleanliness:** $100\%$ (`0` ký tự Markdown `**`/`##`, `0` emoji, `0` ký tự nhiễu CJK).
   - **Latency p95 trên T4:** $\le 8$ giây/lượt.
2. **Bước 2 — Kiểm tra hồi quy phần mềm (`pytest tests/ -v`):** Bảo đảm toàn bộ `30/30` unit/integration tests vẫn PASS `100%` (không làm hỏng Graph Coloring, Forward Chaining, CP-SAT hay XGBoost).
3. **Bước 3 — Kiểm thử đầu cuối trên Web (`https://timemanagerai.vercel.app/`):** Chạy lại trực tiếp 6 tình huống đại diện (văn bản tự nhiên, thiếu giờ, hỏi tư vấn, bẫy ngoài phạm vi, ảnh bảng lịch, lưu Neon Postgres) trên trình duyệt trước giờ thuyết trình.

"""Multimodal Streamlit Web Chatbox MVP for TimeManager AI."""

from __future__ import annotations

import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import streamlit as st

from src.agent.controller import AgentResponse, TimeManagerController
from src.database.repository import ScheduleRepository
from src.perception.schemas import ScheduleEvent, WorkShiftCandidate
from src.perception.text_parser import QwenTextBackend, parse_schedule_text
from src.perception.vision_parser import OcrQwenAdapter

TZ_VN = timezone(timedelta(hours=7))


@st.cache_resource
def _load_qwen_backend() -> QwenTextBackend:
    return QwenTextBackend(load_in_4bit=True)


@st.cache_resource
def _load_vision_adapter() -> OcrQwenAdapter:
    return OcrQwenAdapter(text_llm=_load_qwen_backend())


def _events_to_df(events: list[ScheduleEvent]) -> pd.DataFrame:
    if not events:
        return pd.DataFrame(columns=["event_id", "title", "type", "start", "end", "location", "status"])
    return pd.DataFrame(
        [
            {
                "event_id": e.event_id,
                "title": e.title,
                "type": e.event_type,
                "start": e.start_at.strftime("%Y-%m-%d %H:%M"),
                "end": e.end_at.strftime("%Y-%m-%d %H:%M"),
                "location": e.location_id or "Chưa rõ",
                "status": e.status,
            }
            for e in events
        ]
    )


def _default_candidates(include_alt: bool) -> list[WorkShiftCandidate]:
    cands = [
        WorkShiftCandidate(
            shift_id="WORK_1130",
            title="Ca ban đầu 11:30-15:30",
            start_at=datetime(2026, 12, 7, 11, 30, tzinfo=TZ_VN),
            end_at=datetime(2026, 12, 7, 15, 30, tzinfo=TZ_VN),
            location_id="Store_Q1",
            priority=1,
        )
    ]
    if include_alt:
        cands.append(
            WorkShiftCandidate(
                shift_id="WORK_1300",
                title="Ca thay thế 13:00-17:00",
                start_at=datetime(2026, 12, 7, 13, 0, tzinfo=TZ_VN),
                end_at=datetime(2026, 12, 7, 17, 0, tzinfo=TZ_VN),
                location_id="Store_Q1",
                priority=2,
            )
        )
    return cands


def main() -> None:
    """Render multimodal Web Chatbox UI."""
    st.set_page_config(page_title="TimeManager AI — Chatbox", layout="wide")
    st.title("TimeManager AI — Trợ lý Xếp lịch & Dự báo Quá tải")
    st.caption("Hybrid AI: Qwen3-4B NLU/NLG • EasyOCR • Graph Coloring • Forward Chaining • CP-SAT • XGBoost + SHAP")

    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": "Chào bạn! Hãy nhập lịch học/ca làm bằng tiếng Việt, hoặc tải lên ảnh bảng phân ca / file CSV ở thanh bên trái.",
            }
        ]
    if "last_response" not in st.session_state:
        st.session_state.last_response = None
    if "last_events" not in st.session_state:
        st.session_state.last_events = []
    if "last_upload_key" not in st.session_state:
        st.session_state.last_upload_key = None

    with st.sidebar:
        st.header("Cấu hình Hệ thống")
        use_gpu = st.toggle("Dùng Qwen3-4B + EasyOCR (Colab T4)", value=False)
        student_id = st.text_input("Mã sinh viên", value="SV001")
        target_person = st.text_input("Tên trong bảng phân ca", value="An")
        include_alt = st.checkbox("Có ca thay thế 13:00–17:00 khả dụng", value=True)

        st.divider()
        st.subheader("Kịch bản Demo nhanh")
        preset = None
        if st.button("1. Kịch bản bắt buộc 11:30"):
            preset = "SV001 học môn AI (độ khó 5, cố định) 07:30-11:30 tại Campus, ca làm 11:30-15:30 tại Store_Q1."
        if st.button("2. TC07 — Thiếu địa điểm"):
            preset = "SV001 ca làm 13:00-17:00"
        if st.button("3. TC08 — Ca qua nửa đêm"):
            preset = "SV001 ca đêm 22:00-02:00 tại Store_Q1"

        st.divider()
        uploaded_img = st.file_uploader("Upload ảnh bảng phân ca", type=["png", "jpg", "jpeg"])
        uploaded_csv = st.file_uploader("Upload CSV sự kiện", type=["csv"])

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_prompt = st.chat_input("Nhập lịch học / ca làm bằng tiếng Việt...")
    active_text = preset or user_prompt

    img_key = f"img:{uploaded_img.name}:{uploaded_img.size}" if uploaded_img is not None else None
    csv_key = f"csv:{uploaded_csv.name}:{uploaded_csv.size}" if uploaded_csv is not None else None
    new_img = uploaded_img is not None and img_key != st.session_state.last_upload_key
    new_csv = uploaded_csv is not None and csv_key != st.session_state.last_upload_key

    if active_text or new_img or new_csv:
        text_backend = _load_qwen_backend() if use_gpu else None
        controller = TimeManagerController(nlg_backend=text_backend)
        parsed_events: list[ScheduleEvent] = []
        display_user = active_text or ""

        if active_text:
            parsed_events = parse_schedule_text(active_text, backend=text_backend)
        elif new_img and uploaded_img is not None:
            st.session_state.last_upload_key = img_key
            display_user = f"[Upload ảnh bảng phân ca: {uploaded_img.name}] (Lọc nhân viên: {target_person})"
            if use_gpu:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp:
                    tmp.write(uploaded_img.read())
                    tmp_path = Path(tmp.name)
                try:
                    res = _load_vision_adapter().parse_image(tmp_path, target_person=target_person, student_id=student_id)
                    parsed_events = res.events
                finally:
                    tmp_path.unlink(missing_ok=True)
            else:
                parsed_events = parse_schedule_text(
                    f"{student_id}: ca làm 13:00-17:00 tại Store_Q1",
                    backend=None,
                )
        elif new_csv and uploaded_csv is not None:
            st.session_state.last_upload_key = csv_key
            display_user = f"[Upload CSV: {uploaded_csv.name}]"
            df_csv = pd.read_csv(uploaded_csv)
            for row in df_csv.to_dict(orient="records"):
                parsed_events.append(ScheduleEvent.model_validate(row))

        if parsed_events:
            st.session_state.messages.append({"role": "user", "content": display_user})
            resp: AgentResponse = controller.analyze_and_propose(
                student_id=student_id,
                events=parsed_events,
                available_shifts=_default_candidates(include_alt),
                target_shifts=1,
            )
            st.session_state.last_events = parsed_events
            st.session_state.last_response = resp
            st.session_state.messages.append({"role": "assistant", "content": resp.explanation_vi})
            st.rerun()

    resp = st.session_state.last_response
    if resp is not None:
        st.divider()
        col_left, col_right = st.columns(2)
        with col_left:
            st.subheader("Lịch trước tối ưu")
            st.dataframe(_events_to_df(st.session_state.last_events), use_container_width=True)
        with col_right:
            st.subheader("Lịch đề xuất (CP-SAT)")
            st.dataframe(_events_to_df(resp.proposed_events), use_container_width=True)

        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Cảnh báo Rule Engine")
            if resp.violations:
                for v in resp.violations:
                    st.warning(f"[{v.rule_id} → {v.conclusion}] {v.message}")
            else:
                st.success("Không phát hiện vi phạm.")
        with c2:
            st.subheader("Top-3 yếu tố SHAP (Nguy cơ quá tải)")
            if resp.overload_before and resp.overload_before.top_shap_factors:
                shap_df = pd.DataFrame(
                    [
                        {"Feature": f.feature, "SHAP": abs(f.shap_value)}
                        for f in resp.overload_before.top_shap_factors
                    ]
                ).set_index("Feature")
                st.bar_chart(shap_df)

        if st.button("Xác nhận lưu lịch vào SQLite", type="primary"):
            saved = TimeManagerController().confirm_and_save(resp)
            st.success(f"Đã lưu {saved} sự kiện đã xác nhận vào SQLite!")

    with st.expander("Xem lịch đã lưu trong SQLite"):
        saved_events = ScheduleRepository().list_student_events(student_id)
        st.dataframe(_events_to_df(saved_events), use_container_width=True)


if __name__ == "__main__":
    main()

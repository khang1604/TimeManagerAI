"""Streamlit Web Chatbox MVP for TimeManager AI."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import streamlit as st

from src.agent.controller import TimeManagerController
from src.perception.schemas import WorkShiftCandidate
from src.perception.text_parser import parse_schedule_text

TZ_VN = timezone(timedelta(hours=7))


def main() -> None:
    """Render Streamlit Web MVP supporting the mandatory 11:30 demo scenario."""
    st.set_page_config(page_title="TimeManager AI — Nhóm 2", layout="wide")
    st.title("TimeManager AI — Trợ lý Xếp lịch & Dự báo Quá tải")
    st.caption("Hybrid AI: Qwen3-4B NLU/NLG • Graph Coloring • Forward Chaining • OR-Tools CP-SAT • XGBoost + SHAP")

    if "last_response" not in st.session_state:
        st.session_state.last_response = None

    default_prompt = "SV001: Thứ Hai học môn nặng 07:30-11:30 tại Campus, ca làm ban đầu 11:30-15:30 tại Store_Q1."
    user_text = st.text_area("Nhập lịch học / ca làm bằng tiếng Việt:", value=default_prompt, height=100)
    include_alt = st.checkbox("Có ca thay thế khả dụng 13:00-17:00 tại Store_Q1", value=True)

    if st.button("Phân tích & Đề xuất lịch", type="primary"):
        events = parse_schedule_text(user_text)
        candidates = [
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
            candidates.append(
                WorkShiftCandidate(
                    shift_id="WORK_1300",
                    title="Ca thay thế 13:00-17:00",
                    start_at=datetime(2026, 12, 7, 13, 0, tzinfo=TZ_VN),
                    end_at=datetime(2026, 12, 7, 17, 0, tzinfo=TZ_VN),
                    location_id="Store_Q1",
                    priority=2,
                )
            )
        controller = TimeManagerController()
        st.session_state.last_response = controller.analyze_and_propose(
            student_id=events[0].student_id if events else "SV001",
            events=events,
            available_shifts=candidates,
            target_shifts=1,
        )

    resp = st.session_state.last_response
    if resp is not None:
        st.subheader("Kết quả phân tích & Giải thích")
        st.text(resp.explanation_vi)
        if st.button("Xác nhận lưu lịch vào SQLite"):
            saved = TimeManagerController().confirm_and_save(resp)
            st.success(f"Đã lưu {saved} sự kiện đã xác nhận vào SQLite!")


if __name__ == "__main__":
    main()

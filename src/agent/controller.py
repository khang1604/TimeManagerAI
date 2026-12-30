"""Decision Controller coordinating Perception, Graph, Forward Chaining, CP-SAT, and ML+SHAP."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from src.database.repository import ScheduleRepository
from src.graph.conflict_graph import build_conflict_graph
from src.graph.greedy_coloring import ColoringResult, greedy_color_graph
from src.knowledge.forward_chaining import run_forward_chaining
from src.machine_learning.explain import explain_instance_shap
from src.machine_learning.features import WEEKLY_FEATURE_COLUMNS, extract_weekly_features
from src.machine_learning.xgboost_model import build_xgboost_classifier
from src.optimization.cp_sat_solver import solve_personal_cpsat
from src.perception.schemas import (
    OverloadPrediction,
    RuleViolation,
    ScheduleEvent,
    SolverResult,
    WorkShiftCandidate,
)

MODELS_DIR = Path("models")
RISK_LABELS = {0: "Thấp", 1: "Trung bình", 2: "Cao"}
FEATURE_LABELS_VI: dict[str, str] = {
    "study_hours_week": "Tổng giờ học trong tuần",
    "work_hours_week": "Tổng giờ làm thêm",
    "total_active_hours": "Tổng giờ học và làm",
    "heavy_study_ratio": "Tỷ trọng môn học nặng",
    "heavy_course_count": "Số buổi học nặng",
    "short_gap_count": "Số lần nghỉ ngắn",
    "min_gap_minutes": "Khoảng nghỉ ngắn nhất",
    "rest_deficit_minutes": "Thời gian nghỉ bị thiếu",
    "travel_minutes_week": "Thời gian di chuyển",
    "late_shift_count": "Số ca làm muộn",
    "long_day_count": "Số ngày hoạt động dài",
    "max_daily_hours": "Ngày bận nhất",
    "consecutive_active_days": "Số ngày làm/học liên tiếp",
    "rest_days": "Số ngày nghỉ",
    "deadline_count": "Số hạn nộp tuần",
    "deadlines_next_48h": "Hạn nộp trong 48 giờ tới",
    "rolling_3d_hours": "Khối lượng 3 ngày gần nhất",
    "rolling_7d_hours": "Khối lượng 7 ngày gần nhất",
    "prev_week_hours": "Khối lượng tuần trước",
    "weekly_load_change": "Mức tăng tải so với tuần trước",
}


@dataclass
class AgentResponse:
    """Structured end-to-end decision output awaiting user confirmation."""

    student_id: str
    violations: list[RuleViolation]
    coloring: ColoringResult
    solver_result: SolverResult | None
    overload_before: OverloadPrediction | None
    overload_after: OverloadPrediction | None
    proposed_events: list[ScheduleEvent]
    explanation_vi: str
    requires_confirmation: bool = True
    has_unresolved_conflict: bool = False


class TimeManagerController:
    """Main Hybrid AI orchestrator (LLM only handles NLU/NLG; deterministic/ML handles math)."""

    def __init__(
        self,
        repository: ScheduleRepository | None = None,
        travel_lookup: dict[tuple[str, str], float] | None = None,
        nlg_backend: Any = None,
    ) -> None:
        self.repository = repository or ScheduleRepository()
        self.travel_lookup: dict[tuple[str, str], float] = dict(travel_lookup) if travel_lookup else {}
        self.nlg_backend = nlg_backend
        self._xgb_model: Any = None

    def _get_xgb_model(self) -> Any:
        model_path = MODELS_DIR / "xgboost_overload.json"
        if self._xgb_model is None and model_path.exists():
            model = build_xgboost_classifier()
            model.load_model(model_path)
            self._xgb_model = model
        return self._xgb_model

    def _predict_overload(
        self,
        student_id: str,
        events: list[ScheduleEvent],
        week: int = 1,
    ) -> OverloadPrediction | None:
        model = self._get_xgb_model()
        if model is None:
            return None
        feats = extract_weekly_features(events, travel_lookup=self.travel_lookup)
        row_df = pd.DataFrame([feats])[WEEKLY_FEATURE_COLUMNS]
        probs = model.predict_proba(row_df)[0]
        pred_cls = 2 if float(probs[2]) >= 0.30 else int(probs[:2].argmax())
        shap_top = explain_instance_shap(model, row_df, predicted_class=pred_cls, top_k=3)
        return OverloadPrediction(
            student_id=student_id,
            week=week,
            risk_level=pred_cls,  # type: ignore[arg-type]
            probabilities={str(i): round(float(p), 4) for i, p in enumerate(probs)},
            top_shap_factors=shap_top,
        )

    def analyze_and_propose(
        self,
        student_id: str,
        events: list[ScheduleEvent],
        available_shifts: list[WorkShiftCandidate] | None = None,
        target_shifts: int = 1,
        week: int = 1,
    ) -> AgentResponse:
        """Run full Hybrid AI pipeline without mutating DB until user confirms."""
        graph, _ = build_conflict_graph(events, travel_lookup=self.travel_lookup)
        coloring = greedy_color_graph(graph, strategy="degree_desc")
        violations, predicates = run_forward_chaining(events, travel_lookup=self.travel_lookup)
        overload_before = self._predict_overload(student_id, events, week=week)

        fixed_events = [e for e in events if e.is_fixed or e.event_type == "study"]
        solver_result: SolverResult | None = None
        proposed_events = list(events)
        overload_after = overload_before

        has_fixed_overlap = "TimetableCheckRequired" in predicates
        if available_shifts and not has_fixed_overlap:
            solver_result = solve_personal_cpsat(
                fixed_events=fixed_events,
                candidates=available_shifts,
                target_shifts=target_shifts,
                student_id=student_id,
                travel_lookup=self.travel_lookup,
            )
            if solver_result.status in ("OPTIMAL", "FEASIBLE") and solver_result.hard_conflicts == 0:
                chosen_map = {s.shift_id: s for s in available_shifts}
                proposed_events = list(fixed_events) + [
                    chosen_map[sid].to_schedule_event(student_id, status="draft")
                    for sid in solver_result.selected_shift_ids
                    if sid in chosen_map
                ]
                overload_after = self._predict_overload(student_id, proposed_events, week=week)

        _, proposed_edges = build_conflict_graph(proposed_events, travel_lookup=self.travel_lookup)
        has_remaining_overlap = any(edge.reason == "time_overlap" for edge in proposed_edges)
        solver_infeasible = solver_result is not None and (
            solver_result.status not in ("OPTIMAL", "FEASIBLE") or solver_result.hard_conflicts > 0
        )
        has_unresolved_conflict = has_fixed_overlap or has_remaining_overlap or solver_infeasible
        if has_unresolved_conflict:
            proposed_events = []
            overload_after = None

        explanation = self._format_vietnamese_explanation(
            student_id=student_id,
            violations=violations,
            predicates=predicates,
            solver_result=solver_result,
            proposed_events=proposed_events,
            overload_before=overload_before,
            overload_after=overload_after,
            has_unresolved_conflict=has_unresolved_conflict,
        )
        return AgentResponse(
            student_id=student_id,
            violations=violations,
            coloring=coloring,
            solver_result=solver_result,
            overload_before=overload_before,
            overload_after=overload_after,
            proposed_events=proposed_events,
            explanation_vi=explanation,
            requires_confirmation=not has_unresolved_conflict,
            has_unresolved_conflict=has_unresolved_conflict,
        )

    def confirm_and_save(self, response: AgentResponse) -> int:
        """Persist proposed events only after explicit user confirmation."""
        confirmed = [
            ev.model_copy(update={"status": "confirmed"}) for ev in response.proposed_events
        ]
        return self.repository.save_confirmed_events(confirmed)

    def _format_vietnamese_explanation(
        self,
        student_id: str,
        violations: list[RuleViolation],
        predicates: set[str],
        solver_result: SolverResult | None,
        proposed_events: list[ScheduleEvent],
        overload_before: OverloadPrediction | None,
        overload_after: OverloadPrediction | None,
        has_unresolved_conflict: bool = False,
    ) -> str:
        lines: list[str] = []
        if "TimetableCheckRequired" in predicates:
            lines.append("Phát hiện hai buổi học cố định bị trùng giờ nhau nên hệ thống không thể tự đổi lịch. Bạn vui lòng kiểm tra lại thời khóa biểu và sửa lại đúng ngày hoặc khung giờ.")
        elif "MissingTravelTimeClarification" in predicates:
            lines.append("Bạn vui lòng cung cấp thời gian di chuyển giữa hai địa điểm, ví dụ 'di chuyển 25 phút' hoặc điền vào ô Thời gian di chuyển, để mình kiểm tra chính xác hơn.")
        elif "MissingLocationClarification" in predicates:
            lines.append("Một số hoạt động chưa có địa điểm cụ thể.")
        if violations:
            shown: list[RuleViolation] = []
            seen_msgs: set[str] = set()
            for v in violations:
                if v.conclusion not in ("RequireRescheduling", "MissingTravelTimeClarification", "MissingLocationClarification", "TimetableCheckRequired") and v.message not in seen_msgs:
                    seen_msgs.add(v.message)
                    shown.append(v)
            if shown:
                lines.append("Mình phát hiện vài điểm cần lưu ý trong lịch của bạn:")
                for v in shown[:4]:
                    lines.append(f"- {v.message}")
        elif not has_unresolved_conflict:
            lines.append("Lịch của bạn hiện khá ổn, không bị trùng giờ hay thiếu thời gian nghỉ.")

        if has_unresolved_conflict:
            if "TimetableCheckRequired" not in predicates:
                lines.append("Hiện chưa thể xếp lịch đề xuất hợp lệ mà không bị trùng giờ. Bạn vui lòng kiểm tra lại thời khóa biểu hoặc chọn khung giờ khác.")
        elif solver_result is not None:
            if solver_result.status in ("OPTIMAL", "FEASIBLE") and solver_result.selected_shift_ids:
                chosen_by_id = {ev.event_id: ev for ev in proposed_events}
                shift_text = ", ".join(
                    f"{chosen_by_id[sid].start_at.strftime('%H:%M')}–{chosen_by_id[sid].end_at.strftime('%H:%M')}"
                    if sid in chosen_by_id
                    else sid
                    for sid in solver_result.selected_shift_ids
                )
                lines.append(f"Gợi ý: bạn nên chọn ca làm {shift_text} để đủ thời gian di chuyển và nghỉ ngơi.")
            else:
                lines.append("Hiện chưa có ca thay thế phù hợp mà không bị trùng với lịch khác của bạn.")

        if overload_before is not None:
            b_lbl = RISK_LABELS[overload_before.risk_level]
            if overload_before.risk_level >= 1:
                top_names = [
                    FEATURE_LABELS_VI.get(f.feature, f.feature)
                    for f in overload_before.top_shap_factors[:2]
                ]
                reason = f" (ảnh hưởng chính: {', '.join(top_names)})" if top_names else ""
            else:
                reason = ""
            lines.append(f"Mức độ áp lực lịch trình hiện tại: {b_lbl}{reason}.")
        if overload_after is not None and overload_before is not None and overload_after.risk_level != overload_before.risk_level:
            a_lbl = RISK_LABELS[overload_after.risk_level]
            lines.append(f"Sau khi điều chỉnh theo gợi ý, mức độ áp lực giảm còn: {a_lbl}.")

        if not has_unresolved_conflict:
            lines.append("Bạn có muốn lưu lịch này không?")
        base_text = "\n".join(lines)
        if self.nlg_backend is not None and hasattr(self.nlg_backend, "generate_text"):
            try:
                polished = self.nlg_backend.generate_text(
                    "Bạn là trợ lý TimeManager AI. Hãy diễn đạt lại bản tóm tắt sau thành câu tiếng Việt "
                    "tự nhiên, thân thiện như đang trò chuyện với sinh viên, giữ nguyên các mốc giờ và câu hỏi lưu lịch ở cuối.",
                    base_text,
                )
                if polished:
                    return polished
            except Exception:
                pass
        return base_text

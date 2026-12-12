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


class TimeManagerController:
    """Main Hybrid AI orchestrator (LLM only handles NLU/NLG; deterministic/ML handles math)."""

    def __init__(
        self,
        repository: ScheduleRepository | None = None,
        travel_lookup: dict[tuple[str, str], float] | None = None,
        nlg_backend: Any = None,
    ) -> None:
        self.repository = repository or ScheduleRepository()
        self.travel_lookup = travel_lookup or {("Campus", "Store_Q1"): 20.0}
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

        if available_shifts:
            solver_result = solve_personal_cpsat(
                fixed_events=fixed_events,
                candidates=available_shifts,
                target_shifts=target_shifts,
                student_id=student_id,
                travel_lookup=self.travel_lookup,
            )
            if solver_result.status in ("OPTIMAL", "FEASIBLE"):
                chosen_map = {s.shift_id: s for s in available_shifts}
                proposed_events = list(fixed_events) + [
                    chosen_map[sid].to_schedule_event(student_id, status="draft")
                    for sid in solver_result.selected_shift_ids
                    if sid in chosen_map
                ]
                overload_after = self._predict_overload(student_id, proposed_events, week=week)

        explanation = self._format_vietnamese_explanation(
            student_id=student_id,
            violations=violations,
            predicates=predicates,
            solver_result=solver_result,
            overload_before=overload_before,
            overload_after=overload_after,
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
            requires_confirmation=True,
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
        overload_before: OverloadPrediction | None,
        overload_after: OverloadPrediction | None,
    ) -> str:
        lines = [f"Đã nhận diện hồ sơ {student_id}."]
        if "MissingLocationClarification" in predicates:
            lines.append("Thiếu thông tin địa điểm cho một số sự kiện; vui lòng bổ sung để tính di chuyển.")
        if violations:
            lines.append("Phát hiện cảnh báo từ Rule Engine:")
            for v in violations[:4]:
                lines.append(f"- [{v.rule_id} -> {v.conclusion}] {v.message}")
        else:
            lines.append("Không phát hiện xung đột cứng hay thiếu đệm nghỉ.")

        if solver_result is not None:
            if solver_result.status in ("OPTIMAL", "FEASIBLE"):
                lines.append(
                    f"Đề xuất CP-SAT ({solver_result.status}): chọn ca {solver_result.selected_shift_ids}, "
                    f"xung đột cứng={solver_result.hard_conflicts}."
                )
            else:
                lines.append("Chưa tìm được ca thay thế khả dụng (không tự ý đổi ca nếu chưa có ca trống).")

        if overload_before is not None:
            b_lbl = RISK_LABELS[overload_before.risk_level]
            top_f = ", ".join(
                f"{f.feature}={f.value} (SHAP {f.shap_value:+.2f})"
                for f in overload_before.top_shap_factors
            )
            lines.append(f"Dự báo quá tải trước tối ưu: Mức {b_lbl} | SHAP: {top_f}.")
        if overload_after is not None and overload_before is not None:
            a_lbl = RISK_LABELS[overload_after.risk_level]
            lines.append(f"Dự báo quá tải sau đề xuất: Mức {a_lbl}.")

        lines.append("Bạn có muốn xác nhận phương án này trước khi lưu lịch không?")
        base_text = "\n".join(lines)
        if self.nlg_backend is not None and hasattr(self.nlg_backend, "generate_text"):
            try:
                polished = self.nlg_backend.generate_text(
                    "Bạn là trợ lý TimeManager AI. Hãy diễn đạt lại bản tóm tắt sau thành câu tiếng Việt "
                    "tự nhiên, súc tích, giữ nguyên mọi con số, mã luật và câu hỏi xác nhận ở cuối.",
                    base_text,
                )
                if polished:
                    return polished
            except Exception:
                pass
        return base_text

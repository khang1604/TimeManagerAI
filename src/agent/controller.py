"""Decision Controller coordinating Perception, Graph, Forward Chaining, CP-SAT, and ML+SHAP."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
import re
from typing import Any

import pandas as pd

from src.agent.nlg import SavedConflictDetail, build_schedule_nlg_spec, render_grounded_reply
from src.database.repository import ScheduleRepository
from src.graph.conflict_graph import build_conflict_graph, resolve_travel_minutes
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

_TRAVEL_PAIR_RE = re.compile(r"từ\s+'([^']+)'\s+đến\s+'([^']+)'", re.IGNORECASE)


def _group_events_by_iso_week(events: list[ScheduleEvent]) -> dict[tuple[int, int], list[ScheduleEvent]]:
    by_week: dict[tuple[int, int], list[ScheduleEvent]] = defaultdict(list)
    for ev in events:
        iso = ev.start_at.date().isocalendar()
        by_week[(iso.year, iso.week)].append(ev)
    return by_week


def _select_representative_week(
    events: list[ScheduleEvent],
    focus_dates: set[date] | None = None,
) -> list[ScheduleEvent]:
    """Pick a single representative ISO week so multi-week recurring events do not inflate XGBoost load."""
    if not events:
        return []
    by_week = _group_events_by_iso_week(events)
    if len(by_week) <= 1:
        return events
    if focus_dates:
        focus_weeks = {(d.isocalendar().year, d.isocalendar().week) for d in focus_dates}
        matching = [wk_evs for wk, wk_evs in by_week.items() if wk in focus_weeks]
        if matching:
            return max(matching, key=lambda wk_evs: sum(e.duration_minutes for e in wk_evs))
    return max(by_week.values(), key=lambda wk_evs: sum(e.duration_minutes for e in wk_evs))


def _max_weekly_streak_and_hours(events: list[ScheduleEvent]) -> tuple[int, float]:
    """Compute max consecutive active days and max total hours within any single ISO week."""
    by_week = _group_events_by_iso_week(events)
    max_streak = 0
    max_hours = 0.0
    for wk_evs in by_week.values():
        active_dates = sorted({ev.start_at.date() for ev in wk_evs})
        streak = 0
        prev_d = None
        for d in active_dates:
            streak = streak + 1 if (prev_d is not None and (d - prev_d).days == 1) else 1
            max_streak = max(max_streak, streak)
            prev_d = d
        wk_hours = sum(ev.duration_minutes / 60.0 for ev in wk_evs)
        max_hours = max(max_hours, wk_hours)
    return max_streak, max_hours


def _extract_missing_travel_pair(violations: list[RuleViolation]) -> tuple[str, str] | None:
    """Extract first (origin, destination) pair from MissingTravelTimeClarification messages."""
    for v in violations:
        if v.conclusion != "MissingTravelTimeClarification":
            continue
        m = _TRAVEL_PAIR_RE.search(v.message)
        if m:
            return m.group(1), m.group(2)
    return None


def _suggest_free_slots_for_event(
    target_ev: ScheduleEvent,
    occupied_events: list[ScheduleEvent],
    travel_lookup: dict[tuple[str, str], float] | None = None,
    max_slots: int = 2,
) -> tuple[tuple[str, ...], str | None]:
    """Find up to max_slots valid free time windows on the same day (or next day) avoiding conflicts."""
    duration = max(timedelta(minutes=30), target_ev.end_at - target_ev.start_at)
    tz = target_ev.start_at.tzinfo
    travel_map = travel_lookup or {}
    suggestions: list[str] = []
    first_start_hhmm: str | None = None

    for day_offset in (0, 1):
        day_dt = target_ev.start_at.date() + timedelta(days=day_offset)
        day_occupied = [
            ev
            for ev in occupied_events
            if ev.event_id != target_ev.event_id and ev.start_at.date() == day_dt
        ]
        # Candidate anchors in 30-min steps from 07:30 to 20:30
        cursor = datetime(day_dt.year, day_dt.month, day_dt.day, 7, 30, tzinfo=tz)
        limit_end = datetime(day_dt.year, day_dt.month, day_dt.day, 22, 0, tzinfo=tz)
        while cursor + duration <= limit_end and len(suggestions) < max_slots:
            cand_end = cursor + duration
            ok = True
            for occ in day_occupied:
                if max(cursor, occ.start_at) < min(cand_end, occ.end_at):
                    ok = False
                    break
                if cand_end <= occ.start_at:
                    gap = (occ.start_at - cand_end).total_seconds() / 60.0
                    t_mv = resolve_travel_minutes(target_ev.location_id, occ.location_id, travel_map) or 0.0
                    req = (60.0 if target_ev.is_heavy_study else 45.0) + t_mv
                else:
                    gap = (cursor - occ.end_at).total_seconds() / 60.0
                    t_mv = resolve_travel_minutes(occ.location_id, target_ev.location_id, travel_map) or 0.0
                    req = (60.0 if occ.is_heavy_study else 45.0) + t_mv
                if gap < req:
                    ok = False
                    break
            if ok:
                label = f"{cursor.strftime('%d/%m %H:%M')}–{cand_end.strftime('%H:%M')}"
                suggestions.append(label)
                if first_start_hhmm is None:
                    first_start_hhmm = cursor.strftime("%H:%M")
                cursor = cand_end + timedelta(minutes=60)
            else:
                cursor += timedelta(minutes=30)
        if suggestions:
            break

    return tuple(suggestions), first_start_hhmm


def _detect_saved_vs_new_conflicts(
    *,
    events: list[ScheduleEvent],
    saved_event_ids: set[str],
    new_event_ids: set[str],
    duplicate_saved_pairs: list[tuple[ScheduleEvent, ScheduleEvent]],
    travel_lookup: dict[tuple[str, str], float] | None = None,
) -> list[SavedConflictDetail]:
    """Identify every conflict or duplicate between DB-saved events and newly entered events."""
    details: list[SavedConflictDetail] = []
    travel_map = travel_lookup or {}

    for sv, nw in duplicate_saved_pairs:
        slots, first_hm = _suggest_free_slots_for_event(nw, events, travel_lookup=travel_map)
        details.append(
            SavedConflictDetail(
                saved_event=sv,
                new_event=nw,
                issue_kind="duplicate",
                issue_vi="trùng lặp y hệt với lịch đang lưu trong CSDL",
                suggested_slots_vi=slots,
                suggested_start_hhmm=first_hm,
            )
        )

    if not saved_event_ids or not new_event_ids:
        return details

    saved_list = [e for e in events if e.event_id in saved_event_ids]
    new_list = [e for e in events if e.event_id in new_event_ids]
    seen_pairs: set[tuple[str, str]] = set()

    for sv in saved_list:
        for nw in new_list:
            if sv.start_at.date() != nw.start_at.date():
                continue
            pair_key = (sv.event_id, nw.event_id)
            if pair_key in seen_pairs:
                continue

            if max(sv.start_at, nw.start_at) < min(sv.end_at, nw.end_at):
                seen_pairs.add(pair_key)
                both_fixed = (sv.is_fixed or sv.event_type == "study") and (
                    nw.is_fixed or nw.event_type == "study"
                )
                if both_fixed:
                    slots, first_hm = _suggest_free_slots_for_event(nw, events, travel_lookup=travel_map)
                    details.append(
                        SavedConflictDetail(
                            saved_event=sv,
                            new_event=nw,
                            issue_kind="fixed_overlap",
                            issue_vi="trùng trực tiếp khung giờ cố định với lịch đang lưu",
                            suggested_slots_vi=slots,
                            suggested_start_hhmm=first_hm,
                        )
                    )
                else:
                    details.append(
                        SavedConflictDetail(
                            saved_event=sv,
                            new_event=nw,
                            issue_kind="overlap",
                            issue_vi="bị trùng giờ với lịch đang lưu",
                        )
                    )
                continue

            first_ev, second_ev = (sv, nw) if sv.end_at <= nw.start_at else (nw, sv)
            gap_min = (second_ev.start_at - first_ev.end_at).total_seconds() / 60.0
            if gap_min > 180.0:
                continue
            t_mv = resolve_travel_minutes(first_ev.location_id, second_ev.location_id, travel_map)
            req_rest = 60.0 if first_ev.is_heavy_study else 45.0
            if t_mv is None and first_ev.location_id and second_ev.location_id:
                seen_pairs.add(pair_key)
                details.append(
                    SavedConflictDetail(
                        saved_event=sv,
                        new_event=nw,
                        issue_kind="missing_travel",
                        issue_vi=(
                            f"sát giờ lịch đang lưu ở hai địa điểm khác nhau "
                            f"('{first_ev.location_id}' và '{second_ev.location_id}', chỉ cách nhau {gap_min:.0f} phút)"
                        ),
                    )
                )
            elif (gap_min - (t_mv or 0.0)) < req_rest:
                seen_pairs.add(pair_key)
                issue_parts: list[str] = []
                if (t_mv or 0.0) > 0 and gap_min < (t_mv or 0.0):
                    issue_parts.append(f"không đủ {t_mv:.0f} phút di chuyển (chỉ có {gap_min:.0f} phút trống)")
                avail_rest = max(0.0, gap_min - (t_mv or 0.0))
                issue_parts.append(f"thiếu thời gian nghỉ (chỉ còn {avail_rest:.0f} phút, cần {req_rest:.0f} phút)")
                details.append(
                    SavedConflictDetail(
                        saved_event=sv,
                        new_event=nw,
                        issue_kind="tight_gap",
                        issue_vi=" và ".join(issue_parts),
                    )
                )

    return details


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
    awaiting_travel: bool = False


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
        focus_dates: set[date] | None = None,
    ) -> OverloadPrediction | None:
        model = self._get_xgb_model()
        if model is None:
            return None
        week_events = _select_representative_week(events, focus_dates=focus_dates)
        feats = extract_weekly_features(week_events, travel_lookup=self.travel_lookup)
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
        focus_dates: set[date] | None = None,
        user_message: str = "",
        history: list[dict[str, str]] | None = None,
        recurrence_note: str = "",
        is_advisory: bool = False,
        saved_event_ids: set[str] | None = None,
        new_event_ids: set[str] | None = None,
        duplicate_saved_pairs: list[tuple[ScheduleEvent, ScheduleEvent]] | None = None,
    ) -> AgentResponse:
        """Run full Hybrid AI pipeline without mutating DB until user confirms."""
        graph, _ = build_conflict_graph(events, travel_lookup=self.travel_lookup)
        coloring = greedy_color_graph(graph, strategy="degree_desc")
        max_streak, max_wk_hours = _max_weekly_streak_and_hours(events)
        violations, predicates = run_forward_chaining(
            events,
            travel_lookup=self.travel_lookup,
            consecutive_active_days=max_streak,
            total_weekly_hours=max_wk_hours,
        )
        saved_conflicts = _detect_saved_vs_new_conflicts(
            events=events,
            saved_event_ids=saved_event_ids or set(),
            new_event_ids=new_event_ids or set(),
            duplicate_saved_pairs=duplicate_saved_pairs or [],
            travel_lookup=self.travel_lookup,
        )
        for sc in saved_conflicts:
            if sc.issue_kind == "duplicate":
                violations.append(
                    RuleViolation(
                        rule_id="R01",
                        conclusion="HardConflict",
                        severity="WARNING",
                        involved_events=[sc.saved_event.event_id],
                        message=(
                            f"Lịch mới '{sc.new_event.title}' ({sc.new_event.start_at.strftime('%d/%m %H:%M')}–"
                            f"{sc.new_event.end_at.strftime('%H:%M')}) trùng lặp y hệt với lịch đang lưu."
                        ),
                        trace=["DuplicateSavedEvent -> HardConflict"],
                    )
                )
        overload_before = self._predict_overload(student_id, events, week=week, focus_dates=focus_dates)

        fixed_events = [e for e in events if e.is_fixed or e.event_type == "study"]
        solver_result: SolverResult | None = None
        proposed_events = list(events)
        overload_after = overload_before

        has_fixed_overlap = "TimetableCheckRequired" in predicates
        awaiting_travel = ("MissingTravelTimeClarification" in predicates) and not has_fixed_overlap

        if available_shifts and not has_fixed_overlap and not awaiting_travel:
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
                overload_after = self._predict_overload(
                    student_id, proposed_events, week=week, focus_dates=focus_dates
                )

        _, proposed_edges = build_conflict_graph(proposed_events, travel_lookup=self.travel_lookup)
        has_remaining_overlap = any(edge.reason == "time_overlap" for edge in proposed_edges)
        solver_infeasible = solver_result is not None and (
            solver_result.status not in ("OPTIMAL", "FEASIBLE") or solver_result.hard_conflicts > 0
        )
        has_unresolved_conflict = has_fixed_overlap or has_remaining_overlap or solver_infeasible
        if has_unresolved_conflict or awaiting_travel:
            proposed_events = []
            overload_after = None

        explanation = self._format_vietnamese_explanation(
            student_id=student_id,
            events=events,
            violations=violations,
            predicates=predicates,
            solver_result=solver_result,
            proposed_events=proposed_events,
            overload_before=overload_before,
            overload_after=overload_after,
            has_unresolved_conflict=has_unresolved_conflict,
            awaiting_travel=awaiting_travel,
            user_message=user_message,
            history=history,
            recurrence_note=recurrence_note,
            is_advisory=is_advisory,
            saved_conflicts=saved_conflicts,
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
            requires_confirmation=(not has_unresolved_conflict and not awaiting_travel),
            has_unresolved_conflict=has_unresolved_conflict,
            awaiting_travel=awaiting_travel,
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
        events: list[ScheduleEvent],
        violations: list[RuleViolation],
        predicates: set[str],
        solver_result: SolverResult | None,
        proposed_events: list[ScheduleEvent],
        overload_before: OverloadPrediction | None,
        overload_after: OverloadPrediction | None,
        has_unresolved_conflict: bool = False,
        awaiting_travel: bool = False,
        user_message: str = "",
        history: list[dict[str, str]] | None = None,
        recurrence_note: str = "",
        is_advisory: bool = False,
        saved_conflicts: list[SavedConflictDetail] | None = None,
    ) -> str:
        pair = _extract_missing_travel_pair(violations) if awaiting_travel else None
        sc_list = list(saved_conflicts or [])
        lines: list[str] = []
        if recurrence_note and not awaiting_travel and not has_unresolved_conflict:
            lines.append(recurrence_note)
        if sc_list:
            for sc in sc_list[:2]:
                sv, nw = sc.saved_event, sc.new_event
                sv_txt = f"'{sv.title}' ({sv.start_at.strftime('%d/%m %H:%M')}–{sv.end_at.strftime('%H:%M')})"
                nw_txt = f"'{nw.title}' ({nw.start_at.strftime('%d/%m %H:%M')}–{nw.end_at.strftime('%H:%M')})"
                lines.append(f"Lịch mới {nw_txt} đang có vấn đề với lịch đang lưu {sv_txt}: {sc.issue_vi}.")
                if sc.suggested_slots_vi and sc.issue_kind in ("fixed_overlap", "duplicate"):
                    lines.append(
                        f"Đề xuất: bạn có thể chuyển '{nw.title}' sang khung giờ trống {', '.join(sc.suggested_slots_vi)}, "
                        f"hoặc xóa lịch đang lưu '{sv.title}' nếu muốn thay thế."
                    )
        if "TimetableCheckRequired" in predicates:
            lines.append(
                "Phát hiện hai buổi học cố định bị trùng giờ nhau nên hệ thống không thể tự đổi lịch. "
                "Bạn vui lòng kiểm tra lại thời khóa biểu và sửa lại đúng ngày hoặc khung giờ."
            )
        elif awaiting_travel:
            if pair is not None:
                lines.append(
                    f"Từ '{pair[0]}' sang '{pair[1]}' bạn đi mất khoảng bao nhiêu phút? "
                    "Bạn chỉ cần nhắn số phút (ví dụ '25 phút' hoặc '25') để mình kiểm tra di chuyển và đề xuất lịch chính xác nhé."
                )
            else:
                lines.append(
                    "Bạn đi chuyển giữa hai địa điểm này mất khoảng bao nhiêu phút? "
                    "Bạn chỉ cần nhắn số phút (ví dụ '25 phút' hoặc '25') để mình kiểm tra và đề xuất lịch chính xác nhé."
                )
        elif "MissingLocationClarification" in predicates:
            lines.append("Một số hoạt động chưa có địa điểm cụ thể.")

        if not awaiting_travel:
            if violations:
                shown: list[RuleViolation] = []
                seen_msgs: set[str] = set()
                for v in violations:
                    if (
                        v.conclusion
                        not in (
                            "RequireRescheduling",
                            "MissingTravelTimeClarification",
                            "MissingLocationClarification",
                            "TimetableCheckRequired",
                        )
                        and v.message not in seen_msgs
                    ):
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
                    lines.append(
                        "Hiện chưa thể xếp lịch đề xuất hợp lệ mà không bị trùng giờ. "
                        "Bạn vui lòng kiểm tra lại thời khóa biểu hoặc chọn khung giờ khác."
                    )
            elif solver_result is not None:
                if solver_result.status in ("OPTIMAL", "FEASIBLE") and solver_result.selected_shift_ids:
                    chosen_by_id = {ev.event_id: ev for ev in proposed_events}
                    shift_text = ", ".join(
                        f"{chosen_by_id[sid].title} ({chosen_by_id[sid].start_at.strftime('%d/%m %H:%M')}–{chosen_by_id[sid].end_at.strftime('%H:%M')})"
                        if sid in chosen_by_id
                        else sid
                        for sid in solver_result.selected_shift_ids
                    )
                    lines.append(
                        f"Gợi ý: bạn nên điều chỉnh sang khung giờ {shift_text} để đủ thời gian di chuyển và nghỉ ngơi."
                    )
                else:
                    lines.append("Hiện chưa có khung giờ thay thế phù hợp mà không bị trùng với lịch khác của bạn.")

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
            if (
                overload_after is not None
                and overload_before is not None
                and overload_after.risk_level != overload_before.risk_level
            ):
                a_lbl = RISK_LABELS[overload_after.risk_level]
                lines.append(f"Sau khi điều chỉnh theo gợi ý, mức độ áp lực giảm còn: {a_lbl}.")

            if not has_unresolved_conflict:
                lines.append("Bạn có muốn lưu lịch này không?")

        fallback_text = "\n".join(lines)
        if self.nlg_backend is None or not hasattr(self.nlg_backend, "generate_text"):
            return fallback_text

        task_instruction, facts, req_all, req_any, forbidden = build_schedule_nlg_spec(
            events=events,
            violations=violations,
            predicates=predicates,
            solver_result=solver_result,
            proposed_events=proposed_events,
            overload_before=overload_before,
            overload_after=overload_after,
            feature_labels_vi=FEATURE_LABELS_VI,
            missing_travel_pair=pair,
            has_unresolved_conflict=has_unresolved_conflict,
            awaiting_travel=awaiting_travel,
            recurrence_note=recurrence_note,
            is_advisory=is_advisory,
            saved_conflicts=sc_list,
        )
        return render_grounded_reply(
            self.nlg_backend,
            task_instruction=task_instruction,
            facts=facts,
            user_message=user_message,
            fallback_text=fallback_text,
            history=None,
            required_all=req_all,
            required_any=req_any,
            forbidden_substrings=forbidden,
            max_new_tokens=160,
        )

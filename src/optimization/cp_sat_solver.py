"""OR-Tools CP-SAT constraint programming solver for optimal shift scheduling (RQ3)."""

from __future__ import annotations

import time
from typing import Any

from ortools.sat.python import cp_model

from src.graph.conflict_graph import build_conflict_graph
from src.optimization.greedy import evaluate_personal_schedule
from src.perception.schemas import ScheduleEvent, SolverResult, SolverStatus, WorkShiftCandidate

_STATUS_MAP: dict[int, SolverStatus] = {
    cp_model.OPTIMAL: "OPTIMAL",
    cp_model.FEASIBLE: "FEASIBLE",
    cp_model.INFEASIBLE: "INFEASIBLE",
    cp_model.UNKNOWN: "UNKNOWN",
    cp_model.MODEL_INVALID: "UNKNOWN",
}


def solve_personal_cpsat(
    fixed_events: list[ScheduleEvent],
    candidates: list[WorkShiftCandidate],
    target_shifts: int,
    student_id: str,
    travel_lookup: dict[tuple[str, str], float] | None = None,
    time_limit_seconds: float = 5.0,
) -> SolverResult:
    """Solve personal shift selection with OR-Tools CP-SAT."""
    t0 = time.perf_counter()
    available = [c for c in candidates if c.is_available]
    if len(available) < target_shifts:
        return SolverResult(
            solver_name="cp_sat",
            status="INFEASIBLE",
            selected_shift_ids=[],
            hard_conflicts=1,
            soft_penalty=0.0,
            objective_value=1000.0,
            solve_time_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    model = cp_model.CpModel()
    x = [model.new_bool_var(f"x_{i}") for i in range(len(available))]
    model.add(sum(x) == target_shifts)

    if target_shifts > 1:
        by_day: dict[Any, list[int]] = {}
        for i, c in enumerate(available):
            by_day.setdefault(c.start_at.date(), []).append(i)
        if len(by_day) == target_shifts:
            for idxs in by_day.values():
                model.add(sum(x[i] for i in idxs) == 1)

    cand_events = [c.to_schedule_event(student_id) for c in available]
    all_events = list(fixed_events) + cand_events
    _, edges = build_conflict_graph(all_events, travel_lookup=travel_lookup)

    fixed_ids = {e.event_id for e in fixed_events}
    cand_idx_by_id = {c.shift_id: i for i, c in enumerate(available)}

    soft_terms: list[cp_model.LinearExpr] = []
    for edge in edges:
        a_in_cand = edge.event_a in cand_idx_by_id
        b_in_cand = edge.event_b in cand_idx_by_id
        if edge.edge_type == "hard":
            if edge.event_a in fixed_ids and b_in_cand:
                model.add(x[cand_idx_by_id[edge.event_b]] == 0)
            elif edge.event_b in fixed_ids and a_in_cand:
                model.add(x[cand_idx_by_id[edge.event_a]] == 0)
            elif a_in_cand and b_in_cand:
                model.add(x[cand_idx_by_id[edge.event_a]] + x[cand_idx_by_id[edge.event_b]] <= 1)
        else:
            penalty = int(round(max(1.0, edge.required_minutes - edge.gap_minutes)))
            if edge.event_a in fixed_ids and b_in_cand:
                soft_terms.append(penalty * x[cand_idx_by_id[edge.event_b]])
            elif edge.event_b in fixed_ids and a_in_cand:
                soft_terms.append(penalty * x[cand_idx_by_id[edge.event_a]])

    for i, c in enumerate(available):
        if c.end_at.hour >= 21 or c.end_at.date() > c.start_at.date():
            soft_terms.append(15 * x[i])
        if c.priority > 1:
            soft_terms.append((c.priority - 1) * 5 * x[i])

    model.minimize(sum(soft_terms) if soft_terms else 0)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit_seconds
    raw_status = solver.solve(model)
    status = _STATUS_MAP.get(raw_status, "UNKNOWN")

    if status in ("OPTIMAL", "FEASIBLE"):
        chosen = [available[i] for i in range(len(available)) if solver.value(x[i]) == 1]
        hard, soft = evaluate_personal_schedule(fixed_events, chosen, student_id, travel_lookup)
        return SolverResult(
            solver_name="cp_sat",
            status=status,
            selected_shift_ids=[c.shift_id for c in chosen],
            hard_conflicts=hard,
            soft_penalty=soft,
            objective_value=round(float(solver.objective_value), 2),
            solve_time_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    return SolverResult(
        solver_name="cp_sat",
        status=status,
        selected_shift_ids=[],
        hard_conflicts=1,
        soft_penalty=0.0,
        objective_value=1000.0,
        solve_time_ms=round((time.perf_counter() - t0) * 1000.0, 2),
    )


def solve_scenario_cpsat(
    scenario: dict[str, Any],
    time_limit_seconds: float = 5.0,
) -> SolverResult:
    """Solve multi-staff benchmark scenario using OR-Tools CP-SAT."""
    t0 = time.perf_counter()
    num_staff = int(scenario["num_staff"])
    horizon = int(scenario["horizon_days"])
    shifts_per_day = int(scenario["shifts_per_day"])
    soft_w = int(scenario["soft_penalty_weight"])
    max_consec = int(scenario["max_consecutive_days"])
    staff_list: list[dict[str, Any]] = scenario["staff"]
    unavail_sets = [{tuple(slot) for slot in st["unavailable_slots"]} for st in staff_list]
    min_rest_slots = max(1, int(scenario["min_rest_hours"]) // int(scenario.get("shift_hours", 8)))

    model = cp_model.CpModel()
    x: dict[tuple[int, int, int], cp_model.IntVar] = {}
    for s in range(num_staff):
        for d in range(horizon):
            for sh in range(shifts_per_day):
                x[(s, d, sh)] = model.new_bool_var(f"x_{s}_{d}_{sh}")
                if (d, sh) in unavail_sets[s]:
                    model.add(x[(s, d, sh)] == 0)

    # Exactly 1 staff per shift slot
    for d in range(horizon):
        for sh in range(shifts_per_day):
            model.add(sum(x[(s, d, sh)] for s in range(num_staff)) == 1)

    # Rest constraint between consecutive slots
    total_slots = horizon * shifts_per_day
    for s in range(num_staff):
        for idx in range(total_slots):
            d0, sh0 = divmod(idx, shifts_per_day)
            for offset in range(1, min_rest_slots + 1):
                if idx + offset < total_slots:
                    d1, sh1 = divmod(idx + offset, shifts_per_day)
                    model.add(x[(s, d0, sh0)] + x[(s, d1, sh1)] <= 1)

    # Max consecutive working days
    if max_consec < horizon:
        for s in range(num_staff):
            day_worked = []
            for d in range(horizon):
                dw = model.new_bool_var(f"dw_{s}_{d}")
                model.add(sum(x[(s, d, sh)] for sh in range(shifts_per_day)) >= dw)
                model.add(sum(x[(s, d, sh)] for sh in range(shifts_per_day)) <= shifts_per_day * dw)
                day_worked.append(dw)
            for start_d in range(horizon - max_consec):
                model.add(sum(day_worked[start_d : start_d + max_consec + 1]) <= max_consec)

    soft_terms: list[cp_model.LinearExpr] = []
    for s in range(num_staff):
        pref = int(staff_list[s]["preferred_shift"])
        for d in range(horizon):
            for sh in range(shifts_per_day):
                if sh != pref:
                    soft_terms.append(soft_w * x[(s, d, sh)])

    model.minimize(sum(soft_terms) if soft_terms else 0)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit_seconds
    raw_status = solver.solve(model)
    status = _STATUS_MAP.get(raw_status, "UNKNOWN")

    if status in ("OPTIMAL", "FEASIBLE"):
        selected = [
            f"D{d}_S{sh}_{staff_list[s]['staff_id']}"
            for d in range(horizon)
            for sh in range(shifts_per_day)
            for s in range(num_staff)
            if solver.value(x[(s, d, sh)]) == 1
        ]
        obj = round(float(solver.objective_value), 2)
        return SolverResult(
            solver_name="cp_sat",
            status=status,
            selected_shift_ids=selected,
            hard_conflicts=0,
            soft_penalty=obj,
            objective_value=obj,
            solve_time_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    return SolverResult(
        solver_name="cp_sat",
        status=status,
        selected_shift_ids=[],
        hard_conflicts=1,
        soft_penalty=0.0,
        objective_value=1000.0,
        solve_time_ms=round((time.perf_counter() - t0) * 1000.0, 2),
    )

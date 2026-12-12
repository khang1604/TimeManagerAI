"""Baseline Greedy shift selection solver."""

from __future__ import annotations

import time
from typing import Any

from src.graph.conflict_graph import build_conflict_graph
from src.perception.schemas import ScheduleEvent, SolverResult, WorkShiftCandidate


def evaluate_personal_schedule(
    fixed_events: list[ScheduleEvent],
    chosen_shifts: list[WorkShiftCandidate],
    student_id: str,
    travel_lookup: dict[tuple[str, str], float] | None = None,
) -> tuple[int, float]:
    """Compute (hard_conflicts, soft_penalty) for a candidate set of work shifts."""
    combined = list(fixed_events) + [s.to_schedule_event(student_id) for s in chosen_shifts]
    _, edges = build_conflict_graph(combined, travel_lookup=travel_lookup)
    hard_conflicts = sum(1 for e in edges if e.edge_type == "hard")
    soft_penalty = 0.0
    for e in edges:
        if e.edge_type == "soft":
            soft_penalty += max(0.0, e.required_minutes - e.gap_minutes)
    for s in chosen_shifts:
        if s.end_at.hour >= 21 or s.end_at.date() > s.start_at.date():
            soft_penalty += 15.0
        soft_penalty += (s.priority - 1) * 5.0
    return hard_conflicts, round(soft_penalty, 2)


def solve_personal_greedy(
    fixed_events: list[ScheduleEvent],
    candidates: list[WorkShiftCandidate],
    target_shifts: int,
    student_id: str,
    travel_lookup: dict[tuple[str, str], float] | None = None,
) -> SolverResult:
    """Greedily pick available shifts by priority without adding hard conflicts."""
    t0 = time.perf_counter()
    available = sorted(
        [c for c in candidates if c.is_available],
        key=lambda c: (c.priority, c.start_at),
    )
    chosen: list[WorkShiftCandidate] = []
    for cand in available:
        if len(chosen) >= target_shifts:
            break
        hard, _ = evaluate_personal_schedule(
            fixed_events, chosen + [cand], student_id, travel_lookup
        )
        if hard == 0:
            chosen.append(cand)

    hard, soft = evaluate_personal_schedule(fixed_events, chosen, student_id, travel_lookup)
    status = "FEASIBLE" if len(chosen) == target_shifts and hard == 0 else "INFEASIBLE"
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return SolverResult(
        solver_name="greedy",
        status=status,
        selected_shift_ids=[c.shift_id for c in chosen],
        hard_conflicts=hard,
        soft_penalty=soft,
        objective_value=round(hard * 1000.0 + soft, 2),
        solve_time_ms=round(elapsed_ms, 2),
    )


def solve_scenario_greedy(scenario: dict[str, Any]) -> SolverResult:
    """Solve a multi-staff benchmark scenario greedily."""
    t0 = time.perf_counter()
    num_staff = int(scenario["num_staff"])
    horizon = int(scenario["horizon_days"])
    shifts_per_day = int(scenario["shifts_per_day"])
    soft_w = float(scenario["soft_penalty_weight"])
    staff_list: list[dict[str, Any]] = scenario["staff"]

    unavail_sets = [
        {tuple(slot) for slot in st["unavailable_slots"]} for st in staff_list
    ]
    assigned_counts = [0] * num_staff
    last_slot = [-999] * num_staff
    hard_conflicts = 0
    soft_penalty = 0.0
    selected_ids: list[str] = []
    min_rest_slots = max(1, int(scenario["min_rest_hours"]) // int(scenario.get("shift_hours", 8)))

    for d in range(horizon):
        for sh in range(shifts_per_day):
            slot_idx = d * shifts_per_day + sh
            best_s = -1
            best_score = 1e9
            for s_idx in range(num_staff):
                if (d, sh) in unavail_sets[s_idx]:
                    continue
                if slot_idx - last_slot[s_idx] <= min_rest_slots:
                    continue
                pref = int(staff_list[s_idx]["preferred_shift"])
                score = assigned_counts[s_idx] * 10.0 + (0.0 if sh == pref else soft_w)
                if score < best_score:
                    best_score = score
                    best_s = s_idx
            if best_s == -1:
                hard_conflicts += 1
            else:
                assigned_counts[best_s] += 1
                last_slot[best_s] = slot_idx
                if sh != int(staff_list[best_s]["preferred_shift"]):
                    soft_penalty += soft_w
                selected_ids.append(f"D{d}_S{sh}_{staff_list[best_s]['staff_id']}")

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    status = "FEASIBLE" if hard_conflicts == 0 else "INFEASIBLE"
    return SolverResult(
        solver_name="greedy",
        status=status,
        selected_shift_ids=selected_ids,
        hard_conflicts=hard_conflicts,
        soft_penalty=round(soft_penalty, 2),
        objective_value=round(hard_conflicts * 1000.0 + soft_penalty, 2),
        solve_time_ms=round(elapsed_ms, 2),
    )

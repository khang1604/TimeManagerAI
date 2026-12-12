"""Hill Climbing with random restarts for schedule optimization."""

from __future__ import annotations

import random
import time
from typing import Any

from src.optimization.greedy import evaluate_personal_schedule
from src.perception.schemas import ScheduleEvent, SolverResult, WorkShiftCandidate


def solve_personal_hill_climbing(
    fixed_events: list[ScheduleEvent],
    candidates: list[WorkShiftCandidate],
    target_shifts: int,
    student_id: str,
    travel_lookup: dict[tuple[str, str], float] | None = None,
    restarts: int = 5,
    max_iters: int = 80,
    seed: int = 42,
) -> SolverResult:
    """Optimize personal shift selection via Hill Climbing with random restarts."""
    t0 = time.perf_counter()
    rng = random.Random(seed)
    available = [c for c in candidates if c.is_available]
    if len(available) < target_shifts:
        return SolverResult(
            solver_name="hill_climbing",
            status="INFEASIBLE",
            selected_shift_ids=[],
            hard_conflicts=1,
            soft_penalty=0.0,
            objective_value=1000.0,
            solve_time_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    def score_state(chosen_idx: list[int]) -> tuple[int, float, float]:
        chosen = [available[i] for i in chosen_idx]
        hard, soft = evaluate_personal_schedule(fixed_events, chosen, student_id, travel_lookup)
        return hard, soft, hard * 1000.0 + soft

    best_idx: list[int] = []
    best_hard, best_soft, best_obj = 999, 0.0, 1e12

    for _ in range(restarts):
        current = rng.sample(range(len(available)), target_shifts)
        c_hard, c_soft, c_obj = score_state(current)

        for _ in range(max_iters):
            improved = False
            unused = [i for i in range(len(available)) if i not in current]
            if not unused:
                break
            for pos in range(len(current)):
                for cand_i in unused:
                    neighbor = list(current)
                    neighbor[pos] = cand_i
                    n_hard, n_soft, n_obj = score_state(neighbor)
                    if n_obj < c_obj:
                        current, c_hard, c_soft, c_obj = neighbor, n_hard, n_soft, n_obj
                        improved = True
                        break
                if improved:
                    break
            if not improved:
                break

        if c_obj < best_obj:
            best_idx, best_hard, best_soft, best_obj = current, c_hard, c_soft, c_obj

    chosen_final = [available[i] for i in best_idx]
    status = "FEASIBLE" if best_hard == 0 else "INFEASIBLE"
    return SolverResult(
        solver_name="hill_climbing",
        status=status,
        selected_shift_ids=[c.shift_id for c in chosen_final],
        hard_conflicts=best_hard,
        soft_penalty=best_soft,
        objective_value=round(best_obj, 2),
        solve_time_ms=round((time.perf_counter() - t0) * 1000.0, 2),
    )


def solve_scenario_hill_climbing(
    scenario: dict[str, Any],
    restarts: int = 3,
    max_iters: int = 60,
    seed: int = 42,
) -> SolverResult:
    """Solve multi-staff benchmark scenario using Hill Climbing with random restarts."""
    t0 = time.perf_counter()
    rng = random.Random(seed)
    num_staff = int(scenario["num_staff"])
    horizon = int(scenario["horizon_days"])
    shifts_per_day = int(scenario["shifts_per_day"])
    soft_w = float(scenario["soft_penalty_weight"])
    staff_list: list[dict[str, Any]] = scenario["staff"]
    unavail_sets = [{tuple(slot) for slot in st["unavailable_slots"]} for st in staff_list]
    min_rest_slots = max(1, int(scenario["min_rest_hours"]) // int(scenario.get("shift_hours", 8)))

    total_slots = horizon * shifts_per_day

    def evaluate(assign: list[int]) -> tuple[int, float, float]:
        hard = 0
        soft = 0.0
        last_slot = [-999] * num_staff
        for idx, s_idx in enumerate(assign):
            d, sh = divmod(idx, shifts_per_day)
            if (d, sh) in unavail_sets[s_idx]:
                hard += 1
            if idx - last_slot[s_idx] <= min_rest_slots:
                hard += 1
            last_slot[s_idx] = idx
            if sh != int(staff_list[s_idx]["preferred_shift"]):
                soft += soft_w
        return hard, soft, hard * 1000.0 + soft

    best_assign = [0] * total_slots
    best_hard, best_soft, best_obj = 999, 0.0, 1e12

    for _ in range(restarts):
        curr = [rng.randrange(num_staff) for _ in range(total_slots)]
        c_h, c_s, c_o = evaluate(curr)
        for _ in range(max_iters):
            improved = False
            for pos in rng.sample(range(total_slots), min(total_slots, 25)):
                orig = curr[pos]
                for s_cand in range(num_staff):
                    if s_cand == orig:
                        continue
                    curr[pos] = s_cand
                    n_h, n_s, n_o = evaluate(curr)
                    if n_o < c_o:
                        c_h, c_s, c_o = n_h, n_s, n_o
                        improved = True
                        break
                if not improved:
                    curr[pos] = orig
                else:
                    break
            if not improved:
                break
        if c_o < best_obj:
            best_assign, best_hard, best_soft, best_obj = list(curr), c_h, c_s, c_o

    status = "FEASIBLE" if best_hard == 0 else "INFEASIBLE"
    selected = [
        f"D{idx // shifts_per_day}_S{idx % shifts_per_day}_{staff_list[s]['staff_id']}"
        for idx, s in enumerate(best_assign)
    ]
    return SolverResult(
        solver_name="hill_climbing",
        status=status,
        selected_shift_ids=selected,
        hard_conflicts=best_hard,
        soft_penalty=round(best_soft, 2),
        objective_value=round(best_obj, 2),
        solve_time_ms=round((time.perf_counter() - t0) * 1000.0, 2),
    )

"""RQ3 Benchmark: Greedy vs Hill Climbing vs CP-SAT across 50 conflict scenarios."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.optimization.cp_sat_solver import solve_scenario_cpsat
from src.optimization.greedy import solve_scenario_greedy
from src.optimization.hill_climbing import solve_scenario_hill_climbing

ROOT_DIR = Path(__file__).resolve().parent.parent
CPSAT_DIR = ROOT_DIR / "data" / "benchmarks" / "cpsat_instances"


def run_solver_benchmark() -> pd.DataFrame:
    """Run Greedy, Hill Climbing, and CP-SAT on all 50 scenarios (15 tuning / 35 test)."""
    rows = []
    for path in sorted(CPSAT_DIR.glob("SC_*.json")):
        scenario = json.loads(path.read_text(encoding="utf-8"))
        for fn in (solve_scenario_greedy, solve_scenario_hill_climbing, solve_scenario_cpsat):
            res = fn(scenario)
            rows.append(
                {
                    "scenario_id": scenario["scenario_id"],
                    "split": scenario["split"],
                    "solver": res.solver_name,
                    "status": res.status,
                    "feasible": res.status in ("OPTIMAL", "FEASIBLE"),
                    "hard_conflicts": res.hard_conflicts,
                    "soft_penalty": res.soft_penalty,
                    "objective_value": res.objective_value,
                    "solve_time_ms": res.solve_time_ms,
                }
            )
    df = pd.DataFrame(rows)
    out_path = ROOT_DIR / "data" / "processed" / "solver_benchmark.csv"
    df.to_csv(out_path, index=False)
    return df


if __name__ == "__main__":
    df = run_solver_benchmark()
    summary = (
        df.groupby(["split", "solver"])
        .agg(
            feasible_rate=("feasible", "mean"),
            avg_obj=("objective_value", "mean"),
            avg_ms=("solve_time_ms", "mean"),
        )
        .round(3)
    )
    print(summary)

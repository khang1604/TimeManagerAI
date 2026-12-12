"""Generate synthetic datasets (3,000 weekly, 21,000 daily, 50 CP-SAT, 33 inference cases)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
REF_DIR = ROOT_DIR / "data" / "drive_reference"
SYN_DIR = ROOT_DIR / "data" / "synthetic"
BENCH_DIR = ROOT_DIR / "data" / "benchmarks"
CPSAT_DIR = BENCH_DIR / "cpsat_instances"

NUM_STUDENTS = 200
NUM_WEEKS = 15
DAYS_PER_WEEK = 7
SEED = 42


def _load_references() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    lifestyle = pd.read_csv(REF_DIR / "student_lifestyle_reference_2000.csv")
    oulad = pd.read_csv(REF_DIR / "oulad_assessments_reference.csv")
    travel = pd.read_csv(REF_DIR / "travel_matrix.csv")
    scenarios = pd.read_csv(REF_DIR / "cpsat_50_conflict_scenarios.csv")
    return lifestyle, oulad, travel, scenarios


def generate_student_and_schedule_datasets(
    rng: np.random.Generator,
    lifestyle: pd.DataFrame,
    oulad: pd.DataFrame,
    travel: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Generate 200 student profiles, 21,000 daily rows, and 3,000 weekly rows."""
    sample_idx = rng.integers(0, len(lifestyle), size=NUM_STUDENTS)
    base_life = lifestyle.iloc[sample_idx].reset_index(drop=True)
    mean_travel = float((travel["travel_minutes"] + travel["peak_buffer"] * 0.5).mean())

    profiles = pd.DataFrame(
        {
            "student_id": [f"SV_{i:03d}" for i in range(1, NUM_STUDENTS + 1)],
            "base_study_day": base_life["Study_Hours_Per_Day"].round(2),
            "base_work_day": np.clip(
                base_life["Extracurricular_Work_Hours_Per_Day"] * 0.85, 0.0, 6.0
            ).round(2),
            "base_sleep_day": base_life["Sleep_Hours_Per_Day"].round(2),
            "resilience_u": rng.normal(0.0, 0.45, size=NUM_STUDENTS).round(4),
        }
    )

    weekly_deadlines = (
        oulad.assign(week=lambda df: np.clip((df["date"] // 7) + 1, 1, NUM_WEEKS))
        .groupby("week")["id_assessment"]
        .count()
        .reindex(range(1, NUM_WEEKS + 1), fill_value=1)
    )

    daily_rows: list[dict[str, float | int | str]] = []
    weekly_rows: list[dict[str, float | int | str]] = []

    for _, prof in profiles.iterrows():
        sid = str(prof["student_id"])
        u_res = float(prof["resilience_u"])
        prev_week_hours = float(prof["base_study_day"] * 5 + prof["base_work_day"] * 4)

        for week in range(1, NUM_WEEKS + 1):
            week_factor = 1.0 + (0.18 if week in (7, 8, 14, 15) else 0.0)
            dl_base = int(weekly_deadlines.loc[week])
            dl_week = int(max(0, dl_base + rng.integers(-1, 3)))
            dl_48h = int(min(dl_week, rng.integers(0, 3)))

            day_totals: list[float] = []
            day_study: list[float] = []
            day_work: list[float] = []
            heavy_hours = 0.0
            heavy_count = 0
            short_gaps = 0
            min_gap = 180.0
            rest_deficit = 0.0
            travel_week = 0.0
            late_shifts = 0

            for dow in range(1, DAYS_PER_WEEK + 1):
                is_weekend = dow >= 6
                s_h = float(
                    np.clip(
                        prof["base_study_day"] * (0.45 if is_weekend else 1.0) * week_factor
                        + rng.normal(0.0, 0.9),
                        0.0,
                        9.0,
                    )
                )
                w_h = float(
                    np.clip(
                        prof["base_work_day"] * (1.2 if is_weekend else 0.9) + rng.normal(0.0, 1.0),
                        0.0,
                        8.0,
                    )
                )
                tot_h = s_h + w_h
                day_study.append(s_h)
                day_work.append(w_h)
                day_totals.append(tot_h)

                if s_h >= 3.0 and rng.random() < 0.42:
                    heavy_hours += s_h * 0.7
                    heavy_count += 1

                if w_h >= 3.5 and rng.random() < 0.30:
                    late_shifts += 1

                if s_h > 0 and w_h > 0:
                    t_move = float(np.clip(mean_travel + rng.normal(0.0, 8.0), 10.0, 60.0))
                    travel_week += t_move
                    gap = float(np.clip(rng.normal(65.0, 30.0), 0.0, 180.0))
                    min_gap = min(min_gap, gap)
                    req = 60.0 if s_h >= 3.0 else 45.0
                    deficit = max(0.0, req - (gap - t_move))
                    if deficit > 0:
                        short_gaps += 1
                        rest_deficit += deficit

                rolling_3d_day = float(sum(day_totals[-3:]))
                rolling_7d_day = float(sum(day_totals))
                daily_rows.append(
                    {
                        "student_id": sid,
                        "week": week,
                        "day_of_week": dow,
                        "study_hours": round(s_h, 2),
                        "work_hours": round(w_h, 2),
                        "total_active_hours": round(tot_h, 2),
                        "rolling_3d_hours": round(rolling_3d_day, 2),
                        "rolling_7d_hours": round(rolling_7d_day, 2),
                    }
                )

            study_w = float(sum(day_study))
            work_w = float(sum(day_work))
            total_w = study_w + work_w
            heavy_ratio = (heavy_hours / study_w) if study_w > 0 else 0.0
            long_days = int(sum(1 for h in day_totals if h >= 10.0))
            max_daily = float(max(day_totals))

            streak = 0
            max_streak = 0
            active_days = 0
            for h in day_totals:
                if h >= 1.5:
                    active_days += 1
                    streak += 1
                    max_streak = max(max_streak, streak)
                else:
                    streak = 0
            rest_days = 7 - active_days
            rolling_3d = float(sum(day_totals[-3:]))
            rolling_7d = total_w
            load_change = total_w - prev_week_hours

            # Latent overload score z (kept out of feature matrix)
            z = (
                -3.1
                + 0.055 * total_w
                + 0.90 * heavy_ratio
                + 0.008 * rest_deficit
                + 0.25 * late_shifts
                + 0.16 * max_streak
                + 0.22 * dl_48h
                + 0.045 * rolling_3d
                + 0.025 * max(0.0, load_change)
                + u_res
                + float(rng.normal(0.0, 0.35))
            )

            weekly_rows.append(
                {
                    "student_id": sid,
                    "week": week,
                    "study_hours_week": round(study_w, 2),
                    "work_hours_week": round(work_w, 2),
                    "total_active_hours": round(total_w, 2),
                    "heavy_study_ratio": round(heavy_ratio, 4),
                    "heavy_course_count": heavy_count,
                    "short_gap_count": short_gaps,
                    "min_gap_minutes": round(min_gap, 1),
                    "rest_deficit_minutes": round(rest_deficit, 1),
                    "travel_minutes_week": round(travel_week, 1),
                    "late_shift_count": late_shifts,
                    "long_day_count": long_days,
                    "max_daily_hours": round(max_daily, 2),
                    "consecutive_active_days": max_streak,
                    "rest_days": rest_days,
                    "deadline_count": dl_week,
                    "deadlines_next_48h": dl_48h,
                    "rolling_3d_hours": round(rolling_3d, 2),
                    "rolling_7d_hours": round(rolling_7d, 2),
                    "prev_week_hours": round(prev_week_hours, 2),
                    "weekly_load_change": round(load_change, 2),
                    "_z_latent": z,
                }
            )
            prev_week_hours = total_w

    weekly_df = pd.DataFrame(weekly_rows)
    tau1, tau2 = np.quantile(weekly_df["_z_latent"], [0.40, 0.75])
    weekly_df["overload_label"] = np.where(
        weekly_df["_z_latent"] < tau1,
        0,
        np.where(weekly_df["_z_latent"] < tau2, 1, 2),
    )
    weekly_df = weekly_df.drop(columns=["_z_latent"])

    return (
        profiles.drop(columns=["resilience_u"]),
        pd.DataFrame(daily_rows),
        weekly_df,
    )


def generate_cpsat_instances(rng: np.random.Generator, scenarios: pd.DataFrame) -> None:
    """Generate 50 detailed JSON instances matching cpsat_50_conflict_scenarios.csv."""
    CPSAT_DIR.mkdir(parents=True, exist_ok=True)
    for _, row in scenarios.iterrows():
        sc_id = str(row["scenario_id"])
        num_staff = int(row["num_staff"])
        horizon_days = int(row["horizon_days"])
        shifts_per_day = int(row["shifts_per_day"])
        density = float(row["conflict_density"])

        staff_list = []
        for s_idx in range(num_staff):
            unavail = []
            for d in range(horizon_days):
                for sh in range(shifts_per_day):
                    if rng.random() < density:
                        unavail.append([d, sh])
            staff_list.append(
                {
                    "staff_id": f"STAFF_{s_idx + 1:02d}",
                    "unavailable_slots": unavail,
                    "target_shifts": max(1, (horizon_days * shifts_per_day) // max(1, num_staff)),
                    "preferred_shift": int(rng.integers(0, shifts_per_day)),
                }
            )

        payload = {
            "scenario_id": sc_id,
            "split": str(row["split"]),
            "num_staff": num_staff,
            "horizon_days": horizon_days,
            "shifts_per_day": shifts_per_day,
            "min_rest_hours": int(row["min_rest_hours"]),
            "max_consecutive_days": int(row["max_consecutive_days"]),
            "soft_penalty_weight": int(row["soft_penalty_weight"]),
            "conflict_density": density,
            "shift_hours": 8,
            "staff": staff_list,
        }
        (CPSAT_DIR / f"{sc_id}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def generate_inference_cases() -> None:
    """Generate TC01-TC08 mandatory cases plus 25 independent scenarios (33 total)."""
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    cases = [
        {"case_id": "TC01", "name": "Trùng giờ học và làm", "expected": ["HardConflict", "RequireRescheduling"]},
        {"case_id": "TC02", "name": "Tan 11:30, làm 11:30", "expected": ["TravelConflict", "ShortGapWarning"]},
        {"case_id": "TC03", "name": "Môn nặng và ca sát giờ", "expected": ["HighFatigueWarning", "ShortGapWarning"]},
        {"case_id": "TC04", "name": "Thiếu di chuyển", "expected": ["TravelConflict"]},
        {"case_id": "TC05", "name": "Đủ nghỉ và di chuyển", "expected": []},
        {"case_id": "TC06", "name": "Hoạt động nhiều ngày liên tục", "expected": ["AccumulatedLoadWarning"]},
        {"case_id": "TC07", "name": "Thiếu địa điểm", "expected": ["MissingLocationClarification"]},
        {"case_id": "TC08", "name": "Ca qua nửa đêm", "expected": ["ValidOvernightShift"]},
    ]
    for i in range(9, 34):
        cases.append(
            {
                "case_id": f"TC{i:02d}",
                "name": f"Independent inference scenario {i:02d}",
                "expected": ["ShortGapWarning"] if i % 2 == 0 else ["AccumulatedLoadWarning"],
            }
        )
    (BENCH_DIR / "inference_cases.json").write_text(
        json.dumps(cases, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def main() -> None:
    """Run full synthetic dataset generation."""
    SYN_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    lifestyle, oulad, travel, scenarios = _load_references()

    profiles, daily_df, weekly_df = generate_student_and_schedule_datasets(
        rng, lifestyle, oulad, travel
    )
    profiles.to_csv(SYN_DIR / "student_profiles.csv", index=False)
    daily_df.to_csv(SYN_DIR / "daily_features.csv", index=False)
    weekly_df.to_csv(SYN_DIR / "weekly_features.csv", index=False)

    generate_cpsat_instances(rng, scenarios)
    generate_inference_cases()
    print(
        f"Generated: {len(profiles)} profiles, {len(daily_df)} daily, "
        f"{len(weekly_df)} weekly, {len(scenarios)} CP-SAT instances."
    )


if __name__ == "__main__":
    main()

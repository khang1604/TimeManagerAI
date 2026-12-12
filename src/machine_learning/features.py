"""Feature engineering for weekly and daily overload risk prediction (20 canonical features)."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from typing import Iterable

from src.perception.schemas import ScheduleEvent

WEEKLY_FEATURE_COLUMNS: list[str] = [
    "study_hours_week",
    "work_hours_week",
    "total_active_hours",
    "heavy_study_ratio",
    "heavy_course_count",
    "short_gap_count",
    "min_gap_minutes",
    "rest_deficit_minutes",
    "travel_minutes_week",
    "late_shift_count",
    "long_day_count",
    "max_daily_hours",
    "consecutive_active_days",
    "rest_days",
    "deadline_count",
    "deadlines_next_48h",
    "rolling_3d_hours",
    "rolling_7d_hours",
    "prev_week_hours",
    "weekly_load_change",
]

REQUIRED_REST_NORMAL_MINUTES = 45.0
REQUIRED_REST_HEAVY_MINUTES = 60.0
LONG_DAY_THRESHOLD_HOURS = 10.0
LATE_SHIFT_HOUR = 21


def extract_weekly_features(
    events: Iterable[ScheduleEvent],
    travel_lookup: dict[tuple[str, str], float] | None = None,
    deadline_count: int = 0,
    deadlines_next_48h: int = 0,
    prev_week_hours: float = 0.0,
) -> dict[str, float]:
    """Compute the 20 canonical weekly features from a student's weekly ScheduleEvents."""
    ordered = sorted(events, key=lambda e: e.start_at)
    travel_map = travel_lookup or {}

    study_hours = 0.0
    work_hours = 0.0
    heavy_study_hours = 0.0
    heavy_course_count = 0
    late_shift_count = 0
    daily_hours: dict[datetime.date, float] = defaultdict(float)

    for ev in ordered:
        dur_h = ev.duration_minutes / 60.0
        day_key = ev.start_at.date()
        daily_hours[day_key] += dur_h
        if ev.event_type == "study":
            study_hours += dur_h
            if ev.is_heavy_study:
                heavy_study_hours += dur_h
                heavy_course_count += 1
        elif ev.event_type == "work":
            work_hours += dur_h
            if ev.end_at.hour >= LATE_SHIFT_HOUR or ev.end_at.date() > ev.start_at.date():
                late_shift_count += 1

    total_active_hours = study_hours + work_hours
    heavy_study_ratio = (heavy_study_hours / study_hours) if study_hours > 0 else 0.0

    short_gap_count = 0
    min_gap_minutes = 999.0
    rest_deficit_minutes = 0.0
    travel_minutes_week = 0.0

    for prev_ev, next_ev in zip(ordered, ordered[1:]):
        if prev_ev.start_at.date() != next_ev.start_at.date():
            continue
        gap_min = (next_ev.start_at - prev_ev.end_at).total_seconds() / 60.0
        t_move = 0.0
        if prev_ev.location_id and next_ev.location_id and prev_ev.location_id != next_ev.location_id:
            t_move = travel_map.get((prev_ev.location_id, next_ev.location_id), 20.0)
        travel_minutes_week += t_move

        effective_rest = gap_min - t_move
        required_rest = (
            REQUIRED_REST_HEAVY_MINUTES if prev_ev.is_heavy_study else REQUIRED_REST_NORMAL_MINUTES
        )
        deficit = max(0.0, required_rest - effective_rest)
        if deficit > 0:
            short_gap_count += 1
            rest_deficit_minutes += deficit
        if gap_min < min_gap_minutes:
            min_gap_minutes = gap_min

    if min_gap_minutes == 999.0:
        min_gap_minutes = 480.0

    active_dates = sorted(d for d, h in daily_hours.items() if h > 0)
    max_daily_hours = max(daily_hours.values(), default=0.0)
    long_day_count = sum(1 for h in daily_hours.values() if h >= LONG_DAY_THRESHOLD_HOURS)

    consecutive_active_days = 0
    current_streak = 0
    prev_date = None
    for d in active_dates:
        if prev_date is not None and (d - prev_date).days == 1:
            current_streak += 1
        else:
            current_streak = 1
        consecutive_active_days = max(consecutive_active_days, current_streak)
        prev_date = d

    rest_days = max(0, 7 - len(active_dates))
    rolling_7d_hours = total_active_hours
    if active_dates:
        last_day = active_dates[-1]
        rolling_3d_hours = sum(
            h for d, h in daily_hours.items() if 0 <= (last_day - d).days <= 2
        )
    else:
        rolling_3d_hours = 0.0

    weekly_load_change = total_active_hours - prev_week_hours

    return {
        "study_hours_week": round(study_hours, 2),
        "work_hours_week": round(work_hours, 2),
        "total_active_hours": round(total_active_hours, 2),
        "heavy_study_ratio": round(heavy_study_ratio, 4),
        "heavy_course_count": float(heavy_course_count),
        "short_gap_count": float(short_gap_count),
        "min_gap_minutes": round(min_gap_minutes, 1),
        "rest_deficit_minutes": round(rest_deficit_minutes, 1),
        "travel_minutes_week": round(travel_minutes_week, 1),
        "late_shift_count": float(late_shift_count),
        "long_day_count": float(long_day_count),
        "max_daily_hours": round(max_daily_hours, 2),
        "consecutive_active_days": float(consecutive_active_days),
        "rest_days": float(rest_days),
        "deadline_count": float(deadline_count),
        "deadlines_next_48h": float(deadlines_next_48h),
        "rolling_3d_hours": round(rolling_3d_hours, 2),
        "rolling_7d_hours": round(rolling_7d_hours, 2),
        "prev_week_hours": round(prev_week_hours, 2),
        "weekly_load_change": round(weekly_load_change, 2),
    }

"""Knowledge Base: facts extraction from events and declarative Horn rules loader."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from src.perception.schemas import ScheduleEvent

RULES_PATH = Path(__file__).resolve().parent / "rules.json"
DEFAULT_TRAVEL_MINUTES = 20.0
REST_HEAVY_MINUTES = 60.0
REST_NORMAL_MINUTES = 45.0


@dataclass(frozen=True)
class Fact:
    """Grounded predicate fact attached to one or more event IDs."""

    predicate: str
    involved_events: tuple[str, ...]
    detail: str = ""


def load_rules(path: Path = RULES_PATH) -> list[dict[str, object]]:
    """Load Horn rules from rules.json."""
    return json.loads(path.read_text(encoding="utf-8"))


def extract_initial_facts(
    events: list[ScheduleEvent],
    travel_lookup: dict[tuple[str, str], float] | None = None,
    consecutive_active_days: int = 0,
    total_weekly_hours: float = 0.0,
) -> list[Fact]:
    """Extract initial grounded facts from schedule events and weekly context."""
    facts: list[Fact] = []
    travel_map = travel_lookup or {}
    ordered = sorted(events, key=lambda e: e.start_at)

    for ev in ordered:
        if ev.location_id is None:
            facts.append(
                Fact(
                    predicate="MissingLocation",
                    involved_events=(ev.event_id,),
                    detail=f"Sự kiện '{ev.title}' chưa có địa điểm.",
                )
            )
        if ev.end_at.date() > ev.start_at.date():
            facts.append(
                Fact(
                    predicate="ValidOvernightShift",
                    involved_events=(ev.event_id,),
                    detail=f"Ca '{ev.title}' hợp lệ qua nửa đêm.",
                )
            )

    for i, ev_a in enumerate(ordered):
        for ev_b in ordered[i + 1 :]:
            if max(ev_a.start_at, ev_b.start_at) < min(ev_a.end_at, ev_b.end_at):
                facts.append(
                    Fact(
                        predicate="TimeOverlap",
                        involved_events=(ev_a.event_id, ev_b.event_id),
                        detail=f"'{ev_a.title}' trùng giờ với '{ev_b.title}'.",
                    )
                )
                continue

            gap_min = (ev_b.start_at - ev_a.end_at).total_seconds() / 60.0
            if gap_min > 180.0:
                continue

            if ev_a.location_id is None or ev_b.location_id is None:
                continue

            t_move = (
                travel_map.get((ev_a.location_id, ev_b.location_id), DEFAULT_TRAVEL_MINUTES)
                if ev_a.location_id != ev_b.location_id
                else 0.0
            )
            req_rest = REST_HEAVY_MINUTES if ev_a.is_heavy_study else REST_NORMAL_MINUTES

            if gap_min < t_move:
                facts.append(
                    Fact(
                        predicate="InsufficientTravel",
                        involved_events=(ev_a.event_id, ev_b.event_id),
                        detail=f"chỉ có {gap_min:.0f} phút trống trong khi cần khoảng {t_move:.0f} phút đi lại",
                    )
                )

            if (gap_min - t_move) < req_rest:
                avail_rest = max(0.0, gap_min - t_move)
                facts.append(
                    Fact(
                        predicate="ShortGap",
                        involved_events=(ev_a.event_id, ev_b.event_id),
                        detail=f"chỉ còn khoảng {avail_rest:.0f} phút nghỉ (nên nghỉ tầm {req_rest:.0f} phút)",
                    )
                )
                if ev_a.is_heavy_study and ev_b.event_type == "work":
                    facts.append(
                        Fact(
                            predicate="HeavyCourse",
                            involved_events=(ev_a.event_id, ev_b.event_id),
                            detail="",
                        )
                    )
                    facts.append(
                        Fact(
                            predicate="ConsecutiveWork",
                            involved_events=(ev_a.event_id, ev_b.event_id),
                            detail="",
                        )
                    )

    if ordered and (consecutive_active_days == 0 or total_weekly_hours == 0.0):
        active_dates = sorted({ev.start_at.date() for ev in ordered})
        streak, max_streak = 0, 0
        prev_d = None
        for d in active_dates:
            streak = streak + 1 if (prev_d is not None and (d - prev_d).days == 1) else 1
            max_streak = max(max_streak, streak)
            prev_d = d
        consecutive_active_days = max(consecutive_active_days, max_streak)
        total_weekly_hours = max(total_weekly_hours, sum(ev.duration_minutes / 60.0 for ev in ordered))

    if consecutive_active_days >= 6 and total_weekly_hours >= 45.0:
        facts.append(
            Fact(
                predicate="LongStreakDays",
                involved_events=(),
                detail=f"Hoạt động {consecutive_active_days} ngày liên tục.",
            )
        )
        facts.append(
            Fact(
                predicate="HighWeeklyLoad",
                involved_events=(),
                detail=f"Tổng tải tuần {total_weekly_hours:.1f} giờ.",
            )
        )

    return facts

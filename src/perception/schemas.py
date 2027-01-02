"""Pydantic v2 data contracts for TimeManager AI."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

EventType = Literal["study", "work", "personal"]
EventStatus = Literal["confirmed", "draft"]
SeverityLevel = Literal["CRITICAL", "WARNING", "INFO"]
SolverStatus = Literal["OPTIMAL", "FEASIBLE", "INFEASIBLE", "UNKNOWN"]


class ScheduleEvent(BaseModel):
    """Canonical event model for study, work, and personal schedule items."""

    model_config = ConfigDict(extra="forbid")

    event_id: str = Field(..., min_length=1)
    student_id: str = Field(..., min_length=1)
    title: str = Field(..., min_length=1)
    event_type: EventType
    start_at: datetime
    end_at: datetime
    difficulty: int | None = Field(default=None, ge=1, le=5)
    location_id: str | None = Field(default=None, min_length=1)
    is_fixed: bool = False
    priority: int = Field(default=3, ge=1, le=5)
    source: str = Field(default="manual", min_length=1)
    status: EventStatus = "confirmed"

    @model_validator(mode="after")
    def validate_datetimes(self) -> ScheduleEvent:
        """Ensure start_at and end_at are timezone-aware and end_at > start_at."""
        if self.start_at.tzinfo is None or self.end_at.tzinfo is None:
            raise ValueError("start_at and end_at must include timezone information.")
        if self.end_at <= self.start_at:
            raise ValueError("end_at must be strictly after start_at.")
        return self

    @property
    def duration_minutes(self) -> float:
        """Return event duration in minutes."""
        return (self.end_at - self.start_at).total_seconds() / 60.0

    @property
    def is_heavy_study(self) -> bool:
        """Return True if this is a study event with difficulty >= 4."""
        return self.event_type == "study" and (self.difficulty or 0) >= 4


class WorkShiftCandidate(BaseModel):
    """Available work shift option used by optimization solvers."""

    model_config = ConfigDict(extra="forbid")

    shift_id: str = Field(..., min_length=1)
    title: str = Field(..., min_length=1)
    start_at: datetime
    end_at: datetime
    location_id: str | None = Field(default=None, min_length=1)
    event_type: EventType = "work"
    priority: int = Field(default=3, ge=1, le=5)
    is_available: bool = True

    @model_validator(mode="after")
    def validate_datetimes(self) -> WorkShiftCandidate:
        """Ensure shift timestamps are timezone-aware and ordered."""
        if self.start_at.tzinfo is None or self.end_at.tzinfo is None:
            raise ValueError("start_at and end_at must include timezone information.")
        if self.end_at <= self.start_at:
            raise ValueError("end_at must be strictly after start_at.")
        return self

    def to_schedule_event(
        self,
        student_id: str,
        status: EventStatus = "draft",
        source: str = "solver",
    ) -> ScheduleEvent:
        """Convert candidate shift into a ScheduleEvent."""
        return ScheduleEvent(
            event_id=self.shift_id,
            student_id=student_id,
            title=self.title,
            event_type=self.event_type,
            start_at=self.start_at,
            end_at=self.end_at,
            difficulty=None,
            location_id=self.location_id,
            is_fixed=False,
            priority=self.priority,
            source=source,
            status=status,
        )


class TravelEdge(BaseModel):
    """Travel time and peak buffer between two locations."""

    model_config = ConfigDict(extra="forbid")

    origin: str = Field(..., min_length=1)
    destination: str = Field(..., min_length=1)
    travel_minutes: float = Field(..., ge=0.0)
    peak_buffer: float = Field(default=0.0, ge=0.0)


class ConflictEdge(BaseModel):
    """Conflict edge in G = (V, E_h U E_s)."""

    model_config = ConfigDict(extra="forbid")

    event_a: str = Field(..., min_length=1)
    event_b: str = Field(..., min_length=1)
    edge_type: Literal["hard", "soft"]
    reason: str = Field(..., min_length=1)
    gap_minutes: float
    required_minutes: float = Field(..., ge=0.0)


class RuleViolation(BaseModel):
    """Output of the Forward Chaining knowledge engine."""

    model_config = ConfigDict(extra="forbid")

    rule_id: str = Field(..., min_length=1)
    conclusion: str = Field(..., min_length=1)
    severity: SeverityLevel
    involved_events: list[str] = Field(default_factory=list)
    message: str = Field(..., min_length=1)
    trace: list[str] = Field(default_factory=list)


class ShapFactor(BaseModel):
    """Single feature contribution from SHAP TreeExplainer."""

    model_config = ConfigDict(extra="forbid")

    feature: str = Field(..., min_length=1)
    value: float
    shap_value: float


class OverloadPrediction(BaseModel):
    """Weekly or daily overload risk prediction (0=low, 1=medium, 2=high)."""

    model_config = ConfigDict(extra="forbid")

    student_id: str = Field(..., min_length=1)
    week: int = Field(..., ge=1)
    risk_level: Literal[0, 1, 2]
    probabilities: dict[str, float]
    top_shap_factors: list[ShapFactor] = Field(default_factory=list)


class SolverResult(BaseModel):
    """Unified output contract for Greedy, Hill Climbing, and CP-SAT solvers."""

    model_config = ConfigDict(extra="forbid")

    solver_name: str = Field(..., min_length=1)
    status: SolverStatus
    selected_shift_ids: list[str] = Field(default_factory=list)
    hard_conflicts: int = Field(..., ge=0)
    soft_penalty: float = Field(..., ge=0.0)
    objective_value: float = Field(..., ge=0.0)
    solve_time_ms: float = Field(..., ge=0.0)

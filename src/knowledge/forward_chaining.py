"""Forward Chaining inference engine over Horn rules (R01-R07)."""

from __future__ import annotations

from collections import defaultdict

from src.knowledge.knowledge_base import Fact, extract_initial_facts, load_rules
from src.perception.schemas import RuleViolation, ScheduleEvent


def run_forward_chaining(
    events: list[ScheduleEvent],
    travel_lookup: dict[tuple[str, str], float] | None = None,
    consecutive_active_days: int = 0,
    total_weekly_hours: float = 0.0,
) -> tuple[list[RuleViolation], set[str]]:
    """Run Forward Chaining until fixed point; return RuleViolations and all derived predicates."""
    rules = load_rules()
    initial_facts = extract_initial_facts(
        events=events,
        travel_lookup=travel_lookup,
        consecutive_active_days=consecutive_active_days,
        total_weekly_hours=total_weekly_hours,
    )

    by_scope: dict[tuple[str, ...], dict[str, Fact]] = defaultdict(dict)
    for fact in initial_facts:
        by_scope[fact.involved_events][fact.predicate] = fact

    violations: list[RuleViolation] = []
    fired_keys: set[tuple[str, tuple[str, ...]]] = set()

    changed = True
    while changed:
        changed = False
        for scope, scope_facts in list(by_scope.items()):
            for rule in rules:
                rule_id = str(rule["rule_id"])
                premises: list[str] = list(rule["premises"])  # type: ignore[arg-type]
                conclusion = str(rule["conclusion"])
                if (rule_id, scope) in fired_keys:
                    continue
                if all(p in scope_facts for p in premises):
                    fired_keys.add((rule_id, scope))
                    changed = True
                    details = ", ".join(
                        scope_facts[p].detail for p in premises if scope_facts[p].detail
                    )
                    msg = f"{rule['description']}" if not details else f"{str(rule['description']).rstrip('.')} ({details})."
                    if conclusion not in scope_facts:
                        scope_facts[conclusion] = Fact(
                            predicate=conclusion,
                            involved_events=scope,
                            detail=details,
                        )
                    violations.append(
                        RuleViolation(
                            rule_id=rule_id,
                            conclusion=conclusion,
                            severity=str(rule["severity"]),  # type: ignore[arg-type]
                            involved_events=list(scope),
                            message=msg.strip(),
                            trace=[f"{'+'.join(premises)} -> {conclusion} ({rule_id})"],
                        )
                    )

    all_predicates = {
        pred for scope_facts in by_scope.values() for pred in scope_facts.keys()
    }
    return violations, all_predicates

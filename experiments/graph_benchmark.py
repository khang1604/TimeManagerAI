"""RQ1 Benchmark: Greedy coloring (natural vs degree_desc) on Toronto / synthetic graphs."""

from __future__ import annotations

import json
import time
from pathlib import Path

from src.graph.conflict_graph import build_conflict_graph
from src.graph.greedy_coloring import greedy_color_graph
from src.perception.schemas import ScheduleEvent

ROOT_DIR = Path(__file__).resolve().parent.parent


def run_graph_benchmark() -> dict[str, object]:
    """Compare natural vs degree-descending greedy coloring."""
    from datetime import datetime, timedelta, timezone

    tz = timezone(timedelta(hours=7))
    events = [
        ScheduleEvent(
            event_id=f"E_{i}",
            student_id="SV001",
            title=f"Event {i}",
            event_type="study" if i % 2 == 0 else "work",
            start_at=datetime(2026, 12, 7, 7 + (i % 6), 0, tzinfo=tz),
            end_at=datetime(2026, 12, 7, 9 + (i % 6), 30, tzinfo=tz),
            difficulty=4 if i % 2 == 0 else None,
            location_id="Campus" if i % 2 == 0 else "Store_Q1",
        )
        for i in range(18)
    ]
    graph, edges = build_conflict_graph(events, travel_lookup={("Campus", "Store_Q1"): 20.0})

    results = {}
    for strat in ("natural", "degree_desc"):
        t0 = time.perf_counter()
        res = greedy_color_graph(graph, strategy=strat)
        results[strat] = {
            "num_colors": res.num_colors,
            "is_valid": res.is_valid,
            "time_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    summary = {"nodes": graph.number_of_nodes(), "edges": len(edges), "coloring": results}
    out_path = ROOT_DIR / "data" / "processed" / "graph_benchmark.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    print(json.dumps(run_graph_benchmark(), indent=2))

"""Adversarial & realistic prompt evaluation suite for TimeManager AI.

Usage:
  python -m experiments.prompt_eval --mode offline
  python -m experiments.prompt_eval --mode live --url https://debatable-jawline-undivided.ngrok-free.dev
"""

from __future__ import annotations

import argparse
import json
import re
import urllib.request
from pathlib import Path
from typing import Any

from src.api.server import AnalyzeTextRequest, analyze_text

ROOT_DIR = Path(__file__).resolve().parent.parent
CASES_PATH = ROOT_DIR / "data" / "benchmarks" / "prompt_eval_cases.json"
OUT_PATH = ROOT_DIR / "data" / "processed" / "prompt_eval_report.json"

EMOJI_RE = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]")
CJK_NOISE_RE = re.compile(r"[\u4E00-\u9FFF]")


def _call_case(case: dict[str, Any], mode: str, url: str) -> dict[str, Any]:
    payload = {
        "text": case["prompt"],
        "student_id": "SV001",
        "include_alt": True,
        "use_gpu": mode == "live",
        "history": case.get("history", []),
        "saved_events": case.get("saved_events", []),
    }
    if mode == "offline":
        return analyze_text(AnalyzeTextRequest(**payload))

    req = urllib.request.Request(
        f"{url.rstrip('/')}/api/analyze-text",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "ngrok-skip-browser-warning": "true"},
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def evaluate_case(case: dict[str, Any], response: dict[str, Any]) -> list[str]:
    """Return a list of failure reasons; empty list means PASS."""
    failures: list[str] = []
    reply = str(response.get("explanation_vi") or "")
    reply_low = reply.lower()
    is_chat = bool(response.get("is_chat", False))

    if "expected_is_chat" in case and is_chat != case["expected_is_chat"]:
        failures.append(f"routing_mismatch: expected is_chat={case['expected_is_chat']}, got {is_chat}")

    events = response.get("proposed_events", [])
    if "min_events" in case and len(events) < case["min_events"]:
        failures.append(f"too_few_events: expected >= {case['min_events']}, got {len(events)}")
    if "max_events" in case and len(events) > case["max_events"]:
        failures.append(f"too_many_events: expected <= {case['max_events']}, got {len(events)}")

    for bad_hhmm in case.get("forbid_start_hhmm", []):
        if any(str(e.get("start_at", ""))[11:16] == bad_hhmm for e in events):
            failures.append(f"bad_start_time: {bad_hhmm}")

    for kw in case.get("must_not_contain", []):
        if kw.lower() in reply_low or any(kw.lower() in str(e.get("location_id") or "").lower() for e in events):
            failures.append(f"forbidden_content: '{kw}'")

    must_any = case.get("must_contain_any", [])
    if must_any and not any(kw.lower() in reply_low for kw in must_any):
        failures.append(f"missing_expected_focus: none of {must_any} found")

    if "**" in reply or "##" in reply or EMOJI_RE.search(reply) or CJK_NOISE_RE.search(reply):
        failures.append("formatting_or_token_noise")

    return failures


def run_eval(mode: str, url: str) -> dict[str, Any]:
    cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    results: list[dict[str, Any]] = []
    passed = 0
    by_category: dict[str, dict[str, int]] = {}

    for case in cases:
        cat = case["category"]
        by_category.setdefault(cat, {"total": 0, "passed": 0})
        by_category[cat]["total"] += 1
        try:
            resp = _call_case(case, mode=mode, url=url)
            failures = evaluate_case(case, resp)
        except Exception as exc:
            resp = {"error": str(exc)}
            failures = [f"runtime_error: {exc}"]

        ok = len(failures) == 0
        if ok:
            passed += 1
            by_category[cat]["passed"] += 1
        results.append(
            {
                "id": case["id"],
                "category": cat,
                "prompt": case["prompt"],
                "passed": ok,
                "failures": failures,
                "is_chat": resp.get("is_chat"),
                "reply": resp.get("explanation_vi"),
            }
        )

    summary = {
        "mode": mode,
        "total_cases": len(cases),
        "passed": passed,
        "failed": len(cases) - passed,
        "pass_rate": round(passed / max(1, len(cases)), 4),
        "by_category": by_category,
        "failures": [r for r in results if not r["passed"]],
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run TimeManager AI prompt evaluation suite.")
    parser.add_argument("--mode", choices=["offline", "live"], default="offline")
    parser.add_argument("--url", default="https://debatable-jawline-undivided.ngrok-free.dev")
    args = parser.parse_args()
    summary = run_eval(mode=args.mode, url=args.url)
    print(json.dumps({k: v for k, v in summary.items() if k != "failures"}, ensure_ascii=False, indent=2))
    print(f"Saved detailed failures ({summary['failed']}) to {OUT_PATH}")


if __name__ == "__main__":
    main()

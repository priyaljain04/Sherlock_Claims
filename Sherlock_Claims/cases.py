"""Case persistence behind the single approval gate (use case section 7).

Only the approval node of the agent calls these functions, and only after the
analyst decides. Approve / edit+approve -> a case file is written to
output/cases/. Reject -> no case is saved; the decision and reason are
recorded in output/cases/decisions.jsonl (used later for reject rate per rule).
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

import config

ACTIONS = ("case_note", "review_queue")
DECISIONS = ("approve", "edit", "reject")


def _dir(cases_dir) -> Path:
    d = Path(cases_dir) if cases_dir else config.cases_dir()
    d.mkdir(parents=True, exist_ok=True)
    return d


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def validate_decision(decision: dict) -> dict:
    if not isinstance(decision, dict) or decision.get("decision") not in DECISIONS:
        raise ValueError(f"decision must be a dict with decision in {DECISIONS}")
    if decision["decision"] == "reject" and not str(decision.get("reason") or "").strip():
        raise ValueError("A rejection needs a reason.")
    return decision


def apply_decision(package: dict, decision: dict, tool_log: list[dict],
                   cases_dir=None) -> dict:
    """Save or reject a proposed case. Returns what happened, for the agent."""
    decision = validate_decision(decision)
    d = _dir(cases_dir)
    kind = decision["decision"]
    final = dict(package)
    if kind == "edit":
        edits = {k: v for k, v in (decision.get("edits") or {}).items() if k in package}
        final.update(edits)
    record = {"decided_at": _now(), "decision": kind, "reason": decision.get("reason"),
              "analyst": decision.get("analyst"), "subject_type": package.get("subject_type"),
              "subject_id": package.get("subject_id"), "rules": package.get("rules_triggered", [])}

    if kind == "reject":
        record["case_id"] = None
        with open(d / "decisions.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        return {"saved": False, "decision": "reject", "reason": decision["reason"]}

    case_id = f"CASE-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"
    record["case_id"] = case_id
    case = {"case_id": case_id, "status": "saved", "action": final.get("action"),
            "package": final, "proposed_package": package if kind == "edit" else None,
            "decision": record, "tool_log": tool_log,
            "disclaimer": "Risk indicators for analyst review, not a fraud determination."}
    path = d / f"{case_id}.json"
    path.write_text(json.dumps(case, indent=2, default=str), encoding="utf-8")
    with open(d / "decisions.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    return {"saved": True, "decision": kind, "case_id": case_id, "path": str(path)}


def list_cases(cases_dir=None) -> list[dict]:
    d = _dir(cases_dir)
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(d.glob("CASE-*.json"))]

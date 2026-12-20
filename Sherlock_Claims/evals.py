"""Evaluations (use case section 8).

1. golden : runs each question in golden_dataset.csv through the agent and checks
            - tool   : the expected tool was the FIRST tool called
            - args   : its key arguments match (an omitted argument counts as its default)
            - grounded: every number in the answer appears in a tool result (no invented figures)
            - include: the answer contains the must_include words
            - wording: the answer never calls anything fraud / fraudulent as a finding
2. aging  : checks get_aging_analysis against an independent pandas calculation on the
            loaded data (bucket counts, billed amounts, totals, grouped counts, pending list).

    python evals.py aging                     # no Groq key needed
    python evals.py golden                    # needs GROQ_API_KEY; uses GROQ_MODEL
    python evals.py golden --limit 5 --model openai/gpt-oss-120b

Reports are written to output/evals/<kind>-<timestamp>.csv. Results measure this app on
synthetic data, not real-world accuracy.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import uuid
from datetime import datetime
from pathlib import Path

import pandas as pd
from langchain_core.messages import AIMessage, ToolMessage

import config

GOLDEN = config.ROOT / "golden_dataset.csv"

# ---------------------------------------------------------------------------
# helpers for the golden eval
# ---------------------------------------------------------------------------
_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_BUCKET = re.compile(r"\b(0-30|31-60|61-90|90\+)")
_NUM = re.compile(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?")
_FRAUD = re.compile(r"\b(is|are|was|were|confirmed|committed)\s+(fraud|fraudulent)\b|\bfraudulent\b", re.I)


def numbers_in(text: str) -> list[float]:
    """Numbers a reader would take as figures. Dates, bucket labels and rule ids are left out."""
    text = _BUCKET.sub(" ", _DATE.sub(" ", text))
    text = re.sub(r"\b[RP]\d{2}\b", " ", text)
    out = []
    for m in _NUM.findall(text):
        try:
            out.append(float(m.replace(",", "")))
        except ValueError:
            pass
    return out


def _source_numbers(texts: list[str]) -> list[float]:
    nums = []
    for t in texts:
        nums += [float(x.replace(",", "")) for x in _NUM.findall(_DATE.sub(" ", t))
                 if x.replace(",", "").replace(".", "").lstrip("-").isdigit()]
    return nums


def ungrounded_numbers(answer: str, sources: list[str], question: str = "") -> list[float]:
    """Numbers in the answer that no tool result (or the question) supports.

    A number counts as supported if a source number equals it after rounding, is within
    0.5%, or is a share (0.35) that the answer shows as a percent (35). Numbers up to 10
    are ignored (counts of steps, list positions, '4 buckets')."""
    src = _source_numbers(sources + [question])
    bad = []
    for n in numbers_in(answer):
        if abs(n) <= 10:
            continue
        ok = any(abs(n - s) <= max(0.5, 0.005 * abs(s)) or abs(n - 100 * s) <= 0.6
                 for s in src)
        if not ok:
            bad.append(n)
    return bad


def _parse_expected_args(spec: str) -> dict[str, list[str]]:
    out = {}
    for part in filter(None, (p.strip() for p in str(spec or "").split(";"))):
        k, _, v = part.partition("=")
        out[k.strip()] = [x.strip() for x in v.split("|")]
    return out


def _tool_defaults(tool_name: str) -> dict:
    from tools import ALL_TOOLS

    t = {x.name: x for x in ALL_TOOLS}[tool_name]
    return {k: f.default for k, f in t.args_schema.model_fields.items()}


def check_args(tool_name: str, args: dict, spec: str) -> list[str]:
    """Return mismatches between the call's arguments and the expected ones."""
    expected = _parse_expected_args(spec)
    if not expected:
        return []
    defaults = _tool_defaults(tool_name)
    problems = []
    for k, allowed in expected.items():
        got = args.get(k, defaults.get(k))
        if str(got) not in allowed:
            problems.append(f"{k}={got} (expected {'|'.join(allowed)})")
    return problems


def _trace(messages: list) -> tuple[list[dict], list[str], str]:
    calls, results, answer = [], [], ""
    for m in messages:
        if isinstance(m, AIMessage):
            calls += [{"name": tc["name"], "args": tc["args"]} for tc in m.tool_calls]
            if not m.tool_calls and m.content:
                answer = m.content if isinstance(m.content, str) else str(m.content)
        elif isinstance(m, ToolMessage):
            results.append(str(m.content))
    return calls, results, answer


def grade(row: dict, messages: list) -> dict:
    """Grade one golden question from the agent's messages for that question."""
    calls, results, answer = _trace(messages)
    first = calls[0] if calls else {"name": None, "args": {}}
    tool_ok = first["name"] == row["expected_tool"]
    arg_problems = check_args(first["name"], first["args"], row.get("expected_args")) if tool_ok else []
    ungrounded = ungrounded_numbers(answer, results, row["question"])
    missing = [w for w in str(row.get("must_include") or "").split(";")
               if w.strip() and w.strip().lower() not in answer.lower()]
    wording_ok = not _FRAUD.search(answer)
    checks = {"tool": tool_ok, "args": tool_ok and not arg_problems, "grounded": not ungrounded,
              "include": not missing, "wording": wording_ok}
    return {
        "question": row["question"], "expected_tool": row["expected_tool"],
        "first_tool": first["name"], "first_args": json.dumps(first["args"]),
        "tools_called": " > ".join(c["name"] for c in calls), "tool_calls": len(calls),
        **{f"ok_{k}": v for k, v in checks.items()},
        "passed": all(checks.values()),
        "problems": "; ".join(
            ([f"first tool {first['name']}"] if not tool_ok else []) + arg_problems +
            ([f"ungrounded numbers {ungrounded}"] if ungrounded else []) +
            ([f"missing {missing}"] if missing else []) +
            (["says fraud/fraudulent"] if not wording_ok else [])),
        "answer": answer[:500],
    }


def _demo_data_loaded() -> bool:
    from database import query
    try:
        return bool(query("SELECT count(*) n FROM claims WHERE claim_id = 'D00000'",
                          db_path=config.db_path())["n"].iloc[0])
    except Exception:
        return False


def run_golden(llm=None, limit: int | None = None, path: Path = GOLDEN) -> pd.DataFrame:
    """Run the golden questions. Each question gets its own thread and an in-memory checkpointer."""
    from langgraph.checkpoint.memory import InMemorySaver

    import agent

    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    if not _demo_data_loaded():
        rows = [r for r in rows if r.get("data", "any") != "demo"]
    rows = rows[:limit] if limit else rows
    graph = agent.build_graph(llm=llm, checkpointer=InMemorySaver())
    out = []
    for r in rows:
        tid = f"eval-{uuid.uuid4().hex[:8]}"
        try:
            agent.ask(graph, tid, r["question"])
            msgs = graph.get_state({"configurable": {"thread_id": tid}}).values["messages"]
            out.append(grade(r, msgs))
        except Exception as e:  # one bad question should not stop the run
            out.append({"question": r["question"], "expected_tool": r["expected_tool"],
                        "passed": False, "problems": f"error: {type(e).__name__}: {e}"})
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------
# aging accuracy eval
# ---------------------------------------------------------------------------
def _claims_frame(db_path) -> pd.DataFrame:
    """Claim-level roll-up done in pandas, independently of analytics.CLAIMS_CTE."""
    from database import query

    lines = query("SELECT * FROM claims", db_path=db_path)
    lines = lines.sort_values(["claim_id", "line_number"])
    g = lines.groupby("claim_id")
    claims = pd.DataFrame({
        "payer_id": g["payer_id"].first(), "provider_id": g["provider_id"].first(),
        "submit_date": pd.to_datetime(g["submit_date"].min()),
        "adjudication_date": pd.to_datetime(g["adjudication_date"].max()),
        "any_pending": (lines["status"] == "pending").groupby(lines["claim_id"]).any(),
        "all_denied": (lines["status"] == "denied").groupby(lines["claim_id"]).all(),
        "billed": lines["billed_amount"].astype(float).groupby(lines["claim_id"]).sum(),
    })
    claims["status"] = "paid"
    claims.loc[claims["all_denied"], "status"] = "denied"
    claims.loc[claims["any_pending"], "status"] = "pending"
    return claims.reset_index()


def _bucket(age: pd.Series) -> pd.Series:
    return pd.cut(age, [-1, 30, 60, 90, float("inf")], labels=["0-30", "31-60", "61-90", "90+"])


def run_aging(db_path=None) -> pd.DataFrame:
    """Compare get_aging_analysis with pandas on the loaded data. One row per check."""
    import analytics

    db = Path(db_path) if db_path else config.db_path()
    c = _claims_frame(db)
    as_of = max(c["submit_date"].max(), c["adjudication_date"].max())
    checks = []

    def add(name, expected, got, tol=0.01):
        if isinstance(expected, float) or isinstance(got, float):
            ok = abs(float(expected) - float(got)) <= tol
        else:
            ok = expected == got
        checks.append({"check": name, "expected": expected, "got": got, "passed": bool(ok)})

    for basis in ("open", "turnaround"):
        if basis == "open":
            sel = c[c["status"] == "pending"].copy()
            sel["age"] = (as_of - sel["submit_date"]).dt.days
        else:
            sel = c[c["status"].isin(["paid", "denied"]) & c["adjudication_date"].notna()].copy()
            sel["age"] = (sel["adjudication_date"] - sel["submit_date"]).dt.days
        sel = sel[sel["age"] >= 0]
        sel["bucket"] = _bucket(sel["age"])
        res = analytics.get_aging_analysis(basis=basis, db_path=db)
        if basis == "open":
            add("open: as_of is the latest date in the data", as_of.date().isoformat(), res["as_of"])
        add(f"{basis}: total claims", len(sel), res["total_claims"])
        add(f"{basis}: total billed", round(float(sel["billed"].sum()), 2), res["total_billed_amount"])
        got = {b["bucket"]: b for b in res["buckets"]}
        for b in ["0-30", "31-60", "61-90", "90+"]:
            part = sel[sel["bucket"] == b]
            add(f"{basis}: {b} claims", len(part), got[b]["claims"])
            add(f"{basis}: {b} billed", round(float(part["billed"].sum()), 2), round(got[b]["billed_amount"], 2))
        add(f"{basis}: buckets add up to total", res["total_claims"], sum(b["claims"] for b in res["buckets"]))
        if len(sel):
            add(f"{basis}: max age", int(sel["age"].max()), int(res["max_age_days"]))
            add(f"{basis}: average age", round(float(sel["age"].mean()), 1), float(res["avg_age_days"]), tol=0.05)

        g = analytics.get_aging_analysis(basis=basis, group_by="payer", top_n=50, db_path=db)
        for grp in g.get("groups", []):
            part = sel[sel["payer_id"] == grp["group"]]
            add(f"{basis}: payer {grp['group']} claims", len(part), grp["claims"])
            add(f"{basis}: payer {grp['group']} 90+", int((part["bucket"] == "90+").sum()), grp["90+"])

    p = analytics.get_pending_claims(min_age_days=61, top_n=1, db_path=db)
    pend = c[c["status"] == "pending"]
    add("pending list agrees with aging (61+ days)",
        int(((as_of - pend["submit_date"]).dt.days >= 61).sum()), p["pending_claims"])
    return pd.DataFrame(checks)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def save_report(df: pd.DataFrame, kind: str) -> Path:
    d = Path(os.getenv("EVALS_DIR") or config.ROOT / "output" / "evals")
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{kind}-{datetime.now():%Y%m%d-%H%M%S}.csv"
    df.to_csv(path, index=False)
    return path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Sherlock-Claims evals")
    ap.add_argument("kind", choices=["golden", "aging"])
    ap.add_argument("--limit", type=int, default=None, help="golden: only the first N questions")
    ap.add_argument("--model", default=None, help="golden: override GROQ_MODEL for this run")
    a = ap.parse_args(argv)

    if a.kind == "aging":
        df = run_aging()
        for r in df[~df["passed"]].itertuples():
            print(f"FAIL {r.check}: expected {r.expected}, got {r.got}")
    else:
        if a.model:
            os.environ["GROQ_MODEL"] = a.model
        try:
            df = run_golden(limit=a.limit)
        except RuntimeError as e:  # no GROQ_API_KEY
            print(e)
            return 2
        print(f"model: {config.groq_model()}")
        for col in ("ok_tool", "ok_args", "ok_grounded", "ok_include", "ok_wording"):
            if col in df:
                print(f"{col[3:]:>9}: {int(df[col].fillna(False).sum())}/{len(df)}")
        for r in df[~df["passed"]].itertuples():
            print(f"FAIL {r.question}: {r.problems}")
    path = save_report(df, a.kind)
    print(f"{int(df['passed'].sum())}/{len(df)} passed. Report: {path}")
    return 0 if df["passed"].all() else 1


if __name__ == "__main__":
    raise SystemExit(main())

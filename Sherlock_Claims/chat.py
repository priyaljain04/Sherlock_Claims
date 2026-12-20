"""Terminal chat with the agent, including the approval gate. The Streamlit app
(Phase 7) will use the same agent.ask / agent.resume functions.

    python chat.py                 # new conversation
    python chat.py --thread abc    # continue (or approve a pending case in) thread abc
"""

from __future__ import annotations

import argparse
import json
import uuid

import agent


def _review(package: dict) -> dict:
    print("\n=== APPROVAL NEEDED: proposed case ===")
    print(json.dumps(package["package"], indent=2))
    while True:
        choice = input("[a]pprove, [e]dit then approve, [r]eject? ").strip().lower()
        if choice == "a":
            return {"decision": "approve"}
        if choice == "e":
            summary = input("New summary (blank keeps it): ").strip()
            action = input("Action case_note/review_queue (blank keeps it): ").strip()
            edits = {k: v for k, v in (("summary", summary), ("action", action)) if v}
            return {"decision": "edit", "edits": edits}
        if choice == "r":
            reason = input("Reason (required): ").strip()
            if reason:
                return {"decision": "reject", "reason": reason}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Chat with Sherlock-Claims")
    ap.add_argument("--thread", default=None)
    a = ap.parse_args(argv)
    thread = a.thread or uuid.uuid4().hex[:8]
    graph = agent.build_graph()
    print(f"Sherlock-Claims (thread {thread}). Ctrl-D to quit.")
    out = agent._outcome(graph, thread)
    while True:
        while out["pending_approval"]:
            out = agent.resume(graph, thread, _review(out["pending_approval"]))
            if out["case_result"]:
                print(f"[case] {out['case_result']}")
        if out["answer"]:
            print(f"\nagent> {out['answer']}  ({out['tool_calls_used']} tool calls)\n")
            out["answer"] = ""
        try:
            text = input("you> ").strip()
        except EOFError:
            return 0
        if text:
            out = agent.ask(graph, thread, text)


if __name__ == "__main__":
    raise SystemExit(main())

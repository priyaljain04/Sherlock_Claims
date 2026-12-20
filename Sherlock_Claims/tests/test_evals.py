"""Evals run offline: aging eval on demo data, golden eval with a scripted model."""

import evals
from fake_llm import ScriptedLLM, ai, call


def test_aging_eval_passes_on_demo_and_fixture(demo_db, aging_db):
    for db in (demo_db, aging_db):
        df = evals.run_aging(db)
        assert len(df) > 20
        assert df["passed"].all(), df[~df["passed"]].to_string()


def test_aging_eval_catches_a_wrong_bucket(aging_db, monkeypatch):
    import analytics
    real = analytics.get_aging_analysis

    def broken(*a, **k):
        r = real(*a, **k)
        r["buckets"][0]["claims"] += 1  # simulate an off-by-one bug
        return r
    monkeypatch.setattr(analytics, "get_aging_analysis", broken)
    df = evals.run_aging(aging_db)
    assert not df["passed"].all()
    assert any("0-30 claims" in c for c in df[~df["passed"]]["check"])


def test_number_grounding():
    src = ['{"total_claims": 412, "buckets": [{"bucket": "0-30", "share_of_claims": 0.3519}],'
           ' "total_billed_amount": 45751.32, "as_of": "2025-01-20"}']
    ok = "As of 2025-01-20, 412 claims are pending ($45,751 billed); 35% are 0-30 days old."
    assert evals.ungrounded_numbers(ok, src) == []
    bad = "There are 999 pending claims worth $12,345."
    assert evals.ungrounded_numbers(bad, src) == [999.0, 12345.0]


def test_check_args_uses_defaults_and_alternatives():
    assert evals.check_args("get_aging_analysis", {}, "basis=open") == []
    assert evals.check_args("get_aging_analysis", {"basis": "turnaround"}, "basis=open")
    assert evals.check_args("get_pending_claims", {"min_age_days": 60}, "min_age_days=60|61") == []


def _golden(tmp_path, rows):
    p = tmp_path / "golden.csv"
    p.write_text("question,expected_tool,expected_args,must_include,data,notes\n" + "\n".join(rows) + "\n")
    return p


def test_golden_eval_grades_tool_args_numbers_and_wording(app_env, tmp_path):
    path = _golden(tmp_path, [
        "How old are pending claims?,get_aging_analysis,basis=open,0-30,any,",
        "How long do payers take?,get_aging_analysis,basis=turnaround,,any,",
    ])
    script = [
        # Q1: right tool and args; answer quotes a real number from the result
        ai(call("get_aging_analysis", {"basis": "open"}, id="a")),
        None,  # filled below after we know the true total
        # Q2: wrong basis, invented number, and says fraudulent
        ai(call("get_aging_analysis", {"basis": "open"}, id="b")),
        ai(content="Payers take 987654 days. These claims are fraudulent."),
    ]
    import analytics
    total = analytics.get_aging_analysis()["total_claims"]
    script[1] = ai(content=f"{total} claims are pending; most are 0-30 days old.")
    df = evals.run_golden(llm=ScriptedLLM(script=script, calls=[]), path=path)
    q1, q2 = df.iloc[0], df.iloc[1]
    assert q1["passed"], q1["problems"]
    assert not q2["passed"]
    assert q2["ok_tool"] and not q2["ok_args"]
    assert not q2["ok_grounded"] and not q2["ok_wording"]


def test_golden_dataset_file_is_valid():
    import csv
    from tools import ALL_TOOLS
    names = {t.name for t in ALL_TOOLS}
    rows = list(csv.DictReader(open(evals.GOLDEN, encoding="utf-8")))
    assert len(rows) >= 15
    for r in rows:
        assert r["expected_tool"] in names, r
        for k in evals._parse_expected_args(r["expected_args"]):
            assert k in evals._tool_defaults(r["expected_tool"]), (r["question"], k)

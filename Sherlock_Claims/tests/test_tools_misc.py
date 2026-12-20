import json

import retrieval
import tools


def test_all_tools_have_descriptions():
    names = [t.name for t in tools.ALL_TOOLS]
    assert "get_aging_analysis" in names and "propose_case_action" in names
    assert all(t.description for t in tools.ALL_TOOLS)


def test_search_knowledge_finds_rule_and_aging_definitions():
    r = retrieval.search_knowledge("R01 duplicate")
    assert r["results"][0]["text"].startswith("R01")
    a = retrieval.search_knowledge("what does the 90+ aging bucket mean")
    assert a["results"][0]["source"] == "claims_aging.txt"


def test_inventory_and_trends_tools(app_env):
    inv = json.loads(tools.get_claims_inventory.invoke({"group_by": "status"}))
    assert {g["group"] for g in inv["groups"]} == {"paid", "denied", "pending"}
    assert sum(g["claims"] for g in inv["groups"]) == inv["totals"]["claims"]
    tr = json.loads(tools.get_trends.invoke({"metric": "claims", "period": "quarter"}))
    assert len(tr["series"]) >= 4

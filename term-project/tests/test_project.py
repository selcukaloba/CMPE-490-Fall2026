"""python -m pytest -q     (needs neither Ollama nor an API key)"""
import json
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage

from app import agent, retrieval, tools
from app.config import DATA, LOG_FILE, TRUTH_FILE
from app.generate_logs import generate
from app.parse_logs import build_db, parse_line
from evaluation import build_questions
from evaluation.scoring import contains, is_correct, tool_scores, ungrounded_values

TEST, DEV = build_questions.build()      # stops with an error if generator and SQL disagree


@pytest.fixture(autouse=True)
def keyword_search_only(monkeypatch):
    """Embeddings need Ollama, so tests search by keyword."""
    original = retrieval.Index.rank
    monkeypatch.setattr(retrieval.Index, "rank", lambda self, q, method="bm25": original(self, q, "bm25"))


def test_generator_is_reproducible():
    before = LOG_FILE.read_bytes(), TRUTH_FILE.read_bytes()
    generate()
    assert (LOG_FILE.read_bytes(), TRUTH_FILE.read_bytes()) == before


def test_every_line_is_parsed_exactly_as_generated():
    parsed, unknown = build_db()
    rows = [parse_line(l) for l in LOG_FILE.read_text(encoding="utf-8").splitlines()]
    truth = json.loads(TRUTH_FILE.read_text(encoding="utf-8"))["events"]
    assert unknown == 0 and parsed == len(truth)
    assert sorted((r[0], r[3], str(r[4]), str(r[5]), str(r[6])) for r in rows) == \
        sorted((e["ts"], e["event_type"], str(e["username"]), str(e["source_ip"]), str(e["command"])) for e in truth)


@pytest.mark.parametrize("q", [q for q in TEST + DEV if q["type"] in ("counting", "lookup")], ids=lambda q: q["id"])
def test_tools_can_answer_the_question(q):
    """Third check of the answer key: the planned tool calls really return the expected value."""
    results = []
    for call in q["gold_calls"]:
        ok, text = agent.run_tool(call["tool"], call["args"])
        assert ok, text
        results.append(json.loads(text))
    r, gold = results[0], q["gold"]["value"]
    if "count" in r:
        assert r["count"] == gold
    elif q["gold"]["kind"] == "number":
        assert r["distinct_groups"] == gold
    elif "groups" in r:
        assert next(iter(r["groups"][0].values())) == gold
    else:
        assert str(gold) in r["lines"][0].replace("/usr/sbin/", "")


def test_detector_finds_attacks_and_ignores_decoys():
    text = json.dumps(tools.detect_suspicious())
    assert all(ip in text for ip in ("203.0.113.45", "198.51.100.23", "192.0.2.77"))
    assert "10.0.0." not in text and "emma" not in text
    assert "No suspicious" in tools.detect_suspicious("2026-12-15", "2026-12-15")["findings"]


def test_tool_errors_are_returned_as_text():
    assert not agent.run_tool("count_events", {"event_type": "hacking"})[0]
    assert not agent.run_tool("count_events", {"event_type": "failed_login", "start": "yesterday"})[0]
    assert not agent.run_tool("delete_logs", {})[0]
    assert "warning" in tools.count_events("failed_login", "2026-12-01", "2026-12-05")
    assert "warning" in tools.count_events("failed_login", "2026-12-01")
    assert tools.count_events("failed_login", "2026-11-30", "2026-11-30")["count"] == "unknown"
    one_day = tools.count_events("failed_login", "2026-12-18", "2026-12-18")
    assert one_day == {"count": 83, "period_searched": "2026-12-18 00:00 to 2026-12-18 23:59"}


def test_agent_loop(monkeypatch):
    """A scripted model: wrong date first, then a correct call, then the answer."""
    call = lambda args, i: AIMessage("", tool_calls=[dict(name="count_events", args=args, id=str(i))])
    script = [call(dict(event_type="failed_login", start="yesterday"), 1),
              call(dict(event_type="failed_login", start="2026-12-20", end="2026-12-20"), 2),
              AIMessage("There were 144.\nFINAL: 144")]
    fake = SimpleNamespace(invoke=lambda messages: script.pop(0))
    fake.bind_tools = lambda tools: fake
    monkeypatch.setattr(agent, "chat_model", lambda key: fake)
    q = TEST[0]
    trace = agent.answer_with_tools(q["question"], "llama3.2-3b")
    assert [s["ok"] for s in trace["steps"]] == [False, True] and is_correct(q, trace["answer"])
    scores = tool_scores(q, trace["steps"])
    assert scores["selection"] and scores["params"] == 1 and scores["ok_calls"] == 1


def test_scoring_rules():
    by = {q["id"]: q for q in TEST}
    assert is_correct(by["cou01"], "On 2026-12-20 there were 144.\nFINAL: 144")
    assert not is_correct(by["cou01"], "Between 144 and 150.\nFINAL: 150")
    assert is_correct(by["loo05"], "FINAL: 02:10:54") and is_correct(by["loo05"], "FINAL: 2:10 AM")
    assert is_correct(by["loo05"], "FINAL: 2026-12-20T02:10:54+03:00")
    spraying = "It tried 35 accounts (10 invalid and 25 valid), password spraying, T1110.003.\nFINAL: "
    assert not is_correct(by["mix04"], spraying + "35, T1110.003") and is_correct(by["mix04"], spraying + "25, T1110.003")
    assert is_correct(by["loo03"], "FINAL: December 16, 2026")
    assert not is_correct(by["kno01"], "FINAL: T1110") and is_correct(by["kno01"], "**FINAL:** T1110.003")
    assert not contains("T1110.003", "T1110") and contains("It is T1110.", "T1110")
    assert is_correct(by["una02"], "Not logged.\nFINAL: CANNOT_ANSWER") and not is_correct(by["una01"], "FINAL: No")
    assert is_correct(by["mix10"], "FINAL: No") is None
    trace = dict(answer="10.9.9.9 failed 777 times. FINAL: 777", context='{"count": 144}')
    assert ungrounded_values("How many?", trace) == ["10.9.9.9", 777, 777]


def test_mcp_server_offers_the_same_tools():
    import asyncio

    from app.mcp_server import server
    assert {t.name for t in asyncio.run(server.list_tools())} == set(agent.BY_NAME)

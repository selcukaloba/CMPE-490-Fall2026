"""The assistant: a hand-written tool-calling loop, and the no-tools baseline it is compared with.

Both return the same trace dictionary, so the evaluation can read every step:
  answer, steps (tool calls), llm_calls (latency and tokens), latency, waited, context, error
"""
import json
import re
import time

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import StructuredTool

from app.config import FIRST_DAY, HOST, LAST_DAY, MAX_TOOL_ROUNDS, MODELS, NOW
from app.llm import chat_model, invoke
from app.retrieval import search_kb, search_raw_logs
from app.tools import TOOLS

COMMON = f"""You are a log analysis assistant for the Linux server {HOST}.
The current time is {NOW} (Monday), so "yesterday" is 2026-12-20 (Sunday).
The log covers {FIRST_DAY} to {LAST_DAY} and contains only authentication events: SSH logins, sudo commands, \
new accounts and cron sessions."""

ANSWER_RULES = """First explain the answer in one to four short sentences.
If the logs or the knowledge base cannot contain the answer (other systems, passwords, network traffic, dates outside \
the log and so on), say so and do not guess.
Then end with one separate line: "FINAL: " followed by only the short answer: the number, name, IP address, time, command, \
technique ID or yes/no. Write "FINAL: CANNOT_ANSWER" if the question cannot be answered."""

TOOLS_PROMPT = COMMON + """
Use the tools to get facts. Never count or guess yourself, and never invent log entries.
- Questions about events: count_events, group_events or search_events.
- Questions about attacks or suspicious activity in the log: detect_suspicious.
- Explanations of attack techniques and their ATT&CK IDs: search_attack_kb.
- Questions about activity in the log and its ATT&CK technique need two steps: first look at the log, then call \
search_attack_kb with a description of the pattern you found.
For one specific day, set both start and end to that day. Set username, source_ip or keyword only when the question \
names them. When you have the facts, stop calling tools and answer.
""" + ANSWER_RULES

BASELINE_PROMPT = COMMON + """
Below the question you get excerpts of the raw log and of the MITRE ATT&CK knowledge base, chosen by a search engine.
Use only these excerpts.
""" + ANSWER_RULES

LC_TOOLS = [StructuredTool.from_function(f, parse_docstring=True) for f in TOOLS]
BY_NAME = {t.name: t for t in LC_TOOLS}


def _new_trace():
    return dict(answer="", steps=[], llm_calls=[], latency=0.0, waited=0.0, context="", error=None)


def _call_llm(trace, model_key, messages, tools=None):
    model = chat_model(model_key)
    cfg = MODELS[model_key]
    message, seconds, waited = invoke(model.bind_tools(tools) if tools else model, messages, cfg["rpm"], cfg["model"])
    usage = message.usage_metadata or {}
    trace["llm_calls"].append(dict(seconds=round(seconds, 3), input_tokens=usage.get("input_tokens", 0),
                                   output_tokens=usage.get("output_tokens", 0)))
    trace["latency"] += seconds
    trace["waited"] += waited
    return message


def run_tool(name, args):
    """Executes one tool call. Returns (ok, result as text); errors go back to the model as text."""
    if name not in BY_NAME:
        return False, f"Error: there is no tool named '{name}'. Available: {', '.join(BY_NAME)}."
    try:
        args = {k: v for k, v in args.items() if v is not None}
        return True, json.dumps(BY_NAME[name].invoke(args), ensure_ascii=False)
    except ValueError as e:            # includes pydantic validation errors
        return False, f"Error: {str(e)[:400]}"


def _calls_written_as_text(text):
    """Small models sometimes write a tool call as plain JSON instead of using the tool interface."""
    match = re.search(r"\{.*\}", text, re.S)
    try:
        data = json.loads(match.group(0)) if match else {}
    except json.JSONDecodeError:
        return []
    args = data.get("parameters", data.get("arguments", data.get("args")))
    if data.get("name") in BY_NAME and isinstance(args, dict):
        return [dict(name=data["name"], args=args, id="text_call")]
    return []


def answer_with_tools(question, model_key):
    trace = _new_trace()
    messages = [SystemMessage(TOOLS_PROMPT), HumanMessage(question)]
    for _ in range(MAX_TOOL_ROUNDS):
        message = _call_llm(trace, model_key, messages, LC_TOOLS)
        calls, as_text = list(message.tool_calls), False
        for bad in message.invalid_tool_calls:
            trace["steps"].append(dict(tool=bad.get("name"), args=str(bad.get("args")), ok=False, seconds=0,
                                       result="Error: unreadable tool call", malformed=True))
        if not calls and not message.invalid_tool_calls:
            calls = _calls_written_as_text(message.text)
            as_text = bool(calls)
            if not calls:
                trace["answer"] = message.text.strip()
                break
        if as_text:      # rebuild the message so that the history stays well-formed
            message = AIMessage("", tool_calls=calls)
        messages.append(message)
        for bad in message.invalid_tool_calls:
            messages.append(ToolMessage("Error: the tool arguments were not valid JSON.",
                                        tool_call_id=bad.get("id") or "invalid"))
        for call in calls:
            start = time.perf_counter()
            ok, result = run_tool(call["name"], call["args"])
            seconds = time.perf_counter() - start
            trace["latency"] += seconds
            trace["steps"].append(dict(tool=call["name"], args=call["args"], ok=ok, seconds=round(seconds, 3),
                                       result=result, malformed=as_text))
            messages.append(ToolMessage(result, tool_call_id=call["id"], name=call["name"]))
    else:
        # Out of rounds: ask once more, this time without tools.
        messages.append(HumanMessage("Stop using tools. Give your final answer now from the results above."))
        trace["answer"] = _call_llm(trace, model_key, messages).text.strip()
        trace["hit_round_limit"] = True
    trace["context"] = "\n".join(s["result"] for s in trace["steps"])
    return trace


def answer_baseline(question, model_key):
    """Plain RAG: retrieve raw log chunks and ATT&CK entries, then answer in a single model call."""
    trace = _new_trace()
    start = time.perf_counter()
    logs = search_raw_logs(question, k=4)
    techniques = [f"{d['id']} {d['name']}: {d['description'][:700]}" for d in search_kb(question, k=2)]
    trace["latency"] = time.perf_counter() - start
    trace["context"] = "LOG EXCERPTS\n" + "\n...\n".join(logs) + "\n\nATT&CK EXCERPTS\n" + "\n\n".join(techniques)
    message = _call_llm(trace, model_key, [SystemMessage(BASELINE_PROMPT),
                                           HumanMessage(f"Question: {question}\n\n{trace['context']}")])
    trace["answer"] = message.text.strip()
    return trace


def ask(question, mode="tools", model_key="llama3.2-3b"):
    return (answer_with_tools if mode == "tools" else answer_baseline)(question, model_key)


def cost_usd(trace, model_key):
    price_in, price_out = MODELS[model_key]["price"]
    return sum(c["input_tokens"] * price_in + c["output_tokens"] * price_out for c in trace["llm_calls"]) / 1e6


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Ask one question and print every step.")
    p.add_argument("question")
    p.add_argument("--model", default="llama3.2-3b", choices=MODELS)
    p.add_argument("--mode", default="tools", choices=["tools", "baseline"])
    a = p.parse_args()
    t = ask(a.question, a.mode, a.model)
    for s in t["steps"]:
        print(f"[tool] {s['tool']}({s['args']}) -> {s['result'][:300]}")
    tokens = sum(c["input_tokens"] + c["output_tokens"] for c in t["llm_calls"])
    print(f"\n{t['answer']}\n\n({t['latency']:.1f}s, {len(t['llm_calls'])} model calls, {tokens} tokens)")

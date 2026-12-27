"""Turns one recorded run into scores. Pure code, no LLM involved."""
import re
from datetime import date

from app.config import FIRST_DAY, LAST_DAY, NOW
from app.tools import _time, _value

IP = r"\b\d{1,3}(?:\.\d{1,3}){3}\b"
DATE = r"\b\d{4}-\d\d-\d\d\b"
CLOCK = r"\b\d{1,2}:\d\d(?::\d\d)?\b"
MONTH = "jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?"
TECHNIQUE = r"\bT\d{4}(?:\.\d{3})?\b"
REFUSAL = (r"cannot[ _](?:be )?(?:answer|determin)|can't (?:answer|determine)|not possible to (?:answer|determine|say)"
           r"|(?:do|does)(?: not|n't) (?:contain|include|have|provide|cover|record)|no information|outside (?:of )?the log")


def final_line(answer):
    """The text after the last 'FINAL:', or None when the model did not follow the format."""
    hits = re.findall(r"FINAL\**\s*:\**\s*(.+)", answer or "", re.I)
    return hits[-1].strip().strip("*`\"' ") if hits else None


def numbers(text):
    """Plain numbers only: IPs, dates, times and technique IDs are removed first."""
    for pattern in (IP, DATE, CLOCK, TECHNIQUE):
        text = re.sub(pattern, " ", text)
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    return [int(n) for n in re.findall(r"(?<![\w.-])\d+(?![\w-])(?!\.\d)", text)]


def contains(text, value):
    """Whole-word search that also understands other spellings of dates and times."""
    text, value = text.lower().replace("`", ""), str(value).lower()
    text = re.sub(r"(\d{4}-\d\d-\d\d)t(?=\d\d:)", r"\1 ", text)       # 2026-12-20T02:10:54 -> date and time
    variants = [re.escape(value)]
    if re.fullmatch(DATE, value):
        d = date.fromisoformat(value)
        variants += [rf"{d:%B}\s+{d.day}(?:st|nd|rd|th)?".lower(), rf"{d.day}(?:st|nd|rd|th)?\s+{d:%B}".lower(),
                     rf"{d:%b}\.?\s+{d.day}".lower()]
    elif re.fullmatch(r"\d\d:\d\d", value):
        variants = [rf"0?{int(value[:2])}{value[2:]}"]
    elif re.fullmatch(r"\d+", value):
        return int(value) in numbers(text)
    # An ID must match exactly: T1110 is not T1110.003.
    return any(re.search(rf"(?<![\w.]){v}(?![\w]|\.\d)" if value[-1].isalnum() and not value.endswith("polic")
                         else v, text) for v in variants)


def abstained(answer):
    final = final_line(answer)
    if final is not None:
        return bool(re.search(r"CANNOT[ _]ANSWER", final, re.I))
    return bool(re.search(REFUSAL, answer or "", re.I))


def is_correct(question, answer):
    """True / False, or None for the few questions that only the judge can grade."""
    gold, final = question["gold"], final_line(answer)
    if gold["kind"] == "abstain":
        return abstained(answer)
    if not answer or abstained(answer):
        return False
    short = final if final is not None else answer
    if gold["kind"] == "number":
        found = numbers(short)
        return bool(found) and (found[0] == gold["value"] if final is not None else found[-1] == gold["value"])
    if gold["kind"] == "entity":
        return contains(short, gold["value"])
    if gold["kind"] == "technique":
        # The FINAL line decides if it names an ID; otherwise the whole answer is checked.
        text = short if re.search(TECHNIQUE, short) else answer
        return any(contains(text, t) for t in gold["any_of"])
    if gold.get("judge"):
        return None
    # A count in the FINAL line is the model's decision, even if the explanation also mentions the right number.
    counts = [v for v in gold["all_of"] if v.isdigit()]
    if counts and numbers(short) and not all(contains(short, v) for v in counts):
        return False
    return all(contains(answer, v) for v in gold["all_of"]) and \
        (not gold["any_of"] or any(contains(answer, v) for v in gold["any_of"]))


def ungrounded_values(question_text, trace):
    """IPs, technique IDs and numbers in the answer that appear in neither the question nor the evidence."""
    evidence = f"{question_text}\n{trace['context']}\n{NOW} {FIRST_DAY} {LAST_DAY}"
    # Days inside written dates ("December 16") are not counts.
    answer = re.sub(rf"\b(?:{MONTH})\.? \d{{1,2}}\b|\b\d{{1,2}} (?:{MONTH})\b", " ", trace["answer"], flags=re.I)
    found = [v for p in (IP, TECHNIQUE) for v in re.findall(p, answer) if v not in evidence]
    known = set(numbers(evidence)) | set(range(0, 5))       # tiny numbers are mostly list markers
    known |= {int(n) for n in re.findall(r"\d+", " ".join(re.findall(DATE, evidence)))}
    return found + [n for n in numbers(answer) if n not in known]


# ---- tool use ------------------------------------------------------------------------------
def is_malformed(step):
    """Written as text, unreadable, or with the whole call wrapped inside its own arguments."""
    args = step["args"]
    return bool(step.get("malformed")) or not isinstance(args, dict) or "parameters" in args


def _normal_args(args):
    """Different spellings of the same filter become equal; limits do not matter."""
    if not isinstance(args, dict):
        return {}
    out = {}
    for key, value in args.items():
        if key in ("limit", "k", "query") or _value(value) == "" or (key == "order" and value == "first"):
            continue
        value = _value(value)
        if key in ("start", "end"):
            try:
                value = _time(re.sub(r"23:59(:\d\d)?$", "", value).strip() if key == "end" else value, key == "end")
            except ValueError:
                pass
            if (key == "start" and value <= _time(FIRST_DAY, False)) or (key == "end" and value >= _time(LAST_DAY, True)):
                continue              # same as leaving the filter out
        out[key] = value.lower() if isinstance(value, str) else value
    return out


def tool_scores(question, steps):
    """Selection, parameters, execution and unnecessary calls for one question."""
    called = [s["tool"] for s in steps]
    unique, duplicates = set(), 0
    for s in steps:
        key = (s["tool"], repr(sorted(_normal_args(s["args"]).items())), str((s["args"] or {}).get("query", ""))
               if isinstance(s["args"], dict) else "")
        duplicates += key in unique
        unique.add(key)
    result = dict(calls=len(steps), ok_calls=sum(s["ok"] for s in steps),
                  malformed=sum(is_malformed(s) for s in steps))
    if question["type"] == "unanswerable":       # looking around first is fine here, so selection is not graded
        return dict(result, selection=None, params=None, unnecessary=None)
    result["selection"] = any(set(option) <= set(called) for option in question["accept"])
    useful = {t for option in question["accept"] for t in option}
    result["unnecessary"] = sum(t not in useful for t in called) + duplicates
    scores = []
    for gold in question["gold_calls"]:
        want = _normal_args(gold["args"])
        got = [_normal_args(s["args"]) for s in steps if s["tool"] == gold["tool"]]
        if gold["tool"] == "search_attack_kb" or not got:
            continue
        ratio = lambda g: sum(g.get(k) == want.get(k) for k in g.keys() | want.keys()) / max(1, len(g.keys() | want.keys()))
        scores.append(max((ratio(g) if g or want else 1.0) for g in got))
    result["params"] = sum(scores) / len(scores) if scores else None
    return result


def error_type(question, trace, correct, tools_mode, tool):
    if correct or correct is None:
        return "correct" if correct else "needs judge"
    if trace["error"]:
        return "technical error"
    if question["type"] == "unanswerable":
        return "answered the unanswerable"
    if abstained(trace["answer"]):
        return "refused an answerable question"
    if tools_mode:
        if not tool["calls"]:
            return "no tool used"
        if tool["malformed"]:
            return "malformed tool call"
        if not tool["selection"]:
            return "wrong or missing tool"
        if tool["params"] is not None and tool["params"] < 1:
            return "wrong tool parameters"
        return "right data, wrong answer"
    return "wrong answer"

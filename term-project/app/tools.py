"""The five tools the assistant can call. Plain functions with fixed, read-only SQL.

The docstrings are part of the system: they are sent to the model as tool descriptions.
"""
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta
from typing import Literal

from app.config import DB_FILE, FIRST_DAY, LAST_DAY
from app.retrieval import search_kb

EventType = Literal["failed_login", "successful_login", "invalid_user", "session_opened", "session_closed",
                    "sudo_command", "sudo_denied", "user_created", "cron_session"]
# Same list plus "any" (Gemini does not accept an empty string as an enum value).
SearchType = Literal["any", "failed_login", "successful_login", "invalid_user", "session_opened", "session_closed",
                     "sudo_command", "sudo_denied", "user_created", "cron_session"]
EMPTY = {"", "none", "null", "any", "all", "*"}


@contextmanager
def _db():
    con = sqlite3.connect(DB_FILE.resolve().as_uri() + "?mode=ro", uri=True)    # read-only
    con.row_factory = sqlite3.Row
    try:
        yield con
    finally:
        con.close()


def _value(x):
    x = str(x if x is not None else "").strip()
    return "" if x.lower() in EMPTY else x


def _time(value, is_end):
    """Accepts 'YYYY-MM-DD' or 'YYYY-MM-DD HH:MM[:SS]'. A bare end date includes that whole day."""
    value = _value(value).replace("T", " ")
    if not value:
        return None
    try:
        t = datetime.fromisoformat(value).replace(tzinfo=None)
    except ValueError:
        raise ValueError(f"'{value}' is not a valid date. Use YYYY-MM-DD or 'YYYY-MM-DD HH:MM'.") from None
    if is_end and len(value) == 10:
        t += timedelta(days=1)
    return t.strftime("%Y-%m-%d %H:%M:%S")


def _where(event_type="", start="", end="", username="", source_ip="", keyword=""):
    clauses, params = [], []
    lo, hi = _time(start, False), _time(end, True)
    if lo and hi and lo >= hi:
        raise ValueError("start must be earlier than end.")
    for clause, value in [("event_type = ?", _value(event_type)), ("ts >= ?", lo), ("ts < ?", hi),
                          ("username = ?", _value(username)), ("source_ip = ?", _value(source_ip))]:
        if value:
            clauses.append(clause)
            params.append(value)
    if _value(keyword):
        clauses.append("instr(lower(raw), lower(?)) > 0")
        params.append(_value(keyword))
    return " AND ".join(clauses) or "1=1", params


def _coverage(start, end):
    """The period that was really searched, plus a warning when it is not fully inside the log."""
    lo, hi = _time(start, False), _time(end, True)
    log_start, log_end = _time(FIRST_DAY, False), _time(LAST_DAY, True)
    if (hi and hi <= log_start) or (lo and lo >= log_end):
        return {"warning": f"No data: the log only covers {FIRST_DAY} to {LAST_DAY}. Nothing is known about this period."}
    lo, hi = max(lo or log_start, log_start), min(hi or log_end, log_end)
    until = datetime.fromisoformat(hi) - timedelta(seconds=1)
    info = {"period_searched": f"{lo[:16]} to {until:%Y-%m-%d %H:%M}"}
    if _value(start) and _time(start, False) < log_start:
        info["warning"] = f"The log starts on {FIRST_DAY}. Nothing is known about earlier dates."
    return info


def count_events(event_type: EventType, start: str = "", end: str = "", username: str = "",
                 source_ip: str = "") -> dict:
    """Count log events exactly. Use it for every "how many" question.

    Args:
        event_type: kind of event to count.
        start: optional start, 'YYYY-MM-DD' or 'YYYY-MM-DD HH:MM'. Empty means from the beginning.
        end: optional end, same format. A plain date includes that whole day. Empty means that all later days are
            included too, so for a single day give that day as both start and end.
        username: optional, only events of this account.
        source_ip: optional, only events from this IP address.
    """
    where, params = _where(event_type, start, end, username, source_ip)
    with _db() as con:
        n = con.execute(f"SELECT COUNT(*) FROM events WHERE {where}", params).fetchone()[0]
    info = _coverage(start, end)
    return {"count": n if "period_searched" in info else "unknown", **info}


def group_events(event_type: EventType, group_by: Literal["username", "source_ip", "date", "hour"],
                 start: str = "", end: str = "", username: str = "", source_ip: str = "", limit: int = 5) -> dict:
    """Count events per username, IP address, date or hour of day, largest first. Use it for "which ... most"
    and "how many different ..." questions.

    Args:
        event_type: kind of event to count.
        group_by: what to group by.
        start: optional start, 'YYYY-MM-DD' or 'YYYY-MM-DD HH:MM'.
        end: optional end, same format. Empty means that all later days are included too, so for a single day give
            that day as both start and end.
        username: optional, only events of this account.
        source_ip: optional, only events from this IP address.
        limit: how many groups to list. distinct_groups always counts all of them.
    """
    column = {"username": "username", "source_ip": "source_ip", "date": "substr(ts,1,10)",
              "hour": "substr(ts,12,2)"}[group_by]
    where, params = _where(event_type, start, end, username, source_ip)
    with _db() as con:
        rows = con.execute(f"SELECT {column} AS g, COUNT(*) AS n FROM events WHERE {where} AND {column} IS NOT NULL "
                           f"GROUP BY g ORDER BY n DESC, g", params).fetchall()
    return {"distinct_groups": len(rows), "groups": [{group_by: r["g"], "count": r["n"]} for r in
                                                     rows[:max(1, min(limit, 50))]], **_coverage(start, end)}


def search_events(event_type: SearchType = "any", start: str = "", end: str = "", username: str = "",
                  source_ip: str = "", keyword: str = "", order: Literal["first", "last"] = "first",
                  limit: int = 5) -> dict:
    """Show individual log lines. Use it for "when", "who", "from where" and "which command" questions.

    Args:
        event_type: kind of event, or "any".
        start: optional start, 'YYYY-MM-DD' or 'YYYY-MM-DD HH:MM'.
        end: optional end, same format. Empty means that all later days are included too, so for a single day give
            that day as both start and end.
        username: optional, only events of this account.
        source_ip: optional, only events from this IP address.
        keyword: optional text that the log line must contain, for example part of a command.
        order: 'first' for the oldest matching lines, 'last' for the newest.
        limit: how many lines to show, at most 20.
    """
    where, params = _where(event_type, start, end, username, source_ip, keyword)
    direction = "DESC" if order == "last" else "ASC"
    with _db() as con:
        total = con.execute(f"SELECT COUNT(*) FROM events WHERE {where}", params).fetchone()[0]
        rows = con.execute(f"SELECT raw FROM events WHERE {where} ORDER BY ts {direction}, id {direction} LIMIT ?",
                           params + [max(1, min(limit, 20))]).fetchall()
    return {"total_matches": total, "lines": [r["raw"] for r in rows], **_coverage(start, end)}


def detect_suspicious(start: str = "", end: str = "") -> dict:
    """Run rule-based checks for suspicious activity (many failed logins, many accounts tried, login after many
    failures, privileged actions after such a login). It describes patterns but does not name attack techniques;
    use search_attack_kb for that.

    Args:
        start: optional start, 'YYYY-MM-DD' or 'YYYY-MM-DD HH:MM'.
        end: optional end, same format. Empty means that all later days are included too, so for a single day give
            that day as both start and end.
    """
    where, params = _where(start=start, end=end)
    with _db() as con:
        rows = con.execute(f"SELECT * FROM events WHERE {where} ORDER BY ts, id", params).fetchall()
    when = lambda r: datetime.fromisoformat(r["ts"])
    failures = {}
    for r in rows:
        if r["event_type"] == "failed_login":
            failures.setdefault(r["source_ip"], []).append(r)

    findings = []
    for ip, fails in failures.items():
        by_user = {}
        for r in fails:
            by_user.setdefault(r["username"], []).append(r)
        # Rule 1: at least 20 failures for one account from one IP within 10 minutes
        for user, tries in by_user.items():
            if any(when(tries[i + 19]) - when(tries[i]) <= timedelta(minutes=10) for i in range(len(tries) - 19)):
                findings.append(dict(pattern="many failed logins for a single account from one IP", source_ip=ip,
                                     username=user, failed_attempts=len(tries), first=tries[0]["ts"],
                                     last=tries[-1]["ts"]))
        # Rule 2: at least 10 different accounts tried from one IP within an hour, only a few times each
        burst = any(len({x["username"] for x in fails[i:] if when(x) - when(r) <= timedelta(hours=1)}) >= 10
                    for i, r in enumerate(fails)) if len(by_user) >= 10 else False
        if burst and len(fails) / len(by_user) <= 5:
            findings.append(dict(pattern="a few password attempts against each of many accounts from one IP",
                                 source_ip=ip, accounts_tried=len(by_user), failed_attempts=len(fails),
                                 first=fails[0]["ts"], last=fails[-1]["ts"]))
    # Rule 3: a login that follows at least 20 failures for the same account and IP within the last hour
    for r in rows:
        if r["event_type"] != "successful_login":
            continue
        recent = [f for f in failures.get(r["source_ip"], []) if f["username"] == r["username"]
                  and timedelta(0) <= when(r) - when(f) <= timedelta(hours=1)]
        if len(recent) < 20:
            continue
        findings.append(dict(pattern="successful login right after many failed attempts (account probably compromised)",
                             source_ip=r["source_ip"], username=r["username"], login_time=r["ts"],
                             failed_attempts_before=len(recent)))
        # Rule 4: privileged actions within an hour after such a login
        after = [x for x in rows if timedelta(0) <= when(x) - when(r) <= timedelta(hours=1)]
        commands = [x["command"] for x in after if x["event_type"] == "sudo_command" and x["username"] == r["username"]]
        created = [x["username"] for x in after if x["event_type"] == "user_created"]
        if commands:
            findings.append(dict(pattern="sudo commands run as root by the compromised account",
                                 username=r["username"], commands=commands))
        if created:
            findings.append(dict(pattern="new local account created after the compromised login",
                                 new_accounts=created))
    return {"findings": findings or "No suspicious pattern found in this period.", **_coverage(start, end)}


def search_attack_kb(query: str) -> dict:
    """Search the MITRE ATT&CK knowledge base for attack techniques, their IDs, explanations and mitigations.

    Args:
        query: description of the behaviour, a technique name or a technique ID.
    """
    if not query.strip():
        raise ValueError("query must not be empty.")
    return {"techniques": [dict(id=d["id"], name=d["name"], tactics=", ".join(d["tactics"]),
                                description=d["description"][:700], mitigations=", ".join(d["mitigations"]))
                           for d in search_kb(query, 3)]}


TOOLS = [count_events, group_events, search_events, detect_suspicious, search_attack_kb]

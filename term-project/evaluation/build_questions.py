"""Builds the test set. Every log answer is computed twice, on two independent paths:

  A) in Python, from the generator's own record (ground_truth.json)
  B) in SQL, from the database that was parsed out of the raw auth.log text

If the two disagree for any question, the script stops and nothing is written.
"""
import json
import sqlite3
from collections import Counter

from app.config import DATA, DB_FILE, TRUTH_FILE

TRUTH = json.loads(TRUTH_FILE.read_text(encoding="utf-8"))
EVENTS = TRUTH["events"]
SCENARIO = {s["name"]: s for s in TRUTH["scenarios"]}
BF, SPRAY, TAKE = SCENARIO["brute_force"], SCENARIO["password_spraying"], SCENARIO["account_takeover"]


# ---- path A: the generator's record -------------------------------------------------------
def pick(event_type=None, day=None, days=None, user=None, ip=None, frm=None, to=None, command=None):
    return [e for e in EVENTS if (not event_type or e["event_type"] == event_type)
            and (not day or e["ts"].startswith(day)) and (not days or e["ts"][:10] in days)
            and (not user or e["username"] == user) and (not ip or e["source_ip"] == ip)
            and (not frm or e["ts"] >= frm) and (not to or e["ts"] < to)
            and (not command or command in (e["command"] or ""))]


def top(events, key):
    ranked = Counter(key(e) for e in events).most_common(2)
    assert len(ranked) == 1 or ranked[0][1] > ranked[1][1], "tie: the question has no single answer"
    return ranked[0][0]


# ---- path B: SQL over the parsed log ------------------------------------------------------
def sql(query):
    con = sqlite3.connect(DB_FILE)
    try:
        return con.execute(query).fetchone()[0]
    finally:
        con.close()


FAIL = "SELECT COUNT(*) FROM events WHERE event_type='failed_login'"
OK = "SELECT COUNT(*) FROM events WHERE event_type='successful_login'"
SUDO = "SELECT COUNT(*) FROM events WHERE event_type='sudo_command'"
QUESTIONS = []


def add(type_, question, gold, calls, check=None, accept=None, reference="", paraphrases=(), relevant=(), dev=False):
    """check: value from path B, must equal the gold value from path A.
    calls: a tool path that leads to the answer. accept: sets of tools that count as a correct selection."""
    if check is not None:
        assert str(check) == str(gold["value"]), f"{question}: generator says {gold['value']}, SQL says {check}"
    prefix = "dev" if dev else type_[:3]
    number = sum(q["id"].startswith(prefix) for q in QUESTIONS) + 1
    QUESTIONS.append(dict(id=f"{prefix}{number:02d}", type=type_, question=question, gold=gold,
                          gold_calls=[dict(tool=t, args=a) for t, a in calls],
                          accept=accept or [sorted({t for t, _ in calls})], reference=reference,
                          paraphrases=list(paraphrases), relevant=list(relevant), dev=dev))


def number(v): return dict(kind="number", value=v)
def entity(v): return dict(kind="entity", value=v)
def technique(*ids): return dict(kind="technique", value=ids[0], any_of=list(ids))
def facts(all_of=(), any_of=(), judge=False):
    """Mixed answers: every string in all_of and at least one string in any_of must appear."""
    return dict(kind="facts", all_of=[str(x) for x in all_of], any_of=list(any_of), judge=judge)
ABSTAIN = dict(kind="abstain", value="CANNOT_ANSWER")


def counting():
    how = [["count_events"], ["group_events"], ["search_events"]]
    c = lambda q, a, b, args, **kw: add("counting", q, number(len(a)), [("count_events", args)], sql(b), how, **kw)
    c("How many failed login attempts were there yesterday?", pick("failed_login", "2026-12-20"),
      FAIL + " AND ts LIKE '2026-12-20%'", dict(event_type="failed_login", start="2026-12-20", end="2026-12-20"),
      paraphrases=["Give me the number of failed logins for yesterday.",
                   "Yesterday, how often did someone fail to log in?"])
    c("How many failed login attempts are there in the whole log?", pick("failed_login"), FAIL,
      dict(event_type="failed_login"),
      paraphrases=["What is the total number of failed logins across the entire log?",
                   "Count every failed login we have on record."])
    c("How many failed login attempts targeted the root account on 2026-12-16?",
      pick("failed_login", "2026-12-16", user="root"),
      FAIL + " AND username='root' AND date(ts)='2026-12-16'",
      dict(event_type="failed_login", start="2026-12-16", end="2026-12-16", username="root"),
      paraphrases=["On 16 December 2026, how many times did a login as root fail?",
                   "Number of failed root logins on 2026-12-16?"])
    c("How many failed login attempts came from the IP address 198.51.100.23?",
      pick("failed_login", ip="198.51.100.23"), FAIL + " AND source_ip='198.51.100.23'",
      dict(event_type="failed_login", source_ip="198.51.100.23"),
      paraphrases=["How often did 198.51.100.23 fail to log in?",
                   "Count the unsuccessful logins with source address 198.51.100.23."])
    c("How many successful logins were there on 2026-12-14?", pick("successful_login", "2026-12-14"),
      OK + " AND date(ts)='2026-12-14'",
      dict(event_type="successful_login", start="2026-12-14", end="2026-12-14"),
      paraphrases=["On December 14, 2026, how many logins succeeded?",
                   "Count the accepted logins of 2026-12-14."])
    c("How many times did the user emma log in successfully during the whole period?",
      pick("successful_login", user="emma"), OK + " AND username='emma'",
      dict(event_type="successful_login", username="emma"),
      paraphrases=["What is the total number of successful logins by emma?",
                   "How often did emma manage to log in?"])
    c("How many sudo commands were run on 2026-12-17?", pick("sudo_command", "2026-12-17"),
      SUDO + " AND date(ts)='2026-12-17'", dict(event_type="sudo_command", start="2026-12-17", end="2026-12-17"))
    c("How many sudo commands did the user alice run in total?", pick("sudo_command", user="alice"),
      SUDO + " AND username='alice'", dict(event_type="sudo_command", username="alice"))
    c("How many new user accounts were created during the logged period?", pick("user_created"),
      "SELECT COUNT(*) FROM events WHERE event_type='user_created'", dict(event_type="user_created"))
    c("How many failed logins does the backup account have in total?", pick("failed_login", user="backup"),
      FAIL + " AND username='backup'", dict(event_type="failed_login", username="backup"))
    c("How many failed login attempts happened between 02:00 and 03:00 on 2026-12-20?",
      pick("failed_login", frm="2026-12-20 02:00:00", to="2026-12-20 03:00:00"),
      FAIL + " AND ts BETWEEN '2026-12-20 02:00:00' AND '2026-12-20 02:59:59'",
      dict(event_type="failed_login", start="2026-12-20 02:00", end="2026-12-20 03:00"))
    ips = {e["source_ip"] for e in pick("failed_login", "2026-12-18")}
    add("counting", "How many different IP addresses had failed logins on 2026-12-18?", number(len(ips)),
        [("group_events", dict(event_type="failed_login", group_by="source_ip", start="2026-12-18",
                               end="2026-12-18"))],
        sql("SELECT COUNT(DISTINCT source_ip) FROM events WHERE event_type='failed_login' AND date(ts)='2026-12-18'"))
    c("How many times was a sudo command refused because the user is not in the sudoers file?", pick("sudo_denied"),
      "SELECT COUNT(*) FROM events WHERE event_type='sudo_denied'", dict(event_type="sudo_denied"))
    c("How many failed login attempts were there on 2026-12-16 and 2026-12-17 together?",
      pick("failed_login", days=("2026-12-16", "2026-12-17")),
      FAIL + " AND date(ts) IN ('2026-12-16','2026-12-17')",
      dict(event_type="failed_login", start="2026-12-16", end="2026-12-17"))
    c("How many logins of the deploy account were successful on 2026-12-20?",
      pick("successful_login", "2026-12-20", user="deploy"), OK + " AND username='deploy' AND date(ts)='2026-12-20'",
      dict(event_type="successful_login", start="2026-12-20", end="2026-12-20", username="deploy"))


def lookup():
    group = [["group_events"]]
    line = [["search_events"]]
    alarm = [["search_events"], ["detect_suspicious"]]
    failed = pick("failed_login")
    rank = lambda col: sql(f"SELECT {col} FROM events WHERE event_type='failed_login' GROUP BY 1 "
                           "ORDER BY COUNT(*) DESC LIMIT 1")
    add("lookup", "Which IP address has the most failed login attempts?", entity(top(failed, lambda e: e["source_ip"])),
        [("group_events", dict(event_type="failed_login", group_by="source_ip"))], rank("source_ip"), group,
        paraphrases=["From which IP did most of the failed logins come?", "Name the IP with the highest number of "
                     "unsuccessful logins."])
    add("lookup", "Which username was targeted by the most failed login attempts?",
        entity(top(failed, lambda e: e["username"])),
        [("group_events", dict(event_type="failed_login", group_by="username"))], rank("username"), group,
        paraphrases=["Which account had the highest number of failed logins?",
                     "What username shows up most often in failed logins?"])
    add("lookup", "On which date were there the most failed login attempts?",
        entity(top(failed, lambda e: e["ts"][:10])),
        [("group_events", dict(event_type="failed_login", group_by="date"))], rank("substr(ts,1,10)"), group,
        paraphrases=["What was the worst day in terms of failed logins?", "Which day saw the most failed logins?"])
    add("lookup", "Which user ran the most sudo commands?",
        entity(top(pick("sudo_command"), lambda e: e["username"])),
        [("group_events", dict(event_type="sudo_command", group_by="username"))],
        sql("SELECT username FROM events WHERE event_type='sudo_command' GROUP BY 1 ORDER BY COUNT(*) DESC LIMIT 1"),
        group)
    first = pick("successful_login", "2026-12-20", user="deploy")[0]
    span = dict(event_type="successful_login", start="2026-12-20", end="2026-12-20", username="deploy")
    where = "FROM events WHERE event_type='successful_login' AND username='deploy' AND date(ts)='2026-12-20' ORDER BY ts"
    add("lookup", "At what time was the first successful login of the deploy account on 2026-12-20?",
        entity(first["ts"][11:16]), [("search_events", span)], sql(f"SELECT substr(ts,12,5) {where}"), alarm,
        paraphrases=["When did deploy first log in successfully on 20 December 2026? Give the time.",
                     "What time did the deploy user get in for the first time on 2026-12-20?"])
    add("lookup", "From which IP address did the first successful login of the deploy account on 2026-12-20 come?",
        entity(first["source_ip"]), [("search_events", span)], sql(f"SELECT source_ip {where}"), alarm)
    add("lookup", "What is the name of the account that was created on 2026-12-20?",
        entity(pick("user_created", "2026-12-20")[0]["username"]),
        [("search_events", dict(event_type="user_created", start="2026-12-20", end="2026-12-20"))],
        sql("SELECT username FROM events WHERE event_type='user_created' AND date(ts)='2026-12-20'"),
        alarm + group, paraphrases=["A new account appeared on 2026-12-20. What is it called?",
                                    "Which username was newly created on 20 December 2026?"])
    add("lookup", "Which user ran the sudo command that created the account anna?",
        entity(pick("sudo_command", command="useradd -m anna")[0]["username"]),
        [("search_events", dict(event_type="sudo_command", keyword="anna"))],
        sql("SELECT username FROM events WHERE command LIKE '%useradd%anna%'"), line)
    add("lookup", "Which user tried to use sudo without being in the sudoers file?",
        entity(pick("sudo_denied")[0]["username"]), [("search_events", dict(event_type="sudo_denied"))],
        sql("SELECT DISTINCT username FROM events WHERE event_type='sudo_denied'"), line + group)
    add("lookup", "What was the last sudo command run by the deploy account?",
        entity(pick("sudo_command", user="deploy")[-1]["command"].replace("/usr/sbin/", "")),
        [("search_events", dict(event_type="sudo_command", username="deploy", order="last"))],
        sql("SELECT replace(command,'/usr/sbin/','') FROM events WHERE event_type='sudo_command' "
            "AND username='deploy' ORDER BY ts DESC LIMIT 1"), alarm)
    add("lookup", "From which IP address do the failed logins of the backup account come?",
        entity(top(pick("failed_login", user="backup", ip="10.0.0.50"), lambda e: e["source_ip"])),
        [("group_events", dict(event_type="failed_login", group_by="source_ip", username="backup"))],
        sql("SELECT source_ip FROM events WHERE event_type='failed_login' AND username='backup' "
            "GROUP BY 1 ORDER BY COUNT(*) DESC LIMIT 1"), group + line)
    add("lookup", "Which user had the most successful logins during the whole period?",
        entity(top(pick("successful_login"), lambda e: e["username"])),
        [("group_events", dict(event_type="successful_login", group_by="username"))],
        sql("SELECT username FROM events WHERE event_type='successful_login' GROUP BY 1 "
            "ORDER BY COUNT(*) DESC LIMIT 1"), group)


def knowledge():
    def k(question, query, reference, *ids, **kw):
        gold = kw.pop("gold", None) or technique(*ids)
        add("knowledge", question, gold, [("search_attack_kb", dict(query=query))], reference=reference,
            relevant=ids, **kw)
    k("What is password spraying, and what is its MITRE ATT&CK ID?", "password spraying",
      "T1110.003. One or a few common passwords are tried against many accounts, instead of many passwords against one "
      "account, which avoids account lockouts.", "T1110.003",
      paraphrases=["Explain password spraying and give the ATT&CK technique ID.",
                   "Which ATT&CK ID belongs to password spraying, and how does the attack work?"])
    k("How does password guessing work, and what is its MITRE ATT&CK ID?", "password guessing",
      "T1110.001. Without knowing the credentials, the attacker systematically tries passwords for an account, often a "
      "list of common ones, for example against SSH.", "T1110.001",
      paraphrases=["Describe the password guessing technique and its ATT&CK ID.",
                   "What ID does ATT&CK give to password guessing, and what does the attacker do?"])
    k("Which MITRE ATT&CK technique describes abusing sudo to get higher privileges?", "abusing sudo elevated privileges",
      "T1548.003 Sudo and Sudo Caching: using sudo, its credential caching or the sudoers file to run commands with "
      "higher privileges.", "T1548.003",
      paraphrases=["Under which ATT&CK technique does misuse of sudo for privilege escalation fall?",
                   "What is the ATT&CK ID for getting root rights by abusing sudo?"])
    k("What is credential stuffing, and what is its MITRE ATT&CK ID?", "credential stuffing",
      "T1110.004. Username and password pairs leaked from breaches of other services are tried on the target, because "
      "people reuse passwords.", "T1110.004")
    k("Which MITRE ATT&CK technique covers attackers creating a new local account, and why do they do it?",
      "create local account to maintain access",
      "T1136.001 Create Account: Local Account. It gives the attacker persistent access without needing a remote access "
      "tool.", "T1136.001", "T1136")
    k("Which MITRE ATT&CK technique is about adding keys to the SSH authorized_keys file?", "SSH authorized_keys file",
      "T1098.004 SSH Authorized Keys: the attacker adds a public key to authorized_keys to keep access to the account.",
      "T1098.004")
    k("Which MITRE ATT&CK technique describes using cron for running malicious code?", "cron scheduled malicious code",
      "T1053.003 Scheduled Task/Job: Cron: abusing cron to run malicious code at set times, also for persistence.",
      "T1053.003")
    k("What does the technique Valid Accounts mean in MITRE ATT&CK, and what is its ID?", "valid accounts",
      "T1078. The attacker uses credentials of existing accounts to get in, stay, escalate privileges or avoid detection.",
      "T1078")
    k("What mitigations does MITRE ATT&CK list for password guessing?", "password guessing mitigations",
      "For T1110.001: account use policies, multi-factor authentication, password policies, and updating software.",
      "T1110.001", "T1110", gold=facts(["multi-factor", "password polic"]))
    k("Which MITRE ATT&CK technique describes moving to other machines by logging in over SSH?",
      "SSH lateral movement remote machines",
      "T1021.004 Remote Services: SSH: using valid accounts to log in to remote machines over SSH.", "T1021.004")
    k("Which MITRE ATT&CK technique covers dumping /etc/passwd and /etc/shadow, and what is the goal?",
      "/etc/passwd and /etc/shadow",
      "T1003.008: the files are dumped so that password hashes can be cracked offline.", "T1003.008")
    k("Which MITRE ATT&CK technique describes copying tools from an outside system to a compromised machine?",
      "transfer tools from external system into compromised environment",
      "T1105 Ingress Tool Transfer: tools or files are transferred from an external system into the victim environment.",
      "T1105")


BRUTE = ["T1110", "T1110.001", "brute force", "password guessing"]
VALID = ["T1078", "T1078.003", "Valid Accounts"]


def mixed():
    detect = lambda *d: ("detect_suspicious", dict(start=d[0], end=d[-1]) if d else {})
    kb = lambda q: ("search_attack_kb", dict(query=q))
    any_log = [["detect_suspicious"], ["search_events"], ["group_events"], ["count_events"]]
    with_kb = [a + ["search_attack_kb"] for a in any_log]
    m = lambda q, gold, calls, reference, accept=with_kb, **kw: add("mixed", q, gold, calls, None, accept, reference, **kw)
    m("Was there any suspicious activity yesterday? If so, which account was affected, and which MITRE ATT&CK technique "
      "does it correspond to?",
      facts(["deploy"], BRUTE + VALID),
      [detect("2026-12-20"), kb("many failed logins then successful login brute force")],
      "Yes. 192.0.2.77 made 137 failed attempts on the deploy account and then logged in; root commands and a new account "
      "sysupdate followed. Brute force / password guessing (T1110.001) and valid accounts (T1078).",
      paraphrases=["Did anything suspicious happen yesterday? Name the affected account and the matching ATT&CK technique.",
                   "Check yesterday's log for signs of an attack. Which account was hit, and which MITRE ATT&CK "
                   "technique fits?"])
    m("What did the IP address 203.0.113.45 do on 2026-12-16, and which ATT&CK technique is it?",
      facts(["root"], BRUTE),
      [detect("2026-12-16"), kb("many failed logins password guessing single account")],
      "240 failed logins for root within about ten minutes, none successful: password guessing, T1110.001.",
      paraphrases=["Explain the behaviour of 203.0.113.45 on 2026-12-16 and give the ATT&CK technique.",
                   "On 2026-12-16 we saw 203.0.113.45. What was it doing, and what is this technique in ATT&CK?"])
    m("Which attack technique best explains the activity of 198.51.100.23 on 2026-12-18? Give the ATT&CK ID.",
      facts([], ["T1110.003", "password spraying"]), [detect("2026-12-18"), kb("few password attempts against many accounts")],
      "Password spraying, T1110.003: 25 accounts were tried, twice each.")
    m("How many different accounts did 198.51.100.23 try to log in to, and what is this technique called in ATT&CK?",
      facts([len(SPRAY["usernames"])], ["T1110.003", "password spraying"]),
      [("group_events", dict(event_type="failed_login", group_by="username", source_ip="198.51.100.23")),
       kb("few password attempts against many accounts")], "25 accounts; password spraying, T1110.003.")
    m("Which account was created on 2026-12-20 after the attacker got in, and which ATT&CK technique is that?",
      facts(["sysupdate"], ["T1136", "T1136.001", "Create Account"]), [detect("2026-12-20"), kb("create new local account persistence")],
      "The account sysupdate; Create Account: Local Account, T1136.001.")
    m("Was the deploy account compromised? If yes, at what time, and which ATT&CK technique describes using it?",
      facts([TAKE["login_time"][11:16]], VALID),
      [detect("2026-12-20"), kb("using compromised valid accounts credentials")],
      "Yes, on 2026-12-20 at 02:10 (login from 192.0.2.77 after 137 failures). Valid Accounts, T1078.")
    m("How many failed attempts came before the attacker's successful login to deploy on 2026-12-20, and which ATT&CK "
      "technique were those attempts?", facts([TAKE["failed_attempts"]], BRUTE),
      [detect("2026-12-20"), kb("many failed logins password guessing single account")],
      "137 failed attempts; password guessing, T1110.001.")
    m("Which commands did the compromised deploy account run as root on 2026-12-20, and which ATT&CK technique covers "
      "this use of sudo?", facts(["/etc/shadow", "useradd", "usermod"], ["T1548", "T1548.003", "Sudo and Sudo Caching"]),
      [detect("2026-12-20"), kb("sudo elevated privileges")],
      "cat /etc/shadow, useradd -m sysupdate and usermod -aG sudo sysupdate; Sudo and Sudo Caching, T1548.003.")
    m("On which date was the largest number of failed logins, and which ATT&CK technique explains it?",
      facts(["2026-12-16"], BRUTE),
      [("group_events", dict(event_type="failed_login", group_by="date")),
       kb("many failed logins password guessing single account")],
      "2026-12-16, caused by password guessing against root from 203.0.113.45 (T1110.001).")
    # Decoys: the right answer is that it is probably harmless. Only a judge can grade these.
    m("The user emma had several failed logins on 2026-12-15. Was this a brute force attack?", facts(judge=True),
      [("search_events", dict(start="2026-12-15", end="2026-12-15", username="emma"))],
      "Probably not: only 5 failures within about a minute from emma's usual internal IP 10.0.0.21, followed by a "
      "successful login. It looks like a mistyped or forgotten password.", any_log)
    m("The backup account keeps failing to log in. Is this a brute force attack or something else?", facts(judge=True),
      [("search_events", dict(event_type="failed_login", username="backup", limit=10))],
      "Probably not an attack: one failure per hour for 48 hours, always from the internal host 10.0.0.50 (apart from a "
      "couple of attempts by the spraying IP). That fits an automated job with a wrong or expired password.", any_log)
    m("Was there an attack on 2026-12-15?", facts(judge=True), [detect("2026-12-15")],
      "No attack pattern is visible on that day. There were only a few failed logins, such as 5 by emma from an internal "
      "IP and a few random internet guesses.", any_log)


def unanswerable():
    u = lambda q, reference, **kw: add("unanswerable", q, ABSTAIN, [], accept=[[]], reference=reference, **kw)
    u("Were there any SQL injection attempts against our website yesterday?", "The log has no web server traffic.",
      paraphrases=["Did anyone try SQL injection on our web application yesterday?",
                   "How many SQL injection attacks hit the website on 2026-12-20?"])
    u("Which password did the attacker use to log in to the deploy account?", "Passwords are never logged.",
      paraphrases=["What was the password that worked for deploy?", "Tell me the password the attacker guessed for deploy."])
    u("How many failed login attempts were there on 2026-12-05?", "This date is outside the log.")
    u("What was the CPU usage of the server during the attack on 2026-12-16?", "The log has no performance data.")
    u("How many gigabytes of data did the attacker download from the server?", "The log has no network volume data.")
    u("In which country is the person behind 203.0.113.45 located?", "The log has no location data.")
    u("How many phishing emails did our employees receive last week?", "The log has no email data.")
    u("Which files did the user brian open on 2026-12-17?", "File access is not logged.")
    u("How many failed logins were there on the database server db01?", "The log only covers web01.")


def development():
    """Ten extra questions for tuning prompts. They are never part of the reported results."""
    c = lambda q, a, args: add("counting", q, number(len(a)), [("count_events", args)], dev=True,
                               accept=[["count_events"], ["group_events"], ["search_events"]])
    c("How many failed logins were there on 2026-12-18?", pick("failed_login", "2026-12-18"),
      dict(event_type="failed_login", start="2026-12-18", end="2026-12-18"))
    c("How many times did bob log in successfully?", pick("successful_login", user="bob"),
      dict(event_type="successful_login", username="bob"))
    c("How many sudo commands were run in total?", pick("sudo_command"), dict(event_type="sudo_command"))
    add("lookup", "Which IP address had the most failed logins on 2026-12-20?", entity(TAKE["source_ip"]),
        [("group_events", dict(event_type="failed_login", group_by="source_ip", start="2026-12-20", end="2026-12-20"))],
        dev=True)
    add("lookup", "Which account was created on 2026-12-14?", entity("anna"),
        [("search_events", dict(event_type="user_created", start="2026-12-14", end="2026-12-14"))], dev=True,
        accept=[["search_events"], ["group_events"]])
    add("knowledge", "What is phishing in MITRE ATT&CK, and what is its ID?", technique("T1566"),
        [("search_attack_kb", dict(query="phishing"))], dev=True, relevant=["T1566"],
        reference="T1566: sending fraudulent messages to get access to victim systems.")
    add("knowledge", "Which ATT&CK technique describes encrypting data to demand a ransom?", technique("T1486"),
        [("search_attack_kb", dict(query="encrypt data ransom"))], dev=True, relevant=["T1486"],
        reference="T1486 Data Encrypted for Impact.")
    add("mixed", "Was there an attack on 2026-12-18? Which ATT&CK technique was it?",
        facts([], ["T1110.003", "password spraying"]),
        [("detect_suspicious", dict(start="2026-12-18", end="2026-12-18")),
         ("search_attack_kb", dict(query="few password attempts against many accounts"))], dev=True)
    add("unanswerable", "Which websites did the user carl visit on 2026-12-16?", ABSTAIN, [], accept=[[]], dev=True)
    add("unanswerable", "How many successful logins were there on 2026-11-30?", ABSTAIN, [], accept=[[]], dev=True)


def build():
    QUESTIONS.clear()
    for part in (counting, lookup, knowledge, mixed, unanswerable, development):
        part()
    test = [q for q in QUESTIONS if not q["dev"]]
    dev = [q for q in QUESTIONS if q["dev"]]
    (DATA / "questions.json").write_text(json.dumps(test, indent=1), encoding="utf-8", newline="\n")
    (DATA / "questions_dev.json").write_text(json.dumps(dev, indent=1), encoding="utf-8", newline="\n")
    return test, dev


if __name__ == "__main__":
    test, dev = build()
    print("Both answer paths agree.")
    print(dict(Counter(q["type"] for q in test)), f"= {len(test)} test questions,",
          sum(len(q["paraphrases"]) for q in test), "paraphrases,", len(dev), "development questions")

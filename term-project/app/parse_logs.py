"""Raw auth.log text -> SQLite. Knows nothing about the generator or the injected scenarios."""
import re
import sqlite3

from app.config import DB_FILE, LOG_FILE

LINE = re.compile(r"^(\d{4}-\d\d-\d\d)T(\d\d:\d\d:\d\d)\S* (\S+) ([\w-]+)(?:\[\d+\])?: (.*)$")
RULES = [
    ("failed_login", r"Failed password for (?:invalid user )?(?P<user>\S+) from (?P<ip>\S+) port"),
    ("invalid_user", r"Invalid user (?P<user>\S+) from (?P<ip>\S+)"),
    ("successful_login", r"Accepted \w+ for (?P<user>\S+) from (?P<ip>\S+) port"),
    ("session_opened", r"pam_unix\(sshd:session\): session opened for user (?P<user>[^\s(]+)"),
    ("session_closed", r"pam_unix\(sshd:session\): session closed for user (?P<user>[^\s(]+)"),
    ("cron_session", r"pam_unix\(cron:session\): session opened for user (?P<user>[^\s(]+)"),
    ("sudo_denied", r"\s*(?P<user>\S+) : user NOT in sudoers ;.*COMMAND=(?P<cmd>.*)"),
    ("sudo_command", r"\s*(?P<user>\S+) : TTY=.*COMMAND=(?P<cmd>.*)"),
    ("user_created", r"new user: name=(?P<user>[^,]+),"),
]
RULES = [(name, re.compile(rx)) for name, rx in RULES]
EVENT_TYPES = [name for name, _ in RULES]


def parse_line(line):
    m = LINE.match(line)
    if not m:
        return None
    day, clock, host, process, message = m.groups()
    for name, rx in RULES:
        hit = rx.match(message)
        if hit:
            g = hit.groupdict()
            return (f"{day} {clock}", host, process, name, g.get("user"), g.get("ip"), g.get("cmd"), line)
    return (f"{day} {clock}", host, process, "other", None, None, None, line)


def build_db(log_file=LOG_FILE, db_file=DB_FILE):
    rows = [parse_line(l) for l in log_file.read_text(encoding="utf-8").splitlines() if l.strip()]
    unparsed = sum(r is None for r in rows)
    con = sqlite3.connect(db_file)
    con.executescript("""DROP TABLE IF EXISTS events;
        CREATE TABLE events (id INTEGER PRIMARY KEY, ts TEXT, host TEXT, process TEXT, event_type TEXT,
                             username TEXT, source_ip TEXT, command TEXT, raw TEXT);""")
    con.executemany("INSERT INTO events (ts,host,process,event_type,username,source_ip,command,raw) "
                    "VALUES (?,?,?,?,?,?,?,?)", [r for r in rows if r])
    con.commit()
    con.close()
    return len(rows) - unparsed, unparsed


if __name__ == "__main__":
    ok, bad = build_db()
    print(f"{ok} lines parsed, {bad} lines not recognised -> {DB_FILE}")

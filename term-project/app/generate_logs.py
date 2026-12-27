"""Creates a synthetic Linux auth.log with injected attack scenarios.

Two files are written:
  auth.log           raw text only, this is all the assistant's pipeline ever sees
  ground_truth.json  the generator's own record of every event and scenario
The same seed always produces exactly the same files.
"""
import json
import random
from datetime import datetime, timedelta

from app.config import DATA, FIRST_DAY, HOST, LOG_FILE, TRUTH_FILE

SEED = 490
START = datetime.fromisoformat(FIRST_DAY)

ADMINS = {"alice": "10.0.0.11", "bob": "10.0.0.12"}
EMPLOYEES = {"emma": "10.0.0.21", "mike": "10.0.0.22", "diana": "10.0.0.23", "brian": "10.0.0.24",
             "sophie": "10.0.0.25", "carl": "10.0.0.26", "eva": "10.0.0.27", "eric": "10.0.0.28",
             "irene": "10.0.0.29", "oscar": "10.0.0.30", "paula": "10.0.0.31"}
SERVICES = {"deploy": "10.0.0.40", "backup": "10.0.0.50"}
REAL_USERS = {**ADMINS, **EMPLOYEES, **SERVICES}
FAKE_USERS = ["admin", "test", "oracle", "postgres", "ubuntu", "guest", "ftpuser", "mysql", "pi", "jenkins"]
ADMIN_COMMANDS = ["/usr/bin/apt update", "/usr/bin/apt upgrade -y", "/usr/bin/systemctl restart nginx",
                  "/usr/bin/systemctl status nginx", "/usr/bin/journalctl -u nginx",
                  "/usr/bin/tail -n 100 /var/log/nginx/error.log", "/usr/sbin/nginx -t", "/usr/bin/df -h"]


class LogWriter:
    def __init__(self):
        self.rng = random.Random(SEED)
        self.events = []      # structured record of what we intended
        self.lines = []       # (timestamp, order, text)
        self.scenarios = []

    def _add(self, ts, process, message, event_type, username=None, source_ip=None, command=None):
        text = f"{ts.isoformat()}+03:00 {HOST} {process}: {message}"
        self.lines.append((ts, len(self.lines), text))
        self.events.append(dict(ts=ts.strftime("%Y-%m-%d %H:%M:%S"), event_type=event_type,
                                username=username, source_ip=source_ip, command=command))

    def _sshd(self):
        return f"sshd[{self.rng.randint(1000, 60000)}]"

    def failed(self, ts, user, ip):
        sshd, port = self._sshd(), self.rng.randint(30000, 65000)
        prefix = ""
        if user not in REAL_USERS and user != "root":
            # Real sshd logs an extra "Invalid user" line for accounts that do not exist.
            self._add(ts, sshd, f"Invalid user {user} from {ip} port {port}", "invalid_user", user, ip)
            prefix = "invalid user "
        self._add(ts, sshd, f"Failed password for {prefix}{user} from {ip} port {port} ssh2",
                  "failed_login", user, ip)

    def login(self, ts, user, ip, minutes=None, method="password"):
        sshd, port = self._sshd(), self.rng.randint(30000, 65000)
        extra = ": ED25519 SHA256:Zk3vYb0c9QxT1n" if method == "publickey" else ""
        self._add(ts, sshd, f"Accepted {method} for {user} from {ip} port {port} ssh2{extra}",
                  "successful_login", user, ip)
        self._add(ts, sshd, f"pam_unix(sshd:session): session opened for user {user}(uid=1000) by (uid=0)",
                  "session_opened", user)
        end = ts + timedelta(minutes=minutes or self.rng.randint(5, 180))
        self._add(end, sshd, f"pam_unix(sshd:session): session closed for user {user}",
                  "session_closed", user)

    def sudo(self, ts, user, command):
        self._add(ts, "sudo", f"{user:>8} : TTY=pts/0 ; PWD=/home/{user} ; USER=root ; COMMAND={command}",
                  "sudo_command", user, command=command)

    def sudo_denied(self, ts, user, command):
        self._add(ts, "sudo", f"{user:>8} : user NOT in sudoers ; TTY=pts/0 ; PWD=/home/{user} ; "
                  f"USER=root ; COMMAND={command}", "sudo_denied", user, command=command)

    def new_user(self, ts, name, uid):
        self._add(ts, f"useradd[{self.rng.randint(1000, 60000)}]",
                  f"new user: name={name}, UID={uid}, GID={uid}, home=/home/{name}, shell=/bin/bash, "
                  "from=/dev/pts/0", "user_created", name)

    def cron(self, ts):
        proc = f"CRON[{self.rng.randint(1000, 60000)}]"
        self._add(ts, proc, "pam_unix(cron:session): session opened for user root(uid=0) by (uid=0)",
                  "cron_session", "root")

    # ---- normal behaviour ---------------------------------------------------------------
    def normal_traffic(self):
        rng = self.rng
        for d in range(7):
            day = START + timedelta(days=d)
            weekend = d >= 5
            for minute in range(0, 24 * 60, 15):
                self.cron(day + timedelta(minutes=minute, seconds=1))
            for user, ip in {**ADMINS, **EMPLOYEES}.items():
                for _ in range(rng.choice([0, 0, 1]) if weekend else rng.randint(5, 10)):
                    ts = day + timedelta(seconds=int(rng.triangular(8, 19, 10) * 3600))
                    # ordinary typos (never for emma, whose failures are a planned decoy)
                    if user != "emma" and rng.random() < 0.08:
                        self.failed(ts - timedelta(seconds=rng.randint(4, 15)), user, ip)
                    self.login(ts, user, ip)
                    if user in ADMINS and rng.random() < 0.8:
                        for k in range(rng.randint(1, 3)):
                            self.sudo(ts + timedelta(minutes=1 + 2 * k, seconds=rng.randint(0, 59)),
                                      user, rng.choice(ADMIN_COMMANDS))
            for hour in (7, 13, 19):   # automated deployments, key based, never sudo
                self.login(day + timedelta(hours=hour, minutes=rng.randint(0, 9)), "deploy",
                           SERVICES["deploy"], minutes=3, method="publickey")
            # internet background noise: a few random guesses, far below attack level
            for _ in range(rng.randint(2, 4)):
                ip = f"203.0.113.{rng.randint(100, 250)}"
                ts = day + timedelta(seconds=rng.randint(6 * 3600, 23 * 3600))
                for k in range(rng.randint(1, 3)):
                    self.failed(ts + timedelta(seconds=7 * k), rng.choice(FAKE_USERS), ip)

    # ---- injected attacks ---------------------------------------------------------------
    def brute_force(self, ts, user, ip, attempts):
        first = ts
        for _ in range(attempts):
            self.failed(ts, user, ip)
            last = ts
            ts += timedelta(seconds=self.rng.randint(1, 4))
        return first, last

    def scenario_brute_force(self):
        first, last = self.brute_force(START + timedelta(days=2, hours=3, minutes=12), "root", "203.0.113.45", 240)
        self.note("brute_force", True, first, last, "203.0.113.45", ["root"], 240, ["T1110.001"])

    def scenario_spraying(self):
        ip, ts = "198.51.100.23", START + timedelta(days=4, hours=14, minutes=20)
        first, users = ts, list(REAL_USERS) + FAKE_USERS
        for _ in range(2):
            for user in self.rng.sample(users, len(users)):
                self.failed(ts, user, ip)
                last = ts
                ts += timedelta(seconds=self.rng.randint(25, 50))
        self.note("password_spraying", True, first, last, ip, users, 2 * len(users), ["T1110.003"])

    def scenario_takeover(self):
        ip, ts = "192.0.2.77", START + timedelta(days=6, hours=2, minutes=5)
        first, last = self.brute_force(ts, "deploy", ip, 137)
        entry = last + timedelta(seconds=3)
        self.login(entry, "deploy", ip, minutes=25)
        self.sudo(entry + timedelta(minutes=2, seconds=10), "deploy", "/usr/bin/cat /etc/shadow")
        self.sudo(entry + timedelta(minutes=4, seconds=31), "deploy", "/usr/sbin/useradd -m sysupdate")
        self.new_user(entry + timedelta(minutes=4, seconds=32), "sysupdate", 1050)
        self.sudo(entry + timedelta(minutes=6, seconds=5), "deploy", "/usr/sbin/usermod -aG sudo sysupdate")
        self.note("account_takeover", True, first, entry + timedelta(minutes=7), ip, ["deploy", "sysupdate"], 137,
                  ["T1110.001", "T1078", "T1548.003", "T1136.001"],
                  login_time=entry.strftime("%Y-%m-%d %H:%M:%S"))

    # ---- harmless decoys that look suspicious ----------------------------------------------
    def decoys(self):
        ts = START + timedelta(days=1, hours=9, minutes=2)
        first = ts
        for _ in range(5):
            self.failed(ts, "emma", REAL_USERS["emma"])
            ts += timedelta(seconds=self.rng.randint(8, 20))
        self.login(ts, "emma", REAL_USERS["emma"])
        self.note("forgotten_password", False, first, ts, REAL_USERS["emma"], ["emma"], 5, [])

        first = START + timedelta(days=3, minutes=30)
        for h in range(48):
            ts = first + timedelta(hours=h)
            self.failed(ts, "backup", SERVICES["backup"])
        self.note("expired_service_password", False, first, ts, SERVICES["backup"], ["backup"], 48, [])

        ts = START + timedelta(hours=11, minutes=15)
        self.sudo(ts, "alice", "/usr/sbin/useradd -m anna")
        self.new_user(ts + timedelta(seconds=1), "anna", 1040)
        self.note("legitimate_new_account", False, ts, ts, None, ["alice", "anna"], 0, [])

        ts = START + timedelta(days=3, hours=15, minutes=40)
        for k in range(3):
            self.sudo_denied(ts + timedelta(seconds=40 * k), "mike", "/usr/bin/apt install htop")
        self.note("sudo_without_permission", False, ts, ts + timedelta(seconds=80), None, ["mike"], 3, [])

    def note(self, name, malicious, start, end, ip, users, attempts, techniques, **extra):
        self.scenarios.append(dict(name=name, malicious=malicious, start=str(start), end=str(end), source_ip=ip,
                                   usernames=users, failed_attempts=attempts, techniques=techniques, **extra))


def generate():
    w = LogWriter()
    w.normal_traffic()
    w.scenario_brute_force()
    w.scenario_spraying()
    w.scenario_takeover()
    w.decoys()
    # A session opened late on the last day may close after the log ends: cut it off in both files.
    end = START + timedelta(days=7)
    keep = [i for i, (ts, _, _) in enumerate(w.lines) if ts < end]
    lines = sorted(w.lines[i] for i in keep)
    DATA.mkdir(exist_ok=True)
    LOG_FILE.write_text("\n".join(t for _, _, t in lines) + "\n", encoding="utf-8", newline="\n")
    events = sorted((w.events[i] for i in keep), key=lambda e: e["ts"])
    TRUTH_FILE.write_text(json.dumps(dict(seed=SEED, scenarios=w.scenarios, events=events), indent=1),
                          encoding="utf-8", newline="\n")
    return len(lines)


if __name__ == "__main__":
    print(f"{generate()} log lines written to {LOG_FILE}")

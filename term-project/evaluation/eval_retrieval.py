"""Recall@K and MRR of the ATT&CK search, for keyword, embedding and hybrid search. No LLM calls.

  python -m evaluation.eval_retrieval            all three methods (needs Ollama for the embeddings)
  python -m evaluation.eval_retrieval bm25       keyword search only
"""
import json
import sys

import pandas as pd

from app.config import RESULTS
from app.retrieval import kb_index, load_kb

# Behaviour described in everyday words, without the technique's own name -> relevant technique IDs
QUERIES = [
    ("one common password tried against a long list of different user accounts", ["T1110.003"]),
    ("hundreds of wrong passwords for the same account from one address", ["T1110.001", "T1110"]),
    ("trying leaked username and password pairs from another company's breach", ["T1110.004"]),
    ("recovering plain text passwords from stolen hashes offline", ["T1110.002"]),
    ("logging in with stolen but real employee credentials", ["T1078"]),
    ("running commands as root by abusing the sudoers configuration", ["T1548.003"]),
    ("making a new user on the machine to come back later", ["T1136.001", "T1136"]),
    ("putting an attacker's public key into a user's SSH configuration to keep access", ["T1098.004"]),
    ("adding a user to a privileged group", ["T1098.007", "T1098"]),
    ("scheduling a malicious script to run every night on Linux", ["T1053.003", "T1053"]),
    ("hopping from one Linux server to another with a remote shell login", ["T1021.004", "T1021"]),
    ("reading the Linux file that stores password hashes", ["T1003.008"]),
    ("downloading extra malware onto a hacked machine", ["T1105"]),
    ("fake emails that trick employees into opening attachments", ["T1566.001", "T1566"]),
    ("exploiting a bug in an internet-facing web server", ["T1190"]),
    ("encrypting a company's files and asking for money", ["T1486"]),
    ("deleting shell command history to hide what was typed", ["T1070.003"]),
    ("installing a malicious background service with systemd", ["T1543.002"]),
    ("using bash scripts to execute commands", ["T1059.004"]),
    ("scanning the network to find open ports and running services", ["T1046"]),
    ("listing all user accounts on a system", ["T1087.001", "T1087"]),
    ("recording what the user types on the keyboard", ["T1056.001"]),
    ("using a company's VPN from outside to get into the network", ["T1133"]),
    ("flooding a service with traffic so that it goes offline", ["T1498", "T1498.001", "T1499"]),
    ("using the victim's processors to mine cryptocurrency", ["T1496", "T1496.001"]),
    ("sending stolen data out through the command and control connection", ["T1041"]),
    ("a program that hides its presence deep inside the operating system", ["T1014"]),
    ("changing file permissions to get access to protected files", ["T1222", "T1222.002"]),
    ("searching files for passwords saved in plain text", ["T1552.001"]),
    ("stealing private SSH keys from a home directory", ["T1552.004"]),
]


def evaluate(method):
    ids = [d["id"] for d in load_kb()]
    rows = []
    for query, relevant in QUERIES:
        ranking = [ids[i] for i in kb_index().rank(query, method)]
        first = min(ranking.index(r) for r in relevant) + 1
        rows.append(dict(method=method, query=query, relevant=relevant[0], rank=first, top=ranking[0]))
    return rows


def main(methods):
    known = {d["id"] for d in load_kb()}
    missing = {r for _, rel in QUERIES for r in rel} - known
    assert not missing, f"unknown technique IDs: {missing}"
    rows = pd.DataFrame([r for m in methods for r in evaluate(m)])
    # "Recall@K" here means: at least one relevant technique is among the first K results.
    summary = pd.DataFrame({m: {**{f"Recall@{k}": (g["rank"] <= k).mean() for k in (1, 3, 5)},
                                "MRR": (1 / g["rank"]).mean()} for m, g in rows.groupby("method", sort=False)}).T
    RESULTS.mkdir(exist_ok=True)
    rows.to_csv(RESULTS / "retrieval_details.csv", index=False)
    summary.round(3).to_csv(RESULTS / "retrieval_summary.csv", index_label="method")
    print(f"{len(QUERIES)} queries, {len(known)} techniques\n{summary.round(3)}")


if __name__ == "__main__":
    main(sys.argv[1:] or ["bm25", "dense", "hybrid"])

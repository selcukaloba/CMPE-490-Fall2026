"""Turns the official MITRE ATT&CK STIX file into a small JSON knowledge base (one document per technique).

data/attack_kb.json is already in the repository; run this only to refresh it:
  1. download enterprise-attack.json from https://github.com/mitre-attack/attack-stix-data
  2. put it in data/ and run: python -m app.build_kb
"""
import json
import re

from app.config import DATA, KB_FILE


def clean(text):
    text = re.sub(r"\(Citation:[^)]*\)", "", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)      # markdown links -> their text
    text = re.sub(r"</?code>", "`", text)
    return re.sub(r"\s+", " ", text).strip()


def cut(text, size):
    """Shorten to at most `size` characters, ending at a full sentence where possible."""
    if len(text) <= size:
        return text
    head = text[:size]
    end = head.rfind(". ")
    return head[:end + 1] if end > size // 2 else head


def build():
    objects = json.loads((DATA / "enterprise-attack.json").read_text(encoding="utf-8"))["objects"]
    active = {o["id"]: o for o in objects if not o.get("revoked") and not o.get("x_mitre_deprecated")}
    ext_id = lambda o: o["external_references"][0]["external_id"]
    mitigations = {}
    for o in active.values():
        if o["type"] == "relationship" and o["relationship_type"] == "mitigates" and o["source_ref"] in active:
            mitigations.setdefault(o["target_ref"], []).append(active[o["source_ref"]]["name"])
    techniques = {ext_id(o): o for o in active.values() if o["type"] == "attack-pattern"}
    docs = []
    for tid, o in sorted(techniques.items()):
        parent = techniques.get(tid.split(".")[0])
        name = f"{parent['name']}: {o['name']}" if "." in tid and parent else o["name"]
        docs.append(dict(id=tid, name=name, tactics=[k["phase_name"] for k in o["kill_chain_phases"]],
                         description=cut(clean(o["description"]), 1200),
                         mitigations=sorted(set(mitigations.get(o["id"], [])))))
    version = next(o["x_mitre_version"] for o in objects if o["type"] == "x-mitre-collection")
    KB_FILE.write_text(json.dumps(dict(source=f"MITRE ATT&CK Enterprise v{version}", techniques=docs), indent=1),
                       encoding="utf-8")
    return version, len(docs)


if __name__ == "__main__":
    print("ATT&CK v%s, %d techniques" % build())

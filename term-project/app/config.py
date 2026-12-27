"""All settings in one place."""
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")
for stream in (sys.stdout, sys.stderr):      # Windows consoles cannot print every character
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(errors="replace")

DATA = ROOT / "data"
RESULTS = ROOT / "results"
LOG_FILE = DATA / "auth.log"
TRUTH_FILE = DATA / "ground_truth.json"
DB_FILE = DATA / "logs.db"
KB_FILE = DATA / "attack_kb.json"

# The assistant lives in a fixed moment, so "yesterday" always means the same day.
NOW = "2026-12-21 09:00:00"
FIRST_DAY, LAST_DAY = "2026-12-14", "2026-12-20"
HOST = "web01"

# 127.0.0.1 instead of localhost: on Windows, localhost can cost about 2 extra seconds per new connection.
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
NUM_CTX = int(os.getenv("NUM_CTX", "8192"))
MAX_TOOL_ROUNDS = 4

# "llama3.2-3b-tools" is llama3.2:3b with a corrected prompt template, see Modelfile.
# Prices: USD per 1M tokens (input, output), checked 2026-12-27.
# Gemini: official paid tier. Llama: DeepInfra list prices, used only as an
# "API-equivalent" estimate, because running the local models is free of charge.
# rpm = how many requests per minute we allow ourselves (see AI Studio > Rate limits).
MODELS = {
    "llama3.2-3b": dict(provider="ollama", model=os.getenv("LOCAL_MODEL", "llama3.2-3b-tools"),
                        price=(0.02, 0.02), rpm=None),
    "gemini": dict(provider="google", model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
                   price=(0.30, 2.50), rpm=float(os.getenv("GEMINI_RPM", "12"))),
}
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "gemini-3.8-flash")
JUDGE_RPM = float(os.getenv("JUDGE_RPM", "4"))

# Evaluated systems: name -> (mode, model key)
CONFIGS = {
    "baseline-3b": ("baseline", "llama3.2-3b"),
    "baseline-gemini": ("baseline", "gemini"),
    "tools-3b": ("tools", "llama3.2-3b"),
    "tools-gemini": ("tools", "gemini"),
}

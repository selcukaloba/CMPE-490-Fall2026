"""One interface to local (Ollama) and cloud (Gemini) models, through LangChain chat models."""
import re
import time
from functools import lru_cache

from app.config import MODELS, NUM_CTX, OLLAMA_URL


class DailyQuotaReached(Exception):
    """The free tier's daily request limit is used up; a run can be resumed after the reset."""


@lru_cache
def chat_model(key):
    cfg = MODELS[key]
    if cfg["provider"] == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(model=cfg["model"], base_url=OLLAMA_URL, temperature=0, seed=490, num_ctx=NUM_CTX,
                          num_predict=600, keep_alive="30m")
    return gemini(cfg["model"])


@lru_cache
def gemini(model):
    from langchain_google_genai import ChatGoogleGenerativeAI
    # max_retries=1 means a single attempt: waiting for quota is handled in invoke(), so that it
    # never leaks into the measured latency. Gemini 3.5+ ignores temperature, so none is set.
    return ChatGoogleGenerativeAI(model=model, max_retries=1, timeout=120)


_last_request = {}


def _is_rate_limit(error):
    return "429" in str(error) or "RESOURCE_EXHAUSTED" in str(error)


def invoke(runnable, messages, rpm=None, group="default"):
    """Calls the model once. Returns (message, seconds, seconds spent waiting for the rate limit)."""
    waited = 0.0
    for attempt in range(6):
        if rpm:
            pause = _last_request.get(group, 0) + 60 / rpm - time.monotonic()
            if pause > 0:
                time.sleep(pause)
                waited += pause
            _last_request[group] = time.monotonic()
        start = time.perf_counter()
        try:
            message = runnable.invoke(messages)
            return message, time.perf_counter() - start, waited
        except Exception as e:
            text = str(e)
            if _is_rate_limit(e) and re.search(r"per ?day", text, re.I):
                raise DailyQuotaReached(text[:300]) from e
            temporary = _is_rate_limit(e) or any(c in text for c in ("500 ", "503", "UNAVAILABLE", "overloaded"))
            if not temporary or attempt == 5:
                raise
            hint = re.search(r"retry in ([\d.]+)s|retryDelay\W+([\d.]+)s", text)
            pause = float(hint.group(1) or hint.group(2)) + 1 if hint else 15 * (attempt + 1)
            print(f"  temporary API limit or error, waiting {pause:.0f}s")
            time.sleep(pause)
            waited += pause

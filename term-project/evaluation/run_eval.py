"""Runs the test questions and records every step in results/runs/<config>.jsonl.

  python -m evaluation.run_eval tools-3b               one configuration
  python -m evaluation.run_eval all                    everything
  python -m evaluation.run_eval tools-3b --half        every second question of each type (slow computers)
  python -m evaluation.run_eval tools-3b --dev         the 10 development questions, for tuning only

Each answer is saved immediately. Stopping and starting again continues where it left off, which also
covers the daily limit of the Gemini free tier.
"""
import argparse
import json
import sys
from collections import defaultdict

from app.agent import ask, cost_usd
from app.config import CONFIGS, DATA, MODELS, RESULTS
from app.llm import DailyQuotaReached, chat_model
from app.retrieval import kb_index, log_index
from evaluation.scoring import final_line, is_correct


def load_questions(dev=False, half=False):
    questions = json.loads((DATA / ("questions_dev.json" if dev else "questions.json")).read_text(encoding="utf-8"))
    if half:
        groups = defaultdict(list)
        for q in questions:
            groups[q["type"]].append(q)
        questions = [q for g in groups.values() for q in g[::2]]
    return questions


def read_runs(path):
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def jobs_for(config, questions, paraphrases):
    """First all original questions, then the reworded ones (robustness test, tool configurations only)."""
    jobs = [(q, 0, q["question"]) for q in questions]
    if paraphrases and CONFIGS[config][0] == "tools":
        jobs += [(q, i + 1, text) for q in questions for i, text in enumerate(q["paraphrases"])]
    return jobs


def warm_up(config):
    """Loads the models and builds the embeddings before the clock starts."""
    mode, model_key = CONFIGS[config]
    print("  preparing embeddings (the first time can take several minutes) ...")
    kb_index().rank("warm up")
    if mode == "baseline":
        log_index().rank("warm up")
    if MODELS[model_key]["provider"] == "ollama":
        print("  loading the model ...")
        chat_model(model_key).invoke("Say OK.")


def run(config, questions, paraphrases=True, dev=False):
    mode, model_key = CONFIGS[config]
    path = RESULTS / ("runs_dev" if dev else "runs") / f"{config}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    done = {(r["id"], r["variant"]) for r in read_runs(path)}
    jobs = [j for j in jobs_for(config, questions, paraphrases) if (j[0]["id"], j[1]) not in done]
    print(f"\n{config}: {len(jobs)} to run, {len(done)} already done")
    if not jobs:
        return
    warm_up(config)
    for n, (q, variant, text) in enumerate(jobs, 1):
        try:
            trace = ask(text, mode, model_key)
        except DailyQuotaReached:
            raise
        except Exception as e:
            fatal = MODELS[model_key]["provider"] == "google" or any(
                s in str(e).lower() for s in ("connect", "not found", "refused"))
            if fatal:
                raise
            # A local model that breaks on one question is a result, not a reason to stop.
            trace = dict(answer="", steps=[], llm_calls=[], latency=0.0, waited=0.0, context="", error=str(e)[:500])
        record = dict(id=q["id"], variant=variant, question=text, cost=cost_usd(trace, model_key), **trace)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        mark = {True: "ok   ", False: "WRONG", None: "judge"}[is_correct(q, trace["answer"])]
        print(f"  {n:3}/{len(jobs)} {q['id']}.{variant} {mark} {trace['latency']:6.1f}s  "
              f"{len(trace['steps'])} tools  {str(final_line(trace['answer']) or trace['error'] or '(no FINAL line)')[:70]}",
              flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("configs", nargs="+", choices=[*CONFIGS, "all"])
    p.add_argument("--dev", action="store_true")
    p.add_argument("--half", action="store_true")
    p.add_argument("--no-paraphrases", action="store_true")
    a = p.parse_args()
    questions = load_questions(a.dev, a.half)
    for config in (CONFIGS if "all" in a.configs else a.configs):
        try:
            run(config, questions, not a.no_paraphrases, a.dev)
        except DailyQuotaReached:
            print("\nThe daily Gemini limit is used up. Finished answers are saved; run the same command again "
                  "after the reset (midnight Pacific time, 11:00 in Istanbul).")
        except Exception as e:
            sys.exit(f"\nStopped: {str(e)[:500]}\nFinished answers are saved; fix the problem and run the same "
                     "command again.")


if __name__ == "__main__":
    main()

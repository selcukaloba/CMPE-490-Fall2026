"""Batch mode: answer every question in a CSV file.

    uv run python batch.py data/questions.csv

Answers each question (columns: question_id, question) with the same assistant
chat.py uses, each as a fresh conversation, and writes answers.jsonl in the
repository folder: one record per line, validated by the Pydantic schema below.
At the end it prints the total tokens and what the run would cost at a
commercial model's prices (prices.json).
"""

import asyncio
import csv
import json
import sys
import time

from pydantic import BaseModel, Field

import config
from assistant import open_assistant


class Source(BaseModel):
    document: str
    page: int = Field(ge=1)  # printed page number, counted from 1


class AnswerRecord(BaseModel):
    question_id: str
    answer: str
    sources: list[Source]
    tools_used: list[str]
    model_calls: int = 0
    tool_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0


def read_questions(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return [(row["question_id"].strip(), row["question"].strip()) for row in csv.DictReader(f)]


def print_cost(input_tokens, output_tokens):
    prices = json.loads(config.PRICES_FILE.read_text(encoding="utf-8"))
    default = config.PRICE_MODEL or prices["default"]
    print(f"\nWhat these tokens would cost ({prices['currency']}, {prices['unit']}, as of {prices['as_of']}):")
    for name, p in prices["models"].items():
        cost = input_tokens / 1e6 * p["input"] + output_tokens / 1e6 * p["output"]
        print(f"  {'*' if name == default else ' '} {name}: {cost:.4f} {prices['currency']}")


async def main():
    questions_file = sys.argv[1] if len(sys.argv) > 1 else str(config.QUESTIONS_FILE)
    questions = read_questions(questions_file)
    totals = {"input": 0, "output": 0, "model_calls": 0, "tool_calls": 0}
    started = time.time()

    async with open_assistant() as assistant:
        with open(config.ANSWERS_FILE, "w", encoding="utf-8") as out:
            for n, (qid, question) in enumerate(questions, start=1):
                t0 = time.time()
                try:
                    a = await assistant.ask([{"role": "user", "content": question}])
                    record = AnswerRecord(
                        question_id=qid, answer=a.text, sources=a.sources, tools_used=a.tools_used,
                        model_calls=a.model_calls, tool_calls=a.tool_calls,
                        input_tokens=a.input_tokens, output_tokens=a.output_tokens,
                    )
                except Exception as e:  # noqa: BLE001  one failed question must not stop the run
                    record = AnswerRecord(question_id=qid, answer=f"An error stopped this answer: {e}",
                                          sources=[], tools_used=[])
                out.write(record.model_dump_json() + "\n")
                out.flush()  # answers written so far survive a crash or Ctrl+C

                totals["input"] += record.input_tokens
                totals["output"] += record.output_tokens
                totals["model_calls"] += record.model_calls
                totals["tool_calls"] += record.tool_calls
                print(f"[{n}/{len(questions)}] {qid}: {', '.join(record.tools_used) or 'no tools'}; "
                      f"{record.input_tokens + record.output_tokens} tokens; {time.time() - t0:.1f} s")

    print(f"\nWrote {len(questions)} answers to {config.ANSWERS_FILE.name} in {time.time() - started:.0f} s")
    print(f"Model calls: {totals['model_calls']}, tool calls: {totals['tool_calls']}")
    print(f"Tokens: {totals['input']} input, {totals['output']} output")
    print_cost(totals["input"], totals["output"])


if __name__ == "__main__":
    asyncio.run(main())
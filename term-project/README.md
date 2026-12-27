# LLM-Powered Log Analysis Assistant

CMPE 490 final project, Option A. Selçuk Aloba.

Ask questions about a Linux authentication log in plain English. The assistant gets exact facts through tools
(SQL behind fixed functions) and explains attacks with the MITRE ATT&CK knowledge base (RAG). The same system runs on
a local model (Llama 3.2 3B) and on Gemini, and each is compared with a plain RAG baseline.

```
generate_logs.py -> auth.log -> parse_logs.py -> SQLite -> 4 log tools ---+
        |                                                                 +--> agent loop <-> Llama 3.2 3B / Gemini
        +-> ground_truth.json      ATT&CK (706 techniques) -> KB tool ----+
                 |
                 +-> build_questions.py: every answer computed from both sides, must match
```

## Setup (Windows)

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
ollama pull llama3.2:3b
ollama pull nomic-embed-text
ollama create llama3.2-3b-tools -f Modelfile
copy .env.example .env
```

Then write your Gemini API key into `.env`. On macOS or Linux use `source .venv/bin/activate` and `cp`.
Needs Python 3.11 or newer. The data files are already included.

## Use

| What | Command |
|---|---|
| Tests (no model needed) | `python -m pytest -q` |
| One question, every step printed | `python -m app.agent "How many failed login attempts were there yesterday?"` |
| Same with another model | add `--model gemini` |
| Demo interface | `streamlit run ui.py` |
| MCP server (stdio) | `python -m app.mcp_server` |
| Rebuild the data | `python -m app.generate_logs`, `python -m app.parse_logs`, `python -m evaluation.build_questions` |

## Evaluation

```
python -m evaluation.eval_retrieval                 # Recall@K, MRR: keyword, embedding, hybrid search
python -m evaluation.run_eval tools-3b              # also: tools-gemini, baseline-3b, baseline-gemini, all
python -m evaluation.judge                          # Gemini grades the explanations
python -m evaluation.report                         # tables and charts in results/
```

Runs can be stopped at any time and continue where they left off. Use `--dev` (10 separate questions) while changing
prompts and keep the 60 test questions untouched. If you change a prompt or a tool, delete `results/runs` and run again.

**Test set:** 60 questions (15 counting, 12 lookup, 12 knowledge, 12 mixed, 9 unanswerable). For 18 of them there are
two extra wordings, used only for the robustness test.

| Metric | How it is measured |
|---|---|
| accuracy | code compares numbers, IPs, names and technique IDs with the answer key; only 3 "is this really an attack?" questions depend on the judge |
| hallucination_rate | a wrong answer containing an IP, number or technique ID found in no evidence, or any answer to an unanswerable question |
| false_refusal_rate | answerable questions that were refused |
| judge_correctness, faithfulness | LLM judge on knowledge and mixed questions; `results/human_check.csv` compares it with a human |
| tool_selection_accuracy | an accepted set of tools was called |
| tool_parameter_accuracy | share of filters equal to the planned call, when that tool was called |
| tool_execution_success, malformed_call_rate | calls that ran without error; calls written as text, unreadable, or wrapped inside their own arguments |
| unnecessary_call_rate | tools that do not help, and exact repeats |
| all_wordings_correct | questions answered correctly in all three wordings |
| latency | model, tool and retrieval time, without waiting for API limits; models are loaded beforehand |
| cost | tokens x list price (local models: price of the same model at an API provider, as an estimate) |

## Results

Run on 27 December 2026 on a laptop without a dedicated GPU (16 GB RAM). 60 questions per system.

| | Baseline, 3B | Baseline, Gemini | Tools, 3B | Tools, Gemini |
|---|---|---|---|---|
| Accuracy | 36.7% | 46.7% | 61.7% | 93.3% |
| 95% confidence interval | 25.6-49.3% | 34.6-59.1% | 49.0-72.9% | 84.1-97.4% |
| Hallucination rate | 8.3% | 8.3% | 6.7% | 1.7% |
| Faithfulness (24 questions) | 45.8% | 91.7% | 66.7% | 95.8% |
| Correct in all three wordings (18 questions) | - | - | 61.1% | 100% |
| Average / P95 latency | 53.0 / 61.9 s | 0.9 / 1.0 s | 10.9 / 23.9 s | 2.0 / 3.5 s |
| Estimated cost per 1,000 queries | $0.07 | $1.50 | $0.06 | $1.55 |

ATT&CK search (30 queries): MRR 0.53 with keywords, 0.80 with embeddings, 0.76 hybrid.

The models were `llama3.2:3b` (with the template in `Modelfile`) and `gemini-3.5-flash-lite`. The judge was
`gemini-3.6-flash`, because the default `gemini-3.8-flash` was overloaded that day; set the environment variable
`JUDGE_MODEL` to choose it. The judge agreed with a human on 19 of 20 sampled answers. All tables: `results/results.md`.

**Scoring corrections after the test run.** The system, prompts and questions were not changed after the test started.
Reading the recorded answers showed errors in the scoring code, which were fixed for all systems alike: a correct time
written as `2026-12-20T02:10:54` had been marked wrong, a wrong count had been marked right because the correct number
also appeared in the explanation, refusals and written dates had been counted as hallucinations, and tool calls wrapped
inside their own arguments had not been counted as malformed.

## Design decisions

- **A corrected prompt template for Llama 3.2.** With Ollama's default template the model sees the tool list only until
  its first tool call, so it can never call a second tool. `Modelfile` moves the list to the system message, a placement
  that Meta's own template also supports. The weights are unchanged.
- **LangChain only for the model interface.** The agent loop is written by hand so that each step can be measured.
- **No free SQL.** Fixed read-only tools are easier for small models and make parameters measurable.
- **The attack detector does not name techniques.** The model has to look them up in ATT&CK, so both parts are tested.
- **A fixed clock.** The assistant's "now" is 2026-12-21, so "yesterday" always has the same answer.

## Limitations

- The baseline prompt contains ATT&CK descriptions but not the mitigation lists. This gave the tool systems an advantage
  on one question (`kno09`).
- Hybrid search was chosen before the retrieval test. In that test embedding search alone was slightly better.
- A medium-sized (~8B) local model was planned but left out: it is not practical on a laptop without a dedicated GPU.
- The log is synthetic and cleaner than a real one. It covers SSH, sudo, account and cron events of one server.
- The attacks and the detection rules have the same author, so detection results are optimistic.
- With 60 questions, differences of a few points mean little; see the confidence intervals.
- Gemini ignores the temperature setting, so its answers can vary between runs. Local models run at temperature 0.
- The judge is a Gemini model too and may favour Gemini answers; the human check is there to notice that.

ATT&CK content: © The MITRE Corporation, reproduced and distributed with the permission of The MITRE Corporation.

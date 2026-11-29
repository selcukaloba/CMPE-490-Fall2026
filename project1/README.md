# Harbor University registration assistant (CMPE 490, Project 1)

**Demo video:** <https://youtu.be/FWF0G0LyjeA>

An assistant that answers students' registration questions from Harbor University's
regulations (three PDFs) and its student and course records, the way an academic advisor
would. It runs fully locally: `llama3.2:3b` through Ollama for chat, `nomic-embed-text`
for embeddings. It only reads data; it never registers anyone or changes a record.

## How to run

You need [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com), with both models pulled:

```bash
ollama pull llama3.2:3b
ollama pull nomic-embed-text
uv sync
uv run python check_setup.py
```

1. **Index the documents** (once; rebuilds `vectorstore.json` from scratch):

   ```bash
   uv run python index.py
   ```

2. **Chat mode**: a conversation with one student. Type `quit` to stop and see the session's tokens.

   ```bash
   uv run python chat.py
   ```

3. **Batch mode**: answers every question in a CSV file and writes `answers.jsonl`.

   ```bash
   uv run python batch.py data/questions.csv
   uv run python score.py answers.jsonl data/expected.csv --csv scores.csv
   ```

Both modes start the MCP server themselves over stdio: one command each, no second terminal.

## Files

| File | What it does |
|---|---|
| `index.py` | Reads the PDFs with pypdf, makes one passage per page (pages are short), embeds them and saves an `InMemoryVectorStore` to `vectorstore.json`. Page numbers are the printed ones (pypdf index + 1). |
| `embeddings.py` | The embedding model, shared by `index.py` and `mcp_server.py` so both always use the same settings. |
| `mcp_server.py` | FastMCP server with the three read-only tools. Loads the vector store and the JSON records once at start-up; tools return plain text and a clear message for unknown ids or course codes. |
| `assistant.py` | The system prompt, the MCP client (one session for the whole run) and my own tool loop. Shared by chat and batch mode. Run it directly to see every message of one question. |
| `chat.py` | Terminal chat: memory of earlier turns, a progress line before each tool call, streamed replies (bonus), token totals on quit. |
| `batch.py` | Answers a CSV file; each answer is a Pydantic `AnswerRecord`; prints total tokens and the cost at the prices in `prices.json`. |
| `try_search.py`, `test_tools.py` | Helpers I used to test retrieval and the MCP tools on their own. |
| `answers.jsonl` | The batch answers to the 20 practice questions. |

## Design notes

- **Tool loop** (`Assistant.ask`): call the model with the tools bound; add its reply to the
  messages; if it has tool calls, run every one of them through the MCP client
  (`await tool.ainvoke(call)`, so each result is linked to its call id), add the results and call
  the model again; a reply without tool calls is the answer. After `MAX_ROUNDS` model calls the
  loop stops and says so. Tokens are summed over all model calls of a question.
- **Passages**: first 800-character chunks; the calendar table and its explanation then fell into
  different chunks and the date was missed. One passage per page fixed that (pages are at most
  ~1,450 characters). `SEARCH_K = 4` passages per search.
- **Sources**: every passage starts with `--- <file>, page <n> ---`; the model cites from that line
  and batch mode collects `sources` from it.
- **Chat memory** keeps only the questions and final answers, not the tool results, so the
  8,192-token context fills more slowly. The trade-off: a follow-up cannot see raw data from
  earlier tool calls unless the answer mentioned it.

## System prompt

```text
You are the registration assistant of Harbor University. You answer students' registration questions the way an academic advisor would, using only the university's documents and records, which you reach through your tools.

Today is 11 January 2027. "This term" means Spring 2027, which has not started yet. Fall 2026 grades are final. Courses in the student's current enrollment are in progress: they are not completed and have no grade yet.

Tools:
- search_regulations: rules, deadlines, dates, fees, refunds, credit limits, grading, repeating courses, prerequisites and course restrictions. Prerequisites are in the course catalogue.
- get_student_record: one student's record (completed courses with grades, current enrollment with meeting times, credits, GPA, holds). Needs the student's id, like S-1001.
- get_course_sections: the sections of one course this term (days, times, seats, waitlist).

How to work:
1. If the question is about the student's own record ("I", "my", "can I take ...") and no student id was given in the conversation, ask for the student id and call no tools. Never guess an id.
2. Never answer a rule, date or number from memory: look it up with the tools first.
3. For questions about whether a student can take, add, register for or repeat a course, request all three of these tool calls together, in your first reply, before you answer: (a) get_student_record with the student id, (b) search_regulations with "<course code> prerequisites and restrictions", (c) get_course_sections with the course code. Meeting days: M=Monday, T=Tuesday, W=Wednesday, R=Thursday, F=Friday.
4. For yes/no questions about a student, first write one line per check, each with the exact fact from the tool results and the result, like "Prerequisite ABC100 with C or better: the record shows C- in ABC100, so this check fails." Check what applies: prerequisites completed with the required grade, program and class-standing restrictions, holds, the credit limit, free seats or waitlist, and time clashes with the current enrollment. Letter grades from highest to lowest: A, A-, B+, B, B-, C+, C, C-, D+, D, F. Then give the answer: "No" if any check fails, "Yes" only if every check passes.
5. Use only facts that appear in the tool results. Never invent a rule, date, number, quote or page. If no tool result states the answer, say: "The documents and records do not contain this information." and nothing else about it.
6. Cite a rule with the file name and page from the line above its passage, like (registration-handbook.pdf, page 3). Cite the passage that states the fact you use. Facts from get_student_record and get_course_sections need no page citation.
7. You only read data: you cannot register a student or change a record.

Answer in plain sentences, with the reasons and their sources.
```
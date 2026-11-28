"""The assistant, shared by chat.py and batch.py (requirement 1).

    uv run python assistant.py "I'm S-1003, can I take CS301?"

Run directly, it answers one question and prints every message of the tool
loop, so you can see each step the assistant took.

How the pieces fit:
- open_assistant() starts mcp_server.py over stdio, keeps one MCP session open
  and yields an Assistant that holds the three tools loaded from it.
- Assistant.ask(conversation) runs the tool loop for the last user message and
  returns an Answer: the text, the tools used, the sources and the tokens.
- chat.py and batch.py only handle their own input and output.
"""

import asyncio
import re
import sys
from contextlib import asynccontextmanager
from dataclasses import dataclass, field

from langchain_core.messages import ToolMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools
from langchain_ollama import ChatOllama

import config

SYSTEM_PROMPT = f"""You are the registration assistant of Harbor University. You answer students' \
registration questions the way an academic advisor would, using only the university's documents \
and records, which you reach through your tools.

Today is 11 January 2027. "This term" means Spring 2027, which has not started yet. \
Fall 2026 grades are final. Courses in the student's current enrollment are in progress: \
they are not completed and have no grade yet.

Tools:
- search_regulations: rules, deadlines, dates, fees, refunds, credit limits, grading, repeating \
courses, prerequisites and course restrictions. Prerequisites are in the course catalogue.
- get_student_record: one student's record (completed courses with grades, current enrollment \
with meeting times, credits, GPA, holds). Needs the student's id, like S-1001.
- get_course_sections: the sections of one course this term (days, times, seats, waitlist).

How to work:
1. If the question is about the student's own record ("I", "my", "can I take ...") and no student \
id was given in the conversation, ask for the student id and call no tools. Never guess an id.
2. Never answer a rule, date or number from memory: look it up with the tools first.
3. For questions about whether a student can take, add, register for or repeat a course, \
request all three of these tool calls together, in your first reply, before you answer: \
(a) get_student_record with the student id, \
(b) search_regulations with "<course code> prerequisites and restrictions", \
(c) get_course_sections with the course code. \
Meeting days: M=Monday, T=Tuesday, W=Wednesday, R=Thursday, F=Friday.
4. For yes/no questions about a student, first write one line per check, each with the exact \
fact from the tool results and the result, like "Prerequisite ABC100 with C or better: \
the record shows C- in ABC100, so this check fails." Check what applies: prerequisites completed \
with the required grade, program and class-standing restrictions, holds, the credit limit, \
free seats or waitlist, and time clashes with the current enrollment. \
Letter grades from highest to lowest: A, A-, B+, B, B-, C+, C, C-, D+, D, F. \
Then give the answer: "No" if any check fails, "Yes" only if every check passes.
5. Use only facts that appear in the tool results. Never invent a rule, date, number, quote \
or page. If no tool result states the answer, say: "The documents and records do not contain \
this information." and nothing else about it.
6. Cite a rule with the file name and page from the line above its passage, like \
(registration-handbook.pdf, page 3). Cite the passage that states the fact you use. \
Facts from get_student_record and get_course_sections need no page citation.
7. You only read data: you cannot register a student or change a record.

Answer in plain sentences, with the reasons and their sources."""

SOURCE_LINE = re.compile(r"^--- (.+?\.pdf), page (\d+) ---$", re.MULTILINE)


@dataclass
class Answer:
    """What one question produced: everything batch.py and chat.py need."""
    text: str
    tools_used: list = field(default_factory=list)  
    sources: list = field(default_factory=list)     
    input_tokens: int = 0
    output_tokens: int = 0
    model_calls: int = 0
    tool_calls: int = 0
    messages: list = field(default_factory=list)  

def content_text(content) -> str:
    """Message content can be a string or a list of content blocks; return the text."""
    if isinstance(content, str):
        return content
    return "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)


def describe_call(call) -> str:
    """A short progress line for a tool call (requirement 9)."""
    args = call["args"]
    if call["name"] == "search_regulations":
        return f"… searching the regulations: {args.get('query', '')}"
    if call["name"] == "get_student_record":
        return f"… reading the record of {args.get('student_id', '')}"
    if call["name"] == "get_course_sections":
        return f"… looking up the sections of {args.get('course_code', '')}"
    return f"… calling {call['name']}"


class Assistant:
    def __init__(self, tools):
        self.tools = {tool.name: tool for tool in tools}
        self.model = ChatOllama(
            model=config.CHAT_MODEL,
            base_url=config.OLLAMA_URL,
            num_ctx=config.NUM_CTX,
            num_predict=config.NUM_PREDICT,
            temperature=config.TEMPERATURE,
        ).bind_tools(tools)

    async def _call_model(self, messages, on_text):
        """One model call. With on_text, stream the reply and pass each text chunk to it."""
        if on_text is None:
            return await self.model.ainvoke(messages)
        gathered = None
        async for chunk in self.model.astream(messages):
            if chunk.content and not chunk.tool_call_chunks:
                on_text(content_text(chunk.content))
            gathered = chunk if gathered is None else gathered + chunk
        return gathered  

    async def _run_tool(self, call) -> ToolMessage:
        """Run one tool call through the MCP client; errors become a message, not a crash."""
        tool = self.tools.get(call["name"])
        if tool is None:
            return ToolMessage(content=f"There is no tool called {call['name']!r}.", tool_call_id=call["id"])
        try:
            return await tool.ainvoke(call)  
        except Exception as e:
            return ToolMessage(content=f"The tool failed: {e}", tool_call_id=call["id"])

    async def ask(self, conversation, on_tool_call=None, on_text=None) -> Answer:
        """Answer the last user message of `conversation` with the tool loop.

        conversation: list of {"role": "user" | "assistant", "content": str}, oldest first.
        on_tool_call: called with a progress line before each tool call (chat mode).
        on_text: called with each text chunk as the reply is written (streaming bonus).
        """
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, *conversation]
        answer = Answer(text="", messages=messages)

        for round_number in range(1, config.MAX_ROUNDS + 1):
            reply = await self._call_model(messages, on_text)
            messages.append(reply)
            answer.model_calls += 1
            usage = reply.usage_metadata or {}
            answer.input_tokens += usage.get("input_tokens", 0)
            answer.output_tokens += usage.get("output_tokens", 0)

            if not reply.tool_calls:
                answer.text = content_text(reply.content).strip()
                break
            if round_number == config.MAX_ROUNDS:
                answer.text = (f"I stopped after {config.MAX_ROUNDS} model calls without finishing "
                               "the answer. Please ask a narrower question.")
                break

            for call in reply.tool_calls: 
                if on_tool_call:
                    on_tool_call(describe_call(call))
                result = await self._run_tool(call)
                messages.append(result)
                answer.tool_calls += 1
                if call["name"] not in answer.tools_used:
                    answer.tools_used.append(call["name"])
                if call["name"] == "search_regulations":
                    for document, page in SOURCE_LINE.findall(content_text(result.content)):
                        source = {"document": document, "page": int(page)}
                        if source not in answer.sources:
                            answer.sources.append(source)

        if not answer.text:
            answer.text = "I could not produce an answer to this question."
        return answer


@asynccontextmanager
async def open_assistant():
    """Start the MCP server, keep one session open, and yield the assistant."""
    client = MultiServerMCPClient({"harbor": {
        "command": sys.executable,
        "args": [str(config.ROOT / "mcp_server.py")],
        "transport": "stdio",
    }})
    async with client.session("harbor") as session:
        tools = await load_mcp_tools(session)
        yield Assistant(tools)


def print_messages(messages):
    """Print every message of one question: the best material for failure analysis."""
    for m in messages:
        if isinstance(m, dict):
            role, text, calls = m["role"], m["content"], []
        else:
            role, text, calls = m.type, content_text(m.content), getattr(m, "tool_calls", [])
        print(f"\n===== {role} =====")
        if role == "system":
            print(f"({len(text)} characters)")
            continue
        if text:
            print(text if role != "tool" else text[:800] + (" …" if len(text) > 800 else ""))
        for call in calls:
            print(f"[tool call] {call['name']}({call['args']})")


async def main():
    question = " ".join(sys.argv[1:]) or "What is the last day to drop a course without getting a W?"
    async with open_assistant() as assistant:
        answer = await assistant.ask([{"role": "user", "content": question}], on_tool_call=print)
    print_messages(answer.messages)
    print("\n===== result =====")
    print(f"tools used: {answer.tools_used}")
    print(f"sources: {answer.sources}")
    print(f"model calls: {answer.model_calls}, tool calls: {answer.tool_calls}, "
          f"tokens: {answer.input_tokens} in, {answer.output_tokens} out")


if __name__ == "__main__":
    asyncio.run(main())
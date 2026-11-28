"""Chat mode: a conversation with one student.

    uv run python chat.py

Uses the same assistant as batch.py (assistant.py); this file only handles
the terminal: reading questions, printing progress lines and replies, and
the token totals on quit.

- Memory: every question and answer of the session is kept in `conversation`
  and sent with the next question, so follow-ups can rely on earlier turns.
  Only the final answers are kept, not the tool results, so a long session
  fills the context window more slowly.
- Progress: a short line is printed before each tool call.
- Streaming (bonus): with config.STREAM, replies appear as they are written.
- Quit with "quit" (or "exit", Ctrl+C, Ctrl+D): prints the session's tokens.
"""

import asyncio

import config
from assistant import open_assistant

QUIT_WORDS = {"quit", "exit", "q"}


class ReplyPrinter:
    """Prints a streamed reply, with 'assistant:' in front of its first chunk."""

    def __init__(self):
        self.started = False

    def text(self, chunk):
        if not self.started:
            print("assistant: ", end="", flush=True)
            self.started = True
        print(chunk, end="", flush=True)

    def tool_call(self, line):
        if self.started:  
            print()
            self.started = False
        print(line, flush=True)


async def main():
    conversation = []  
    tokens_in = tokens_out = 0

    print("Harbor University registration assistant. Type 'quit' to stop.\n")
    async with open_assistant() as assistant:
        while True:
            try:
                question = input("you: ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not question:
                continue
            if question.lower() in QUIT_WORDS:
                break

            conversation.append({"role": "user", "content": question})
            printer = ReplyPrinter()
            try:
                answer = await assistant.ask(
                    conversation,
                    on_tool_call=printer.tool_call,
                    on_text=printer.text if config.STREAM else None,
                )
            except KeyboardInterrupt:
                print("\n(stopped)")
                conversation.pop()
                continue

            if printer.started:
                print()  
            else:
                print(f"assistant: {answer.text}")  
            print()

            conversation.append({"role": "assistant", "content": answer.text})
            tokens_in += answer.input_tokens
            tokens_out += answer.output_tokens

    print(f"Session tokens: {tokens_in} in, {tokens_out} out")


if __name__ == "__main__":
    asyncio.run(main())
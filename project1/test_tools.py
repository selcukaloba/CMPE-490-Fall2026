"""Try the three MCP tools through a real MCP client, without the chat model.

    uv run python test_tools.py

Starts mcp_server.py over stdio, the same way the assistant will, and calls
each tool with a known and an unknown id or code. A helper for testing only.
"""

import asyncio
import sys

from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools

import config

CASES = [
    ("search_regulations", {"query": "drop deadline"}),
    ("get_student_record", {"student_id": "S-1003"}),
    ("get_student_record", {"student_id": "s1005"}),   # other spelling, has a hold
    ("get_student_record", {"student_id": "S-9999"}),  # unknown
    ("get_course_sections", {"course_code": "CS301"}),
    ("get_course_sections", {"course_code": "cs 101"}),  # other spelling
    ("get_course_sections", {"course_code": "CS999"}),  # unknown
]


def as_text(result):
    """Tool results can come back as a string or a list of content blocks."""
    if isinstance(result, str):
        return result
    return "\n".join(b.get("text", str(b)) if isinstance(b, dict) else str(b) for b in result)


async def main():
    client = MultiServerMCPClient({"harbor": {
        "command": sys.executable,
        "args": [str(config.ROOT / "mcp_server.py")],
        "transport": "stdio",
    }})
    async with client.session("harbor") as session:
        tools = {t.name: t for t in await load_mcp_tools(session)}
        print("tools:", ", ".join(tools))
        for name, args in CASES:
            print(f"\n===== {name}({args}) =====")
            print(as_text(await tools[name].ainvoke(args))[:1200])


if __name__ == "__main__":
    asyncio.run(main())
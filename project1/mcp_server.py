"""MCP server that provides the assistant's three tools.

The assistant starts this server itself, over stdio, and loads the tools through
an MCP client. You don't run this file yourself (test it with test_tools.py).

Tools (all read-only; no tool registers a student or changes a record):
- search_regulations(query)
- get_student_record(student_id)
- get_course_sections(course_code)

Every tool returns plain text: easier for a small model to read than raw JSON,
and shorter, so it leaves more room in the context window.

Over stdio, stdout carries the MCP protocol itself: never print() here.
"""

import json
import re

from langchain_core.vectorstores import InMemoryVectorStore
from mcp.server.fastmcp import FastMCP

import config
from embeddings import make_embeddings

mcp = FastMCP("harbor")

STUDENTS = {s["student_id"]: s for s in json.loads(config.STUDENTS_FILE.read_text(encoding="utf-8"))["students"]}
SCHEDULE = json.loads(config.COURSES_FILE.read_text(encoding="utf-8"))
COURSES = {c["code"]: c for c in SCHEDULE["courses"]}
TERM = SCHEDULE["term"]

if config.VECTOR_STORE_FILE.exists():
    STORE = InMemoryVectorStore.load(str(config.VECTOR_STORE_FILE), make_embeddings())
else:
    STORE = None  

DAYS_NOTE = "Days: M=Monday, T=Tuesday, W=Wednesday, R=Thursday, F=Friday."


def normalize_student_id(text: str) -> str:
    """'s1003', 'S 1003', '1003' -> 'S-1003'."""
    digits = re.sub(r"\D", "", text)
    return f"S-{digits}" if digits else text.strip().upper()


def normalize_course_code(text: str) -> str:
    """'cs 301', 'CS-301' -> 'CS301'."""
    return re.sub(r"[^A-Za-z0-9]", "", text).upper()


@mcp.tool()
def search_regulations(query: str) -> str:
    """Search Harbor University's regulation documents (Academic Regulations,
    Registration Handbook, Undergraduate Course Catalogue) for rules, deadlines,
    dates, fees, refunds, credit limits, grading, prerequisites and course
    restrictions.

    query: a short description of the rule you need, in English,
    e.g. "drop deadline" or "CS301 prerequisites".

    Returns the most relevant passages. Each starts with a line
    "--- <document>, page <n> ---": cite that document and page.
    """
    if STORE is None:
        return "The regulations index is missing. Run `uv run python index.py` first."
    docs = STORE.similarity_search(query, k=config.SEARCH_K)
    if not docs:
        return "No passages found."
    parts = []
    for doc in docs:
        parts.append(f"--- {doc.metadata['document']}, page {doc.metadata['page']} ---\n{doc.page_content}")
    return "\n\n".join(parts)


@mcp.tool()
def get_student_record(student_id: str) -> str:
    """Get one student's full record by student id (format S-1234).

    Returns: name, program, every completed course attempt (course, title,
    credits, term, letter grade, including repeated courses), current
    enrollment for this term with each section's meeting days and times,
    current credits, earned credits, cumulative GPA and any holds.
    """
    sid = normalize_student_id(student_id)
    s = STUDENTS.get(sid)
    if s is None:
        return f"No student with id {student_id!r} was found. Student ids look like S-1001."

    lines = [
        f"Student {s['student_id']}: {s['name']}",
        f"Program: {s['program']}",
        f"Earned credits: {s['earned_credits']}",
        f"Cumulative GPA: {s['cumulative_gpa']}",
        "Holds: " + ("; ".join(f"{h['type']} hold placed {h['placed']}: {h['note']}" for h in s["holds"]) or "none"),
        "",
        f"Completed courses (every attempt, oldest first):",
    ]
    for c in s["completed_courses"]:
        lines.append(f"- {c['course']} {c['title']}, {c['credits']} credits, {c['term']}: grade {c['grade']}")
    lines += ["", f"Current enrollment, {s['current_term']} ({s['current_credits']} credits):"]
    for c in s["current_enrollment"]:
        lines.append(f"- {c['course']} section {c['section']} {c['title']}, {c['credits']} credits, meets {c['meeting']}")
    if not s["current_enrollment"]:
        lines.append("- none")
    lines += ["", DAYS_NOTE]
    return "\n".join(lines)


@mcp.tool()
def get_course_sections(course_code: str) -> str:
    """Get every section of a course on this term's schedule, by course code
    (e.g. CS301).

    Returns, for each section: meeting days and times, room, instructor,
    capacity, enrolled, free seats, waitlisted and waitlist capacity.
    Prerequisites and restrictions are NOT here: search the regulations
    (course catalogue) for those.
    """
    code = normalize_course_code(course_code)
    c = COURSES.get(code)
    if c is None:
        return (f"{course_code!r} is not on the {TERM} schedule. "
                f"Courses offered this term: {', '.join(COURSES)}.")

    lines = [f"{c['code']} {c['title']}, {c['credits']} credits, {TERM}:"]
    for sec in c["sections"]:
        lines.append(
            f"- Section {sec['section']}: {sec['days']} {sec['start']}-{sec['end']}, {sec['room']}, "
            f"{sec['instructor']}. Capacity {sec['capacity']}, enrolled {sec['enrolled']}, "
            f"free seats {sec['free_seats']}, waitlisted {sec['waitlisted']} "
            f"of {sec['waitlist_capacity']} waitlist places."
        )
    lines += ["", DAYS_NOTE]
    return "\n".join(lines)


if __name__ == "__main__":
    mcp.run() 
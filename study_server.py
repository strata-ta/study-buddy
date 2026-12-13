"""Study Buddy MCP server.

Exposes two tools over the Model Context Protocol:
  - search_documents: static retrieval over the study notes (RAG-lite)
  - lookup_wikipedia: live retrieval from the Wikipedia REST API

The agent connects to this server as an MCP client and executes whichever
tool the model asks for.
"""

from pathlib import Path

import httpx
from mcp.server.mcpserver import MCPServer

DATA_FILE = Path(__file__).parent / "data" / "notes.txt"

mcp = MCPServer("study-buddy")


def _sections() -> list[tuple[str, str]]:
    """Split the notes file into (heading, body) sections."""
    text = DATA_FILE.read_text(encoding="utf-8")
    parts: list[tuple[str, str]] = []
    current_heading, current_lines = "", []
    for line in text.splitlines():
        if line.startswith("* "):
            if current_heading:
                parts.append((current_heading, "\n".join(current_lines).strip()))
            current_heading, current_lines = line[2:].strip(), []
        else:
            current_lines.append(line)
    if current_heading:
        parts.append((current_heading, "\n".join(current_lines).strip()))
    return parts


@mcp.tool()
def search_documents(query: str) -> str:
    """Search the user's study notes and return the sections whose content
    best matches the query. Use this first for study or exam questions."""
    tokens = {t.strip(".,?!:;'\"()").lower() for t in query.split()}
    tokens.discard("")
    scored = []
    for heading, body in _sections():
        heading_l, body_l = heading.lower(), body.lower()
        score = sum(body_l.count(t) for t in tokens if t in body_l)
        score += 3 * sum(1 for t in tokens if t in heading_l)
        if score:
            scored.append((score, heading, body))
    if not scored:
        return "No matching section found in the study notes."
    scored.sort(reverse=True)
    best = scored[0][0]
    hits = [s for s in scored if s[0] == best][:2]
    return "\n\n".join(f"* {h}\n{b}" for _, h, b in hits)


@mcp.tool()
def lookup_wikipedia(topic: str) -> str:
    """Look up a short summary of a topic on Wikipedia. Used when the
    study notes do not cover the topic"""
    url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{topic.strip().replace(' ', '_')}"
    try:
        resp = httpx.get(
            url,
            headers={"User-Agent": "study-buddy/1.0"},
            timeout=10,
        )
        resp.raise_for_status()
        data = resp.json()
    except Exception as exc:  # noqa: BLE001 - report failure to the model as text
        return f"Wikipedia lookup failed: {exc}"
    title = data.get("title", topic)
    extract = data.get("extract", "")
    return f"{title}: {extract}"


if __name__ == "__main__":
    mcp.run()  # stdio transport

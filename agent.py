"""Study Buddy agent.

Architecture:

    terminal chat  ->  agent loop  ->  (stub or real) model client
                          |
                          | MCP client (stdio)
                          v
                    study_server.py  (MCP server)
                          |- search_documents  (static notes file)
                          `- lookup_wikipedia  (live HTTP API)

Run interactively:
    python agent.py
Run one question and exit (handy for testing):
    python agent.py --message "What is the difference between TCP and UDP?"
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from model_clients import ModelReply, StubModelClient, Tool

SERVER_SCRIPT = Path(__file__).parent / "study_server.py"

SYSTEM_PROMPT = (
    "You are a study buddy for a networking course. Answer exam-prep questions "
    "from the user's study notes via the search_documents tool whenever they "
    "cover the topic, and use lookup_wikipedia for background topics the notes "
    "do not cover. Ground every answer in the tool results."
)

MAX_TOOL_ROUNDS = 6

def tool_result_text(result) -> str:
    parts = [
        getattr(block, "text", "")
        for block in getattr(result, "content", None) or []
    ]
    text = "\n".join(p for p in parts if p)
    return text or str(result)

async def run_agent(model, session: ClientSession, history: list[dict], user_message: str) -> str:
    history.append({"role": "user", "content": user_message})

    listed = await session.list_tools()
    tools = [
        Tool(t.name, t.description or "", dict(t.input_schema))
        for t in listed.tools
    ]
    print(f"[agent] tools available: {[t.name for t in tools]}")

    for _round in range(MAX_TOOL_ROUNDS):
        reply: ModelReply = model.complete(history, tools)
        if reply.tool_calls:
            for call in reply.tool_calls:
                print(f"[agent] model requested tool: {call.name}({call.arguments})")
                result = await session.call_tool(call.name, call.arguments)
                text = tool_result_text(result)
                history.append(
                    {"role": "tool", "name": call.name, "content": text}
                )
            continue
        history.append({"role": "assistant", "content": reply.text or ""})
        return reply.text or "(empty reply)"

    return "(reached tool-call limit before the model produced an answer)"


async def main() -> None:
    parser = argparse.ArgumentParser(description="Study Buddy agent")
    parser.add_argument("--message", help="ask one question and exit")
    args = parser.parse_args()

    server = StdioServerParameters(command=sys.executable, args=[str(SERVER_SCRIPT)])
    model = StubModelClient()

    async with stdio_client(server) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            history: list[dict] = []
            if args.message:
                answer = await run_agent(model, session, history, args.message)
                print("\n=== FINAL ANSWER ===")
                print(answer)
                return
            print("Study Buddy (stub model). Type your question, or 'quit'.")
            while True:
                try:
                    question = input("\nYou: ").strip()
                except (EOFError, KeyboardInterrupt):
                    break
                if not question or question.lower() in {"quit", "exit"}:
                    break
                answer = await run_agent(model, session, history, question)
                print(f"\nBuddy: {answer}")
            print("bye!")


if __name__ == "__main__":
    asyncio.run(main())

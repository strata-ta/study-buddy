"""Model clients for the Study Buddy agent.

Every client, real or stub, implements the same tiny interface:

    complete(messages, tools) -> ModelReply

ModelReply is either final text or a list of ToolCall requests. The agent
loop never knows which model (if any) produced the reply, so swapping the
stub for a real provider means changing one import in agent.py.

Real provider notes (all SDKs expose the same capability underneath):
  - Anthropic: pass tools as {"name", "description", "input_schema"} and read
    stop_reason == "tool_use" plus content blocks of type "tool_use".
  - OpenAI: pass tools as {"type": "function", "function": {...}} and read
    message.tool_calls (name + json arguments).
  - Bedrock: Converse API takes {"toolSpec": {...}} and returns a
    stopReason == "tool_use" block; same shape again.

Each adapter only has to translate our neutral Tool/ToolCall types into its
provider's format and back.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

STOPWORDS = {
    "what", "who", "why", "how", "when", "where", "is", "are", "was", "were",
    "the", "a", "an", "of", "in", "on", "for", "to", "and", "or", "does",
    "do", "explain", "difference", "between", "tell", "me", "about", "please",
}


@dataclass
class Tool:
    name: str
    description: str
    input_schema: dict


@dataclass
class ToolCall:
    name: str
    arguments: dict


@dataclass
class ModelReply:
    text: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)


class StubModelClient:
    """Scripted stand-in for a real model. Behaviour:

    - greetings get a direct answer (no tool),
    - biography/background questions trigger lookup_wikipedia,
    - anything else triggers search_documents over the notes,
    - once a tool result is back in the conversation, it composes the final
      answer from that result, exactly like a real model would.
    """

    GREETING = re.compile(r"^\s*(hi|hello|hey)\b", re.IGNORECASE)
    WIKI_HINT = re.compile(
        r"\b(who (is|was|are|were)|biography|inventor|invented|wikipedia|"
        r"background (of|on))\b",
        re.IGNORECASE,
    )

    def complete(self, messages: list[dict], tools: list[Tool]) -> ModelReply:
        last_user = next(
            (m["content"] for m in reversed(messages) if m["role"] == "user"), ""
        )
        last_user_index = max(
            (i for i, m in enumerate(messages) if m["role"] == "user"), default=-1
        )
        tail = messages[last_user_index + 1 :]
        if any(m["role"] == "tool" for m in tail):
            results = "\n\n".join(
                f"[{m.get('name', 'tool')} said]\n{m['content']}"
                for m in tail
                if m["role"] == "tool"
            )
            trimmed = results[:1200]
            return ModelReply(
                text=(
                    "(Stub model reply, composed from the tool results below.)\n\n"
                    + trimmed
                    + "\n\nA real model would rewrite this into a natural, "
                    "grounded answer citing both sources."
                )
            )

        if self.GREETING.search(last_user) and "?" not in last_user:
            return ModelReply(
                text="Hi! I'm your study buddy. Ask me anything from your notes, "
                "or about background topics and I'll look them up."
            )

        if self.WIKI_HINT.search(last_user):
            words = [
                w for w in re.split(r"[^\w\s]", last_user)[0].split()
                if w.lower() not in STOPWORDS
            ]
            topic = " ".join(words)[:60] or last_user
            return ModelReply(tool_calls=[ToolCall("lookup_wikipedia", {"topic": topic})])

        return ModelReply(
            tool_calls=[ToolCall("search_documents", {"query": last_user})]
        )

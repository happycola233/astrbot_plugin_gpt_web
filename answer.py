"""Read the output of an OpenAI Responses call: the answer, and what was looked up.

Plain functions without AstrBot, so they can be tested on their own.
"""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import urlsplit

RECORD_TAG = "工具记录"
# The same block "Claude 工具记录" writes, so other plugins know one format.
RECORD_HEADER = (
    f'<{RECORD_TAG} 说明="程序自动记录的、你这一轮真实调用过的工具；原始结果没有保存">'
)
RECORD_FOOTER = f"</{RECORD_TAG}>"
RECORD_PATTERN = re.compile(
    rf"\s*<{RECORD_TAG}[^>]*>.*?</{RECORD_TAG}>\s*"
    rf"|\s*</?{RECORD_TAG}[^>]*>\s*",
    re.S,
)
RECORD_BLOCK = re.compile(rf"<{RECORD_TAG}[^>]*>(.*?)</{RECORD_TAG}>", re.S)
RECORD_NOTE = (
    "程序记录：写上面那条回复之前，你真的联网查过：{calls}。"
    "那条回复是照查到的内容写的，查到的原文没有保存。"
)
MAX_RECORD_LINES = 12

URL = r"https?://(?:[^\s()]|\([^\s()]*\))+"
LINK = rf"\[[^\[\]\n]{{1,300}}\]\({URL}(?:\s+\"[^\"\n]*\")?\)"
# One or more links in brackets of their own: "([github.com](https://…))".
CITATION_PATTERN = re.compile(rf"\s*[(（]\s*{LINK}(?:[\s,，;；、]*{LINK})*\s*[)）]")
LINK_PATTERN = re.compile(
    rf"(\s*)\[([^\[\]\n]{{1,300}})\]\(({URL})(?:\s+\"[^\"\n]*\")?\)"
)
# Raw markers that slip through: private use characters, "【12†source】".
MARKER_PATTERN = re.compile(
    "\ue200[^\ue201]*\ue201|[\ue200-\ue2ff]|【\\d+(?::\\d+)?†[^】]*】"
)
TRACKING_PATTERN = re.compile(r"([?&])utm_source=(?:openai|chatgpt\.com)(&?)")
INVISIBLE = "\u200b\u200c\u2060\ufeff"


def get(source: Any, key: str, default: Any = None) -> Any:
    """Read a field from an SDK model or a plain dict."""
    if isinstance(source, dict):
        return source.get(key, default)
    return getattr(source, key, default)


def output_items(response: Any) -> list[Any]:
    """The output items of a response, or an empty list."""
    items = get(response, "output")
    return list(items) if isinstance(items, (list, tuple)) else []


def is_search(item: Any) -> bool:
    """Whether an output item is a call the provider runs by itself."""
    kind = str(get(item, "type") or "")
    return kind.endswith("_call") and kind != "function_call"


def message_text(item: Any) -> str:
    """The text of an output item of the type ``message``."""
    return "".join(
        str(get(part, "text") or get(part, "refusal") or "")
        for part in get(item, "content") or []
    ).strip()


def answer_text(items: list[Any], aside: bool = True) -> tuple[str, str]:
    """Tell the answer from what the model said on the way to it.

    Args:
        items: The response's output items.
        aside: Whether the words before a call of AstrBot's tools stay.
            AstrBot sends them on their own.

    Returns:
        The answer, and the remarks that were left out.
    """
    said = []
    last_search = -1
    wants_tool = False
    for index, item in enumerate(items):
        if is_search(item):
            last_search = index
        elif get(item, "type") == "function_call":
            wants_tool = True
        elif get(item, "type") == "message" and (text := message_text(item)):
            said.append((index, get(item, "phase"), text))
    # Not every message carries a phase. What comes before a search is a remark.
    after = [entry for entry in said if entry[0] > last_search]
    if wants_tool:
        final = after if aside else []
    else:
        final = [entry for entry in said if entry[1] == "final_answer"]
        final = final or [e for e in after if e[1] != "commentary"] or said[-1:]
    remarks = [entry[2] for entry in said if entry not in final]
    return "\n".join(entry[2] for entry in final), " ".join(remarks)


def strip_citations(text: str) -> str:
    """Remove the source links the search forces into an answer.

    Links the answer is about stay: those after a colon or standing alone, as
    plain addresses, and those with a label of their own.
    """
    text = MARKER_PATTERN.sub("", text)

    def drop(match: re.Match) -> str:
        before = match.string[: match.start()].rstrip()
        if before and not before.endswith((":", "：")):
            return ""
        return (" " if before else "") + " ".join(
            found[2] for found in LINK_PATTERN.findall(match.group())
        )

    def drop_named_after_host(match: re.Match) -> str:
        host = (urlsplit(match.group(3)).hostname or "").removeprefix("www.")
        if match.group(2).strip().lower().removeprefix("www.") != host:
            return match.group()
        return drop(match)

    text = CITATION_PATTERN.sub(drop, text)
    text = LINK_PATTERN.sub(drop_named_after_host, text)
    text = TRACKING_PATTERN.sub(lambda m: m.group(1) if m.group(2) else "", text)
    text = re.sub(r"[ \t]+(?=\n|$)", "", text)
    return text.strip().strip(INVISIBLE).strip()


def record(items: list[Any]) -> str:
    """The searches of a response as a block for the chat history.

    AstrBot keeps only the text. Without a trace the model later believes it
    never searched and takes back what was right.

    Args:
        items: The response's output items.

    Returns:
        The block, or an empty string when nothing was looked up.
    """
    lines: list[str] = []
    for item in items:
        if get(item, "type") != "web_search_call":
            continue
        action = get(item, "action")
        failed = " → 失败" if get(item, "status") == "failed" else ""
        if get(action, "url"):
            lines.append(f"web_fetch {get(action, 'url')}{failed}")
            continue
        for query in get(action, "queries") or [get(action, "query")]:
            if query:
                lines.append(
                    f"web_search「{' '.join(str(query).split())[:80]}」{failed}"
                )
    lines = list(dict.fromkeys(lines))
    if not lines:
        return ""
    if len(lines) > MAX_RECORD_LINES:
        rest = len(lines) - MAX_RECORD_LINES + 1
        lines = [*lines[: MAX_RECORD_LINES - 1], f"……另外还有 {rest} 条调用"]
    return "\n".join([RECORD_HEADER, *lines, RECORD_FOOTER])


def explain_records(messages: list[Any]) -> list[Any]:
    """Turn records in the history into notes of the program.

    GPT takes a record inside its own reply for something it made up. Said by
    the program, after the reply, it believes it.

    Args:
        messages: The input items of a request. They are not changed.

    Returns:
        The items, with each note behind the turn it belongs to.
    """
    result: list[Any] = []
    notes: list[Any] = []
    for item in messages:
        role = get(item, "role")
        if role == "user":
            result += notes
            notes = []
        text = get(item, "content")
        if role == "assistant" and isinstance(text, str) and RECORD_HEADER in text:
            calls = [
                line.strip()
                for block in RECORD_BLOCK.findall(text)
                for line in block.splitlines()
                if line.strip()
            ]
            notes.append(
                {
                    "type": "message",
                    "role": "developer",
                    "content": RECORD_NOTE.format(calls="；".join(calls)),
                }
            )
            text = strip_records(text)
            if not text:
                continue
            item = {**item, "content": text}
        result.append(item)
    return result + notes


def strip_records(text: str) -> str:
    """Remove record blocks and stray record tags from a reply."""
    if not text or RECORD_TAG not in text:
        return text
    return RECORD_PATTERN.sub("\n", text).strip()


def leading_record(text: str) -> str:
    """The record in front of a reply, or an empty string."""
    end = text.find(RECORD_FOOTER)
    if end < 0 or not text.startswith(RECORD_HEADER):
        return ""
    return text[: end + len(RECORD_FOOTER)]

"""Hear what GPT says before it searches while it is still at work.

One answer holds the remark ("let me check"), the searches and the reply.
Read while GPT is writing it, the remark reaches the chat before the search.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any

from .answer import get, is_search, message_text


class Listener:
    """Stands in for the OpenAI client of one streamed request.

    Args:
        client: The real client.
        say: Told what GPT said, once it starts a search after it.
    """

    def __init__(self, client: Any, say: Callable[[str], Awaitable[None]]) -> None:
        self._client = client
        self._say = say
        self.responses = self

    def __getattr__(self, name: str) -> Any:
        return getattr(self._client, name)

    async def create(self, **request: Any) -> AsyncIterator[Any]:
        """Open the stream."""
        return self._read(await self._client.responses.create(**request))

    async def _read(self, stream: Any) -> AsyncIterator[Any]:
        said = ""
        async with stream:
            async for event in stream:
                kind, item = get(event, "type"), get(event, "item")
                if kind == "response.output_item.done" and is_message(item):
                    said = f"{said}\n{message_text(item)}".strip()
                elif kind == "response.output_item.added" and said and is_search(item):
                    await self._say(said)
                    said = ""
                yield event


def is_message(item: Any) -> bool:
    """Whether an output item is something GPT said."""
    return get(item, "type") == "message"

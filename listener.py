"""Hear what GPT says before it searches while it is still at work.

One answer holds the remark ("let me check"), the searches and the reply.
Read while GPT is writing it, the remark reaches the chat before the search.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import aclosing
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
        async with stream if hasattr(stream, "__aenter__") else aclosing(stream):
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


class NativeClient:
    """Watch one opted-in SDK exchange before logging and text-only parsing."""

    def __init__(self, client, turn):
        self._client = client.with_options(max_retries=0)
        self.turn = turn
        self.responses = self
        self.used = False

    def __getattr__(self, name):
        return getattr(self._client, name)

    async def create(self, **request):
        if self.used:
            raise RuntimeError("Native tool request already submitted")
        self.used = True
        response = await self._client.responses.create(**request)
        if request.get("stream"):
            return self._read(response)
        await self.turn.finish(response)
        return response

    async def _read(self, stream):
        async with stream:
            async for event in stream:
                kind = get(event, "type")
                if kind in ("response.output_item.added", "response.output_item.done"):
                    await self.turn.item(
                        get(event, "output_index", 0),
                        get(event, "item"),
                        kind == "response.output_item.done",
                    )
                elif kind in (
                    "response.completed",
                    "response.failed",
                    "response.incomplete",
                ):
                    await self.turn.finish(get(event, "response"))
                yield event

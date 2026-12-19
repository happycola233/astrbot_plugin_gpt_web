"""Make GPT's own web search work well in AstrBot's chats.

AstrBot's OpenAI Responses provider needs help in four places:

- tools in the custom request body replace AstrBot's function tools instead of
  joining them, so the model loses them all once the web search is on;
- remarks from the ``commentary`` channel ("let me check") and the citations
  the search forces on the model are glued into the reply;
- the searches leave no trace in the chat history;
- relays answer some requests with a passing 400, which AstrBot does not retry,
  and put their own system prompt in place of an empty one.

The plugin wraps four methods of the provider class. If AstrBot's internals
change and they cannot be wrapped, it logs a warning and only keeps its tool
for reading pages.
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import re
import sys
from collections.abc import AsyncGenerator
from contextlib import aclosing
from typing import Any

from astrbot.api import AstrBotConfig, logger
from astrbot.api.event import AstrMessageEvent, filter
from astrbot.api.message_components import Plain
from astrbot.api.provider import LLMResponse
from astrbot.api.star import Context, Star
from astrbot.core.utils.network_utils import is_connection_error

from .answer import (
    RECORD_TAG,
    answer_text,
    explain_records,
    leading_record,
    output_items,
    record,
    strip_citations,
    strip_records,
)
from .page import PageError, PageReader, excerpt

# In a payload: this call comes from AstrBot's tool loop, so it is a reply.
REPLY_MARK = "_gpt_web_reply"
# An empty system prompt would be filled by the relay with its own.
FALLBACK_PROMPT = "You are a helpful assistant."
# Stands in for the system prompt, which goes into a message of its own.
POINTER_PROMPT = "Follow the system message."
ATTEMPTS = 3
# Errors of the relay's upstream that a second try usually gets past.
PASSING_ERRORS = re.compile(
    r"upstream|server_error|overloaded|rate_limit|without a terminal event", re.I
)
_RECORD_EXTRA = "gpt_web_record"
_WRAPPER_FLAG = "__gpt_web__"


class ToolsWithNative:
    """AstrBot's function tools plus tools the provider runs itself.

    The provider builds each entry as ``{"type": "function", **function}``, so a
    native tool that names its own type goes through unchanged.
    """

    def __init__(self, tools: Any, native: list[dict]) -> None:
        self._tools = tools
        self._native = native

    def openai_schema(self) -> list[dict]:
        """The tools in the format the provider expects."""
        own = self._tools.openai_schema() if self._tools else []
        return [*own, *({"function": tool} for tool in self._native)]


def is_passing(error: Exception, single: bool) -> bool:
    """Whether the same request is worth another try.

    Args:
        error: What went wrong.
        single: Whether AstrBot was told not to repeat the request itself.
    """
    if is_connection_error(error):
        # AstrBot repeats a request that cannot start, not one that breaks off.
        return True
    status = getattr(error, "status_code", 400)
    if status != 400:
        return single and (status in (408, 409, 429) or status >= 500)
    return bool(PASSING_ERRORS.search(str(error)))


class GptWeb(Star):
    """Web search, page reading and clean replies for GPT."""

    def __init__(self, context: Context, config: AstrBotConfig):
        super().__init__(context)
        self.config = config
        self.reader = PageReader()
        self._wrapped: list[tuple[Any, str, Any]] = []
        self._install()

    # ---- the provider ----

    def _wrap(self, owner: Any, name: str, make_wrapper: Any) -> None:
        current = getattr(owner, name)
        # A wrapper left by an earlier load of this plugin: wrap the original.
        while getattr(current, _WRAPPER_FLAG, False):
            current = current.__wrapped__
        wrapper = make_wrapper(current)
        setattr(wrapper, _WRAPPER_FLAG, True)
        wrapper.__wrapped__ = current
        setattr(owner, name, wrapper)
        self._wrapped.append((owner, name, wrapper))

    def _install(self) -> None:
        try:
            from astrbot.core.provider.sources.openai_responses_source import (
                ProviderOpenAIResponses as Provider,
            )

            for name in ("_prepare_chat_payload", "_query_stream", "_parse_response"):
                if not callable(getattr(Provider, name, None)):
                    raise AttributeError(name)
        except Exception as error:
            logger.warning(
                f"[GPT 联网] AstrBot 的 GPT 接入变了，只剩读网页能用：{error}"
            )
            return
        plugin = self

        def make_prepare(original: Any) -> Any:
            async def _prepare_chat_payload(provider, *args, **kwargs):
                payloads, contexts = await original(provider, *args, **kwargs)
                # Only AstrBot's tool loop passes an abort signal.
                if "abort_signal" in kwargs:
                    payloads[REPLY_MARK] = True
                return payloads, contexts

            return _prepare_chat_payload

        def make_stream(original: Any) -> Any:
            async def _query_stream(provider, payloads, tools, **kwargs):
                async with aclosing(
                    plugin._stream(original, provider, payloads, tools, kwargs, False)
                ) as answers:
                    async for answer in answers:
                        yield answer

            stream_original.append(original)
            return _query_stream

        def make_query(original: Any) -> Any:
            async def _query(provider, payloads, tools, **kwargs):
                if not plugin._is_gpt(provider, payloads):
                    payloads = dict(payloads)
                    payloads.pop(REPLY_MARK, None)
                    return await original(provider, payloads, tools, **kwargs)
                # Streamed requests survive where plain ones get a passing 400.
                final = None
                async with aclosing(
                    plugin._stream(
                        stream_original[0], provider, payloads, tools, kwargs, True
                    )
                ) as answers:
                    async for answer in answers:
                        if not answer.is_chunk:
                            final = answer
                if final is None:
                    raise RuntimeError("The stream ended without an answer")
                return final

            return _query

        def make_parse(original: Any) -> Any:
            async def _parse_response(provider, response, tools):
                answer = await original(provider, response, tools)
                plugin._clean(answer, response)
                return answer

            return _parse_response

        stream_original: list[Any] = []
        self._wrap(Provider, "_prepare_chat_payload", make_prepare)
        self._wrap(Provider, "_query_stream", make_stream)
        self._wrap(Provider, "_query", make_query)
        self._wrap(Provider, "_parse_response", make_parse)
        self._wrap(Provider, "text_chat", self._make_text_chat)
        logger.info("[GPT 联网] 已接管 OpenAI Responses 接入")

    async def terminate(self) -> None:
        """Give the provider its own methods back."""
        for owner, name, wrapper in reversed(self._wrapped):
            # A newer load may have replaced the wrapper; that one must stay.
            if getattr(owner, name) is wrapper:
                setattr(owner, name, wrapper.__wrapped__)
        self._wrapped.clear()

    @staticmethod
    def _is_gpt(provider: Any, payloads: dict) -> bool:
        return "gpt" in str(payloads.get("model") or provider.get_model()).lower()

    def _dress(
        self, provider: Any, payloads: dict, tools: Any, pinned: bool
    ) -> tuple[Any, dict, Any]:
        """Complete one request.

        Args:
            provider: The provider.
            payloads: The request.
            tools: AstrBot's function tools.
            pinned: Whether the request may name the cache it wants.

        Returns:
            The provider to send it with, the payload and the tools. Nothing
            that is passed in gets changed.
        """
        payloads = dict(payloads)
        replying = payloads.pop(REPLY_MARK, False)
        if not self._is_gpt(provider, payloads):
            return provider, payloads, tools
        payloads["input"] = explain_records(payloads.get("input") or [])
        extra = provider.provider_config.get("custom_extra_body")
        extra = extra if isinstance(extra, dict) else {}
        native = [tool for tool in extra.get("tools") or [] if isinstance(tool, dict)]
        if (
            replying
            and self.config.get("web_search", True)
            and not any(str(t.get("type")).startswith("web_search") for t in native)
        ):
            native.append({"type": "web_search"})
        system = payloads.get("instructions")
        payloads["instructions"] = POINTER_PROMPT if system else FALLBACK_PROMPT
        if system:
            # Some accounts behind a relay put their own system prompt over the
            # instructions. A system message still has the last word.
            message = {"role": "system", "content": system}
            payloads["input"] = [message, *payloads["input"]]
        if pinned and "prompt_cache_key" not in {**payloads, **extra}:
            # Requests with the same beginning go to the same cache.
            start = str(system or extra.get("instructions") or FALLBACK_PROMPT)
            digest = hashlib.sha256(start.encode()).hexdigest()
            payloads["prompt_cache_key"] = f"astrbot-{digest[:24]}"
        # The tools are in the tool list now; here they would replace it.
        dropped = {"tools"} if pinned else {"tools", "prompt_cache_key"}
        if dropped & extra.keys():
            provider = copy.copy(provider)
            rest = {key: extra[key] for key in extra.keys() - dropped}
            provider.provider_config = {
                **provider.provider_config,
                "custom_extra_body": rest,
            }
        return provider, payloads, ToolsWithNative(tools, native) if native else tools

    async def _stream(
        self,
        original: Any,
        provider: Any,
        payloads: dict,
        tools: Any,
        options: dict,
        restart: bool,
    ) -> AsyncGenerator[LLMResponse, None]:
        """Send a request, again when it fails in passing.

        Args:
            original: AstrBot's own method.
            provider: The provider.
            payloads: The request.
            tools: AstrBot's function tools.
            options: Further arguments of the method.
            restart: Whether a broken answer may start over, because nobody has
                seen the first part.
        """
        for attempt in range(1, ATTEMPTS + 1):
            started = False
            sender, request, all_tools = self._dress(
                provider, payloads, tools, pinned=attempt == 1
            )
            # A relay sends requests with one cache key to one upstream account.
            # While that is out of quota, only a request without the key gets
            # through, so AstrBot must not spend its own retries on this one.
            single = attempt == 1 and self._is_gpt(provider, payloads)
            limits = {"request_max_retries": 1} if single else {}
            try:
                async with aclosing(
                    original(sender, request, all_tools, **{**options, **limits})
                ) as answers:
                    async for answer in answers:
                        started = True
                        yield answer
                return
            except Exception as error:
                if (
                    attempt == ATTEMPTS
                    or (started and not restart)
                    or not is_passing(error, single)
                ):
                    raise
                logger.warning(f"[GPT 联网] 第 {attempt} 次请求失败，再试一次：{error}")
            await asyncio.sleep(2 * attempt)

    def _clean(self, answer: LLMResponse, response: Any) -> None:
        """Leave only the answer in the text of a reply."""
        try:
            items = output_items(response)
            if not any(str(getattr(i, "type", "")) == "message" for i in items):
                return
            text, remarks = answer_text(items)
            text = strip_citations(text)
            if not text:
                # Only a remark before a tool call: no empty message either.
                answer.result_chain = None
            answer.completion_text = text
            if remarks:
                logger.info(
                    f"[GPT 联网] 去掉了过程话：{' '.join(remarks.split())[:120]}"
                )
        except Exception as error:
            logger.error(f"[GPT 联网] 整理回复出错，原样保留：{error}", exc_info=True)

    @staticmethod
    def _make_text_chat(original: Any) -> Any:
        async def text_chat(provider, *args, **kwargs):
            answer = await original(provider, *args, **kwargs)
            if "abort_signal" in kwargs and answer.role != "err":
                block = record(output_items(answer.raw_completion))
                if block:
                    text = answer.completion_text or ""
                    answer.completion_text = f"{block}\n{text}" if text else block
            return answer

        return text_chat

    # ---- the record of searches: into the history, never into the chat ----

    @filter.on_llm_response(priority=100000)
    async def take_record_out(self, event: AstrMessageEvent, response: LLMResponse):
        """Let other plugins read the plain reply."""
        text = response.completion_text or ""
        event.set_extra(_RECORD_EXTRA, leading_record(text))
        if RECORD_TAG in text:
            response.completion_text = strip_records(text)

    @filter.on_llm_response(priority=-sys.maxsize)
    async def put_record_back(self, event: AstrMessageEvent, response: LLMResponse):
        """After all other plugins: AstrBot 4.30.5 writes the history next."""
        block = event.get_extra(_RECORD_EXTRA)
        if block:
            text = response.completion_text or ""
            response.completion_text = f"{block}\n{text}" if text else block

    @filter.on_agent_done(priority=100000)
    async def drop_record(
        self, event: AstrMessageEvent, run_context: Any, response: LLMResponse | None
    ):
        """The history is written, so nobody needs the record any more."""
        text = response.completion_text if response else ""
        if text and RECORD_TAG in text:
            response.completion_text = strip_records(text)

    @filter.on_decorating_result(priority=100000)
    async def strip_from_outgoing(self, event: AstrMessageEvent):
        """No record reaches the chat, such as one sent along with a tool call."""
        result = event.get_result()
        if not result or not result.chain:
            return
        kept = []
        for part in result.chain:
            if isinstance(part, Plain) and RECORD_TAG in (part.text or ""):
                part.text = strip_records(part.text)
                if not part.text:
                    continue
            kept.append(part)
        result.chain = kept

    # ---- reading pages ----

    @filter.llm_tool(name="read_web_page")
    async def read_web_page(self, event: AstrMessageEvent, url: str, start: int = 1):
        """打开一个网址，读网页现在的内容，PDF 和纯文本也行。有人发来链接、或者要看某个具体网页时用它。联网搜索看到的只是搜索引擎以前存下的内容，可能是旧的，也打不开指定的网页。

        Args:
            url(string): 完整的网址。
            start(number): 从第几个字开始看。第一次填 1，网页太长没看完时按提示接着填。
        """
        try:
            page = await self.reader.read(
                url,
                proxy=str(self.config.get("proxy") or "").strip(),
                render=bool(self.config.get("render", True)),
            )
        except PageError as error:
            return f"没打开：{error}。别猜网页里写了什么，直说没打开。"
        except Exception as error:
            logger.error(f"[GPT 联网] 读网页出错：{error}", exc_info=True)
            return "没打开：读取时出错了。别猜网页里写了什么，直说没打开。"
        limit = max(1000, int(self.config.get("max_chars") or 8000))
        return excerpt(page, int(start or 1), limit)

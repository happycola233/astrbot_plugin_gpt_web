"""Requests as they leave AstrBot's own provider class. Needs AstrBot."""

import asyncio
import json
from types import SimpleNamespace

import pytest

pytest.importorskip("astrbot.core.provider.sources.openai_responses_source")

from aiohttp import web  # noqa: E402
from astrbot.core.agent.tool import FunctionTool, ToolSet  # noqa: E402
from astrbot.core.provider.sources import (  # noqa: E402
    openai_responses_source as source,
)
from astrbot_plugin_gpt_web import main  # noqa: E402

TOOLS = ToolSet(
    [
        FunctionTool(
            name="roll",
            description="掷骰子",
            parameters={"type": "object", "properties": {}},
        )
    ]
)
ANSWER = [
    {
        "id": "m1",
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "phase": "commentary",
        "content": [{"type": "output_text", "text": "我查一下", "annotations": []}],
    },
    {
        "id": "w1",
        "type": "web_search_call",
        "status": "completed",
        "action": {"type": "search", "query": "天气", "queries": ["天气"]},
    },
    {
        "id": "m2",
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "phase": "final_answer",
        "content": [
            {
                "type": "output_text",
                "text": "晴。([a.com](https://a.com))",
                "annotations": [],
            }
        ],
    },
]


class Event:
    """The message being answered, and what the chat got to hear."""

    def __init__(self):
        self.heard, self.extras = [], {}

    def get_extra(self, key):
        return self.extras.get(key)

    def set_extra(self, key, value):
        self.extras[key] = value

    async def send(self, chain):
        self.heard.append((chain.type, chain.get_plain_text()))


def chat(monkeypatch, *, config=None, extra=None, event=None, tool=False, **call):
    """One call through the wrapped provider: the answer and the requests."""
    seen = []

    async def respond(request):
        body = await request.json()
        seen.append(body)
        done = {
            "id": "r1",
            "object": "response",
            "created_at": 1,
            "model": body["model"],
            "status": "completed",
            "output": ANSWER,
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
            "usage": {
                "input_tokens": 9,
                "output_tokens": 1,
                "total_tokens": 10,
                "input_tokens_details": {"cached_tokens": 4},
                "output_tokens_details": {"reasoning_tokens": 0},
            },
        }
        if not body.get("stream"):
            return web.json_response(done)
        answer = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await answer.prepare(request)
        events = [
            {"type": f"response.output_item.{state}", "output_index": at, "item": item}
            for at, item in enumerate(ANSWER)
            for state in ("added", "done")
        ]
        events.append({"type": "response.completed", "response": done})
        events = [{**one, "sequence_number": at} for at, one in enumerate(events)]
        for event in events:
            await answer.write(
                f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode()
            )
        return answer

    async def run():
        app = web.Application()
        app.router.add_post("/v1/responses", respond)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        plugin = main.GptWeb(SimpleNamespace(), config or {})
        settings = {
            "id": "t",
            "type": "openai_responses",
            "key": ["k"],
            "api_base": f"http://127.0.0.1:{port}/v1",
            "model": "gpt-6.2-sol",
            "custom_extra_body": extra or {"reasoning": {"effort": "high"}},
        }
        before = json.dumps(settings["custom_extra_body"])
        try:
            provider = source.ProviderOpenAIResponses(settings, {})
            if event is not None:
                await plugin.note_chat(event, None)
            if tool:
                await plugin.leave_chat(event, None, None)
            answer = await provider.text_chat(prompt="今天天气", **call)
            assert json.dumps(provider.provider_config["custom_extra_body"]) == before
            return answer
        finally:
            await plugin.terminate()
            await runner.cleanup()

    async def unrecorded(*args, **kwargs):
        return None

    from astrbot.core import db_helper

    for name in dir(db_helper):
        if "chat_request" in name:
            monkeypatch.setattr(db_helper, name, unrecorded)
    try:
        return asyncio.run(run()), seen
    except Exception as error:  # noqa: BLE001
        return error, seen


REPLY = {"abort_signal": None, "func_tool": TOOLS, "system_prompt": "你是群里的机器人"}


def test_reply_searches_and_keeps_the_other_tools(monkeypatch):
    answer, seen = chat(monkeypatch, **REPLY)
    assert [tool.get("name") or tool["type"] for tool in seen[0]["tools"]] == [
        "roll",
        "web_search",
    ]
    # A relay's own prompt covers the instructions, but not a system message.
    assert seen[0]["input"][0] == {"role": "system", "content": "你是群里的机器人"}
    assert seen[0]["instructions"] and seen[0]["reasoning"] == {"effort": "high"}
    assert main.REPLY_MARK not in seen[0]
    assert main.strip_records(answer.completion_text) == "晴。"
    assert "web_search「天气」" in main.leading_record(answer.completion_text)
    assert answer.usage.input_cached == 4


def test_the_chat_hears_what_is_said_before_a_search(monkeypatch):
    event = Event()
    answer, seen = chat(monkeypatch, event=event, **REPLY)
    assert event.heard == [("commentary", "我查一下")] and seen[0]["stream"]
    assert main.strip_records(answer.completion_text) == "晴。"
    assert "web_search「天气」" in main.leading_record(answer.completion_text)
    # A repeated request says it again, but the chat has heard it.
    chat(monkeypatch, event=event, **REPLY)
    assert len(event.heard) == 1


@pytest.mark.parametrize(
    "call",
    [
        {**REPLY, "config": {"say_first": False}},
        # An agent that works inside a tool does not talk to the chat.
        {**REPLY, "tool": True},
        # Another plugin asks GPT something while a message is being answered.
        {},
    ],
)
def test_the_chat_hears_nothing_that_is_not_meant_for_it(monkeypatch, call):
    event = Event()
    answer, _ = chat(monkeypatch, event=event, **call)
    assert not event.heard and answer.completion_text.endswith("晴。")


def test_tools_from_the_custom_body_join_the_others(monkeypatch):
    extra = {"tools": [{"type": "web_search", "search_context_size": "low"}]}
    _, seen = chat(monkeypatch, extra=extra, **REPLY)
    assert seen[0]["tools"][0]["name"] == "roll"
    assert seen[0]["tools"][1:] == extra["tools"]


def test_calls_of_plugins_do_not_search(monkeypatch):
    answer, seen = chat(monkeypatch)
    assert "tools" not in seen[0] and answer.completion_text == "晴。"
    assert seen[0]["instructions"]


def test_one_system_prompt_goes_to_one_cache(monkeypatch):
    keys = [
        chat(monkeypatch, system_prompt=text)[1][0]["prompt_cache_key"]
        for text in ("你是云朵", "你是云朵", "你是星屿")
    ]
    assert keys[0] == keys[1] != keys[2]
    _, seen = chat(
        monkeypatch, extra={"prompt_cache_key": "mine"}, system_prompt="你是云朵"
    )
    assert seen[0]["prompt_cache_key"] == "mine"


@pytest.mark.parametrize(
    ("config", "senses", "offered"),
    [
        ({}, None, True),
        ({"screenshot": False}, None, False),
        # Nor to a model that cannot see.
        ({}, ["text"], False),
    ],
)
def test_pictures_of_pages_can_be_switched_off(config, senses, offered):
    async def run():
        model = SimpleNamespace(provider_config={"modalities": senses})
        context = SimpleNamespace(get_using_provider=lambda origin: model)
        tools = ToolSet(
            [
                FunctionTool(name=name, description="", parameters={})
                for name in ("roll", main.LOOK_TOOL)
            ]
        )
        plugin = main.GptWeb(context, config)
        try:
            await plugin.offer_looking(
                SimpleNamespace(unified_msg_origin="chat"),
                SimpleNamespace(func_tool=tools),
            )
        finally:
            await plugin.terminate()
        return tools.names()

    assert asyncio.run(run()) == ["roll", main.LOOK_TOOL][: 1 + offered]

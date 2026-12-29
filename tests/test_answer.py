"""The text that reaches the chat, and what is remembered of a search."""

import pytest
from astrbot_plugin_gpt_web.answer import (
    answer_text,
    explain_records,
    is_search,
    leading_record,
    record,
    strip_citations,
    strip_records,
)

PAGE = "https://github.com/AstrBotDevs/AstrBot/releases?utm_source=openai"


def message(text, phase=None):
    item = {"type": "message", "content": [{"type": "output_text", "text": text}]}
    return item | ({"phase": phase} if phase else {})


SEARCH = {"type": "web_search_call", "action": {"type": "search", "queries": ["天气"]}}
CALL = {"type": "function_call", "name": "roll", "arguments": "{}"}


def test_only_search_can_release_the_search_preamble():
    assert is_search(SEARCH)
    assert not is_search(CALL)
    assert not is_search({"type": "image_generation_call"})


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (f"最新是 **v4.30.5**。([github.com]({PAGE}))", "最新是 **v4.30.5**。"),
        ("有 28.4 分 ([arxiv.org](https://arxiv.org/a_(b)))。", "有 28.4 分。"),
        (
            f"两处都这么说。 ([a.com](https://a.com/1), [github.com]({PAGE}))\n\n第二段",
            "两处都这么说。\n\n第二段",
        ),
        ("晴天 [weather.com](https://www.weather.com/x)", "晴天"),
        ("晴天\ue200cite\ue202turn0search0\ue201，不冷", "晴天，不冷"),
        # What somebody asked for must survive.
        (
            f"在这：([github.com]({PAGE}))",
            "在这： https://github.com/AstrBotDevs/AstrBot/releases",
        ),
        (
            "看 [发布说明](https://a.com/x?utm_source=openai&y=1)",
            "看 [发布说明](https://a.com/x?y=1)",
        ),
        ("print(a[0](1)) 这样写（别漏括号）", "print(a[0](1)) 这样写（别漏括号）"),
    ],
)
def test_forced_citations_go_and_wanted_links_stay(text, expected):
    assert strip_citations(text) == expected


@pytest.mark.parametrize(
    ("items", "answer"),
    [
        (
            [message("我查一下", "commentary"), SEARCH, message("晴", "final_answer")],
            "晴",
        ),
        ([message("我查一下"), SEARCH, message("晴")], "晴"),
        ([message("我掷一次", "commentary"), CALL], "我掷一次"),
        ([message("我查一下"), SEARCH, message("再掷一次"), CALL], "再掷一次"),
        ([message("我查一下"), SEARCH, CALL], ""),
        ([message("在", "commentary")], "在"),
        ([message("在")], "在"),
    ],
)
def test_only_the_answer_is_kept(items, answer):
    assert answer_text(items)[0] == answer


def test_words_before_a_tool_can_be_left_out():
    assert answer_text([message("我掷一次"), CALL], aside=False) == ("", "我掷一次")


def test_record_names_searches_and_never_reaches_the_chat():
    page = {
        "type": "web_search_call",
        "action": {"type": "open_page", "url": "https://a.com"},
    }
    block = record([SEARCH, SEARCH, page, message("晴")])
    assert block.splitlines()[1:-1] == ["web_search「天气」", "web_fetch https://a.com"]
    assert leading_record(f"{block}\n晴") == block
    assert strip_records(f"{block}\n晴") == "晴"
    assert record([message("晴")]) == ""


def test_record_in_the_history_becomes_a_note_behind_the_turn():
    block = record([SEARCH])
    call = {"type": "function_call", "call_id": "c", "name": "roll", "arguments": "{}"}
    history = [
        {"type": "message", "role": "user", "content": "天气"},
        {"type": "message", "role": "assistant", "content": block},
        call,
        {"type": "message", "role": "assistant", "content": f"{block}\n晴"},
        {"type": "message", "role": "user", "content": "真搜了？"},
    ]
    sent = explain_records(history)
    roles = [item.get("role") or item["type"] for item in sent]
    assert roles == [
        "user",
        "function_call",
        "assistant",
        "developer",
        "developer",
        "user",
    ]
    assert sent[2]["content"] == "晴" and "web_search「天气」" in sent[3]["content"]
    assert history[1]["content"] == block

"""回复入账时间戳锚定：回复必须紧跟它回答的那条消息。

回归 2026-12-18 09:08 / 2026-12-13 15:18 两次「逐字相同二次回复」：
账本按 timestamp 排序，而 assistant 回复原先以「生成完成时刻」入账；
生成期间新到的用户消息 B 排到了回复前面，随后以 B 为边界截断上下文时
把这条回复切掉，模型以为 A 还没人回，于是又答了一遍。
"""

from __future__ import annotations

import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

CHAT = "aiocqhttp:GroupMessage:824657172"


class _Config:
    max_conversation_tokens = 100000
    context_compression_threshold = 0.82
    context_content_retain_tokens = 10000
    context_forgetting_timeout = 86400


@pytest.fixture
def ledger(tmp_path):
    from astrbot_plugin_angel_heart.core.conversation_ledger import ConversationLedger

    lg = ConversationLedger(_Config(), tmp_path)
    yield lg
    lg.db_conn.close()


def _user(mid: str, text: str, ts: float) -> dict:
    return {
        "role": "user",
        "content": text,
        "source_message_id": mid,
        "sender_id": "562672304",
        "sender_name": "柏拉图Mml",
        "timestamp": ts,
        "chat_id": CHAT,
    }


def _assistant(text: str, ts: float) -> dict:
    return {
        "role": "assistant",
        "content": text,
        "sender_id": "1775992160",
        "sender_name": "assistant",
        "timestamp": ts,
        "chat_id": CHAT,
    }


class _ImmediateTasks:
    async def run(self, event, fn, *, owns_pipeline=False):
        return await fn()


def _event(anchor_id: str = "", message_id: str = "a"):
    event = MagicMock()
    event.unified_msg_origin = CHAT

    def _get_extra(key, default=None):
        if key == "angelheart_debounce_end_message_id":
            return anchor_id
        return default

    event.get_extra.side_effect = _get_extra
    event.get_self_id.return_value = "1775992160"
    event.message_obj = SimpleNamespace(message_id=message_id)
    return event


def _plugin(ledger):
    from astrbot_plugin_angel_heart.main import AngelHeartPlugin

    plugin = object.__new__(AngelHeartPlugin)
    plugin.config_manager = MagicMock()
    plugin._runtime_tasks = _ImmediateTasks()
    plugin.angel_context = SimpleNamespace(
        conversation_ledger=ledger, work_ledger=MagicMock(), silenced_until={}
    )
    return plugin


def _assistant_msg(text: str, tool_calls=None, tool_call_id=None):
    return SimpleNamespace(
        role="assistant", content=text, tool_calls=tool_calls, tool_call_id=tool_call_id
    )


def _tool_msg(text: str, tool_call_id: str):
    return SimpleNamespace(role="tool", content=text, tool_call_id=tool_call_id)


def _response(text: str):
    return SimpleNamespace(completion_text=text, result_chain=None)


def test_anchored_reply_stays_right_after_its_trigger(ledger):
    """A 的回复锚定到 A 后：账本顺序 [A, replyA, B]，切片不再切掉 replyA。"""
    from astrbot_plugin_angel_heart.core.utils.context_utils import (
        partition_dialogue_raw,
    )

    base = time.time()
    ledger.add_messages(CHAT, [_user("a", "是这样说话的", base)])
    ledger.add_messages(CHAT, [_user("b", "[图片]", base + 3.0)])
    # 生成期间 B 已入账；回复完成时按锚点时间入账
    ledger.add_messages(CHAT, [_assistant("别喊别喊！", base + 0.0001)])

    contents = [m["content"] for m in ledger.get_all_messages(CHAT)]
    assert contents == ["是这样说话的", "别喊别喊！", "[图片]"]

    # 以 B 为边界：replyA 必须还在（原 bug 在这里被切掉）
    _, raw_recent, _ = partition_dialogue_raw(ledger, CHAT, "b")
    assert [m["content"] for m in raw_recent] == ["是这样说话的", "别喊别喊！", "[图片]"]

    _, snapshot, _ = ledger.get_context_snapshot(CHAT, "b")
    assert "别喊别喊！" in [m["content"] for m in snapshot]

    # 以 A 为边界（A 自己那轮判断点在回复之前）：不含 replyA
    _, snapshot_a, _ = ledger.get_context_snapshot(CHAT, "a")
    assert [m["content"] for m in snapshot_a] == ["是这样说话的"]


def test_slice_after_resort_does_not_push_reply_back(ledger):
    """切片后按 timestamp 重排不能把 replyA 弹回 B 后面。"""
    from astrbot_plugin_angel_heart.core.utils.context_utils import (
        partition_dialogue,
        partition_dialogue_raw,
    )

    base = time.time()
    ledger.add_messages(CHAT, [_user("a", "A", base)])
    ledger.add_messages(CHAT, [_user("b", "B", base + 3.0)])
    ledger.add_messages(CHAT, [_assistant("replyA", base + 0.0001)])

    _, raw_recent, _ = partition_dialogue_raw(ledger, CHAT, "b")
    _, recent, _ = partition_dialogue(ledger, CHAT, "b")

    assert [m["content"] for m in raw_recent] == ["A", "replyA", "B"]
    assert [m["content"] for m in recent] == ["A", "replyA", "B"]


def test_find_message_by_source_id(ledger):
    base = time.time()
    ledger.add_messages(CHAT, [_user("a", "A", base)])

    found = ledger.find_message_by_source_id(CHAT, "a")
    assert found is not None and found["content"] == "A"
    assert found["timestamp"] == base
    assert ledger.find_message_by_source_id(CHAT, "missing") is None
    assert ledger.find_message_by_source_id(CHAT, "") is None
    # 只读：未知会话不创建账本
    assert ledger.find_message_by_source_id("aiocqhttp:GroupMessage:404", "a") is None
    assert "aiocqhttp:GroupMessage:404" not in ledger._ledgers


@pytest.mark.asyncio
async def test_capture_anchors_reply_to_trigger_message(ledger):
    """capture_completed_agent_messages 按锚点时间入账，而不是完成时刻。"""
    base = time.time()
    ledger.add_messages(CHAT, [_user("a", "是这样说话的", base)])
    ledger.add_messages(CHAT, [_user("b", "[图片]", base + 3.0)])
    plugin = _plugin(ledger)

    with patch(
        "astrbot_plugin_angel_heart.main.extract_completed_agent_messages",
        return_value=[_assistant_msg("别喊别喊！")],
    ):
        await plugin.capture_completed_agent_messages(
            _event(anchor_id="a"), SimpleNamespace(messages=[]), _response("别喊别喊！")
        )

    all_messages = ledger.get_all_messages(CHAT)
    assert [m["content"] for m in all_messages] == ["是这样说话的", "别喊别喊！", "[图片]"]
    reply = all_messages[1]
    assert reply["role"] == "assistant"
    assert reply["timestamp"] == pytest.approx(base + 0.0001)
    assert reply["timestamp"] < base + 3.0


@pytest.mark.asyncio
async def test_capture_falls_back_to_message_obj_when_extra_missing(ledger):
    """extra 没有边界 ID 时退回 event.message_obj.message_id。"""
    base = time.time()
    ledger.add_messages(CHAT, [_user("a", "A", base)])
    plugin = _plugin(ledger)

    with patch(
        "astrbot_plugin_angel_heart.main.extract_completed_agent_messages",
        return_value=[_assistant_msg("replyA")],
    ):
        await plugin.capture_completed_agent_messages(
            _event(anchor_id="", message_id="a"),
            SimpleNamespace(messages=[]),
            _response("replyA"),
        )

    reply = ledger.get_all_messages(CHAT)[-1]
    assert reply["content"] == "replyA"
    assert reply["timestamp"] == pytest.approx(base + 0.0001)


@pytest.mark.asyncio
async def test_capture_fallback_when_anchor_missing(ledger):
    """锚点找不到（被压缩收走 / 合成事件）：回退当前时刻，消息不丢。"""
    base = time.time()
    ledger.add_messages(CHAT, [_user("b", "B", base)])
    plugin = _plugin(ledger)
    before = time.time()

    with patch(
        "astrbot_plugin_angel_heart.main.extract_completed_agent_messages",
        return_value=[_assistant_msg("reply")],
    ):
        await plugin.capture_completed_agent_messages(
            _event(anchor_id="ghost"), SimpleNamespace(messages=[]), _response("reply")
        )

    all_messages = ledger.get_all_messages(CHAT)
    assert [m["content"] for m in all_messages] == ["B", "reply"]
    assert all_messages[-1]["timestamp"] >= before


@pytest.mark.asyncio
async def test_capture_tool_chain_keeps_order_and_stays_before_b(ledger):
    """工具链整批锚定、连续递增、相对顺序不变，全部排在 B 之前。"""
    base = time.time()
    ledger.add_messages(CHAT, [_user("a", "查一下", base)])
    ledger.add_messages(CHAT, [_user("b", "B", base + 3.0)])
    plugin = _plugin(ledger)

    tool_calls = [
        {
            "id": "call_1",
            "type": "function",
            "function": {"name": "t", "arguments": "{}"},
        }
    ]
    chain = [
        _assistant_msg("", tool_calls=tool_calls),
        _tool_msg("结果", "call_1"),
        _assistant_msg("查到了"),
    ]
    with patch(
        "astrbot_plugin_angel_heart.main.extract_completed_agent_messages",
        return_value=chain,
    ):
        await plugin.capture_completed_agent_messages(
            _event(anchor_id="a"), SimpleNamespace(messages=[]), _response("查到了")
        )

    all_messages = ledger.get_all_messages(CHAT)
    assert [m["content"] for m in all_messages][0] == "查一下"
    assert all_messages[-1]["content"] == "B"
    chain_part = all_messages[1:-1]
    assert [m["role"] for m in chain_part] == ["assistant", "tool", "assistant"]
    assert [m["content"] for m in chain_part][-1] == "查到了"
    assert [m["timestamp"] for m in chain_part] == pytest.approx(
        [base + 0.0001, base + 0.0002, base + 0.0003]
    )
    assert all(m["timestamp"] < base + 3.0 for m in chain_part)


def test_budget_split_keeps_reply_next_to_trigger(ledger):
    """压缩预算切分按 timestamp 重排后，回复仍紧跟在锚点后。"""
    base = time.time()
    ledger.add_messages(CHAT, [_user("a", "A", base)])
    ledger.add_messages(CHAT, [_user("b", "B", base + 3.0)])
    ledger.add_messages(CHAT, [_assistant("replyA", base + 0.0001)])

    _, keep = ledger._split_by_budget(ledger.get_all_messages(CHAT), budget=100000)

    assert [m["content"] for m in keep] == ["A", "replyA", "B"]

"""测试图节点与路由逻辑（core/nodes.py, core/state.py）"""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from core.nodes import should_continue
from core.state import AgentState


def _make_state(messages: list, iteration_count: int = 0) -> AgentState:
    """辅助函数：构建包含 iteration_count 的 AgentState。"""
    return {
        "messages": messages,
        "session_id": None,
        "current_user": None,
        "retrieved_context": [],
        "tool_outputs": [],
        "iteration_count": iteration_count,
    }


def _mock_settings(max_iterations: int = 10) -> MagicMock:
    """辅助函数：创建模拟的 Settings 对象，返回真实 int 属性。"""
    mock = MagicMock()
    mock.agent_max_iterations = max_iterations
    return mock


class TestShouldContinue:
    """条件路由函数测试。"""

    def test_routes_to_tools_with_tool_calls(self) -> None:
        """有 tool_calls 时应路由到 'tools'。"""
        state = _make_state([
            HumanMessage(content="帮我算 2+3"),
            AIMessage(content="", tool_calls=[{
                "name": "calculator",
                "args": {"expression": "2+3"},
                "id": "call_001",
            }]),
        ])
        with patch("core.nodes.get_settings", return_value=_mock_settings(10)):
            result = should_continue(state)
        assert result == "tools"

    def test_routes_to_end_without_tool_calls(self) -> None:
        """无 tool_calls 时应路由到 '__end__'。"""
        state = _make_state([
            HumanMessage(content="你好"),
            AIMessage(content="你好！有什么可以帮你的？"),
        ])
        with patch("core.nodes.get_settings", return_value=_mock_settings(10)):
            result = should_continue(state)
        assert result == "__end__"

    def test_routes_to_end_with_empty_tool_calls(self) -> None:
        """tool_calls 为空列表时应路由到 '__end__'。"""
        state = _make_state([
            HumanMessage(content="测试"),
            AIMessage(content="回复", tool_calls=[]),
        ])
        with patch("core.nodes.get_settings", return_value=_mock_settings(10)):
            result = should_continue(state)
        assert result == "__end__"

    def test_handles_tool_message_last(self) -> None:
        """最后一条为 ToolMessage 时应路由到 '__end__'（工具结果已返回）。"""
        state = _make_state([
            HumanMessage(content="测试"),
            AIMessage(content="", tool_calls=[{
                "name": "calculator",
                "args": {"expression": "1+1"},
                "id": "call_001",
            }]),
            ToolMessage(content="2", tool_call_id="call_001"),
        ])
        with patch("core.nodes.get_settings", return_value=_mock_settings(10)):
            result = should_continue(state)
        assert result == "__end__"

    def test_routes_to_end_on_max_iterations(self) -> None:
        """达到最大迭代次数时应强制结束，即使有 tool_calls。"""
        state = _make_state([
            HumanMessage(content="测试"),
            AIMessage(content="", tool_calls=[{
                "name": "calculator",
                "args": {"expression": "1+1"},
                "id": "call_001",
            }]),
        ], iteration_count=3)
        with patch("core.nodes.get_settings", return_value=_mock_settings(3)):
            result = should_continue(state)
        assert result == "__end__"


class TestAgentState:
    """AgentState 定义测试。"""

    def test_messages_required(self) -> None:
        """messages 是唯一必填字段。"""
        state: AgentState = {
            "messages": [HumanMessage(content="test")],
        }
        assert len(state["messages"]) == 1

    def test_optional_fields_default_none(self) -> None:
        """可选字段应可省略。"""
        state: AgentState = {
            "messages": [],
            "session_id": None,
            "current_user": None,
            "retrieved_context": [],
            "tool_outputs": [],
            "iteration_count": 0,
        }
        assert state["session_id"] is None
        assert state["current_user"] is None
        assert state["retrieved_context"] == []
        assert state["tool_outputs"] == []
        assert state["iteration_count"] == 0

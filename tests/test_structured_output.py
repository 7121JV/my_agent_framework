"""
结构化输出模块测试

覆盖：
  - AgentResponse schema 序列化/反序列化
  - parse_response_node 节点逻辑（mock LLM）
  - should_parse_structured 路由逻辑
  - StructuredOutputTool 工具基本功能
  - JSON 提取工具函数
  - 图拓扑包含 parse_structured 节点
"""
from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest

# ── Schema 测试 ──────────────────────────────────────────────────────────────


class TestSchemas:
    """测试 core.schemas 中定义的 Pydantic 模型"""

    def test_agent_response_defaults(self):
        from core.schemas import AgentResponse, ResponseType, IntentCategory

        response = AgentResponse(content="你好")
        assert response.response_type == ResponseType.TEXT
        assert response.intent == IntentCategory.UNKNOWN
        assert response.content == "你好"
        assert response.structured_data is None
        assert response.code_block is None
        assert response.analysis is None
        assert response.steps == []
        assert response.sources == []
        assert response.confidence == 1.0

    def test_agent_response_full(self):
        from core.schemas import (
            AgentResponse,
            AnalysisResult,
            CodeBlock,
            IntentCategory,
            ResponseType,
            StepResult,
            StructuredData,
        )

        response = AgentResponse(
            response_type=ResponseType.STRUCTURED,
            intent=IntentCategory.ANALYSIS,
            content="数据分析结果",
            structured_data=StructuredData(
                title="销售数据",
                items=[{"month": "1月", "sales": 1000}],
                columns=["month", "sales"],
                summary="1月销售1000元",
            ),
            analysis=AnalysisResult(
                conclusion="整体上升趋势",
                key_findings=["发现1", "发现2"],
                confidence=0.85,
                recommendation="继续观察",
            ),
            steps=[
                StepResult(step_number=1, description="收集数据", result="1000条", is_final=False),
                StepResult(step_number=2, description="分析数据", result="趋势向上", is_final=True),
            ],
            code_block=CodeBlock(language="python", code="print('hello')", explanation="打印hello"),
            sources=["知识库", "网页搜索"],
            confidence=0.9,
        )

        assert response.response_type == ResponseType.STRUCTURED
        assert response.intent == IntentCategory.ANALYSIS
        assert len(response.steps) == 2
        assert response.analysis is not None
        assert response.code_block is not None

    def test_to_display_dict(self):
        from core.schemas import AgentResponse, ResponseType, IntentCategory

        response = AgentResponse(
            response_type=ResponseType.CODE,
            intent=IntentCategory.CODE_EXEC,
            content="代码示例",
            confidence=0.95,
        )
        result = response.to_display_dict()

        assert isinstance(result, dict)
        assert result["response_type"] == "code"
        assert result["intent"] == "code_exec"
        assert result["content"] == "代码示例"
        assert result["confidence"] == 0.95
        # None 字段应被排除
        assert "structured_data" not in result
        assert "analysis" not in result
        assert "code_block" not in result
        assert "tool_plan" not in result

    def test_query_analysis(self):
        from core.schemas import IntentCategory, QueryAnalysis

        qa = QueryAnalysis(
            intent=IntentCategory.CALCULATION,
            complexity=3,
            keywords=["计算", "加"],
            needs_tools=True,
        )
        assert qa.intent == IntentCategory.CALCULATION
        assert qa.complexity == 3
        assert qa.needs_tools is True


# ── JSON 提取测试 ────────────────────────────────────────────────────────────


class TestJsonExtraction:
    """测试 _extract_json_from_text 工具函数"""

    def test_extract_from_markdown_block(self):
        from core.structured import _extract_json_from_text

        text = '```json\n{"key": "value"}\n```'
        result = _extract_json_from_text(text)
        assert result == {"key": "value"}

    def test_extract_from_plain_json(self):
        from core.structured import _extract_json_from_text

        text = '{"name": "test", "value": 42}'
        result = _extract_json_from_text(text)
        assert result == {"name": "test", "value": 42}

    def test_extract_from_surrounded_text(self):
        from core.structured import _extract_json_from_text

        text = 'Here is the result: {"type": "text", "content": "hello"} end.'
        result = _extract_json_from_text(text)
        assert result is not None
        assert result["type"] == "text"

    def test_extract_none_on_invalid(self):
        from core.structured import _extract_json_from_text

        text = "No JSON here at all!"
        result = _extract_json_from_text(text)
        assert result is None


# ── 路由逻辑测试 ────────────────────────────────────────────────────────────


class TestShouldParseStructured:
    """测试 should_parse_structured 条件路由"""

    def test_route_to_parse_on_final_response(self):
        from core.structured import should_parse_structured
        from langchain_core.messages import AIMessage

        state = {
            "messages": [AIMessage(content="这是最终回复")],
        }
        assert should_parse_structured(state) == "parse"

    def test_route_to_skip_on_tool_calls(self):
        from core.structured import should_parse_structured
        from langchain_core.messages import AIMessage

        state = {
            "messages": [
                AIMessage(
                    content="",
                    tool_calls=[{"name": "calculator", "args": {"expression": "1+1"}, "id": "tc1"}],
                )
            ],
        }
        assert should_parse_structured(state) == "skip"

    def test_route_to_skip_on_empty_messages(self):
        from core.structured import should_parse_structured

        state = {"messages": []}
        assert should_parse_structured(state) == "skip"

    def test_route_to_skip_on_human_message(self):
        from core.structured import should_parse_structured
        from langchain_core.messages import HumanMessage

        state = {"messages": [HumanMessage(content="你好")]}
        assert should_parse_structured(state) == "skip"


# ── parse_response_node 测试 ────────────────────────────────────────────────


class TestParseResponseNode:
    """测试 parse_response_node 节点逻辑"""

    def test_returns_none_on_empty_messages(self):
        from core.structured import parse_response_node

        state = {"messages": []}
        result = parse_response_node(state)
        assert result == {"structured_output": None}

    def test_returns_none_on_non_ai_message(self):
        from core.structured import parse_response_node
        from langchain_core.messages import HumanMessage

        state = {"messages": [HumanMessage(content="你好")]}
        result = parse_response_node(state)
        assert result == {"structured_output": None}

    def test_returns_none_on_empty_content(self):
        from core.structured import parse_response_node
        from langchain_core.messages import AIMessage

        state = {"messages": [AIMessage(content="")]}
        result = parse_response_node(state)
        assert result == {"structured_output": None}

    @patch("core.structured._get_structured_llm")
    def test_native_mode_success(self, mock_get_llm):
        """测试原生 with_structured_output 模式成功解析"""
        from core.schemas import AgentResponse, ResponseType, IntentCategory
        from core.structured import parse_response_node
        from langchain_core.messages import AIMessage

        # 构造 mock 返回值
        mock_response = AgentResponse(
            response_type=ResponseType.TEXT,
            intent=IntentCategory.QUESTION,
            content="这是一个测试回答",
            confidence=0.9,
        )
        # mock structured_llm.invoke() 返回 mock_response
        mock_structured_llm = MagicMock()
        mock_structured_llm.invoke.return_value = mock_response
        mock_get_llm.return_value = (mock_structured_llm, "native")

        state = {"messages": [AIMessage(content="测试问题")]}
        result = parse_response_node(state)

        assert result["structured_output"] is not None
        assert result["structured_output"]["response_type"] == "text"
        assert result["structured_output"]["content"] == "这是一个测试回答"

    @patch("core.structured._get_structured_llm")
    def test_json_fallback_success(self, mock_get_llm):
        """测试 JSON 回退模式成功解析"""
        from core.structured import parse_response_node
        from langchain_core.messages import AIMessage, SystemMessage

        # Mock 返回 JSON 字符串
        mock_llm = MagicMock()
        mock_llm.invoke.return_value = AIMessage(
            content='```json\n{"response_type": "text", "intent": "question", "content": "回答", "confidence": 1.0}\n```'
        )
        mock_get_llm.return_value = (mock_llm, "json_fallback")

        with patch("core.structured.get_llm", return_value=mock_llm):
            state = {"messages": [AIMessage(content="测试问题")]}
            result = parse_response_node(state)

            assert result["structured_output"] is not None
            assert result["structured_output"]["content"] == "回答"

    @patch("core.structured._get_structured_llm")
    def test_exception_returns_none(self, mock_get_llm):
        """测试异常时返回 None（不中断流程）"""
        from core.structured import parse_response_node
        from langchain_core.messages import AIMessage

        mock_get_llm.side_effect = RuntimeError("LLM 不可用")

        state = {"messages": [AIMessage(content="测试问题")]}
        result = parse_response_node(state)

        assert result == {"structured_output": None}


# ── StructuredOutputTool 测试 ──────────────────────────────────────────────


class TestStructuredOutputTool:
    """测试 StructuredOutputTool 工具"""

    def test_tool_metadata(self):
        from core.structured import StructuredOutputTool

        tool = StructuredOutputTool()
        assert tool.name == "format_structured_output"
        assert "结构化" in tool.description

    @patch("core.structured.get_llm")
    @patch("core.structured._parse_response_json_fallback", return_value=None)
    def test_run_fallback_to_manual(self, mock_parse, mock_get_llm):
        """当 LLM 解析失败时，回退到手动构造"""
        from core.structured import StructuredOutputTool

        tool = StructuredOutputTool()
        result = tool._run("测试文本")

        # 应该返回合法 JSON
        data = json.loads(result)
        assert data["content"] == "测试文本"
        assert "response_type" in data


# ── 图拓扑测试 ──────────────────────────────────────────────────────────────


class TestGraphTopology:
    """测试图是否正确包含结构化输出节点"""

    @patch("core.graph._compiled_graph", None)
    @patch("core.nodes._get_llm_with_tools")
    @patch("core.nodes._get_tool_node")
    def test_graph_has_parse_structured_node(self, mock_tool, mock_llm):
        """验证图包含 parse_structured 节点"""
        from core.graph import create_agent_graph

        mock_tool.return_value = lambda state: {"messages": []}

        graph = create_agent_graph(enable_memory=False, enable_structured=True)
        node_names = list(graph.get_graph().nodes.keys())

        assert "parse_structured" in node_names
        assert "agent" in node_names
        assert "tools" in node_names

    @patch("core.graph._compiled_graph", None)
    @patch("core.nodes._get_llm_with_tools")
    @patch("core.nodes._get_tool_node")
    def test_graph_without_structured(self, mock_tool, mock_llm):
        """验证禁用结构化输出时，图中没有 parse_structured 节点"""
        from core.graph import create_agent_graph

        mock_tool.return_value = lambda state: {"messages": []}

        graph = create_agent_graph(enable_memory=False, enable_structured=False)
        node_names = list(graph.get_graph().nodes.keys())

        assert "parse_structured" not in node_names


# ── State 测试 ──────────────────────────────────────────────────────────────


class TestStateSchema:
    """测试 AgentState 包含 structured_output 字段"""

    def test_state_has_structured_output(self):
        from core.state import AgentState

        # TypedDict 不限制字段，但 __annotations__ 应该包含该字段
        assert "structured_output" in AgentState.__annotations__

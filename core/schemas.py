"""
结构化输出 Schema 定义

设计原则：
  - 所有 Schema 均为 Pydantic BaseModel，可直接传给 LLM.with_structured_output()
  - AgentResponse 是顶层包装，包含内容、意图分类、结构化数据
  - 通过 response_type 字段区分普通文本回复和结构化数据回复
  - 支持 JSON Schema 序列化，供前端消费

使用场景：
  1. LLM 调用 with_structured_output(AgentResponse) 直接返回结构化对象
  2. 前端根据 response_type 决定渲染方式（纯文本 / 表格 / 代码 / 图表等）
  3. 日志和审计时结构化数据便于检索和分析
"""
from __future__ import annotations

from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


# ── 枚举类型 ────────────────────────────────────────────────────────────────

class ResponseType(str, Enum):
    """Agent 响应类型，决定前端渲染方式"""
    TEXT = "text"               # 纯文本回复
    STRUCTURED = "structured"   # 结构化数据（表格/卡片）
    CODE = "code"               # 代码块
    ERROR = "error"             # 错误信息


class IntentCategory(str, Enum):
    """用户意图分类，辅助工具路由和日志分析"""
    QUESTION = "question"       # 一般问答
    CALCULATION = "calculation" # 数学计算
    SEARCH = "search"           # 信息搜索
    CODE_EXEC = "code_exec"     # 代码执行
    KNOWLEDGE = "knowledge"     # 知识库查询
    ANALYSIS = "analysis"       # 数据分析
    CHITCHAT = "chitchat"       # 闲聊
    UNKNOWN = "unknown"         # 未知意图


# ── 结构化数据模型 ──────────────────────────────────────────────────────────

class StepResult(BaseModel):
    """推理或执行步骤（用于多步推理展示）"""
    step_number: int = Field(description="步骤序号，从 1 开始")
    description: str = Field(description="步骤描述")
    result: str = Field(description="步骤执行结果")
    is_final: bool = Field(default=False, description="是否为最终步骤")


class StructuredData(BaseModel):
    """通用结构化数据容器"""
    title: str = Field(default="", description="数据标题")
    items: list[dict[str, Any]] = Field(default_factory=list, description="数据项列表")
    columns: list[str] = Field(default_factory=list, description="列名列表（用于表格渲染）")
    summary: str = Field(default="", description="数据摘要")


class AnalysisResult(BaseModel):
    """分析结果（用于数据分析类回答）"""
    conclusion: str = Field(description="分析结论")
    key_findings: list[str] = Field(default_factory=list, description="关键发现")
    data_points: list[dict[str, Any]] = Field(default_factory=list, description="关键数据点")
    confidence: float = Field(default=0.0, ge=0.0, le=1.0, description="置信度 0-1")
    recommendation: str = Field(default="", description="建议措施")


class CodeBlock(BaseModel):
    """代码块（用于代码类回答）"""
    language: str = Field(default="python", description="编程语言")
    code: str = Field(description="代码内容")
    explanation: str = Field(default="", description="代码说明")


class ToolCallPlan(BaseModel):
    """工具调用计划（Agent 决策透明化）"""
    reasoning: str = Field(description="推理过程：为什么需要调用工具")
    tools_to_call: list[str] = Field(description="计划调用的工具名称列表")
    expected_outcome: str = Field(default="", description="预期结果")


# ── 顶层响应模型 ──────────────────────────────────────────────────────────

class AgentResponse(BaseModel):
    """
    Agent 顶层结构化响应

    这是传给 LLM.with_structured_output() 的主模型。
    LLM 会根据用户输入，将回答填充到相应字段中。

    典型用法：
        llm = get_llm()
        structured_llm = llm.with_structured_output(AgentResponse)
        response: AgentResponse = structured_llm.invoke(messages)
    """
    # 响应类型
    response_type: ResponseType = Field(
        default=ResponseType.TEXT,
        description="响应类型：text(纯文本), structured(结构化数据), code(代码), error(错误)"
    )

    # 意图分类
    intent: IntentCategory = Field(
        default=IntentCategory.UNKNOWN,
        description="用户意图分类"
    )

    # 核心内容（所有类型都有）
    content: str = Field(description="回复的正文内容")

    # 可选：结构化数据（仅 response_type=structured 时填充）
    structured_data: Optional[StructuredData] = Field(
        default=None,
        description="结构化数据，用于表格/卡片渲染"
    )

    # 可选：分析结果（仅 response_type=structured 且涉及分析时填充）
    analysis: Optional[AnalysisResult] = Field(
        default=None,
        description="分析结果，包含结论和建议"
    )

    # 可选：代码块（仅 response_type=code 时填充）
    code_block: Optional[CodeBlock] = Field(
        default=None,
        description="代码块，包含代码和说明"
    )

    # 可选：多步推理过程（工具调用后整理推理链时填充）
    steps: list[StepResult] = Field(
        default_factory=list,
        description="多步推理过程"
    )

    # 可选：工具调用计划（Agent 决定调用工具前填充）
    tool_plan: Optional[ToolCallPlan] = Field(
        default=None,
        description="工具调用计划"
    )

    # 元数据
    sources: list[str] = Field(
        default_factory=list,
        description="信息来源（知识库检索、网页搜索等）"
    )

    confidence: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="整体回答置信度 0-1"
    )

    def to_display_dict(self) -> dict[str, Any]:
        """
        转换为前端可消费的字典，排除 None 字段。

        Returns:
            清洗后的字典，只包含非 None 的字段，枚举转为字符串值。
        """
        data = self.model_dump(exclude_none=True)
        # 枚举转字符串
        data["response_type"] = self.response_type.value
        data["intent"] = self.intent.value
        return data


# ── 辅助 Schema（用于 tool input/output 标注）──────────────────────────────

class QueryAnalysis(BaseModel):
    """用户查询的快速分析结果，用于预路由"""
    intent: IntentCategory = Field(description="用户意图")
    complexity: int = Field(default=1, ge=1, le=5, description="查询复杂度 1-5")
    keywords: list[str] = Field(default_factory=list, description="提取的关键词")
    needs_tools: bool = Field(default=False, description="是否需要调用工具")

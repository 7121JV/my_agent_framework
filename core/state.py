"""
AgentState —— LangGraph 图状态定义

设计原则：
  - messages 是唯一必填字段，其余均为 Optional，不强迫调用方传入
  - add_messages reducer：节点只需返回新增消息，图自动追加历史，无需手动合并
  - session_id / current_user 预留字段，接入 checkpointer 时自动用于会话隔离

字段说明：
  messages          核心对话历史，由 add_messages reducer 管理
  session_id        会话唯一标识（配合 MemorySaver checkpointer 使用）
  current_user      当前用户标识，用于权限控制、个性化回复等
  retrieved_context 当轮 RAG 检索结果，供 agent_node 注入 Prompt
  tool_outputs      工具调用中间结果，用于多步 reasoning 透传
  iteration_count   迭代计数器，防止 LLM 陷入工具调用死循环
  structured_output 结构化输出结果，由 parse_response_node 写入，供 API 层消费
"""
from __future__ import annotations

from typing import Annotated, Any, Optional

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict


class AgentState(TypedDict):
    """贯穿整个 LangGraph 状态图的共享状态对象。"""

    # ── 必填 ─────────────────────────────────────────────────────────────────
    # add_messages reducer：节点返回新消息列表，图自动 append 到历史
    messages: Annotated[list[BaseMessage], add_messages]

    # ── 可选业务字段（调用时按需传入，不传则默认 None / 空）────────────────────
    # 会话标识 —— 配合 MemorySaver 实现跨轮次记忆
    session_id: Optional[str]

    # 当前用户 —— 用于权限过滤、个性化 Prompt 等场景
    current_user: Optional[str]

    # 当前轮 RAG 检索结果 —— 由知识库节点写入，agent_node 读取并注入上下文
    retrieved_context: list[str]

    # 工具调用中间结果 —— 多步推理时在节点间透传原始输出
    tool_outputs: list[dict[str, Any]]

    # 迭代计数器 —— 防止 LLM 陷入工具调用死循环
    iteration_count: int

    # 结构化输出 —— 由 parse_response_node 解析 Agent 最终回复后写入
    # 包含 response_type / intent / content / structured_data / analysis 等字段
    # 值为 dict 或 None（解析失败时为 None，不影响正常文本回复）
    structured_output: Optional[dict[str, Any]]

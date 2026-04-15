"""
所有图节点函数定义

节点职责：
  - agent_node      调用 LLM，决策下一步行为（是否调用工具）
  - tool_node       执行工具调用（LangGraph 内置 ToolNode，自动处理并发）
  - should_continue 条件路由函数（纯逻辑，不调用模型）

设计原则：
  - 每个节点函数签名为 (state: AgentState) -> dict，只返回需要更新的字段
  - LLM 实例和 ToolNode 均采用「惰性 + 缓存」方式初始化，
    避免 import 阶段触发 LlamaIndex 索引加载
  - 路由函数独立命名为 should_continue（与 LangGraph 官方示例风格对齐），
    同时保留 router_node 别名，旧代码无需修改
"""
from __future__ import annotations

from functools import lru_cache

from langchain_core.messages import AIMessage, BaseMessage
from langgraph.prebuilt import ToolNode

from config.settings import get_settings
from core.state import AgentState
from tools import get_all_tools
from utils.llm_factory import get_llm
from utils.logger import get_logger

logger = get_logger(__name__)


# ── LLM（绑定工具，惰性缓存）─────────────────────────────────────────────────
@lru_cache(maxsize=1)
def _get_llm_with_tools():
    """
    首次调用时初始化并缓存：
      1. 通过 llm_factory 获取配置对应的 ChatModel
      2. 绑定所有注册工具（触发惰性工具注册）
    进程内只执行一次，线程安全（GIL 保护）。
    """
    settings = get_settings()
    llm = get_llm()
    tools = get_all_tools()
    logger.info(
        "初始化 LLM: model=%s, tools=%s",
        settings.llm_model,
        [t.name for t in tools],
    )
    return llm.bind_tools(tools) if tools else llm


# ── ToolNode（惰性缓存，带日志记录）─────────────────────────────────────────
@lru_cache(maxsize=1)
def _get_tool_node():
    """
    惰性构建 ToolNode。
    ToolNode 会在内部持有工具列表引用，须在工具注册完成后调用。
    """
    tools = get_all_tools()
    
    # 包装 ToolNode 以添加日志记录
    original_tool_node = ToolNode(tools)
    
    async def wrapped_tool_node(state: AgentState):
        last_message = state["messages"][-1]
        if hasattr(last_message, "tool_calls") and last_message.tool_calls:
            for tool_call in last_message.tool_calls:
                logger.info(
                    "工具调用: %s, 参数: %s",
                    tool_call.get("name"),
                    tool_call.get("args", {})
                )
        
        # 执行原始 ToolNode
        result = await original_tool_node.ainvoke(state)
        
        # 记录工具执行结果
        if "messages" in result:
            for msg in result["messages"]:
                if hasattr(msg, "tool_call_id") and msg.tool_call_id:
                    logger.info(
                        "工具执行结果: tool_call_id=%s, 内容长度=%d",
                        msg.tool_call_id,
                        len(msg.content) if isinstance(msg.content, str) else 0
                    )
        
        return result
    
    return wrapped_tool_node


# 模块级别可直接引用（graph.py add_node 使用）
def get_tool_node():
    return _get_tool_node()


# ── 节点：Agent ──────────────────────────────────────────────────────────────
def agent_node(state: AgentState) -> dict:
    """
    调用绑定了工具的 LLM。
    返回值只含新增的 AIMessage，由 add_messages reducer 自动追加到历史。

    LLM 返回两种情况：
      ① AIMessage(tool_calls=[...])  → should_continue 路由到 "tools"
      ② AIMessage(content="...")     → should_continue 路由到 "__end__"
    """
    messages: list[BaseMessage] = state["messages"]
    logger.debug("agent_node 调用，历史消息数: %d", len(messages))

    llm_with_tools = _get_llm_with_tools()
    response: AIMessage = llm_with_tools.invoke(messages)

    logger.debug(
        "LLM 响应 | tool_calls=%d | content_len=%d",
        len(response.tool_calls) if response.tool_calls else 0,
        len(response.content) if isinstance(response.content, str) else 0,
    )
    # 递增迭代计数器（每次经过 agent 节点 +1）
    new_count = state.get("iteration_count", 0) + 1
    return {"messages": [response], "iteration_count": new_count}


# ── 路由：条件边逻辑 ──────────────────────────────────────────────────────────
def should_continue(state: AgentState) -> str:
    """
    检查最新消息，决定图的下一步方向：
      - "tools"    → 最新消息含 tool_calls，需要执行工具
      - "__end__"  → 无工具调用，或达到最大迭代次数，直接响应用户

    此函数返回字符串，作为 add_conditional_edges 的路由键。
    """
    settings = get_settings()
    max_iter = settings.agent_max_iterations

    # 检查迭代次数，防止工具调用死循环
    iteration_count = state.get("iteration_count", 0)
    if iteration_count >= max_iter:
        logger.warning(
            "达到最大迭代次数 (%d)，强制结束以防止死循环", max_iter
        )
        return "__end__"

    last_message = state["messages"][-1]
    if isinstance(last_message, AIMessage) and last_message.tool_calls:
        logger.debug("路由 → tools（tool_calls=%d）", len(last_message.tool_calls))
        return "tools"
    logger.debug("路由 → __end__（无工具调用）")
    return "__end__"


# 向后兼容别名
router_node = should_continue

"""
LangGraph 状态图定义与编译

拓扑结构（ReAct Agent 模式 + 结构化输出）：
    START → agent → should_continue → tools → agent → ...
                                   ↘ parse_structured → END

两种获取方式：
  # 方式 A：模块级单例（CLI / 无状态场景）
  from core.graph import app
  result = app.invoke({"messages": [HumanMessage(content="你好")]})

  # 方式 B：get_agent_app_async()（推荐，支持 SQLite 持久化）
  app = await get_agent_app_async()
  result = await app.ainvoke(inputs, config=config)

会话记忆说明：
  - 默认使用 MemorySaver（进程内内存存储，重启后清空）
  - 配置 checkpoint_backend=sqlite 后使用 AsyncSqliteSaver，会话自动持久化到 SQLite
  - 通过 config["configurable"]["thread_id"] 区分不同会话
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from core.nodes import agent_node, get_tool_node, should_continue
from core.state import AgentState
from core.structured import parse_response_node, should_parse_structured
from utils.logger import get_logger

logger = get_logger(__name__)


@asynccontextmanager
async def get_sqlite_checkpointer(db_path=None):
    """
    异步上下文管理器：创建 SQLite checkpointer。

    用法：
        async with get_sqlite_checkpointer() as checkpointer:
            graph = builder.compile(checkpointer=checkpointer)

    退出上下文时自动关闭连接。
    """
    from config.settings import settings

    if db_path is None:
        db_path = settings.checkpoint_db_path
    db_path.parent.mkdir(parents=True, exist_ok=True)

    from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

    async with AsyncSqliteSaver.from_conn_string(str(db_path)) as checkpointer:
        logger.info("SQLite checkpointer 已连接（数据库: %s）", db_path)
        yield checkpointer


def create_agent_graph(
    enable_memory: bool = True,
    enable_structured: bool = True,
    checkpointer=None,
):
    """
    构造并编译 LangGraph 状态图。

    Args:
        enable_memory: True 时启用 checkpointer，支持多轮会话记忆。
        enable_structured: True 时在 Agent 推理后添加结构化输出解析节点。
        checkpointer: 自定义 checkpointer 实例。如果为 None 且 enable_memory=True，
                     使用 MemorySaver。

    Returns:
        编译完成的 CompiledGraph，可直接 .invoke / .stream。
    """
    builder = StateGraph(AgentState)

    # ── 注册节点 ──────────────────────────────────────────────────────────────
    builder.add_node("agent", agent_node)
    builder.add_node("tools", get_tool_node())

    if enable_structured:
        builder.add_node("parse_structured", parse_response_node)

    # ── 连接边 ────────────────────────────────────────────────────────────────
    builder.add_edge(START, "agent")

    if enable_structured:
        builder.add_conditional_edges(
            "agent",
            should_continue,
            {
                "tools": "tools",
                "__end__": "parse_structured",
            },
        )
        builder.add_edge("tools", "agent")
        builder.add_edge("parse_structured", END)
    else:
        builder.add_conditional_edges(
            "agent",
            should_continue,
            {
                "tools": "tools",
                "__end__": END,
            },
        )
        builder.add_edge("tools", "agent")

    # ── 编译 ──────────────────────────────────────────────────────────────────
    if checkpointer is not None:
        actual_checkpointer = checkpointer
    elif enable_memory:
        actual_checkpointer = MemorySaver()
    else:
        actual_checkpointer = None

    checkpointer_name = (
        "MemorySaver"
        if actual_checkpointer is None or isinstance(actual_checkpointer, MemorySaver)
        else "SqliteSaver"
    )

    compiled = builder.compile(checkpointer=actual_checkpointer)

    logger.info(
        "LangGraph 状态图编译完成（memory=%s, structured=%s）",
        checkpointer_name if enable_memory else "disabled",
        "enabled" if enable_structured else "disabled",
    )
    return compiled


# ── 单例管理 ──────────────────────────────────────────────────────────────────
_compiled_graph = None
_async_graph = None


def get_agent_app(enable_memory: bool = True, enable_structured: bool = True):
    """
    获取编译好的 Agent 图（同步版本，进程内单例）。

    同步版本使用 MemorySaver，适合 CLI 等场景。
    """
    global _compiled_graph
    if _compiled_graph is None:
        _compiled_graph = create_agent_graph(
            enable_memory=enable_memory,
            enable_structured=enable_structured,
        )
    return _compiled_graph


async def get_agent_app_async(enable_structured: bool = True):
    """
    获取编译好的 Agent 图（异步版本，支持 SQLite 持久化）。

    根据 settings.checkpoint_backend 配置：
    - memory: 使用 MemorySaver（与同步版本一致）
    - sqlite: 使用 AsyncSqliteSaver（会话持久化到 SQLite 文件）

    注意：SQLite 连接在进程生命周期内保持打开。
    适用场景：FastAPI 等 async 框架。
    """
    global _async_graph
    if _async_graph is not None:
        return _async_graph

    from config.settings import settings

    if settings.checkpoint_backend == "sqlite":
        # 使用 async context manager 获取 SQLite checkpointer
        # 用 __aenter__ 手动进入上下文（进程级生命周期）
        db_path = settings.checkpoint_db_path
        db_path.parent.mkdir(parents=True, exist_ok=True)

        from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

        cm = AsyncSqliteSaver.from_conn_string(str(db_path))
        checkpointer = await cm.__aenter__()
        logger.info("SQLite checkpointer 初始化完成（数据库: %s）", db_path)
    else:
        checkpointer = MemorySaver()

    _async_graph = create_agent_graph(
        enable_memory=True,
        enable_structured=enable_structured,
        checkpointer=checkpointer,
    )
    return _async_graph


# 模块级默认单例（无需参数的快速访问方式，启用 MemorySaver + 结构化输出）
app = get_agent_app()

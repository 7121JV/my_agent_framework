"""
本地命令行测试入口

特性：
  - 流式输出：通过 app.stream() 实时打印 Agent 思考过程
  - 多轮会话记忆：固定 thread_id，配合 MemorySaver 跨轮保留上下文
  - 单次调用模式：命令行参数直接传入问题，方便脚本调用

用法：
    # 交互式 REPL（多轮会话）
    python main.py

    # 单次提问
    python main.py "帮我计算 123 * 456"
"""
from __future__ import annotations

import sys
import uuid

from langchain_core.messages import HumanMessage

from config.langsmith import get_langsmith_config
from core.graph import get_agent_app
from utils.logger import get_logger

logger = get_logger(__name__)


def run_stream(user_input: str, thread_id: str) -> str:
    """
    流式调用 Agent，实时打印中间步骤，返回最终回复文本。

    Args:
        user_input: 用户输入
        thread_id:  会话 ID（相同 ID 共享对话历史）
    """
    agent_app = get_agent_app()
    inputs = {"messages": [HumanMessage(content=user_input)]}
    config = {"configurable": {"thread_id": thread_id}}
    # 注入 LangSmith 追踪配置（CLI 模式）
    config.update(get_langsmith_config(
        run_name="cli-repl",
        tags=["cli", "repl"],
        metadata={"source": "cli", "thread_id": thread_id},
    ))

    logger.info("[%s] 用户: %s", thread_id, user_input)

    final_reply = ""
    print("Agent: ", end="", flush=True)

    for chunk in agent_app.stream(inputs, config=config, stream_mode="updates"):
        for node_name, node_output in chunk.items():

            # ── agent 节点：打印 LLM 文本输出 ───────────────────────────────
            if node_name == "agent" and "messages" in node_output:
                last_msg = node_output["messages"][-1]
                content = getattr(last_msg, "content", "")
                if content:
                    print(content, end="", flush=True)
                    final_reply = content

            # ── tools 节点：显示正在调用哪个工具 ────────────────────────────
            elif node_name == "tools" and "messages" in node_output:
                for msg in node_output["messages"]:
                    tool_name = getattr(msg, "name", "unknown_tool")
                    logger.debug("工具调用完成: %s", tool_name)

    print()  # 换行
    return final_reply


def run_once(user_input: str) -> str:
    """无状态单次调用（不保留上下文，适合脚本场景）。"""
    thread_id = f"cli-once-{uuid.uuid4().hex[:8]}"
    return run_stream(user_input, thread_id)


def main() -> None:
    if len(sys.argv) > 1:
        # ── 单次调用模式 ─────────────────────────────────────────────────────
        user_input = " ".join(sys.argv[1:])
        run_once(user_input)
        return

    # ── 交互式 REPL 模式（多轮会话）────────────────────────────────────────
    # 固定 thread_id：整个 REPL 会话共享同一段对话历史
    thread_id = f"cli-{uuid.uuid4().hex[:8]}"
    print(f"Agent 已启动 (会话 ID: {thread_id})")
    print("   输入 'exit' 退出，输入 '/new' 开启新会话\n")

    while True:
        try:
            user_input = input("你: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见！")
            break

        if not user_input:
            continue

        if user_input.lower() in {"exit", "quit", "q"}:
            print("再见！")
            break

        if user_input.lower() == "/new":
            thread_id = f"cli-{uuid.uuid4().hex[:8]}"
            print(f"新会话已创建 (会话 ID: {thread_id})\n")
            continue

        run_stream(user_input, thread_id)
        print()


if __name__ == "__main__":
    main()

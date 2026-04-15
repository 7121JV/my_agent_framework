"""
LangSmith 追踪配置辅助模块

职责：
  - 提供 get_langsmith_config() 工厂函数，生成带 run_name / tags / metadata 的 config dict
  - 供 api.py、main.py 在 invoke / astream 时合并到 config 中
  - LangSmith 自动追踪的核心开关在 config/settings.py 的 _apply_langsmith_env() 中处理
    （通过 os.environ 注入 LANGCHAIN_TRACING_V2 等变量）

用法：
    from config.langsmith import get_langsmith_config

    config = {"configurable": {"thread_id": "session-001"}}
    langsmith_config = get_langsmith_config(run_name="api-chat", tags=["production"])
    config.update(langsmith_config)

    result = await app.ainvoke(inputs, config=config)
"""
from __future__ import annotations

import uuid
from typing import Any, Dict, List, Optional

from config.settings import settings
from utils.logger import get_logger

logger = get_logger(__name__)


def get_langsmith_config(
    *,
    run_name: Optional[str] = None,
    tags: Optional[List[str]] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    生成 LangSmith 追踪用的 config 片段。

    这个函数始终返回一个 dict，即使 LangSmith 未启用。
    原因：LangChain 在检测到 LANGCHAIN_TRACING_V2=true 时会自动读取
    config 中的 run_name / tags / metadata 来丰富追踪信息；
    未启用时这些字段会被忽略，无副作用。

    Args:
        run_name: 本次运行的名称（如 "api-chat"、"cli-repl"）。
                  未传时使用 langchain_project 或默认值。
        tags: 标签列表，用于在 LangSmith 面板中过滤和分组。
        metadata: 自定义元数据（如 user_id、source、session_id），
                  会直接展示在 LangSmith run 详情页。

    Returns:
        可直接 merge 到 LangGraph invoke/astream config 中的 dict。

    示例：
        >>> get_langsmith_config(run_name="api-chat", tags=["api"], metadata={"user_id": "admin"})
        {'run_name': 'api-chat', 'tags': ['my-agent-framework', 'api'], 'metadata': {'user_id': 'admin'}}
    """
    if not settings.langchain_tracing_v2:
        # 未启用追踪时返回空 dict，避免不必要的开销
        return {}

    # ── run_name ──────────────────────────────────────────────────────────────
    resolved_run_name = run_name or settings.langchain_project or "agent-run"

    # ── tags ──────────────────────────────────────────────────────────────────
    # 始终带上项目名和环境标签，方便在 LangSmith 中按项目/环境过滤
    base_tags = [settings.langchain_project, settings.environment]
    if tags:
        base_tags.extend(tags)
    # 去重
    final_tags = list(dict.fromkeys(base_tags))

    # ── metadata ──────────────────────────────────────────────────────────────
    base_metadata: Dict[str, Any] = {
        "llm_model": settings.llm_model,
        "environment": settings.environment,
    }
    if metadata:
        base_metadata.update(metadata)

    langsmith_config: Dict[str, Any] = {
        "run_name": resolved_run_name,
        "tags": final_tags,
        "metadata": base_metadata,
    }

    logger.debug(
        "LangSmith config 已生成: run_name=%s, tags=%s",
        resolved_run_name,
        final_tags,
    )
    return langsmith_config

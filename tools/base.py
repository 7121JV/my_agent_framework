"""
工具抽象基类

所有自定义工具继承 BaseTool（来自 langchain_core）并实现 _run 方法。
此文件提供统一的工厂函数注册点，方便后续扩展。
"""
from __future__ import annotations

from abc import abstractmethod
from langchain_core.tools import BaseTool as LCBaseTool


class AgentBaseTool(LCBaseTool):
    """
    框架内部工具基类，在 LangChain BaseTool 基础上添加：
      - 统一的错误处理钩子
      - 可选的使用次数统计（stub，按需实现）
    """

    # 子类必须设置
    name: str = ""
    description: str = ""

    @abstractmethod
    def _run(self, *args, **kwargs) -> str:  # type: ignore[override]
        """同步执行入口，必须由子类实现。"""
        ...

    async def _arun(self, *args, **kwargs) -> str:  # type: ignore[override]
        """异步执行入口，默认回退到同步版本；高并发场景可覆写。"""
        return self._run(*args, **kwargs)

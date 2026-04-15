"""
工具注册中心

设计模式：惰性注册（Lazy Registration）
  - AVAILABLE_TOOLS 列表在首次调用 get_all_tools() 时才初始化，
    避免模块导入阶段触发 LlamaIndex 索引加载（可能耗时数秒）。
  - register_tools() 内部做幂等保护，多次调用安全。

扩展方式（两种）：
  1. 传统方式：在 tools/custom/ 或 tools/knowledge/ 下实现新工具，在 register_tools() 中注册
  2. 插件方式：在 plugins/ 目录下创建新插件，插件系统会自动发现和加载

向后兼容：
  - ALL_TOOLS 作为别名保留，指向同一个列表，已有代码无需修改。
"""
from __future__ import annotations

from langchain_core.tools import BaseTool

from plugins import init_plugins, get_plugin_manager
from utils.logger import get_logger

logger = get_logger(__name__)

# 运行时工具列表（由 register_tools 填充）
AVAILABLE_TOOLS: list[BaseTool] = []


def register_tools() -> None:
    """
    初始化并注册所有工具。
    首次调用时执行，后续调用因幂等保护直接跳过。
    """
    global AVAILABLE_TOOLS

    # 幂等保护：已注册则跳过
    if AVAILABLE_TOOLS:
        logger.debug("工具已注册（%d 个），跳过重复初始化", len(AVAILABLE_TOOLS))
        return

    logger.info("开始注册工具...")

    # ── 1. 初始化插件系统 ────────────────────────────────────────────────────
    try:
        init_plugins()
        plugin_manager = get_plugin_manager()
        plugin_tools = plugin_manager.get_all_tools()
        AVAILABLE_TOOLS.extend(plugin_tools)
        logger.info("从插件系统加载工具: %s", [tool.name for tool in plugin_tools])
    except Exception as e:
        logger.warning("插件系统初始化失败: %s", e)

    # ── 2. 知识库查询工具 ────────────────────────────────────────────────────
    from tools.knowledge.query_tool import get_knowledge_base_tool  # noqa: PLC0415
    kb_tool = get_knowledge_base_tool()
    if kb_tool is not None:
        # 检查是否已通过插件系统注册
        if kb_tool.name not in [tool.name for tool in AVAILABLE_TOOLS]:
            AVAILABLE_TOOLS.append(kb_tool)
            logger.info("已注册知识库工具: %s", kb_tool.name)
    else:
        logger.info("知识库目录为空，跳过知识库工具注册")

    # ── 3. 计算器工具 ────────────────────────────────────────────────────────
    from tools.custom.example_tool import CalculatorTool           # noqa: PLC0415
    calculator_tool = CalculatorTool()
    # 检查是否已通过插件系统注册
    if calculator_tool.name not in [tool.name for tool in AVAILABLE_TOOLS]:
        AVAILABLE_TOOLS.append(calculator_tool)

    # ── 4. 网页搜索工具 ────────────────────────────────────────────────────────
    from tools.custom.web_search import WebSearchTool                  # noqa: PLC0415
    web_search_tool = WebSearchTool()
    # 检查是否已通过插件系统注册
    if web_search_tool.name not in [tool.name for tool in AVAILABLE_TOOLS]:
        AVAILABLE_TOOLS.append(web_search_tool)

    # ── 5. 代码安全执行工具 ────────────────────────────────────────────────────
    from tools.custom.code_executor import CodeExecutorTool             # noqa: PLC0415
    code_executor_tool = CodeExecutorTool()
    # 检查是否已通过插件系统注册
    if code_executor_tool.name not in [tool.name for tool in AVAILABLE_TOOLS]:
        AVAILABLE_TOOLS.append(code_executor_tool)

    logger.info("工具注册完成，共 %d 个: %s",
                len(AVAILABLE_TOOLS),
                [t.name for t in AVAILABLE_TOOLS])


def get_all_tools() -> list[BaseTool]:
    """
    获取所有已注册工具。
    若尚未注册，自动触发 register_tools()（惰性初始化入口）。

    用法：
        from tools import get_all_tools
        tools = get_all_tools()
    """
    if not AVAILABLE_TOOLS:
        register_tools()
    return AVAILABLE_TOOLS


# 向后兼容别名（core/nodes.py 等旧代码使用 ALL_TOOLS 的地方无需修改）
# 注意：这是同一个列表对象的引用，register_tools() 填充后这里也会更新
ALL_TOOLS = AVAILABLE_TOOLS

__all__ = ["AVAILABLE_TOOLS", "ALL_TOOLS", "register_tools", "get_all_tools"]

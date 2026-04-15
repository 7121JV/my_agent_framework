"""
网页搜索工具

使用 DuckDuckGo（免费、无需 API Key）提供网页搜索能力。
Agent 可通过此工具获取实时互联网信息。

设计决策：
  - 使用 duckduckgo-search 库，零配置即可使用
  - 返回摘要而非全文，控制 token 消耗
  - 搜索结果限制条数，兼顾信息量与响应速度
"""
from __future__ import annotations

from tools.base import AgentBaseTool


class WebSearchTool(AgentBaseTool):
    name: str = "web_search"
    description: str = (
        "搜索互联网获取实时信息。"
        "适用场景：查询新闻、天气、股价、时事热点、公开资料等实时或最新信息。"
        "不适用场景：数学计算、内部知识库已有答案的问题。"
        "输入应为简洁的搜索关键词，例如：'2024年诺贝尔物理学奖'、'北京今天天气'。"
    )

    max_results: int = 5  # 返回最大结果数

    def _run(self, query: str) -> str:  # type: ignore[override]
        """执行网页搜索，返回结果摘要。"""
        try:
            from duckduckgo_search import DDGS  # noqa: PLC0415
        except ImportError:
            return (
                "网页搜索工具不可用：缺少 duckduckgo-search 依赖。"
                "请执行 pip install duckduckgo-search 安装。"
            )

        try:
            results = []
            with DDGS() as ddgs:
                for r in ddgs.text(query, max_results=self.max_results):
                    results.append(f"- {r['title']}\n  {r['href']}\n  {r['body']}")

            if not results:
                return f"未找到与「{query}」相关的搜索结果。"

            return f"搜索「{query}」的结果：\n\n" + "\n\n".join(results)
        except Exception as e:
            return f"搜索出错：{e}"

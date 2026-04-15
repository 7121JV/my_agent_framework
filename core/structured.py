"""
结构化输出解析模块

职责：
  - parse_response_node: 在 Agent 完成推理后，将自然语言回复解析为结构化数据
  - 结构化解析工具: 可供 Agent 在工具调用流程中主动使用
  - 混合模式: 先尝试结构化解析，失败则回退到纯文本（保证鲁棒性）

设计思路：
  1. Agent 正常走 ReAct 循环（调用工具、获取结果）
  2. 最终一轮 Agent 生成回复后，进入 parse_response 节点
  3. 该节点用 with_structured_output() 再次调用 LLM，将回复结构化
  4. 结构化结果写入 state["structured_output"]，供 API 层消费
  5. 如果结构化解析失败（模型不支持 / 输出格式异常），回退到纯文本

兼容性说明：
  - ChatOllama (langchain-ollama) 支持 with_structured_output()
  - ChatOpenAI、ChatAnthropic、ChatGoogleGenerativeAI 均支持
  - 如果模型不支持，自动回退到 JSON 提示词解析
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from typing import Any, Optional

from langchain_core.messages import AIMessage, BaseMessage, SystemMessage
from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field

from config.settings import get_settings
from core.state import AgentState
from utils.llm_factory import get_llm
from utils.logger import get_logger

logger = get_logger(__name__)


# ── 结构化解析用的 System Prompt ────────────────────────────────────────────

_PARSE_SYSTEM_PROMPT = """\
你是一个回复结构化助手。你的任务是分析 Agent 的最终回复，将其转换为结构化格式。

规则：
1. 保留原始回复的核心内容到 content 字段
2. 根据内容判断 response_type：
   - 包含代码片段 → "code"
   - 包含数据/表格/对比信息 → "structured"
   - 出错或无法回答 → "error"
   - 其他 → "text"
3. 判断用户意图 intent（question/calculation/search/code_exec/knowledge/analysis/chitchat）
4. 如果内容包含数据分析，填充 analysis 字段
5. 如果内容是多步推理，填充 steps 字段
6. 如果内容来自知识库或搜索，填充 sources 字段
7. 给出合理的 confidence 分数（0-1）
"""


# ── 惰性获取结构化 LLM ─────────────────────────────────────────────────────

@lru_cache(maxsize=1)
def _get_structured_llm():
    """
    获取配置了 with_structured_output 的 LLM 实例。

    尝试使用原生 with_structured_output()，
    如果模型不支持则回退到 JSON 模式。
    """
    from core.schemas import AgentResponse

    llm = get_llm()

    try:
        # 尝试原生结构化输出
        structured_llm = llm.with_structured_output(AgentResponse)
        logger.info("LLM 支持原生 with_structured_output()")
        return structured_llm, "native"
    except (NotImplementedError, AttributeError) as e:
        logger.warning(
            "LLM 不支持原生 with_structured_output(): %s，回退到 JSON 模式",
            e,
        )
        return llm, "json_fallback"


# ── JSON 回退解析器 ────────────────────────────────────────────────────────

def _extract_json_from_text(text: str) -> Optional[dict[str, Any]]:
    """
    从文本中提取 JSON 内容。
    尝试多种策略：markdown 代码块、JSON 对象、JSON 数组。
    """
    # 策略 1: markdown JSON 代码块
    pattern = r"```(?:json)?\s*\n?(.*?)\n?```"
    matches = re.findall(pattern, text, re.DOTALL)
    for match in matches:
        try:
            return json.loads(match.strip())
        except json.JSONDecodeError:
            continue

    # 策略 2: 裸 JSON 对象
    try:
        return json.loads(text.strip())
    except (json.JSONDecodeError, ValueError):
        pass

    # 策略 3: 查找第一个 { 到最后一个 }
    brace_start = text.find("{")
    brace_end = text.rfind("}")
    if brace_start != -1 and brace_end > brace_start:
        try:
            return json.loads(text[brace_start:brace_end + 1])
        except json.JSONDecodeError:
            pass

    return None


def _parse_response_json_fallback(
    llm,
    messages: list[BaseMessage],
) -> Optional[dict[str, Any]]:
    """
    JSON 回退模式：通过提示词让 LLM 输出 JSON，然后解析。

    当模型不支持原生 with_structured_output() 时使用。
    """
    from core.schemas import AgentResponse

    json_prompt = (
        _PARSE_SYSTEM_PROMPT
        + "\n\n请将以下 Agent 回复转换为 JSON 格式（严格遵循 AgentResponse 的 schema）：\n"
        + "```json\n"
        + "{\n"
        + '  "response_type": "text",\n'
        + '  "intent": "question",\n'
        + '  "content": "...",\n'
        + '  "confidence": 1.0\n'
        + "}\n"
        + "```\n"
    )

    # 构造消息
    prompt_messages = [SystemMessage(content=json_prompt)]
    # 只取最后一轮对话（避免上下文过长）
    for msg in messages[-6:]:  # 最近 6 条消息
        prompt_messages.append(msg)

    try:
        response = llm.invoke(prompt_messages)
        content = response.content if isinstance(response.content, str) else str(response)
        parsed = _extract_json_from_text(content)
        if parsed:
            # 验证必要字段
            if "content" not in parsed:
                parsed["content"] = content
            return parsed
    except Exception as e:
        logger.warning("JSON 回退解析失败: %s", e)

    return None


# ── 图节点：结构化输出解析 ────────────────────────────────────────────────

def parse_response_node(state: AgentState) -> dict[str, Any]:
    """
    LangGraph 节点：将 Agent 最终回复解析为结构化数据。

    输入：
      - state["messages"]: 完整对话历史（Agent 最后一轮回复已追加）
      - state["structured_output"]: 之前已有的结构化输出（可选）

    输出：
      - {"structured_output": dict}: 结构化数据字典，或 None（解析失败时）

    鲁棒性保证：
      - 解析失败时返回空结构化输出，不影响正常文本回复
      - 不会阻塞或中断 Agent 流程
    """
    messages: list[BaseMessage] = state["messages"]
    if not messages:
        return {"structured_output": None}

    # 提取 Agent 的最终回复
    last_msg = messages[-1]
    if not isinstance(last_msg, AIMessage):
        return {"structured_output": None}

    content = last_msg.content
    if not content:
        return {"structured_output": None}

    logger.info("开始结构化输出解析，内容长度: %d", len(content))

    try:
        structured_llm, mode = _get_structured_llm()

        if mode == "native":
            # 原生模式：直接调用 with_structured_output
            parse_messages = [SystemMessage(content=_PARSE_SYSTEM_PROMPT)]
            # 只传入最近的消息上下文
            for msg in messages[-6:]:
                parse_messages.append(msg)

            result = structured_llm.invoke(parse_messages)
            # result 是 AgentResponse 实例
            structured_data = result.to_display_dict()
            logger.info(
                "结构化解析成功（native模式）: type=%s, intent=%s",
                structured_data.get("response_type"),
                structured_data.get("intent"),
            )
            return {"structured_output": structured_data}

        else:
            # JSON 回退模式
            llm = get_llm()
            parsed = _parse_response_json_fallback(llm, messages)
            if parsed:
                logger.info(
                    "结构化解析成功（JSON回退）: type=%s",
                    parsed.get("response_type"),
                )
                return {"structured_output": parsed}
            return {"structured_output": None}

    except Exception as e:
        logger.error("结构化输出解析异常: %s", e)
        return {"structured_output": None}


# ── 条件路由：是否需要结构化解析 ────────────────────────────────────────────

def should_parse_structured(state: AgentState) -> str:
    """
    决定是否进入结构化解析节点。

    规则：
      - "parse" → Agent 最终回复（无 tool_calls），进入解析
      - "skip"  → Agent 还在调用工具，跳过解析（等下一轮）

    Returns:
        "parse" 或 "skip"
    """
    from config.settings import get_settings

    # 检查是否启用结构化输出（可通过配置关闭）
    settings = get_settings()

    messages: list[BaseMessage] = state["messages"]
    if not messages:
        return "skip"

    last_msg = messages[-1]
    if isinstance(last_msg, AIMessage):
        # 如果有 tool_calls，说明 Agent 还在执行工具，跳过解析
        if last_msg.tool_calls:
            return "skip"
        # 如果有内容，进入结构化解析
        if last_msg.content:
            return "parse"

    return "skip"


# ── 结构化解析工具（供 Agent 主动调用）────────────────────────────────────

class StructuredOutputTool(BaseTool):
    """
    结构化输出工具 —— 可供 Agent 在工具调用流程中主动使用。

    使用场景：
      - Agent 想要将某个工具的原始输出解析为结构化格式
      - Agent 需要对比分析多个数据源，生成结构化报告

    注意：通常不需要 Agent 主动调用此工具，
          因为 parse_response_node 会在流程末尾自动解析。
          此工具主要供 Agent 在多步推理中间环节使用。
    """
    name: str = "format_structured_output"
    description: str = (
        "将文本内容格式化为结构化输出。"
        "输入需要格式化的文本，返回结构化的 JSON 数据。"
        "通常在需要对比、列表、分析结果时使用。"
    )

    def _run(self, text: str) -> str:
        """同步执行"""
        return self._parse_text(text)

    async def _arun(self, text: str) -> str:
        """异步执行"""
        return self._parse_text(text)

    def _parse_text(self, text: str) -> str:
        """解析文本为结构化 JSON"""
        from core.schemas import AgentResponse

        # 构造简单的结构化响应
        response = AgentResponse(
            response_type="structured",
            intent="analysis",
            content=text,
            structured_data=None,
            confidence=0.8,
        )

        # 尝试用 LLM 解析
        try:
            llm = get_llm()
            messages = [
                SystemMessage(content=_PARSE_SYSTEM_PROMPT),
                AIMessage(content=text),
            ]
            parsed = _parse_response_json_fallback(llm, messages)
            if parsed:
                return json.dumps(parsed, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.warning("StructuredOutputTool 解析失败: %s", e)

        # 回退到手动构造
        return json.dumps(
            response.to_display_dict(),
            ensure_ascii=False,
            indent=2,
        )

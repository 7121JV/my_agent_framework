"""
LLM 实例工厂

职责：
  - 根据配置（settings.llm_model）返回对应的 LangChain ChatModel 实例
  - 隔离 LLM 初始化细节，上层代码无需关心底层 SDK 差异
  - 支持一键切换模型提供商（OpenAI / Azure / Ollama / 其他）

扩展方法：
  在 _PROVIDER_MAP 中添加新的构造函数即可。
"""
from __future__ import annotations

from functools import lru_cache
from typing import Callable

from langchain_core.language_models import BaseChatModel

from config.settings import settings
from utils.logger import get_logger

logger = get_logger(__name__)


# ── 各提供商构造函数 ────────────────────────────────────────────────────────
def _build_openai() -> BaseChatModel:
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=settings.llm_model,
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
        openai_api_key=settings.openai_api_key,
        openai_api_base=settings.openai_api_base,
    )


def _build_siliconflow() -> BaseChatModel:
    """硅基流动（SiliconFlow）模型，兼容 OpenAI API 格式"""
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=settings.llm_model,
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
        openai_api_key=settings.siliconflow_api_key,
        openai_api_base=settings.siliconflow_api_base,
    )


def _build_ollama() -> BaseChatModel:
    """本地 Ollama 模型（无需 API Key）。"""
    from langchain_ollama import ChatOllama  # pip install langchain-ollama

    return ChatOllama(
        model=settings.llm_model,
        temperature=settings.llm_temperature,
        base_url=settings.ollama_base_url,  # 支持自定义 Ollama 地址
    )


def _build_azure_openai() -> BaseChatModel:
    from langchain_openai import AzureChatOpenAI

    return AzureChatOpenAI(
        azure_deployment=settings.llm_model,
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
    )


def _build_alibailian() -> BaseChatModel:
    """阿里云百炼模型，兼容 OpenAI API 格式"""
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=settings.alibailian_model,
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
        openai_api_key=settings.alibailian_api_key,
        openai_api_base=settings.alibailian_api_base,
    )


def _build_deepseek() -> BaseChatModel:
    """DeepSeek模型，兼容 OpenAI API 格式"""
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=settings.deepseek_model,
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
        openai_api_key=settings.deepseek_api_key,
        openai_api_base=settings.deepseek_api_base,
    )


def _build_anthropic() -> BaseChatModel:
    """Anthropic Claude模型"""
    from langchain_anthropic import ChatAnthropic

    return ChatAnthropic(
        model=settings.anthropic_model,
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
        api_key=settings.anthropic_api_key,
    )


def _build_google() -> BaseChatModel:
    """Google Gemini模型"""
    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(
        model=settings.google_model,
        temperature=settings.llm_temperature,
        max_output_tokens=settings.llm_max_tokens,
        google_api_key=settings.google_api_key,
    )


# ── 提供商路由表（key 为模型名前缀或关键字）────────────────────────────────
# 注意：字典中后定义的同名 key 会覆盖前面的，因此每个 key 只保留一个条目
_PROVIDER_MAP: dict[str, Callable[[], BaseChatModel]] = {
    # OpenAI
    "gpt":    _build_openai,
    "o1":     _build_openai,
    "o3":     _build_openai,
    # Azure OpenAI
    "azure":  _build_azure_openai,
    # Ollama 本地
    "ollama": _build_ollama,
    # 硅基流动支持的模型前缀（云端）
    "qwen":   _build_siliconflow,
    "yi":     _build_siliconflow,
    "llama":  _build_siliconflow,
    "internlm": _build_siliconflow,
    # 本地 Qwen 模型（特殊处理，优先级高于硅基流动）
    # 同时兼容冒号格式 "qwen3.5:9b" 和短横线格式 "qwen3.5-9b"
    "qwen3.5": _build_ollama,
    # 阿里云百炼
    "alibailian": _build_alibailian,
    "ark": _build_alibailian,
    # DeepSeek（专用配置，需要 DEEPSEEK_API_KEY）
    "deepseek": _build_deepseek,
    # Anthropic Claude
    "claude": _build_anthropic,
    "anthropic": _build_anthropic,
    # Google Gemini
    "gemini": _build_google,
    "google": _build_google,
}


@lru_cache(maxsize=1)
def get_llm() -> BaseChatModel:
    """
    返回配置对应的 LLM 实例（进程内缓存）。

    匹配规则：检查 settings.llm_model 是否以 _PROVIDER_MAP 中某个 key 开头，
    默认回退到 OpenAI。

    特殊处理：如果配置了 OLLAMA_FORCE_LOCAL=true，则强制使用本地 Ollama

    用法：
        from utils.llm_factory import get_llm
        llm = get_llm()
    """
    # 优先级 1：如果配置了 OLLAMA_FORCE_LOCAL，强制使用本地 Ollama
    # 无论是否配置了云服务 API Key，均走本地模型
    if settings.ollama_force_local:
        logger.info("强制使用本地 Ollama 模式，模型: %s", settings.llm_model)
        return _build_ollama()

    # 优先级 2：检查是否配置了特定的云服务 API Key（按优先级排列）
    # 只有 OLLAMA_FORCE_LOCAL=false 时才走此分支
    cloud_providers = [
        ("阿里云百炼",   settings.alibailian_api_key,   _build_alibailian, settings.alibailian_model),
        ("DeepSeek",     settings.deepseek_api_key,     _build_deepseek,   settings.deepseek_model),
        ("Anthropic",    settings.anthropic_api_key,    _build_anthropic,  settings.anthropic_model),
        ("Google Gemini", settings.google_api_key,      _build_google,     settings.google_model),
        ("Azure OpenAI", settings.azure_openai_api_key, _build_azure_openai, settings.llm_model),
        ("硅基流动",     settings.siliconflow_api_key,  _build_siliconflow, settings.llm_model),
        ("OpenAI",       settings.openai_api_key,       _build_openai,     settings.llm_model),
    ]
    for name, api_key, builder, model in cloud_providers:
        if api_key:
            logger.info("使用 %s 模型: %s", name, model)
            return builder()
    
    # 优先级 3：根据模型名前缀匹配
    model_name = settings.llm_model.lower()
    for prefix, builder in _PROVIDER_MAP.items():
        if model_name.startswith(prefix):
            logger.info("初始化 LLM: %s (匹配前缀 '%s')", settings.llm_model, prefix)
            return builder()

    logger.info("未匹配到已知提供商，默认使用 OpenAI: %s", settings.llm_model)
    return _build_openai()

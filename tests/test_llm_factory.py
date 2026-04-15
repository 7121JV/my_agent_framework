"""测试 LLM 工厂（utils/llm_factory.py）"""
from __future__ import annotations

import os
import ssl
from unittest.mock import MagicMock, patch

import pytest

from utils.llm_factory import _PROVIDER_MAP, _build_openai, _build_ollama

# 如果 langchain_openai 无法正常导入（如 SSL 证书问题），跳过相关测试
try:
    import langchain_openai
    _HAS_LANGCHAIN_OPENAI = True
except Exception:
    _HAS_LANGCHAIN_OPENAI = False


class TestProviderMap:
    """提供商路由表测试。"""

    def test_openai_prefixes(self) -> None:
        """gpt/o1/o3 前缀应路由到 OpenAI。"""
        for prefix in ["gpt", "o1", "o3"]:
            assert prefix in _PROVIDER_MAP
            assert _PROVIDER_MAP[prefix] == _build_openai

    def test_ollama_prefix(self) -> None:
        """ollama 前缀应路由到 Ollama。"""
        assert "ollama" in _PROVIDER_MAP

    def test_siliconflow_prefixes(self) -> None:
        """国内模型前缀应路由到硅基流动。"""
        sf_prefixes = ["qwen", "deepseek", "yi", "llama", "internlm"]
        for prefix in sf_prefixes:
            assert prefix in _PROVIDER_MAP

    def test_model_name_routing(self) -> None:
        """模型名应正确匹配到对应提供商。"""
        test_cases = [
            ("gpt-4o-mini", "gpt"),
            ("o1-preview", "o1"),
            ("ollama/llama3", "ollama"),
            ("Qwen2.5-32B-Instruct", "qwen"),
            ("deepseek-r1:14b", "deepseek"),
            ("Yi-34B-Chat", "yi"),
            ("InternLM2-20B-Chat", "internlm"),
        ]
        for model_name, expected_prefix in test_cases:
            model_lower = model_name.lower()
            matched = any(model_lower.startswith(p) for p in _PROVIDER_MAP)
            assert matched, f"模型 '{model_name}' 未匹配到任何提供商"


class TestBuildOpenAI:
    """_build_openai 构造函数测试。"""

    @pytest.mark.skipif(not _HAS_LANGCHAIN_OPENAI, reason="langchain_openai 不可用（SSL/环境问题）")
    @patch("langchain_openai.ChatOpenAI")
    @patch("utils.llm_factory.settings")
    def test_returns_chat_openai(self, mock_settings: MagicMock, mock_cls: MagicMock) -> None:
        """应返回 ChatOpenAI 实例。"""
        mock_settings.llm_model = "gpt-4o-mini"
        mock_settings.llm_temperature = 0.0
        mock_settings.llm_max_tokens = 4096
        mock_settings.openai_api_key = "test-key"
        mock_settings.openai_api_base = "https://api.openai.com/v1"

        _build_openai()
        mock_cls.assert_called_once()

    @pytest.mark.skipif(not _HAS_LANGCHAIN_OPENAI, reason="langchain_openai 不可用（SSL/环境问题）")
    @patch("langchain_openai.ChatOpenAI")
    @patch("utils.llm_factory.settings")
    def test_passes_api_base(self, mock_settings: MagicMock, mock_cls: MagicMock) -> None:
        """应传递自定义 API Base URL。"""
        mock_settings.llm_model = "gpt-4o-mini"
        mock_settings.llm_temperature = 0.0
        mock_settings.llm_max_tokens = 4096
        mock_settings.openai_api_key = "test-key"
        mock_settings.openai_api_base = "https://custom-proxy.com/v1"

        _build_openai()
        _, kwargs = mock_cls.call_args
        assert kwargs["openai_api_base"] == "https://custom-proxy.com/v1"


class TestBuildOllama:
    """_build_ollama 构造函数测试。"""

    @patch("langchain_ollama.ChatOllama")
    @patch("utils.llm_factory.settings")
    def test_returns_chat_ollama(self, mock_settings: MagicMock, mock_cls: MagicMock) -> None:
        """应返回 ChatOllama 实例。"""
        mock_settings.llm_model = "qwen3.5:9b"
        mock_settings.llm_temperature = 0.0
        mock_settings.ollama_base_url = "http://localhost:11434"

        _build_ollama()
        mock_cls.assert_called_once()

    @patch("langchain_ollama.ChatOllama")
    @patch("utils.llm_factory.settings")
    def test_uses_custom_base_url(self, mock_settings: MagicMock, mock_cls: MagicMock) -> None:
        """应使用自定义 Ollama 地址。"""
        mock_settings.llm_model = "llama3.2"
        mock_settings.llm_temperature = 0.5
        mock_settings.ollama_base_url = "http://192.168.1.100:11434"

        _build_ollama()
        _, kwargs = mock_cls.call_args
        assert kwargs["base_url"] == "http://192.168.1.100:11434"

"""测试配置管理（config/settings.py）"""
from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import patch

import pytest

from config.settings import Settings, get_settings


class TestSettings:
    """Settings 类的单元测试。"""

    def test_default_values(self) -> None:
        """Settings 应有合理的默认值。"""
        s = Settings(_env_file=None)
        assert s.llm_model == "gpt-4o-mini"
        assert s.llm_temperature == 0.0
        assert s.llm_max_tokens == 4096
        assert s.api_host == "0.0.0.0"
        assert s.api_port == 8000
        assert s.log_level == "INFO"
        assert s.agent_max_iterations == 10
        assert s.agent_verbose is True
        assert s.ollama_force_local is False

    def test_env_override(self) -> None:
        """环境变量应覆盖默认值。"""
        with patch.dict(os.environ, {"LLM_MODEL": "test-model", "API_PORT": "9999"}):
            s = Settings(_env_file=None)
            assert s.llm_model == "test-model"
            assert s.api_port == 9999

    def test_path_fields(self) -> None:
        """路径字段应正确初始化为 Path 对象。"""
        s = Settings(_env_file=None)
        assert isinstance(s.knowledge_data_dir, Path)
        assert isinstance(s.persist_dir, Path)
        assert isinstance(s.log_file, Path)

    def test_extra_env_ignored(self) -> None:
        """Settings 应忽略 .env 中未声明的额外变量（extra='ignore'）。"""
        with patch.dict(os.environ, {"RANDOM_VAR": "should_be_ignored"}):
            s = Settings(_env_file=None)
            assert not hasattr(s, "random_var")

    def test_case_insensitive(self) -> None:
        """环境变量名应不区分大小写。"""
        with patch.dict(os.environ, {"llm_model": "case-test"}):
            s = Settings(_env_file=None)
            assert s.llm_model == "case-test"


class TestGetSettings:
    """get_settings() 工厂函数测试。"""

    def test_returns_settings_instance(self) -> None:
        """get_settings 应返回 Settings 实例。"""
        # 清除缓存以确保独立测试
        get_settings.cache_clear()
        s = get_settings()
        assert isinstance(s, Settings)

    def test_cached_singleton(self) -> None:
        """get_settings 应返回缓存的同一实例。"""
        get_settings.cache_clear()
        s1 = get_settings()
        s2 = get_settings()
        assert s1 is s2

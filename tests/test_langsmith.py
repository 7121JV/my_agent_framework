"""
LangSmith 可观测性集成测试

覆盖范围：
  - Settings 中 LangSmith 字段默认值与自定义值
  - _apply_langsmith_env() 正确注入 os.environ
  - get_langsmith_config() 生成正确的 config dict
  - 未启用时 get_langsmith_config() 返回空 dict
  - tags 去重、metadata 合并、run_name 回退
"""
from __future__ import annotations

import os
import pytest
from unittest.mock import patch, MagicMock
from typing import Dict, Any


# ── 辅助函数 ──────────────────────────────────────────────────────────────────

def _clear_langsmith_env() -> list[str]:
    """清除所有 LangSmith 相关的环境变量，返回被清除的 key 列表。"""
    keys = [
        "LANGCHAIN_TRACING_V2",
        "LANGCHAIN_API_KEY",
        "LANGCHAIN_PROJECT",
        "LANGCHAIN_ENDPOINT",
    ]
    cleared = []
    for k in keys:
        if k in os.environ:
            del os.environ[k]
            cleared.append(k)
    return cleared


class TestLangSmithSettings:
    """测试 Settings 类中 LangSmith 配置字段。"""

    def test_default_langsmith_fields(self):
        """LangSmith 字段默认值：tracing 关闭，api_key 为空。"""
        from config.settings import Settings
        _clear_langsmith_env()
        s = Settings(_env_file=None)
        assert s.langchain_tracing_v2 is False
        assert s.langchain_api_key == ""
        assert s.langchain_project == "my-agent-framework"
        assert s.langchain_endpoint == "https://api.smith.langchain.com"

    def test_custom_langsmith_fields(self):
        """可通过构造参数设置 LangSmith 字段。"""
        from config.settings import Settings
        _clear_langsmith_env()
        s = Settings(
            _env_file=None,
            langchain_tracing_v2=True,
            langchain_api_key="lsv2_pt_test_key",
            langchain_project="test-project",
        )
        assert s.langchain_tracing_v2 is True
        assert s.langchain_api_key == "lsv2_pt_test_key"
        assert s.langchain_project == "test-project"

    def test_langsmith_env_injection_on_init(self):
        """Settings 初始化后，LangSmith 字段应同步到 os.environ。"""
        from config.settings import Settings
        _clear_langsmith_env()
        s = Settings(
            _env_file=None,
            langchain_tracing_v2=True,
            langchain_api_key="lsv2_pt_test_key",
            langchain_project="proj-test",
            langchain_endpoint="https://custom.endpoint.com",
        )
        assert os.environ.get("LANGCHAIN_TRACING_V2") == "true"
        assert os.environ.get("LANGCHAIN_API_KEY") == "lsv2_pt_test_key"
        assert os.environ.get("LANGCHAIN_PROJECT") == "proj-test"
        assert os.environ.get("LANGCHAIN_ENDPOINT") == "https://custom.endpoint.com"

    def test_langsmith_env_not_set_when_disabled(self):
        """tracing_v2=False 时，TRACING_V2 不应设为 'False'（避免误触发）。"""
        from config.settings import Settings
        _clear_langsmith_env()
        s = Settings(_env_file=None, langchain_tracing_v2=False)
        # False 是 falsy，不应被设置到环境变量
        assert os.environ.get("LANGCHAIN_TRACING_V2") is None

    def test_langsmith_api_key_not_set_when_empty(self):
        """空 api_key 不应覆盖已有环境变量。"""
        from config.settings import Settings
        _clear_langsmith_env()
        # 先设一个环境变量
        os.environ["LANGCHAIN_API_KEY"] = "existing_key"
        s = Settings(_env_file=None, langchain_api_key="")
        # 空字符串不应覆盖已有值
        assert os.environ.get("LANGCHAIN_API_KEY") == "existing_key"

    def test_langsmith_bool_string_from_env(self):
        """.env 文件中的 "true" 字符串应被正确解析为 bool True。"""
        from config.settings import Settings
        _clear_langsmith_env()
        s = Settings(
            _env_file=None,
            langchain_tracing_v2="true",  # pydantic-settings 会自动转换
        )
        assert s.langchain_tracing_v2 is True


class TestGetLangSmithConfig:
    """测试 get_langsmith_config() 工厂函数。"""

    def setup_method(self):
        """每个测试前清除环境变量。"""
        _clear_langsmith_env()

    @patch("config.langsmith.settings")
    def test_returns_empty_when_disabled(self, mock_settings):
        """LangSmith 未启用时返回空 dict。"""
        mock_settings.langchain_tracing_v2 = False
        from config.langsmith import get_langsmith_config
        result = get_langsmith_config()
        assert result == {}

    @patch("config.langsmith.settings")
    def test_returns_config_when_enabled(self, mock_settings):
        """LangSmith 启用时返回包含 run_name / tags / metadata 的 dict。"""
        mock_settings.langchain_tracing_v2 = True
        mock_settings.langchain_project = "test-proj"
        mock_settings.environment = "development"
        mock_settings.llm_model = "gpt-4o-mini"
        from config.langsmith import get_langsmith_config
        result = get_langsmith_config()
        assert "run_name" in result
        assert "tags" in result
        assert "metadata" in result
        assert result["run_name"] == "test-proj"
        assert "test-proj" in result["tags"]
        assert "development" in result["tags"]
        assert result["metadata"]["llm_model"] == "gpt-4o-mini"
        assert result["metadata"]["environment"] == "development"

    @patch("config.langsmith.settings")
    def test_custom_run_name(self, mock_settings):
        """自定义 run_name 应覆盖默认值。"""
        mock_settings.langchain_tracing_v2 = True
        mock_settings.langchain_project = "default-proj"
        mock_settings.environment = "production"
        mock_settings.llm_model = "qwen3.5:9b"
        from config.langsmith import get_langsmith_config
        result = get_langsmith_config(run_name="custom-run")
        assert result["run_name"] == "custom-run"

    @patch("config.langsmith.settings")
    def test_tags_deduplication(self, mock_settings):
        """tags 应自动去重。"""
        mock_settings.langchain_tracing_v2 = True
        mock_settings.langchain_project = "proj"
        mock_settings.environment = "dev"
        mock_settings.llm_model = "test"
        from config.langsmith import get_langsmith_config
        result = get_langsmith_config(tags=["proj", "api"])
        # "proj" 同时出现在 base_tags 和自定义 tags 中，应只出现一次
        assert result["tags"].count("proj") == 1
        assert "api" in result["tags"]

    @patch("config.langsmith.settings")
    def test_metadata_merge(self, mock_settings):
        """自定义 metadata 应与基础 metadata 合并。"""
        mock_settings.langchain_tracing_v2 = True
        mock_settings.langchain_project = "proj"
        mock_settings.environment = "dev"
        mock_settings.llm_model = "test"
        from config.langsmith import get_langsmith_config
        result = get_langsmith_config(metadata={"user_id": "admin", "source": "api"})
        assert result["metadata"]["user_id"] == "admin"
        assert result["metadata"]["source"] == "api"
        # 基础字段应保留
        assert "llm_model" in result["metadata"]
        assert "environment" in result["metadata"]

    @patch("config.langsmith.settings")
    def test_metadata_override_base(self, mock_settings):
        """自定义 metadata 的同名 key 应覆盖基础值。"""
        mock_settings.langchain_tracing_v2 = True
        mock_settings.langchain_project = "proj"
        mock_settings.environment = "dev"
        mock_settings.llm_model = "test"
        from config.langsmith import get_langsmith_config
        result = get_langsmith_config(metadata={"environment": "staging"})
        assert result["metadata"]["environment"] == "staging"

    @patch("config.langsmith.settings")
    def test_full_config_structure(self, mock_settings):
        """完整的 config 结构应符合 LangChain 规范。"""
        mock_settings.langchain_tracing_v2 = True
        mock_settings.langchain_project = "my-agent"
        mock_settings.environment = "production"
        mock_settings.llm_model = "gpt-4o"
        from config.langsmith import get_langsmith_config
        result = get_langsmith_config(
            run_name="api-chat",
            tags=["api", "production"],
            metadata={"user_id": "admin"},
        )
        # 验证结构
        assert isinstance(result, dict)
        assert isinstance(result["run_name"], str)
        assert isinstance(result["tags"], list)
        assert isinstance(result["metadata"], dict)
        # 验证不含 configurable（不应污染 LangGraph 的 config）
        assert "configurable" not in result


class TestLangSmithIntegration:
    """集成测试：验证 LangSmith 配置在实际图调用中的传播。"""

    def setup_method(self):
        _clear_langsmith_env()

    @patch("config.langsmith.settings")
    def test_config_merge_with_graph_config(self, mock_settings):
        """get_langsmith_config() 的输出应能安全 merge 到 LangGraph config 中。"""
        mock_settings.langchain_tracing_v2 = True
        mock_settings.langchain_project = "test"
        mock_settings.environment = "dev"
        mock_settings.llm_model = "test"
        from config.langsmith import get_langsmith_config

        graph_config = {"configurable": {"thread_id": "session-001"}}
        langsmith_config = get_langsmith_config(run_name="test-run")

        # 模拟实际使用：先设 graph config，再 merge langsmith
        graph_config.update(langsmith_config)

        # configurable 不应被覆盖
        assert graph_config["configurable"]["thread_id"] == "session-001"
        # langsmith 字段应正确注入
        assert graph_config["run_name"] == "test-run"
        assert "tags" in graph_config
        assert "metadata" in graph_config

    @patch("config.langsmith.settings")
    def test_config_merge_no_side_effects_when_disabled(self, mock_settings):
        """LangSmith 禁用时 merge 不应有任何副作用。"""
        mock_settings.langchain_tracing_v2 = False
        from config.langsmith import get_langsmith_config

        graph_config = {"configurable": {"thread_id": "session-001"}}
        langsmith_config = get_langsmith_config()
        graph_config.update(langsmith_config)

        # 应保持原样
        assert graph_config == {"configurable": {"thread_id": "session-001"}}

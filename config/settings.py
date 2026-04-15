"""
统一配置管理 —— 基于 pydantic-settings

设计决策：
  - Settings 类持有所有字段声明（类型安全、有默认值、可文档化）
  - get_settings() 通过 lru_cache 返回进程内单例，与 FastAPI 依赖注入模式兼容
  - 直接导出的 settings 对象供非 FastAPI 代码（如 CLI、LangGraph nodes）使用
  - 两种访问方式并存，无需在全项目统一用哪种
  - LangSmith 配置在 Settings 初始化时自动注入到 os.environ，
    确保 LangChain/LangGraph 全局能检测到追踪开关

用法：
  # 方式 A：普通模块直接导入（最常用）
  from config.settings import settings

  # 方式 B：FastAPI 依赖注入（推荐用于路由层，便于测试时覆盖）
  from config.settings import get_settings
  @app.get("/") async def handler(s: Settings = Depends(get_settings)): ...
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """全局配置类，字段名即环境变量名（不区分大小写）。"""

    model_config = SettingsConfigDict(
        # 固定到项目根目录下的 .env，无论从哪里启动都能正确加载
        env_file=Path(__file__).resolve().parents[1] / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",   # 允许 .env 中存在框架未声明的变量，方便本地扩展
    )

    # ── LLM ──────────────────────────────────────────────────────────────────
    openai_api_key: str = ""
    openai_api_base: str = "https://api.openai.com/v1"
    llm_model: str = "gpt-4o-mini"
    llm_temperature: float = 0.0
    llm_max_tokens: int = 4096
    
    # ── 硅基流动（SiliconFlow）配置 ─────────────────────────────────────────────
    siliconflow_api_key: str = ""
    siliconflow_api_base: str = "https://api.siliconflow.cn/v1"

    # ── 阿里云百炼配置 ──────────────────────────────────────────────────────────
    alibailian_api_key: str = ""
    alibailian_api_base: str = "https://ark.cn-beijing.volces.com/api/v3"
    alibailian_model: str = "ep-20240414141346-k58h6"

    # ── DeepSeek 配置 ───────────────────────────────────────────────────────────
    deepseek_api_key: str = ""
    deepseek_api_base: str = "https://api.deepseek.com/v1"
    deepseek_model: str = "deepseek-chat"

    # ── Anthropic Claude 配置 ─────────────────────────────────────────────────
    anthropic_api_key: str = ""
    anthropic_api_base: str = "https://api.anthropic.com/v1"
    anthropic_model: str = "claude-3-opus-20240229"

    # ── Google Gemini 配置 ────────────────────────────────────────────────────
    google_api_key: str = ""
    google_api_base: str = "https://generativelanguage.googleapis.com/v1"
    google_model: str = "gemini-1.5-pro"

    # ── Azure OpenAI 配置 ─────────────────────────────────────────────────────
    azure_openai_api_key: str = ""
    azure_openai_api_base: str = ""
    azure_openai_deployment_name: str = ""
    azure_openai_api_version: str = "2024-02-01"

    # ── Ollama（本地模型）配置 ──────────────────────────────────────────────────
    ollama_base_url: str = "http://localhost:11434"  # Ollama 默认地址
    ollama_force_local: bool = False  # 是否强制使用本地 Ollama（忽略模型前缀匹配）

    # ── Embedding ─────────────────────────────────────────────────────────────
    # embed_provider: "ollama" 使用本地 Ollama 模型（推荐）
    #                 "openai" 使用 OpenAI 兼容 API（含硅基流动）
    embed_provider: Literal["ollama", "openai"] = "ollama"
    embed_model: str = "bge-m3"          # Ollama: bge-m3 | OpenAI: text-embedding-3-small

    # ── LlamaIndex 知识库 ──────────────────────────────────────────────────────
    # 统一使用 knowledge_data_dir / persist_dir 与用户示例代码对齐，
    # 同时保留 Path 类型方便路径拼接
    knowledge_data_dir: Path = Path("data/documents")  # 原始文档目录
    persist_dir: Path = Path("storage")                # 索引持久化目录
    chunk_size: int = 512
    chunk_overlap: int = 50
    retrieval_top_k: int = 5

    # ── Agent 行为 ─────────────────────────────────────────────────────────────
    agent_max_iterations: int = 10
    agent_verbose: bool = True

    # ── 日志 ──────────────────────────────────────────────────────────────────
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    log_file: Path = Path("logs/agent.log")

    # ── FastAPI 服务 ───────────────────────────────────────────────────────────
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_reload: bool = False

    # ── 认证 ──────────────────────────────────────────────────────────────────
    # 注意：以下默认值仅用于开发测试，生产环境务必在 .env 中配置强密码和随机密钥
    super_admin_phone: str = "admin"
    super_admin_password: str = ""                  # 必须在 .env 中配置
    super_admin_password_hash: str = ""              # bcrypt 哈希值，优先使用；为空时自动从明文密码生成
    auth_jwt_secret_key: str = ""                    # 必须在 .env 中配置（至少32位随机字符串）
    auth_jwt_algorithm: str = "HS256"
    auth_jwt_access_token_expire_minutes: int = 30

    # ── 数据库 ──────────────────────────────────────────────────────────────────
    vector_database: str = "postgres"
    vector_user: str = "postgres"
    vector_password: str = "postgres"
    vector_host: str = "localhost"
    vector_port: int = 5432
    vector_table_name: str = "knowledge_vectors"

    # ── LangSmith 可观测性 ────────────────────────────────────────────────────
    # LangSmith 是 LangChain 官方的追踪平台，用于调试、评估和监控 LLM 应用。
    # 设置 langchain_tracing_v2=true 并提供 langchain_api_key 即可启用。
    # 免费注册：https://smith.langchain.com
    langchain_tracing_v2: bool = False           # 是否启用 LangSmith 追踪
    langchain_api_key: str = ""                   # LangSmith API Key（lsv2_pt_...）
    langchain_project: str = "my-agent-framework" # LangSmith 项目名（用于分组）
    langchain_endpoint: str = "https://api.smith.langchain.com"  # LangSmith 服务端点（一般无需修改）

    # ── 会话持久化 ─────────────────────────────────────────────────────────────
    # checkpoint_backend: "memory" 使用内存存储（重启清空，无需依赖）
    #                     "sqlite" 使用 SQLite 持久化（重启保留，推荐生产环境）
    checkpoint_backend: Literal["memory", "sqlite"] = "memory"
    checkpoint_db_path: Path = Path("data/sessions.db")  # SQLite 数据库路径

    # ── 环境 ──────────────────────────────────────────────────────────────────
    environment: Literal["development", "production"] = "development"
    debug: bool = False

    def model_post_init(self, __context: object) -> None:
        """
        Pydantic v2 后置初始化钩子。

        在 Settings 实例化完成后，将 LangSmith 相关配置注入到 os.environ。
        这是因为 pydantic-settings 的 extra="ignore" 不会把 .env 中的
        LANGCHAIN_TRACING_V2 等变量传播到 os.environ，而 LangChain 底层
        依赖 os.environ 来检测追踪开关。
        """
        self._apply_langsmith_env()

    def _apply_langsmith_env(self) -> None:
        """
        将 LangSmith 配置同步到 os.environ。

        LangChain/LangGraph 在运行时通过 os.getenv("LANGCHAIN_TRACING_V2")
        判断是否启用追踪，所以必须在 Settings 初始化时确保环境变量已就位。

        注意：
          - bool 类型字段（如 langchain_tracing_v2）仅在 True 时注入，
            避免 False 被转成 "False" 字符串导致 LangChain 误判为启用。
          - str 类型字段仅在非空时注入，避免覆盖已有的环境变量。
        """
        _LANGCHAIN_BOOL_FIELDS = {
            "langchain_tracing_v2": "LANGCHAIN_TRACING_V2",
        }
        _LANGCHAIN_STR_FIELDS = {
            "langchain_api_key": "LANGCHAIN_API_KEY",
            "langchain_project": "LANGCHAIN_PROJECT",
            "langchain_endpoint": "LANGCHAIN_ENDPOINT",
        }

        # bool 字段：仅 True 时注入
        for field_name, env_key in _LANGCHAIN_BOOL_FIELDS.items():
            field_val = getattr(self, field_name, False)
            if field_val is True:
                os.environ[env_key] = "true"

        # str 字段：仅非空时注入
        for field_name, env_key in _LANGCHAIN_STR_FIELDS.items():
            field_val = getattr(self, field_name, "")
            if field_val:
                os.environ[env_key] = str(field_val)

        # 兜底：如果 .env 直接写了 LANGCHAIN_* 变量（绕过 pydantic 字段），
        # 且 pydantic 字段为空/False，确保已有环境变量不被清除
        for env_key in list(_LANGCHAIN_BOOL_FIELDS.values()) + list(_LANGCHAIN_STR_FIELDS.values()):
            if env_key in os.environ:
                pass  # 已在环境中，无需额外处理


# ── 两种获取方式 ───────────────────────────────────────────────────────────────

@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """
    带缓存的工厂函数。

    优点：
      1. 与 FastAPI Depends(get_settings) 完美配合
      2. 测试时可用 app.dependency_overrides[get_settings] = lambda: mock_settings 覆盖
      3. lru_cache 保证进程内只实例化一次（与直接使用 settings 对象效果相同）
    """
    return Settings()


# 模块级别直接可用的单例 —— 非 FastAPI 代码的首选用法
# 实现上复用 get_settings() 缓存，两者指向同一个对象
settings: Settings = get_settings()

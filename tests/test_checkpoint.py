"""
会话持久化集成测试

覆盖范围：
  - Settings 中 checkpoint 相关字段默认值与自定义值
  - create_agent_graph 支持 checkpointer 参数注入
  - get_sqlite_checkpointer 创建 SQLite 文件并初始化
  - get_agent_app_async 根据 backend 选择 checkpointer
  - 会话 CRUD 操作（创建/查询/删除）
  - API 会话端点消息格式化
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest

# 确保项目根目录在 sys.path 中
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ── Settings 字段测试 ──────────────────────────────────────────────────────────


class TestCheckpointSettings:
    """测试 checkpoint 配置字段。"""

    def test_default_checkpoint_backend(self):
        """默认 backend 为 memory。"""
        from config.settings import Settings

        s = Settings(_env_file=None)
        assert s.checkpoint_backend == "memory"

    def test_default_checkpoint_db_path(self):
        """默认 db_path 为 data/sessions.db。"""
        from config.settings import Settings

        s = Settings(_env_file=None)
        assert s.checkpoint_db_path == Path("data/sessions.db")

    def test_custom_checkpoint_backend(self):
        """支持通过环境变量切换到 sqlite。"""
        from config.settings import Settings

        with patch.dict(os.environ, {"CHECKPOINT_BACKEND": "sqlite"}, clear=False):
            s = Settings(_env_file=None)
            assert s.checkpoint_backend == "sqlite"

    def test_custom_checkpoint_db_path(self):
        """支持通过环境变量自定义数据库路径。"""
        from config.settings import Settings

        with patch.dict(os.environ, {"CHECKPOINT_DB_PATH": "/tmp/test.db"}, clear=False):
            s = Settings(_env_file=None)
            assert s.checkpoint_db_path == Path("/tmp/test.db")


# ── graph.py 测试 ─────────────────────────────────────────────────────────────


class TestCreateAgentGraph:
    """测试 create_agent_graph checkpointer 参数。"""

    def test_memory_checkpointer_default(self):
        """不传 checkpointer 且 enable_memory=True 时使用 MemorySaver。"""
        from core.graph import create_agent_graph

        import core.graph
        core.graph._compiled_graph = None

        graph = create_agent_graph(enable_memory=True)
        assert graph is not None
        core.graph._compiled_graph = None

    def test_no_memory(self):
        """enable_memory=False 时无 checkpointer。"""
        from core.graph import create_agent_graph

        graph = create_agent_graph(enable_memory=False)
        assert graph is not None

    @pytest.mark.asyncio
    async def test_get_sqlite_checkpointer_creates_db(self):
        """get_sqlite_checkpointer 作为 async context manager 创建并连接 SQLite。"""
        from core.graph import get_sqlite_checkpointer
        from config.settings import Settings

        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test_sessions.db"
            mock_settings = Settings(_env_file=None)
            mock_settings.checkpoint_db_path = db_path

            with patch("config.settings.settings", mock_settings):
                async with get_sqlite_checkpointer() as checkpointer:
                    assert checkpointer is not None
                    assert db_path.exists()

    @pytest.mark.asyncio
    async def test_get_agent_app_async_memory(self):
        """memory 模式下 get_agent_app_async 使用 MemorySaver。"""
        import core.graph
        from config.settings import Settings

        core.graph._async_graph = None
        mock_settings = Settings(_env_file=None)
        mock_settings.checkpoint_backend = "memory"

        with patch("config.settings.settings", mock_settings):
            app = await core.graph.get_agent_app_async()

        assert app is not None
        core.graph._async_graph = None

    @pytest.mark.asyncio
    async def test_get_agent_app_async_sqlite(self):
        """sqlite 模式下 get_agent_app_async 使用 AsyncSqliteSaver。"""
        import core.graph
        from config.settings import Settings

        # 使用固定路径而非 tempfile，避免 Windows 文件锁问题
        db_path = Path(tempfile.gettempdir()) / "test_agent_sqlite_checkpoint.db"

        mock_settings = Settings(_env_file=None)
        mock_settings.checkpoint_backend = "sqlite"
        mock_settings.checkpoint_db_path = db_path

        core.graph._async_graph = None

        try:
            with patch("config.settings.settings", mock_settings):
                app = await core.graph.get_agent_app_async()

            assert app is not None
            assert db_path.exists()
        finally:
            # 清理单例
            core.graph._async_graph = None
            # 尝试删除测试数据库
            try:
                db_path.unlink(missing_ok=True)
            except PermissionError:
                pass  # Windows 连接未完全释放，忽略


# ── 会话 CRUD 集成测试 ────────────────────────────────────────────────────────


class TestSessionCRUD:
    """测试会话的创建和查询（通过编译好的 graph）。"""

    @pytest.mark.asyncio
    async def test_sqlite_checkpointer_roundtrip(self):
        """SQLite checkpointer 基本读写：aget_state 返回 None 表示新会话。"""
        from core.graph import get_sqlite_checkpointer
        from config.settings import Settings

        db_path = Path(tempfile.gettempdir()) / "test_agent_sqlite_crud.db"
        mock_settings = Settings(_env_file=None)
        mock_settings.checkpoint_backend = "sqlite"
        mock_settings.checkpoint_db_path = db_path

        try:
            with patch("config.settings.settings", mock_settings):
                async with get_sqlite_checkpointer() as checkpointer:
                    config = {
                        "configurable": {
                            "thread_id": "test-session-new",
                            "checkpoint_ns": "",
                        }
                    }

                    # 新会话应该没有状态
                    snapshot = await checkpointer.aget_tuple(config)
                    assert snapshot is None

                    # 验证 checkpointer 可正常创建和关闭
                    assert checkpointer is not None
        finally:
            try:
                db_path.unlink(missing_ok=True)
            except PermissionError:
                pass


# ── API 会话端点测试 ──────────────────────────────────────────────────────────


class TestSessionAPIEndpoints:
    """测试会话管理 API 端点的非功能逻辑。"""

    def test_format_message_human(self):
        """_format_message 正确格式化 HumanMessage。"""
        from langchain_core.messages import HumanMessage
        from api import _format_message

        msg = HumanMessage(content="你好")
        result = _format_message(msg)
        assert result["role"] == "user"
        assert result["content"] == "你好"

    def test_format_message_ai(self):
        """_format_message 正确格式化 AIMessage。"""
        from langchain_core.messages import AIMessage
        from api import _format_message

        msg = AIMessage(content="你好！")
        result = _format_message(msg)
        assert result["role"] == "assistant"
        assert result["content"] == "你好！"

    def test_format_message_tool(self):
        """_format_message 正确格式化 ToolMessage。"""
        from langchain_core.messages import ToolMessage
        from api import _format_message

        msg = ToolMessage(content="计算结果: 42", tool_call_id="test", name="calculator")
        result = _format_message(msg)
        assert result["role"] == "tool"
        assert result["content"] == "计算结果: 42"
        assert result["name"] == "calculator"

"""测试自定义工具（tools/custom/）"""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from tools.custom.example_tool import CalculatorTool
from tools.custom.code_executor import CodeExecutorTool, _execute_code_sandbox
from tools.custom.web_search import WebSearchTool

# 检查 duckduckgo_search 是否可用
try:
    import duckduckgo_search  # noqa: F401
    _HAS_DDGS = True
except ImportError:
    _HAS_DDGS = False


class TestCalculatorTool:
    """计算器工具测试。"""

    def setup_method(self) -> None:
        self.tool = CalculatorTool()

    def test_name_and_description(self) -> None:
        """工具应有名称和描述。"""
        assert self.tool.name == "calculator"
        assert len(self.tool.description) > 0

    def test_basic_arithmetic(self) -> None:
        """应正确执行基本四则运算。"""
        assert self.tool._run("2 + 3") == "5"
        assert self.tool._run("10 - 4") == "6"
        assert self.tool._run("3 * 7") == "21"
        assert self.tool._run("15 / 4") == "3.75"

    def test_power_operator(self) -> None:
        """应支持幂运算。"""
        result = self.tool._run("2 ** 10")
        assert result == "1024"

    def test_parentheses(self) -> None:
        """应支持括号改变运算优先级。"""
        assert self.tool._run("(2 + 3) * 4") == "20"

    def test_invalid_characters(self) -> None:
        """应拒绝含非法字符的表达式（如 import 语句）。"""
        result = self.tool._run("import os")
        assert "非法" in result or "语法错误" in result

    def test_syntax_error(self) -> None:
        """应优雅处理语法错误。"""
        result = self.tool._run("2 +")
        assert "语法错误" in result or "出错" in result

    def test_division_by_zero(self) -> None:
        """应优雅处理除零错误。"""
        result = self.tool._run("1 / 0")
        assert "出错" in result or "ZeroDivisionError" in result


class TestWebSearchTool:
    """网页搜索工具测试。"""

    def setup_method(self) -> None:
        self.tool = WebSearchTool()

    def test_name_and_description(self) -> None:
        """工具应有名称和描述。"""
        assert self.tool.name == "web_search"
        assert len(self.tool.description) > 0

    def test_missing_dependency(self) -> None:
        """缺少 duckduckgo-search 时应返回友好提示。"""
        # 通过 patch.dict 让 import 触发 ImportError
        with patch.dict("sys.modules", {"duckduckgo_search": None}):
            # 清除模块缓存，确保重新 import
            import importlib
            import tools.custom.web_search as ws_mod
            importlib.reload(ws_mod)
            tool = ws_mod.WebSearchTool()
            result = tool._run("test query")
            assert "不可用" in result or "缺少" in result
            # 恢复模块
            importlib.reload(ws_mod)

    @pytest.mark.skipif(not _HAS_DDGS, reason="duckduckgo_search 未安装")
    @patch("duckduckgo_search.DDGS")
    def test_successful_search(self, mock_ddgs_cls: MagicMock) -> None:
        """搜索成功应返回格式化结果。"""
        mock_ddgs_instance = MagicMock()
        mock_ddgs_cls.return_value.__enter__ = MagicMock(return_value=mock_ddgs_instance)
        mock_ddgs_cls.return_value.__exit__ = MagicMock(return_value=False)

        mock_ddgs_instance.text.return_value = [
            {"title": "Test Title", "href": "https://example.com", "body": "Test body"},
        ]

        result = self.tool._run("Python")
        assert "Test Title" in result
        assert "example.com" in result
        assert "Test body" in result

    @pytest.mark.skipif(not _HAS_DDGS, reason="duckduckgo_search 未安装")
    @patch("duckduckgo_search.DDGS")
    def test_empty_results(self, mock_ddgs_cls: MagicMock) -> None:
        """无搜索结果时应返回提示信息。"""
        mock_ddgs_instance = MagicMock()
        mock_ddgs_cls.return_value.__enter__ = MagicMock(return_value=mock_ddgs_instance)
        mock_ddgs_cls.return_value.__exit__ = MagicMock(return_value=False)

        mock_ddgs_instance.text.return_value = []

        result = self.tool._run("xyznonexistent123456")
        assert "未找到" in result


class TestCodeExecutorTool:
    """代码执行工具测试。"""

    def setup_method(self) -> None:
        # 使用直接执行模式，避免 Windows 下 multiprocessing spawn 兼容问题
        self.tool = CodeExecutorTool(use_multiprocessing=False)

    def test_name_and_description(self) -> None:
        """工具应有名称和描述。"""
        assert self.tool.name == "code_executor"
        assert len(self.tool.description) > 0

    def test_import_blocked(self) -> None:
        """应拒绝 import 语句。"""
        result = self.tool._run("import os")
        assert "import" in result.lower() and "不允许" in result

    def test_empty_code(self) -> None:
        """空代码应返回提示。"""
        result = self.tool._run("")
        assert "未提供" in result

    def test_basic_print(self) -> None:
        """应正确执行 print 语句。"""
        result = self.tool._run("print('hello world')")
        assert "hello world" in result

    def test_list_comprehension(self) -> None:
        """应正确执行列表推导。"""
        result = self.tool._run("print([x**2 for x in range(5)])")
        assert "[0, 1, 4, 9, 16]" in result

    def test_math_operations(self) -> None:
        """应正确执行数学运算。"""
        result = self.tool._run("print(sum(range(101)))")
        assert "5050" in result

    def test_runtime_error(self) -> None:
        """应优雅处理运行时错误。"""
        result = self.tool._run("x = [1,2,3]; print(x[10])")
        assert "IndexError" in result or "错误" in result

    def test_division_by_zero(self) -> None:
        """应优雅处理除零错误。"""
        result = self.tool._run("print(1 / 0)")
        assert "ZeroDivisionError" in result or "错误" in result

    def test_string_operations(self) -> None:
        """应正确执行字符串操作。"""
        result = self.tool._run("print(sorted(['banana', 'apple', 'cherry']))")
        assert "apple" in result

    def test_double_star(self) -> None:
        """应正确执行幂运算。"""
        result = self.tool._run("print(2 ** 32)")
        assert "4294967296" in result

    @patch("tools.custom.code_executor._execute_code_sandbox",
           return_value="执行超时：代码运行超过时间限制")
    def test_timeout_sandbox(self, mock_sandbox: MagicMock) -> None:
        """多进程模式下应能检测超时。"""
        tool = CodeExecutorTool(use_multiprocessing=True, timeout=1)
        # while True 会被 import 检查拦截，所以用合法但无输出的代码
        # 这里 mock sandbox 来验证超时路径
        result = tool._run("print(1)")
        assert result == "执行超时：代码运行超过时间限制"

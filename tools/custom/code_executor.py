"""
代码安全执行工具

在受限沙箱中执行 Python 代码片段，返回 stdout 输出。
适用于需要精确计算、数据处理、字符串操作等场景。

安全措施：
  - 禁止导入模块（无 import 语句）
  - 限制执行超时（默认 5 秒）
  - 白名单内置函数，禁止文件 I/O 和网络操作
  - 捕获所有异常，返回错误信息而非崩溃
"""
from __future__ import annotations

import io
import sys
import textwrap
from typing import Any

from tools.base import AgentBaseTool

# 允许使用的内置函数和常量白名单
_SAFE_BUILTINS: dict[str, Any] = {
    "abs": abs, "all": all, "any": any, "bin": bin, "bool": bool,
    "chr": chr, "complex": complex, "dict": dict, "divmod": divmod,
    "enumerate": enumerate, "filter": filter, "float": float,
    "format": format, "frozenset": frozenset, "hash": hash,
    "hex": hex, "int": int, "isinstance": isinstance,
    "issubclass": issubclass, "iter": iter, "len": len,
    "list": list, "map": map, "max": max, "min": min,
    "next": next, "oct": oct, "ord": ord, "pow": pow,
    "print": print, "range": range, "repr": repr, "reversed": reversed,
    "round": round, "set": set, "slice": slice, "sorted": sorted,
    "str": str, "sum": sum, "tuple": tuple, "zip": zip,
    "True": True, "False": False, "None": None,
    "ValueError": ValueError, "TypeError": TypeError,
    "ZeroDivisionError": ZeroDivisionError,
    "IndexError": IndexError, "KeyError": KeyError,
    "ArithmeticError": ArithmeticError,
    "StopIteration": StopIteration,
    "RuntimeError": RuntimeError,
    "AttributeError": AttributeError,
}


def _execute_code_direct(code: str) -> str:
    """
    在当前进程中安全执行代码（用于简单场景和测试）。

    相比 multiprocessing 版本，此函数不会启动新进程，
    因此无法终止无限循环，但避免了 Windows 下的 spawn 兼容问题。
    """
    old_stdout = sys.stdout
    captured = io.StringIO()
    sys.stdout = captured

    try:
        exec(code, {"__builtins__": _SAFE_BUILTINS})
        output = captured.getvalue()
        return output if output else "(无输出)"
    except Exception as e:
        return f"执行错误：{e}"
    finally:
        sys.stdout = old_stdout


def _execute_code_sandbox(code: str, timeout: int) -> str:
    """
    在独立进程中执行代码，通过 multiprocessing 隔离。

    使用 multiprocessing 而非 threading，确保超时后能真正终止执行。
    """
    import multiprocessing  # noqa: C0415（延迟导入避免 Windows spawn 问题）

    def _worker(result_queue: multiprocessing.Queue) -> None:
        result_queue.put(("success", _execute_code_direct(code)))

    queue: multiprocessing.Queue = multiprocessing.Queue()
    process = multiprocessing.Process(target=_worker, args=(queue,))
    process.start()
    process.join(timeout=timeout)

    if process.is_alive():
        process.terminate()
        process.join(timeout=1)
        return "执行超时：代码运行超过时间限制"

    if not queue.empty():
        status, output = queue.get_nowait()
        if status == "error":
            return f"执行错误：{output}"
        return output

    return "执行异常：进程未返回结果"


class CodeExecutorTool(AgentBaseTool):
    name: str = "code_executor"
    description: str = (
        "在安全沙箱中执行 Python 代码，返回运行结果。"
        "适用场景：需要精确数值计算、数据分析、字符串处理、算法验证等。"
        "不适用场景：需要 import 外部库、文件读写、网络请求的操作。"
        "支持内置函数（print, len, range, sorted, sum 等）和基础数据类型。"
        "输入应为合法的 Python 代码片段，例如：'print([x**2 for x in range(10)])'。"
    )

    timeout: int = 5  # 执行超时（秒）
    use_multiprocessing: bool = True  # 是否使用多进程隔离（生产环境 True，测试环境可设为 False）

    def _run(self, code: str) -> str:  # type: ignore[override]
        """安全执行 Python 代码片段。"""
        # 安全检查：禁止 import、exec、eval、compile、open 等危险操作
        _BLOCKED_KEYWORDS = [
            "import", "exec(", "eval(", "compile(", "open(",
            "__import__", "__builtins__", "globals(", "locals(",
        ]
        code_lower = code.lower()
        for kw in _BLOCKED_KEYWORDS:
            if kw.lower() in code_lower:
                return f"安全限制：不允许使用 {kw}"

        # 代码缩进修正
        code = textwrap.dedent(code).strip()

        if not code:
            return "未提供代码。"

        if self.use_multiprocessing:
            return _execute_code_sandbox(code, self.timeout)

        return _execute_code_direct(code)

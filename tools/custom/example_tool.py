"""
示例自定义工具：简单计算器

展示如何基于 AgentBaseTool 快速创建一个新工具，
复制此文件并修改即可添加新能力。

安全设计：
  - 使用 ast 模块解析表达式，拒绝函数调用和复杂语法
  - 仅允许数值字面量与算术/比较运算符，无 eval/exec 风险
"""
from __future__ import annotations

import ast
import operator

from tools.base import AgentBaseTool

# 支持的运算符映射
_BINARY_OPS: dict[type, object] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS: dict[type, object] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _safe_eval(node: ast.AST) -> float:
    """递归计算 AST 节点，仅允许数值字面量和算术运算。"""
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)

    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPS:
        left = _safe_eval(node.left)
        right = _safe_eval(node.right)
        return _BINARY_OPS[type(node.op)](left, right)

    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        operand = _safe_eval(node.operand)
        return _UNARY_OPS[type(node.op)](operand)

    raise ValueError(f"不支持的表达式元素: {ast.dump(node)}")


class CalculatorTool(AgentBaseTool):
    name: str = "calculator"
    description: str = (
        "执行基本数学运算。"
        "输入格式为合法的 Python 数学表达式，例如：'2 + 3 * 4'、'(10 / 2) ** 2'。"
        "仅在需要精确数值计算时调用，不要用于文字问题。"
    )

    def _run(self, expression: str) -> str:  # type: ignore[override]
        """使用 ast 模块安全地计算数学表达式。"""
        try:
            tree = ast.parse(expression.strip(), mode="eval")
            result = _safe_eval(tree.body)
            # 整数结果不带小数点
            if result == int(result):
                return str(int(result))
            return str(result)
        except SyntaxError:
            return f"表达式语法错误：{expression}"
        except ValueError as e:
            return f"非法表达式（{e}）：{expression}"
        except Exception as e:
            return f"计算出错：{e}"

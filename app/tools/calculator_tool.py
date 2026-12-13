import ast
import math
import operator

from langchain_core.tools import tool


MAX_EXPRESSION_LENGTH = 256
MAX_AST_NODES = 64
MAX_AST_DEPTH = 16
MAX_POWER_EXPONENT = 100
MAX_INTEGER_BITS = 1024
MAX_FLOAT_MAGNITUDE = 1e100

_BINARY_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPERATORS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _validate_number(value: int | float) -> int | float:
    if isinstance(value, int) and value.bit_length() > MAX_INTEGER_BITS:
        raise ValueError("The calculation result is too large.")
    if isinstance(value, float) and (
        not math.isfinite(value) or abs(value) > MAX_FLOAT_MAGNITUDE
    ):
        raise ValueError("The calculation result is out of range.")
    return value


def _evaluate_node(node: ast.AST, depth: int = 0) -> int | float:
    if depth > MAX_AST_DEPTH:
        raise ValueError("The calculation is too complex.")

    if isinstance(node, ast.Expression):
        return _evaluate_node(node.body, depth + 1)

    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return _validate_number(node.value)

    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPERATORS:
        operand = _evaluate_node(node.operand, depth + 1)
        return _validate_number(_UNARY_OPERATORS[type(node.op)](operand))

    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPERATORS:
        left = _evaluate_node(node.left, depth + 1)
        right = _evaluate_node(node.right, depth + 1)
        if isinstance(node.op, ast.Pow) and abs(right) > MAX_POWER_EXPONENT:
            raise ValueError("The exponent is too large.")
        return _validate_number(
            _BINARY_OPERATORS[type(node.op)](left, right)
        )

    raise ValueError(
        "Only numeric literals and basic arithmetic operators are allowed."
    )


@tool("calculator")
def calculator(expression: str) -> str:
    """Calculate a basic arithmetic expression without executing Python code."""
    if not expression.strip() or len(expression) > MAX_EXPRESSION_LENGTH:
        raise ValueError("Provide a non-empty expression of at most 256 characters.")

    try:
        syntax_tree = ast.parse(expression, mode="eval")
    except SyntaxError:
        raise ValueError("The expression is not valid arithmetic.") from None

    if sum(1 for _ in ast.walk(syntax_tree)) > MAX_AST_NODES:
        raise ValueError("The calculation is too complex.")

    try:
        result = _evaluate_node(syntax_tree)
    except ZeroDivisionError:
        raise ValueError("Division by zero is not allowed.") from None
    except OverflowError:
        raise ValueError("The calculation result is out of range.") from None

    if isinstance(result, float) and result.is_integer():
        result = int(result)
    return str(result)


@tool
def calculate_percentage(
    amount: float,
    percentage: float
) -> float:
    """Calculate a percentage of an amount."""

    return amount * percentage / 100
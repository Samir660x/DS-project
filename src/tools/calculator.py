import ast
import math
import operator
from src.tools import Tool

_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}

_FUNCTIONS = {
    "sqrt": math.sqrt,
    "abs": abs,
    "round": round,
}


class CalculatorTool(Tool):
    name = "calculator"
    description = "Evaluates an arithmetic expression and returns the numeric result."
    inputs = {
        "expression": {
            "type": "string",
            "description": "Mathematical expression (e.g. '(45 * 18) + (2**8 - 134) / 4')",
        }
    }
    output_type = "string"

    def forward(self, expression: str = "", **kwargs) -> str:
        expr = expression or kwargs.get("expr") or ""
        if not expr:
            return "Error: empty expression provided"
        # Support caret symbol for exponentiation
        normalized_expr = expr.replace("^", "**")
        try:
            tree = ast.parse(normalized_expr, mode="eval")
            result = self._eval_node(tree.body)
            if isinstance(result, float) and result.is_integer():
                return str(int(result))
            return str(round(result, 6) if isinstance(result, float) else result)
        except Exception as error:
            return f"Error: {error}"

    def _eval_node(self, node: ast.AST):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value

        if isinstance(node, ast.BinOp):
            op_type = type(node.op)
            if op_type not in _OPERATORS:
                raise ValueError(f"Unsupported binary operator: {op_type.__name__}")
            left_val = self._eval_node(node.left)
            right_val = self._eval_node(node.right)
            return _OPERATORS[op_type](left_val, right_val)

        if isinstance(node, ast.UnaryOp):
            op_type = type(node.op)
            if op_type not in _OPERATORS:
                raise ValueError(f"Unsupported unary operator: {op_type.__name__}")
            operand_val = self._eval_node(node.operand)
            return _OPERATORS[op_type](operand_val)

        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in _FUNCTIONS:
                raise ValueError(f"Unsupported function call in expression: {ast.dump(node.func)}")
            func = _FUNCTIONS[node.func.id]
            args = [self._eval_node(arg) for arg in node.args]
            return func(*args)

        raise ValueError(f"Unsupported syntax tree element: {type(node).__name__}")


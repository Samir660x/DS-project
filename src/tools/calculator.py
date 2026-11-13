import ast
import operator
from src.tools import Tool

# Allowed arithmetic operators
SAFE_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.USub: operator.neg,
}


class CalculatorTool(Tool):
    name = "calculator"
    description = "Evaluates a mathematical expression and returns the numeric result."
    inputs = {
        "expression": {
            "type": "string",
            "description": "Mathematical expression (e.g. '45 * 2 + 10')",
        }
    }
    output_type = "string"

    def forward(self, expression: str) -> str:
        try:
            result = self._safe_eval(expression)
            return str(result)
        except Exception as error:
            return f"Error: {error}"

    def _safe_eval(self, expression: str):
        tree = ast.parse(expression, mode="eval")
        return self._eval_node(tree.body)

    def _eval_node(self, node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp):
            operator_fn = SAFE_OPERATORS.get(type(node.op))
            if operator_fn is None:
                raise ValueError(f"Unsupported operator: {type(node.op).__name__}")
            return operator_fn(self._eval_node(node.left), self._eval_node(node.right))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -self._eval_node(node.operand)
        raise ValueError(f"Unsupported syntax: {type(node).__name__}")


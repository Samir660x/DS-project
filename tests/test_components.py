import unittest
from unittest.mock import MagicMock
from src.tools import ToolRegistry
from src.tools.calculator import CalculatorTool
from src.tools.wikipedia_search import WikipediaSearchTool
from src.logger import Step, StepLogger
from react_agent import (
    ParseError,
    ParsedStep,
    ReActAgent,
    parse_step,
    _parse_json_object,
)
from evaluate import check_accuracy, check_numeric_match, check_factual_match
from llm import GenerationResult


class FakeLLM:
    """Simulates an LLM playing back predetermined script responses."""

    def __init__(self, responses: list[str]):
        self._responses = list(responses)
        self.call_count = 0

    def chat(self, messages: list[dict], **kwargs) -> GenerationResult:
        if self.call_count >= len(self._responses):
            text = "Thought: No more responses.\nFinal Answer: DEFAULT"
        else:
            text = self._responses[self.call_count]
        self.call_count += 1
        return GenerationResult(text=text, elapsed=0.05, new_tokens=15)


class TestCalculatorTool(unittest.TestCase):
    def setUp(self):
        self.calculator = CalculatorTool()

    def test_basic_arithmetic(self):
        self.assertEqual(self.calculator(expression="347 * 29 + 158"), "10221")
        self.assertEqual(self.calculator(expression="(1250 - 435) / 5"), "163")
        self.assertEqual(self.calculator(expression="15 * 84 - 360 / 6"), "1200")

    def test_powers_and_functions(self):
        self.assertEqual(self.calculator(expression="2**10"), "1024")
        self.assertEqual(self.calculator(expression="2^8"), "256")
        self.assertEqual(self.calculator(expression="sqrt(144) + abs(-10)"), "22")
        self.assertEqual(self.calculator(expression="round(10 / 3, 2)"), "3.33")

    def test_safety_sandbox(self):
        res1 = self.calculator(expression="__import__('os').system('ls')")
        self.assertTrue(res1.startswith("Error:"))
        res2 = self.calculator(expression="eval('2 + 2')")
        self.assertTrue(res2.startswith("Error:"))
        res3 = self.calculator(expression="open('/etc/passwd').read()")
        self.assertTrue(res3.startswith("Error:"))

    def test_zero_division(self):
        res = self.calculator(expression="10 / 0")
        self.assertTrue(res.startswith("Error:"))


class TestToolRegistry(unittest.TestCase):
    def test_register_and_lookup(self):
        registry = ToolRegistry()
        calc = CalculatorTool()
        registry.register(calc, alias="calc")
        self.assertIn("calculator", registry)
        self.assertIn("calc", registry)
        self.assertEqual(registry.get("calculator"), calc)
        self.assertEqual(registry.get("calc"), calc)
        self.assertIn("calculator", registry.list_descriptions())


class TestReActParser(unittest.TestCase):
    def test_parse_action_json(self):
        text = (
            "Thought: I need to calculate this expression.\n"
            "Action: calculator\n"
            'Action Input: {"expression": "45 * 18"}'
        )
        step = parse_step(text)
        self.assertEqual(step.action, "calculator")
        self.assertEqual(step.action_input, {"expression": "45 * 18"})
        self.assertIn("calculate", step.thought)
        self.assertIsNone(step.final_answer)

    def test_parse_action_with_trailing_observation_stop(self):
        text = (
            "Thought: Computing difference.\n"
            "Action: calculator\n"
            'Action Input: {"expression": "1945 - 1789"}\n'
            "Observation:"
        )
        step = parse_step(text)
        self.assertEqual(step.action, "calculator")
        self.assertEqual(step.action_input, {"expression": "1945 - 1789"})
        self.assertIsNone(step.final_answer)

    def test_parse_final_answer(self):
        text = "Thought: I now have the final result.\nFinal Answer: 840.5"
        step = parse_step(text)
        self.assertEqual(step.final_answer, "840.5")
        self.assertIsNone(step.action)

    def test_parse_order_precedence(self):
        text = (
            "Thought: Evaluating step.\n"
            "Action: calculator\n"
            'Action Input: {"expression": "10+5"}\n'
            "Final Answer: 15"
        )
        step = parse_step(text)
        self.assertEqual(step.action, "calculator")
        self.assertIsNone(step.final_answer)

    def test_parse_error_on_invalid_text(self):
        text = "Just a rambling sentence without Thought or Action tags."
        with self.assertRaises(ParseError):
            parse_step(text)

    def test_parse_json_object_fallbacks(self):
        self.assertEqual(_parse_json_object('{"query": "Paris"}'), {"query": "Paris"})
        self.assertEqual(_parse_json_object("{query: Paris}"), {"query": "Paris"})
        self.assertEqual(_parse_json_object("45 * 18"), {"expression": "45 * 18"})


class TestReActAgentWithFakeLLM(unittest.TestCase):
    def test_immediate_answer(self):
        fake_llm = FakeLLM([
            "Thought: I already know this directly.\nFinal Answer: Canberra"
        ])
        registry = ToolRegistry()
        agent = ReActAgent(llm=fake_llm, tool_registry=registry, max_steps=5)

        result = agent.run("What is the capital of Australia?")
        self.assertEqual(result["answer"], "Canberra")
        self.assertEqual(result["steps"], 1)
        self.assertEqual(result["tool_calls"], 0)

    def test_tool_call_cycle(self):
        fake_llm = FakeLLM([
            'Thought: I will compute the sum.\nAction: calculator\nAction Input: {"expression": "120 + 80"}',
            "Thought: The calculation yielded 200.\nFinal Answer: 200",
        ])
        registry = ToolRegistry()
        registry.register(CalculatorTool())
        agent = ReActAgent(llm=fake_llm, tool_registry=registry, max_steps=5)

        result = agent.run("What is 120 + 80?")
        self.assertEqual(result["answer"], "200")
        self.assertEqual(result["steps"], 2)
        self.assertEqual(result["tool_calls"], 1)

    def test_format_error_recovery(self):
        fake_llm = FakeLLM([
            "Malformed text without Action or Final Answer format",
            "Thought: Correcting format now.\nFinal Answer: 42",
        ])
        registry = ToolRegistry()
        agent = ReActAgent(llm=fake_llm, tool_registry=registry, max_steps=5)

        result = agent.run("What is the answer to life?")
        self.assertEqual(result["answer"], "42")
        self.assertEqual(result["steps"], 2)

    def test_max_steps_limit(self):
        fake_llm = FakeLLM([
            'Thought: Loop.\nAction: calculator\nAction Input: {"expression": "1+1"}'
        ] * 4)
        registry = ToolRegistry()
        registry.register(CalculatorTool())
        agent = ReActAgent(llm=fake_llm, tool_registry=registry, max_steps=2)

        result = agent.run("Infinite calculation")
        self.assertEqual(result["answer"], "MAX_STEPS_REACHED")
        self.assertEqual(result["steps"], 2)


class TestEvaluationMetrics(unittest.TestCase):
    def test_numeric_matching(self):
        self.assertTrue(check_numeric_match("The result is 840.50 exactly.", "840.5"))
        self.assertTrue(check_numeric_match("355", "355"))
        self.assertTrue(check_numeric_match("Total is 9800.00 euros", "9800"))
        self.assertFalse(check_numeric_match("Result is 850.0", "840.5"))

    def test_factual_matching(self):
        self.assertTrue(check_factual_match("Alexander Fleming discovered penicillin", "Alexander Fleming"))
        self.assertTrue(check_factual_match("The capital is Canberra.", "Canberra"))
        self.assertTrue(check_factual_match("Located in The Hague, Netherlands.", "The Hague"))
        self.assertFalse(check_factual_match("Capital is Sydney", "Canberra"))

    def test_accuracy_router(self):
        self.assertTrue(check_accuracy("Result: 24%", "24", "economic"))
        self.assertTrue(check_accuracy("It is Canberra", "Canberra", "geography_politics"))


if __name__ == "__main__":
    unittest.main()


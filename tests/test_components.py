import unittest
from unittest.mock import MagicMock
from src.tools.calculator import CalculatorTool
from src.tools.wikipedia_search import WikipediaSearchTool
from src.tools import ToolRegistry
from src.agent import ReActAgent
from src.logger import StepLogger, Step
from src.model import LLMResponse


class TestCalculatorTool(unittest.TestCase):
    def setUp(self):
        self.calculator = CalculatorTool()

    def test_arithmetic(self):
        self.assertEqual(self.calculator(expression="347 * 29 + 158"), "10221")
        self.assertEqual(self.calculator(expression="(1250 - 435) / 5"), "163.0")
        self.assertEqual(self.calculator(expression="2 ** 10"), "1024")
        self.assertEqual(self.calculator(expression="10 % 3"), "1")
        self.assertEqual(self.calculator(expression="-5 + 20"), "15")

    def test_safety(self):
        result = self.calculator(expression="__import__('os').system('ls')")
        self.assertTrue(result.startswith("Error:"))


class TestToolRegistry(unittest.TestCase):
    def test_registration(self):
        registry = ToolRegistry()
        calc = CalculatorTool()
        registry.register(calc)
        self.assertIn("calculator", registry)
        self.assertIsNotNone(registry.get("calculator"))
        self.assertIn("calculator", registry.list_descriptions())


class TestStepLogger(unittest.TestCase):
    def test_logging(self):
        logger = StepLogger()
        step = Step(step_number=1, thought="Thinking", action="calculator", observation="42")
        logger.log(step)
        self.assertEqual(logger.get_total_steps(), 1)
        self.assertEqual(logger.get_tool_calls_count(), 1)


class TestReActAgentMocked(unittest.TestCase):
    def test_agent_single_step_answer(self):
        mock_llm = MagicMock()
        mock_llm.generate.return_value = LLMResponse(
            content="Thought: I know the answer directly.\nAnswer: 42",
            input_tokens=10,
            output_tokens=5,
        )
        registry = ToolRegistry()
        registry.register(CalculatorTool())
        agent = ReActAgent(llm=mock_llm, tool_registry=registry, max_steps=5)

        result = agent.run("What is 42?")
        self.assertEqual(result["answer"], "42")
        self.assertEqual(result["steps"], 1)
        self.assertEqual(result["tool_calls"], 0)

    def test_agent_tool_call_cycle(self):
        mock_llm = MagicMock()
        mock_llm.generate.side_effect = [
            LLMResponse(
                content='Thought: I need to calculate this.\nAction: calculator(expression="2 + 2")',
                input_tokens=10,
                output_tokens=10,
            ),
            LLMResponse(
                content="Thought: The calculation is 4.\nAnswer: 4",
                input_tokens=25,
                output_tokens=10,
            ),
        ]
        registry = ToolRegistry()
        registry.register(CalculatorTool())
        agent = ReActAgent(llm=mock_llm, tool_registry=registry, max_steps=5)

        result = agent.run("What is 2 + 2?")
        self.assertEqual(result["answer"], "4")
        self.assertEqual(result["steps"], 2)
        self.assertEqual(result["tool_calls"], 1)

    def test_max_steps_reached(self):
        mock_llm = MagicMock()
        mock_llm.generate.return_value = LLMResponse(
            content='Thought: Keep looping.\nAction: calculator(expression="1 + 1")',
            input_tokens=10,
            output_tokens=10,
        )
        registry = ToolRegistry()
        registry.register(CalculatorTool())
        agent = ReActAgent(llm=mock_llm, tool_registry=registry, max_steps=2)

        result = agent.run("Loop forever")
        self.assertEqual(result["answer"], "MAX_STEPS_REACHED")
        self.assertEqual(result["steps"], 2)


if __name__ == "__main__":
    unittest.main()


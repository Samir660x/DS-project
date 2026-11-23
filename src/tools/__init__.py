from abc import ABC, abstractmethod


class Tool(ABC):
    name: str = ""
    description: str = ""
    inputs: dict = {}
    output_type: str = "string"

    @abstractmethod
    def forward(self, **kwargs) -> str:
        pass

    def __call__(self, **kwargs) -> str:
        return self.forward(**kwargs)

    def to_prompt_description(self) -> str:
        params = ", ".join(
            f"{key}: {meta.get('type', 'string')} - {meta.get('description', '')}"
            for key, meta in self.inputs.items()
        )
        return f"- {self.name}({params}): {self.description}"


class ToolRegistry:
    def __init__(self):
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool, alias: str | None = None) -> None:
        self._tools[tool.name] = tool
        if alias:
            self._tools[alias] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def list_descriptions(self) -> str:
        unique_tools = {}
        for tool in self._tools.values():
            unique_tools[tool.name] = tool
        return "\n".join(tool.to_prompt_description() for tool in unique_tools.values())

    def __contains__(self, name: str) -> bool:
        return name in self._tools


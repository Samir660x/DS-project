import os
import requests
from dataclasses import dataclass


@dataclass
class LLMResponse:
    content: str
    input_tokens: int
    output_tokens: int


class LLMClient:
    def __init__(
        self,
        model_id: str = "Qwen/Qwen2.5-7B-Instruct",
        api_url: str = "https://router.huggingface.co/v1/chat/completions",
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ):
        self.model_id = model_id
        self.api_url = api_url
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.token = os.environ.get("HF_TOKEN", "")
        if not self.token:
            raise ValueError("HF_TOKEN environment variable is not set.")

    def generate(self, messages: list[dict]) -> LLMResponse:
        headers = {
            "Authorization": f"Bearer {self.token}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model_id,
            "messages": messages,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
        }
        response = requests.post(self.api_url, headers=headers, json=payload, timeout=120)
        response.raise_for_status()
        data = response.json()
        choice = data["choices"][0]
        usage = data.get("usage", {})
        return LLMResponse(
            content=choice["message"]["content"],
            input_tokens=usage.get("prompt_tokens", 0),
            output_tokens=usage.get("completion_tokens", 0),
        )


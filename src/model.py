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
        model_id: str | None = None,
        api_url: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ):
        self.api_url = api_url or os.environ.get(
            "LLM_API_URL", "https://router.huggingface.co/v1/chat/completions"
        )
        self.model_id = model_id or os.environ.get("LLM_MODEL", "Qwen/Qwen2.5-7B-Instruct")
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.token = (
            os.environ.get("LLM_API_KEY")
            or os.environ.get("HF_TOKEN")
            or os.environ.get("GROQ_API_KEY")
            or ""
        )
        if not self.token:
            raise ValueError("No API key provided. Set LLM_API_KEY or HF_TOKEN in .env.")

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
        if response.status_code != 200:
            raise RuntimeError(f"LLM API Error ({response.status_code}): {response.text}")
        data = response.json()
        choice = data["choices"][0]
        usage = data.get("usage", {})
        return LLMResponse(
            content=choice["message"]["content"],
            input_tokens=usage.get("prompt_tokens", 0),
            output_tokens=usage.get("completion_tokens", 0),
        )


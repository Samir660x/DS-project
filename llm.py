import time
from dataclasses import dataclass
from config import DEFAULT_MODEL, MAX_NEW_TOKENS, TEMPERATURE


@dataclass
class GenerationResult:
    text: str
    elapsed: float = 0.0
    new_tokens: int = 0

    def __iter__(self):
        yield self.text
        yield self.elapsed
        yield self.new_tokens


class LocalLLM:
    def __init__(self, model_name: str = DEFAULT_MODEL):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = self._select_device()
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        dtype = torch.float16 if self.device in ("cuda", "mps") else torch.float32

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            dtype=dtype,
            device_map=self.device,
        )
        self.model.eval()
        print(f"Model '{model_name}' loaded on device '{self.device}' with dtype {dtype}")

    @staticmethod
    def _select_device() -> str:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    def chat(
        self,
        messages: list[dict],
        temperature: float = TEMPERATURE,
        max_new_tokens: int = MAX_NEW_TOKENS,
        stop: list[str] | None = None,
    ) -> GenerationResult:
        inputs = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        ).to(self.device)

        prompt_len = inputs["input_ids"].shape[1]

        generate_kwargs = {
            "max_new_tokens": max_new_tokens,
            "do_sample": temperature > 0.0,
        }
        if temperature > 0.0:
            generate_kwargs.update({"temperature": temperature, "top_p": 0.9})
        if stop:
            generate_kwargs.update({"stop_strings": stop, "tokenizer": self.tokenizer})

        start_time = time.perf_counter()
        output = self.model.generate(**inputs, **generate_kwargs)
        elapsed = time.perf_counter() - start_time

        new_tokens = output.shape[1] - prompt_len
        text = self.tokenizer.decode(output[0, prompt_len:], skip_special_tokens=True)

        return GenerationResult(text=text.strip(), elapsed=elapsed, new_tokens=new_tokens)

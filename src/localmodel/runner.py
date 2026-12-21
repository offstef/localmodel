"""Load a GGUF model with llama.cpp and run chat completions."""

from __future__ import annotations

from typing import Iterator

from llama_cpp import Llama

from .registry import get_model
from .store import model_path


class Runner:
    def __init__(self, model_id: str, n_ctx: int = 4096, n_gpu_layers: int = -1) -> None:
        spec = get_model(model_id)
        path = model_path(spec)
        if not path.is_file():
            raise FileNotFoundError(f"{spec.id} is not downloaded. Run `localmodel pull {spec.id}`.")
        # n_gpu_layers=-1 offloads all layers to Metal/CUDA/Vulkan when available, else runs on CPU.
        self.model_id = spec.id
        self._llm = Llama(
            model_path=str(path),
            n_ctx=n_ctx,
            n_gpu_layers=n_gpu_layers,
            verbose=False,
        )

    def chat(
        self,
        messages: list[dict],
        max_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.95,
    ) -> dict:
        return self._llm.create_chat_completion(
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
        )

    def chat_stream(
        self,
        messages: list[dict],
        max_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.95,
    ) -> Iterator[dict]:
        return self._llm.create_chat_completion(
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stream=True,
        )

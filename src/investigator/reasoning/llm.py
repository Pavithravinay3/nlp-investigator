"""
Local LLM via Ollama (https://ollama.com). Runs on the laptop, no API key, no data leaves the machine.
Model size is a Part G parameter (config.yaml: generation.model), e.g. qwen2.5:1.5b-instruct vs 3b vs 7b.
If Ollama is not running, `available` is False and the pipeline falls back to an extractive answer.
"""
from __future__ import annotations

import json
import time


class LLM:
    def __init__(self, model: str, temperature: float = 0.0, num_ctx: int = 4096):
        self.model, self.temperature, self.num_ctx = model, temperature, num_ctx
        self.last_latency = 0.0
        try:
            import ollama
            self._client = ollama
            ollama.show(model)            # raises if the model is not pulled / server not running
            self.available = True
        except Exception as e:                # noqa: BLE001
            self._client, self.available, self.error = None, False, str(e)

    def json(self, prompt: str, system: str = "") -> dict:
        t = time.time()
        resp = self._client.chat(
            model=self.model, format="json",
            messages=([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}],
            options={"temperature": self.temperature, "num_ctx": self.num_ctx})
        self.last_latency = time.time() - t
        content = resp["message"]["content"] if isinstance(resp, dict) else resp.message.content
        return json.loads(content)

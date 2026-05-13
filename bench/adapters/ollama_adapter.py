import time
import aiohttp
from .base import BaseAdapter, CompletionRequest, CompletionResponse


class OllamaAdapter(BaseAdapter):
    """Runs models locally via Ollama. No API key required."""

    def __init__(self, model_id: str, host: str = "http://localhost:11434"):
        super().__init__(model_id)
        self.host = host.rstrip("/")

    @property
    def provider(self) -> str:
        return "ollama"

    async def complete(self, request: CompletionRequest) -> CompletionResponse:
        messages = []
        if request.system:
            messages.append({"role": "system", "content": request.system})
        messages.append({"role": "user", "content": request.prompt})

        payload = {
            "model": self.model_id,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": request.temperature,
                "seed": request.seed,
                "num_predict": request.max_tokens,
            },
        }

        t0 = time.monotonic()
        async with aiohttp.ClientSession() as session:
            async with session.post(
                f"{self.host}/api/chat", json=payload
            ) as resp:
                resp.raise_for_status()
                data = await resp.json()
        latency_ms = (time.monotonic() - t0) * 1000

        text = data["message"]["content"].strip()

        return CompletionResponse(
            text=text,
            prompt_tokens=data.get("prompt_eval_count", 0),
            completion_tokens=data.get("eval_count", 0),
            latency_ms=latency_ms,
            model_id=self.model_id,
            provider=self.provider,
        )

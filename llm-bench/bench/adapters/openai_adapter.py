import time
import aiohttp
from .base import BaseAdapter, CompletionRequest, CompletionResponse


class OpenAIAdapter(BaseAdapter):
    BASE_URL = "https://api.openai.com/v1/chat/completions"

    @property
    def provider(self) -> str:
        return "openai"

    async def complete(self, request: CompletionRequest) -> CompletionResponse:
        messages = []
        if request.system:
            messages.append({"role": "system", "content": request.system})
        messages.append({"role": "user", "content": request.prompt})

        payload = {
            "model": self.model_id,
            "messages": messages,
            "max_tokens": request.max_tokens,
            "temperature": request.temperature,
            "seed": request.seed,
        }

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        t0 = time.monotonic()
        async with aiohttp.ClientSession() as session:
            async with session.post(self.BASE_URL, json=payload, headers=headers) as resp:
                resp.raise_for_status()
                data = await resp.json()
        latency_ms = (time.monotonic() - t0) * 1000

        choice = data["choices"][0]["message"]["content"]
        usage = data.get("usage", {})

        return CompletionResponse(
            text=choice.strip(),
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
            latency_ms=latency_ms,
            model_id=self.model_id,
            provider=self.provider,
        )

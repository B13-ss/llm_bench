from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional
import time


@dataclass
class CompletionRequest:
    prompt: str
    system: Optional[str] = None
    max_tokens: int = 1024
    temperature: float = 0.0
    seed: int = 42


@dataclass
class CompletionResponse:
    text: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    model_id: str
    provider: str


class BaseAdapter(ABC):
    def __init__(self, model_id: str, api_key: Optional[str] = None):
        self.model_id = model_id
        self.api_key = api_key

    @abstractmethod
    async def complete(self, request: CompletionRequest) -> CompletionResponse:
        pass

    @property
    @abstractmethod
    def provider(self) -> str:
        pass

    def _timer(self):
        return time.monotonic()

    def __repr__(self):
        return f"{self.provider}/{self.model_id}"

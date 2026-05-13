from .base import BaseAdapter, CompletionRequest, CompletionResponse
from .openai_adapter import OpenAIAdapter
from .anthropic_adapter import AnthropicAdapter
from .ollama_adapter import OllamaAdapter


def create_adapter(provider: str, model_id: str, **kwargs) -> BaseAdapter:
    """Factory function — create an adapter by provider name."""
    registry = {
        "openai": OpenAIAdapter,
        "anthropic": AnthropicAdapter,
        "ollama": OllamaAdapter,
    }
    if provider not in registry:
        raise ValueError(
            f"Unknown provider '{provider}'. Available: {list(registry.keys())}"
        )
    return registry[provider](model_id=model_id, **kwargs)


__all__ = [
    "BaseAdapter",
    "CompletionRequest",
    "CompletionResponse",
    "OpenAIAdapter",
    "AnthropicAdapter",
    "OllamaAdapter",
    "create_adapter",
]

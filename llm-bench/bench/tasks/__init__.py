from .base import BaseTask, Sample, SampleResult
from .reasoning import ReasoningTask
from .knowledge import KnowledgeTask

TASK_REGISTRY: dict[str, type[BaseTask]] = {
    "reasoning/general": ReasoningTask,
    "knowledge/general": KnowledgeTask,
}


def get_task(name: str) -> BaseTask:
    if name not in TASK_REGISTRY:
        raise ValueError(f"Unknown task '{name}'. Available: {list(TASK_REGISTRY.keys())}")
    return TASK_REGISTRY[name]()


def all_tasks() -> list[BaseTask]:
    return [cls() for cls in TASK_REGISTRY.values()]


__all__ = ["BaseTask", "Sample", "SampleResult", "get_task", "all_tasks", "TASK_REGISTRY"]

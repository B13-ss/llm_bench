from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Optional, Any


@dataclass
class Sample:
    """A single benchmark sample."""
    id: str
    prompt: str
    expected: Any                        # expected answer (string, list, etc.)
    system: Optional[str] = None         # optional system prompt
    metadata: dict = field(default_factory=dict)


@dataclass
class SampleResult:
    """Result of running one sample through one model."""
    sample_id: str
    model: str
    provider: str
    response: str
    expected: Any
    score: float                         # 0.0 – 1.0
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    scorer: str


class BaseTask(ABC):
    """
    Extend this to add a new benchmark task.
    Only two methods are required: samples() and score().
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique task identifier, e.g. 'reasoning/arithmetic'."""
        pass

    @property
    @abstractmethod
    def description(self) -> str:
        pass

    @property
    def version(self) -> str:
        return "1.0.0"

    @abstractmethod
    def samples(self) -> List[Sample]:
        """Return all samples for this task."""
        pass

    @abstractmethod
    def score(self, response: str, expected: Any) -> float:
        """Score a model response. Returns float in [0.0, 1.0]."""
        pass

    @property
    def scorer_name(self) -> str:
        return self.__class__.__name__

    def __repr__(self):
        return f"Task({self.name} v{self.version}, {len(self.samples())} samples)"

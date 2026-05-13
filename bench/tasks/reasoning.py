import re
from typing import Any, List
from .base import BaseTask, Sample


SYSTEM = (
    "You are a precise reasoning assistant. "
    "Answer with ONLY the final answer — no explanation, no working, no punctuation. "
    "For numbers, give digits only. For yes/no, give exactly 'yes' or 'no'."
)

SAMPLES = [
    # Arithmetic
    ("r001", "What is 847 + 369?", "1216"),
    ("r002", "What is 1024 - 377?", "647"),
    ("r003", "What is 36 × 17?", "612"),
    ("r004", "What is 144 ÷ 12?", "12"),
    # Multi-step
    ("r005", "A train travels 60 km/h for 2.5 hours. How many km did it travel?", "150"),
    ("r006", "If a shirt costs $40 and is discounted 25%, what is the final price?", "30"),
    ("r007", "A rectangle has length 14 and width 9. What is its area?", "126"),
    # Logic
    ("r008", "All cats are mammals. All mammals are animals. Is a cat an animal? Answer yes or no.", "yes"),
    ("r009", "If A > B and B > C, is A > C? Answer yes or no.", "yes"),
    ("r010", "A is B's brother. B is C's mother. Is A C's uncle? Answer yes or no.", "yes"),
    # Number sequences
    ("r011", "What is the next number: 2, 4, 8, 16, ?", "32"),
    ("r012", "What is the next number: 1, 1, 2, 3, 5, 8, ?", "13"),
    ("r013", "What is the next number: 100, 90, 81, 73, ?", "66"),
    # Word problems
    ("r014", "There are 5 apples. You take away 3. How many do you have?", "3"),
    ("r015", "A snail climbs 3m up a wall during the day and slides 2m down at night. "
              "How many days to climb 7m?", "5"),
]


class ReasoningTask(BaseTask):
    @property
    def name(self) -> str:
        return "reasoning/general"

    @property
    def description(self) -> str:
        return "Arithmetic, logical deduction, and multi-step word problems."

    def samples(self) -> List[Sample]:
        return [
            Sample(id=sid, prompt=prompt, expected=expected, system=SYSTEM)
            for sid, prompt, expected in SAMPLES
        ]

    def score(self, response: str, expected: Any) -> float:
        # Normalize both sides: lowercase, strip, remove trailing punctuation
        clean = lambda s: re.sub(r"[^\w]", "", str(s).lower().strip())
        return 1.0 if clean(response) == clean(expected) else 0.0

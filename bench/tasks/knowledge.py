import re
from typing import Any, List
from .base import BaseTask, Sample

SYSTEM = (
    "Answer with ONLY the exact answer — no explanation, no punctuation at the end. "
    "Keep answers as short as possible: a name, a number, a year, or a single phrase."
)

SAMPLES = [
    # Science
    ("k001", "What is the chemical symbol for gold?", "Au"),
    ("k002", "How many chromosomes do humans have?", "46"),
    ("k003", "What is the speed of light in km/s? (approximate integer)", "300000"),
    ("k004", "What planet is closest to the Sun?", "Mercury"),
    ("k005", "What is the powerhouse of the cell?", "mitochondria"),
    # Mathematics
    ("k006", "What is the value of pi rounded to 2 decimal places?", "3.14"),
    ("k007", "What is the square root of 256?", "16"),
    ("k008", "How many sides does a heptagon have?", "7"),
    # History & Geography
    ("k009", "In what year did World War II end?", "1945"),
    ("k010", "What is the capital of Japan?", "Tokyo"),
    ("k011", "What is the longest river in the world?", "Nile"),
    ("k012", "In what year did the Berlin Wall fall?", "1989"),
    # Technology
    ("k013", "Who invented the World Wide Web?", "Tim Berners-Lee"),
    ("k014", "What does CPU stand for?", "Central Processing Unit"),
    ("k015", "In what year was Python first released?", "1991"),
]


class KnowledgeTask(BaseTask):
    @property
    def name(self) -> str:
        return "knowledge/general"

    @property
    def description(self) -> str:
        return "Factual recall across science, mathematics, history, and technology."

    def samples(self) -> List[Sample]:
        return [
            Sample(id=sid, prompt=prompt, expected=expected, system=SYSTEM)
            for sid, prompt, expected in SAMPLES
        ]

    def score(self, response: str, expected: Any) -> float:
        clean = lambda s: str(s).lower().strip().rstrip(".")
        resp = clean(response)
        exp = clean(expected)
        # Exact match OR expected is contained in response
        if resp == exp:
            return 1.0
        if exp in resp:
            return 1.0
        return 0.0

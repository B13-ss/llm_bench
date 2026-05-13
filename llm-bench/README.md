# llm-bench

**Reproducible LLM benchmarking across providers.**

Run the same tasks against GPT-4, Claude, Llama, and any other model — and get results you can actually compare.

---

## The Problem

Every AI lab publishes benchmark numbers. None of them agree.
Different prompts, different environments, different scoring — the results are incomparable by design.

**llm-bench** fixes this:

- One task definition runs identically on every provider
- Every result is stamped with a deterministic `env_hash`
- Same hash = reproducible result, anywhere

---

## Install

```bash
git clone https://github.com/yourname/llm-bench
cd llm-bench
pip install -e .
cp .env.example .env   # add your API keys
```

---

## Usage

### Run a benchmark

```bash
# Against OpenAI
bench run --model gpt-4o --provider openai --task reasoning/general

# Against Claude
bench run --model claude-opus-4-5 --provider anthropic --task all

# Against a local Llama 3 (no API key needed)
bench run --model llama3 --provider ollama --task all
```

### Compare results

```bash
bench compare                          # all results
bench compare --task reasoning/general # filter by task
```

### Leaderboard

```bash
bench leaderboard
```

### List available tasks

```bash
bench tasks
```

---

## Example Output

```
┌──────────────────────────────────────────────────────┐
│         Results: gpt-4o on reasoning/general         │
├──────────────┬───────────────────────────────────────┤
│ Score        │                                  93.3% │
│ Correct      │                                  14/15 │
│ Avg Latency  │                                 820 ms │
│ Total Tokens │                                   2847 │
│ Env Hash     │                           a3f9b12c4e1d │
└──────────────┴───────────────────────────────────────┘
```

```
                    🏆 Leaderboard
┌──────┬────────────────────┬───────────┬───────┬──────────┐
│ Rank │ Model              │ Avg Score │ Tasks │ Latency  │
├──────┼────────────────────┼───────────┼───────┼──────────┤
│    1 │ anthropic/claude.. │     95.0% │     2 │  1240 ms │
│    2 │ openai/gpt-4o      │     93.3% │     2 │   820 ms │
│    3 │ ollama/llama3      │     80.0% │     2 │   340 ms │
└──────┴────────────────────┴───────────┴───────┴──────────┘
```

---

## Adding a New Task

Create a file in `bench/tasks/` and implement two methods:

```python
from bench.tasks.base import BaseTask, Sample

class MyTask(BaseTask):
    @property
    def name(self) -> str:
        return "my_category/my_task"

    @property
    def description(self) -> str:
        return "What this task measures."

    def samples(self) -> list[Sample]:
        return [
            Sample(id="t001", prompt="What is 2+2?", expected="4"),
        ]

    def score(self, response: str, expected) -> float:
        return 1.0 if response.strip() == expected else 0.0
```

Then register it in `bench/tasks/__init__.py`:

```python
from .my_task import MyTask
TASK_REGISTRY["my_category/my_task"] = MyTask
```

That's it.

---

## Adding a New Provider

Extend `BaseAdapter` in `bench/adapters/`:

```python
from bench.adapters.base import BaseAdapter, CompletionRequest, CompletionResponse

class MyProviderAdapter(BaseAdapter):
    @property
    def provider(self) -> str:
        return "myprovider"

    async def complete(self, request: CompletionRequest) -> CompletionResponse:
        # call your API here
        ...
```

Then add it to the registry in `bench/adapters/__init__.py`.

---

## Reproducibility

Every result file includes:

```json
{
  "env_hash": "a3f9b12c4e1d",
  "config": {
    "temperature": 0.0,
    "seed": 42,
    "max_tokens": 256
  }
}
```

Same `env_hash` on two machines = identical conditions. Different hash = don't compare directly.

---

## Roadmap

- [ ] Coding task (execute and test generated code)
- [ ] LLM-as-judge scoring for open-ended tasks
- [ ] Public result registry (submit your runs)
- [ ] Web dashboard
- [ ] GitHub Action for automated regression testing

---

## License

MIT

import asyncio
import hashlib
import json
import platform
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import List

from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn
from rich.table import Table

from .adapters import BaseAdapter, CompletionRequest
from .tasks.base import BaseTask, SampleResult

console = Console()


@dataclass
class RunConfig:
    concurrency: int = 5       # parallel requests per model
    max_tokens: int = 256
    temperature: float = 0.0
    seed: int = 42


@dataclass
class BenchmarkResult:
    run_id: str
    timestamp: str
    env_hash: str
    model: str
    provider: str
    task: str
    task_version: str
    config: dict
    results: List[dict]

    @property
    def score(self) -> float:
        if not self.results:
            return 0.0
        return sum(r["score"] for r in self.results) / len(self.results)

    @property
    def avg_latency_ms(self) -> float:
        if not self.results:
            return 0.0
        return sum(r["latency_ms"] for r in self.results) / len(self.results)

    @property
    def total_tokens(self) -> int:
        return sum(r["prompt_tokens"] + r["completion_tokens"] for r in self.results)

    def to_dict(self) -> dict:
        return {
            **asdict(self),
            "summary": {
                "score": round(self.score, 4),
                "avg_latency_ms": round(self.avg_latency_ms, 1),
                "total_tokens": self.total_tokens,
                "n_samples": len(self.results),
                "n_correct": sum(1 for r in self.results if r["score"] == 1.0),
            },
        }


def _env_hash(adapter: BaseAdapter, task: BaseTask, config: RunConfig) -> str:
    """Deterministic hash of the run environment for reproducibility."""
    payload = json.dumps({
        "model": adapter.model_id,
        "provider": adapter.provider,
        "task": task.name,
        "task_version": task.version,
        "temperature": config.temperature,
        "seed": config.seed,
        "max_tokens": config.max_tokens,
        "python": sys.version,
        "platform": platform.platform(),
    }, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


async def _run_sample(adapter, task, sample, config, semaphore):
    async with semaphore:
        request = CompletionRequest(
            prompt=sample.prompt,
            system=sample.system,
            max_tokens=config.max_tokens,
            temperature=config.temperature,
            seed=config.seed,
        )
        try:
            response = await adapter.complete(request)
            score = task.score(response.text, sample.expected)
            return {
                "sample_id": sample.id,
                "prompt": sample.prompt,
                "expected": sample.expected,
                "response": response.text,
                "score": score,
                "latency_ms": round(response.latency_ms, 1),
                "prompt_tokens": response.prompt_tokens,
                "completion_tokens": response.completion_tokens,
                "error": None,
            }
        except Exception as e:
            return {
                "sample_id": sample.id,
                "prompt": sample.prompt,
                "expected": sample.expected,
                "response": "",
                "score": 0.0,
                "latency_ms": 0.0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "error": str(e),
            }


async def run_benchmark(
    adapter: BaseAdapter,
    task: BaseTask,
    config: RunConfig = None,
    output_dir: Path = Path("results"),
) -> BenchmarkResult:
    config = config or RunConfig()
    samples = task.samples()
    semaphore = asyncio.Semaphore(config.concurrency)
    timestamp = datetime.now(timezone.utc).isoformat()
    env_hash = _env_hash(adapter, task, config)
    run_id = f"{adapter.provider}_{adapter.model_id}_{task.name.replace('/', '_')}_{env_hash}"

    console.rule(f"[bold cyan]{adapter} → {task.name}[/]")

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        console=console,
    ) as progress:
        prog_task = progress.add_task(f"Running {len(samples)} samples...", total=len(samples))
        tasks_coros = [_run_sample(adapter, task, s, config, semaphore) for s in samples]

        results = []
        for coro in asyncio.as_completed(tasks_coros):
            result = await coro
            results.append(result)
            progress.advance(prog_task)

    # Sort by sample_id for deterministic output
    results.sort(key=lambda r: r["sample_id"])

    benchmark = BenchmarkResult(
        run_id=run_id,
        timestamp=timestamp,
        env_hash=env_hash,
        model=adapter.model_id,
        provider=adapter.provider,
        task=task.name,
        task_version=task.version,
        config={
            "concurrency": config.concurrency,
            "max_tokens": config.max_tokens,
            "temperature": config.temperature,
            "seed": config.seed,
        },
        results=results,
    )

    # Save result
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    out_file = output_dir / f"{run_id}.json"
    with open(out_file, "w") as f:
        json.dump(benchmark.to_dict(), f, indent=2)

    _print_summary(benchmark)
    console.print(f"\n[dim]Saved → {out_file}[/dim]")
    return benchmark


def _print_summary(result: BenchmarkResult):
    table = Table(title=f"Results: {result.model} on {result.task}", show_lines=True)
    table.add_column("Metric", style="bold")
    table.add_column("Value", justify="right")

    score_color = "green" if result.score >= 0.8 else "yellow" if result.score >= 0.5 else "red"
    correct = sum(1 for r in result.results if r["score"] == 1.0)

    table.add_row("Score", f"[{score_color}]{result.score:.1%}[/]")
    table.add_row("Correct", f"{correct} / {len(result.results)}")
    table.add_row("Avg Latency", f"{result.avg_latency_ms:.0f} ms")
    table.add_row("Total Tokens", str(result.total_tokens))
    table.add_row("Env Hash", result.env_hash)

    console.print(table)

"""
llm-bench CLI
─────────────
bench run   --model gpt-4o --provider openai --task reasoning/general
bench run   --model llama3 --provider ollama --task all
bench compare
bench leaderboard
"""
import asyncio
import os
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console

from .adapters import create_adapter
from .runner import RunConfig, run_benchmark
from .registry import ResultRegistry
from .tasks import get_task, all_tasks, TASK_REGISTRY

app = typer.Typer(
    name="bench",
    help="Reproducible LLM benchmarking across providers.",
    add_completion=False,
)
console = Console()


@app.command()
def run(
    model: str = typer.Option(..., help="Model ID, e.g. gpt-4o, llama3, claude-opus-4-5"),
    provider: str = typer.Option(..., help="Provider: openai | anthropic | ollama"),
    task: str = typer.Option("all", help="Task name or 'all'"),
    concurrency: int = typer.Option(5, help="Max parallel requests"),
    max_tokens: int = typer.Option(256),
    temperature: float = typer.Option(0.0),
    seed: int = typer.Option(42),
    output_dir: Path = typer.Option(Path("results")),
    api_key: Optional[str] = typer.Option(None, help="API key (or set via env var)"),
):
    """Run a benchmark against a model."""

    # API key resolution: CLI flag > env var
    if api_key is None:
        env_map = {"openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY"}
        if provider in env_map:
            api_key = os.getenv(env_map[provider])

    try:
        adapter = create_adapter(provider, model, api_key=api_key)
    except ValueError as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(1)

    config = RunConfig(
        concurrency=concurrency,
        max_tokens=max_tokens,
        temperature=temperature,
        seed=seed,
    )

    tasks_to_run = all_tasks() if task == "all" else [get_task(task)]

    async def _run():
        for t in tasks_to_run:
            await run_benchmark(adapter, t, config, output_dir)

    asyncio.run(_run())


@app.command()
def compare(
    task: Optional[str] = typer.Option(None, help="Filter by task name"),
    results_dir: Path = typer.Option(Path("results")),
):
    """Compare all benchmark results side by side."""
    ResultRegistry(results_dir).compare(task=task)


@app.command()
def leaderboard(
    results_dir: Path = typer.Option(Path("results")),
):
    """Show aggregated leaderboard across all tasks."""
    ResultRegistry(results_dir).leaderboard()


@app.command()
def tasks():
    """List all available benchmark tasks."""
    console.print("\n[bold]Available tasks:[/bold]")
    for name, cls in TASK_REGISTRY.items():
        t = cls()
        console.print(f"  [cyan]{name}[/cyan] — {t.description} ({len(t.samples())} samples)")
    console.print()


if __name__ == "__main__":
    app()

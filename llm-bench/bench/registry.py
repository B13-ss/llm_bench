import json
from pathlib import Path
from typing import List, Optional

from rich.console import Console
from rich.table import Table

console = Console()


class ResultRegistry:
    """Loads benchmark results from disk and enables comparison across runs."""

    def __init__(self, results_dir: Path = Path("results")):
        self.results_dir = Path(results_dir)

    def all_runs(self) -> List[dict]:
        runs = []
        for f in sorted(self.results_dir.glob("*.json")):
            with open(f) as fh:
                runs.append(json.load(fh))
        return runs

    def filter(
        self,
        task: Optional[str] = None,
        provider: Optional[str] = None,
        model: Optional[str] = None,
    ) -> List[dict]:
        runs = self.all_runs()
        if task:
            runs = [r for r in runs if r["task"] == task]
        if provider:
            runs = [r for r in runs if r["provider"] == provider]
        if model:
            runs = [r for r in runs if r["model"] == model]
        return runs

    def compare(self, task: Optional[str] = None) -> None:
        """Print a comparison table of all runs (optionally filtered by task)."""
        runs = self.filter(task=task)
        if not runs:
            console.print("[yellow]No results found.[/yellow]")
            return

        title = f"Comparison: {task}" if task else "All Results"
        table = Table(title=title, show_lines=True)
        table.add_column("Model", style="bold")
        table.add_column("Provider")
        table.add_column("Task")
        table.add_column("Score", justify="right")
        table.add_column("Correct", justify="right")
        table.add_column("Avg Latency", justify="right")
        table.add_column("Tokens", justify="right")
        table.add_column("Env Hash", style="dim")

        # Sort by score descending
        runs_sorted = sorted(runs, key=lambda r: r["summary"]["score"], reverse=True)

        for run in runs_sorted:
            s = run["summary"]
            score = s["score"]
            color = "green" if score >= 0.8 else "yellow" if score >= 0.5 else "red"
            table.add_row(
                run["model"],
                run["provider"],
                run["task"],
                f"[{color}]{score:.1%}[/]",
                f"{s['n_correct']}/{s['n_samples']}",
                f"{s['avg_latency_ms']:.0f} ms",
                str(s["total_tokens"]),
                run["env_hash"],
            )

        console.print(table)

    def leaderboard(self) -> None:
        """Aggregate scores per model across all tasks."""
        runs = self.all_runs()
        if not runs:
            console.print("[yellow]No results found.[/yellow]")
            return

        from collections import defaultdict
        model_scores: dict = defaultdict(list)
        model_latency: dict = defaultdict(list)

        for run in runs:
            key = f"{run['provider']}/{run['model']}"
            model_scores[key].append(run["summary"]["score"])
            model_latency[key].append(run["summary"]["avg_latency_ms"])

        table = Table(title="🏆 Leaderboard", show_lines=True)
        table.add_column("Rank", justify="right")
        table.add_column("Model", style="bold")
        table.add_column("Avg Score", justify="right")
        table.add_column("Tasks Run", justify="right")
        table.add_column("Avg Latency", justify="right")

        ranked = sorted(
            model_scores.items(),
            key=lambda x: sum(x[1]) / len(x[1]),
            reverse=True,
        )

        for rank, (model_key, scores) in enumerate(ranked, 1):
            avg_score = sum(scores) / len(scores)
            avg_lat = sum(model_latency[model_key]) / len(model_latency[model_key])
            color = "green" if avg_score >= 0.8 else "yellow" if avg_score >= 0.5 else "red"
            table.add_row(
                str(rank),
                model_key,
                f"[{color}]{avg_score:.1%}[/]",
                str(len(scores)),
                f"{avg_lat:.0f} ms",
            )

        console.print(table)

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from rich.console import Console
from rich.table import Table

from memora.evaluation.metrics import BenchmarkResult
from memora.evaluation.scenarios import (
    ContextRotScenario,
    FactDecayScenario,
    MultiSessionScenario,
)


@dataclass
class BenchmarkRunner:
    scenarios: list = field(default_factory=lambda: [
        FactDecayScenario(num_facts=10),
        ContextRotScenario(num_turns=50),
        MultiSessionScenario(num_sessions=3, facts_per_session=5),
    ])
    console: Console = field(default_factory=Console)

    async def run_all(self, agent_factory: Any) -> list[BenchmarkResult]:
        results: list[BenchmarkResult] = []
        for scenario in self.scenarios:
            self.console.print(f"\n[bold]Running:[/] {scenario.__class__.__name__}")
            agent = agent_factory()
            try:
                result = await scenario.run(agent)
                results.append(result)
                self._print_result(result)
            finally:
                await agent.close()
        return results

    def _print_result(self, result: BenchmarkResult) -> None:
        status = "[green]PASS[/]"
        if result.score > 0.7:
            status = "[green]PASS[/]"
        elif result.score > 0.4:
            status = "[yellow]WARN[/]"
        else:
            status = "[red]FAIL[/]"
        self.console.print(f"  {status} {result.name}: {result.score:.2%}")
        for k, v in result.metrics.items():
            if isinstance(v, float):
                self.console.print(f"    {k}: {v:.3f}")
            else:
                self.console.print(f"    {k}: {v}")
        self.console.print(f"    {result.details}")

    def report(self, results: list[BenchmarkResult]) -> None:
        table = Table(title="Memora Benchmark Results", title_style="bold cyan")
        table.add_column("Scenario", style="cyan")
        table.add_column("Score", justify="right")
        table.add_column("Key Metrics", style="green")
        table.add_column("Status")

        for r in results:
            status = "PASS" if r.score > 0.7 else "WARN" if r.score > 0.4 else "FAIL"
            metrics_str = ", ".join(f"{k}={v:.2f}" for k, v in r.metrics.items() if isinstance(v, float))
            table.add_row(r.name, f"{r.score:.2%}", metrics_str, status)

        self.console.print(table)
        avg = sum(r.score for r in results) / len(results) if results else 0
        self.console.print(f"\n[bold]Overall Score: {avg:.2%}[/]")
        self.console.print(f"[bold]Status:[/] {'PASS' if avg > 0.7 else 'WARN' if avg > 0.4 else 'FAIL'}")

    @staticmethod
    def create_default_agent(config: Any = None) -> Any:
        from memora.agent.base import MemoraAgent
        return MemoraAgent(config=config)

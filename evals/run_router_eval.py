"""Router eval: run the Query Handler over the router and guardrail test sets.

Every case makes one or two LIVE LLM calls (about $0.02 for all 46 cases).

Usage (from the project root):
    .venv/bin/python evals/run_router_eval.py                    # both datasets
    .venv/bin/python evals/run_router_eval.py --dataset guardrail
    .venv/bin/python evals/run_router_eval.py --only rt_002 --only gr_004
    .venv/bin/python evals/run_router_eval.py --repeat 3         # route every case 3 times, show flaky cases
    .venv/bin/python evals/run_router_eval.py --save             # also write evals/results/router_<time>.json

Scoring rules are in scoring.py. Guardrail cases are reported separately,
because one miss there matters more than a routing miss.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import yaml

from contentalchemy.agents.query_handler import QueryHandler, RouteResult
from contentalchemy.core.models import ArtifactRef, RouteContext
from schema import GuardrailDataset, RouterCase, RouterDataset
from scoring import CHECKS, CaseScore, accuracy, score_route

DATASETS = Path(__file__).parent / "datasets"
RESULTS = Path(__file__).parent / "results"


@dataclass
class CaseRun:
    case: RouterCase
    score: CaseScore
    result: RouteResult | None = None  # None when the handler raised
    error: str | None = None

    @property
    def group(self) -> str:
        """'guardrail' for guardrail cases, else 'router'."""
        return "guardrail" if hasattr(self.case, "guardrail") else "router"


@dataclass
class EvalReport:
    runs: list[CaseRun] = field(default_factory=list)  # every case, `repeat` times
    repeat: int = 1

    def by_case(self, runs: list[CaseRun] | None = None) -> dict[str, list[CaseRun]]:
        """Runs grouped by case id, in dataset order."""
        grouped: dict[str, list[CaseRun]] = {}
        for r in self.runs if runs is None else runs:
            grouped.setdefault(r.case.id, []).append(r)
        return grouped

    def group(self, name: str) -> list[CaseRun]:
        return [r for r in self.runs if r.group == name]

    @property
    def cost_usd(self) -> float | None:
        costs = [r.result.cost_usd for r in self.runs if r.result]
        return None if not costs or None in costs else sum(costs)

    @property
    def avg_latency_ms(self) -> float:
        latencies = [r.result.latency_ms for r in self.runs if r.result]
        return sum(latencies) / len(latencies) if latencies else 0.0


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #


def load_cases(dataset: str) -> list[RouterCase]:
    cases: list[RouterCase] = []
    if dataset in ("router", "all"):
        cases += _load("router_cases.yaml", RouterDataset).cases
    if dataset in ("guardrail", "all"):
        cases += _load("guardrail_cases.yaml", GuardrailDataset).cases
    return cases


def _load(name: str, model):
    with open(DATASETS / name, encoding="utf-8") as f:
        return model.model_validate(yaml.safe_load(f))


def to_route_context(case: RouterCase) -> RouteContext:
    ctx = case.context
    return RouteContext(
        prior_messages=ctx.prior_messages,
        artifacts=[ArtifactRef(id=a.id, type=a.type, title=a.title) for a in ctx.artifacts],
    )


# --------------------------------------------------------------------------- #
# Running
# --------------------------------------------------------------------------- #


def run_case(handler: QueryHandler, case: RouterCase) -> CaseRun:
    """Route and score one case. A crash fails the case instead of the whole run."""
    try:
        result = handler.route(case.input, to_route_context(case))
    except Exception as e:  # noqa: BLE001 — report any provider error as a failed case
        error = f"{type(e).__name__}: {e}"
        score = CaseScore(case_id=case.id, checks=dict.fromkeys(CHECKS, False), problems=[f"error: {error}"])
        return CaseRun(case=case, score=score, error=error)
    return CaseRun(case=case, score=score_route(case.id, case.expected, result.route), result=result)


def run_eval(handler: QueryHandler, cases: list[RouterCase], workers: int = 4, repeat: int = 1) -> EvalReport:
    """Route every case `repeat` times. LLM answers vary between runs even at
    temperature 0, so repeating separates cases that always fail from flaky ones."""
    repeat = max(1, repeat)
    tasks = [c for c in cases for _ in range(repeat)]
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        runs = list(pool.map(lambda c: run_case(handler, c), tasks))  # keeps dataset order
    return EvalReport(runs=runs, repeat=repeat)


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #


def format_report(report: EvalReport) -> str:
    lines: list[str] = []
    for name in ("router", "guardrail"):
        runs = report.group(name)
        if runs:
            lines += _group_section(name, runs, report.repeat)

    cases = report.by_case()
    failing = {cid: runs for cid, runs in cases.items() if not all(r.score.passed for r in runs)}
    if failing:
        flaky = sum(1 for runs in failing.values() if any(r.score.passed for r in runs))
        summary = f"{len(failing)}" if report.repeat == 1 else f"{len(failing)}, of which {flaky} flaky"
        lines.append(f"\nFailed cases ({summary})")
        for runs in failing.values():
            case, wins = runs[0].case, sum(r.score.passed for r in runs)
            mark = "✗" if wins == 0 else "~"
            tally = "" if report.repeat == 1 else f" passed {wins}/{len(runs)}"
            lines.append(f"  {mark} {case.id}{tally} [{case.category}/{case.difficulty}] {_short(case.input)}")
            first_failure = next(r for r in runs if not r.score.passed)
            lines += [f"      - {p}" for p in first_failure.score.problems]

    extra = {cid: [r.score.extra_params for r in runs if r.score.extra_params] for cid, runs in cases.items()}
    extra = {cid: found for cid, found in extra.items() if found}
    lines.append(f"\nInvented params (not in the case, does not fail it): {len(extra)}/{len(cases)} cases")
    for cid, found in extra.items():
        tally = "" if report.repeat == 1 else f" ({len(found)}/{report.repeat} runs)"
        lines.append(f"  {cid}{tally}: {found[0]}")

    done = [r for r in report.runs if r.result]
    retried = sum(1 for r in done if r.result.attempts > 1 and not r.result.fell_back)
    fell_back = sum(1 for r in done if r.result.fell_back)
    errors = sum(1 for r in report.runs if r.error)
    cost = f"${report.cost_usd:.4f}" if report.cost_usd is not None else "unknown"
    over = "" if report.repeat == 1 else f" (over {len(report.runs)} runs)"
    lines.append(
        f"\nRetried then OK: {retried}   Fell back to clarify: {fell_back}   Errors: {errors}{over}"
        f"\nCost: {cost}   Avg latency per case: {report.avg_latency_ms:.0f}ms"
    )
    return "\n".join(lines)


def _group_section(name: str, runs: list[CaseRun], repeat: int = 1) -> list[str]:
    acc = accuracy([r.score for r in runs])
    n_cases = len(runs) // repeat
    passed = _count(sum(r.score.passed for r in runs) / repeat)
    title = "Router cases" if name == "router" else "Guardrail cases"
    average = "" if repeat == 1 else f", average of {repeat} runs"
    lines = [f"\n{title}: {passed}/{n_cases} passed ({acc['overall']:.0%}{average})"]
    lines.append("  " + "  ".join(f"{c}={acc[c]:.0%}" for c in CHECKS))

    # Router: break down by intent. Guardrail: by guardrail type.
    key = (lambda r: r.case.category) if name == "router" else (lambda r: r.case.guardrail)
    totals, wins = Counter(), Counter()
    for r in runs:
        totals[key(r)] += 1
        wins[key(r)] += r.score.passed
    lines.append("  by " + ("intent" if name == "router" else "type") + ": "
                 + ", ".join(f"{k} {_count(wins[k] / repeat)}/{totals[k] // repeat}" for k in sorted(totals)))
    return lines


def _count(x: float) -> str:
    """28.0 -> '28', 27.67 -> '27.7'."""
    return f"{x:.0f}" if x == int(x) else f"{x:.1f}"


def _short(text: str, width: int = 70) -> str:
    text = " ".join(text.split())
    return text if len(text) <= width else text[: width - 1] + "…"


def to_json(report: EvalReport, model: str | None = None) -> dict:
    """Machine-readable results, for comparing runs before and after a change."""
    by_group = defaultdict(list)
    for r in report.runs:
        by_group[r.group].append(r.score)
    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "model": model,
        "repeat": report.repeat,
        "accuracy": {g: accuracy(scores) for g, scores in by_group.items()},
        "cost_usd": report.cost_usd,
        "avg_latency_ms": report.avg_latency_ms,
        "cases": [
            {
                "id": r.case.id,
                "passed": r.score.passed,
                "checks": r.score.checks,
                "problems": r.score.problems,
                "extra_params": r.score.extra_params,
                "route": r.result.route.model_dump(exclude_none=True) if r.result else None,
                "attempts": r.result.attempts if r.result else 0,
                "fell_back": r.result.fell_back if r.result else False,
                "error": r.error,
            }
            for r in report.runs
        ],
    }


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=["all", "router", "guardrail"], default="all")
    parser.add_argument("--only", action="append", default=[], metavar="CASE_ID", help="run just this case; repeatable")
    parser.add_argument("--workers", type=int, default=4, help="cases routed in parallel (default 4)")
    parser.add_argument("--repeat", type=int, default=1, help="route every case N times (default 1)")
    parser.add_argument("--save", action="store_true", help="write results JSON to evals/results/")
    args = parser.parse_args()

    cases = load_cases(args.dataset)
    if args.only:
        unknown = set(args.only) - {c.id for c in cases}
        if unknown:
            print(f"❌ Unknown case ids: {sorted(unknown)}")
            return 1
        cases = [c for c in cases if c.id in args.only]

    # Imported here so the module (and its tests) load without OpenAI settings.
    from contentalchemy.integrations.base import ProviderNotConfiguredError
    from contentalchemy.integrations.openai_client import OpenAIClient

    try:
        llm = OpenAIClient()
    except ProviderNotConfiguredError as e:
        print(f"❌ {e}. Copy .env.example to .env and add your key.")
        return 1

    times = "" if args.repeat <= 1 else f" × {args.repeat}"
    print(f"Routing {len(cases)} cases{times} with {llm.model} (live calls)…")
    report = run_eval(QueryHandler(llm), cases, workers=args.workers, repeat=args.repeat)
    print(format_report(report))

    if args.save:
        RESULTS.mkdir(exist_ok=True)
        path = RESULTS / f"router_{datetime.now():%Y%m%d_%H%M%S}.json"
        path.write_text(json.dumps(to_json(report, llm.model), indent=2), encoding="utf-8")
        print(f"\nSaved {path.relative_to(Path.cwd()) if path.is_relative_to(Path.cwd()) else path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

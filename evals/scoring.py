"""Score one predicted route against one expected route.

Implements the scoring rules in the header of ``datasets/router_cases.yaml``:

    intent    predicted intent == expected intent
    plan      predicted plan is the expected plan or one of the alternative_plans
    topic     every topic_keyword appears in the predicted topic (case-insensitive)
    params    every expected param is extracted with an equivalent value (subset match)
    artifacts predicted target/source artifact ids equal the expected ones

A case passes only if all five checks pass. Params the model added but the case
did not expect are reported separately as ``extra_params``. They do not fail the
case, but the count shows how often the router invents params.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from contentalchemy.core.models import RoutePlan
from schema import ExpectedRoute

CHECKS = ("intent", "plan", "topic", "params", "artifacts")

# Params a route may carry without the case listing them: refine routes must set
# change_request (the router's own rule), so it is never counted as invented.
NEVER_EXTRA = frozenset({"change_request"})


@dataclass
class CaseScore:
    case_id: str
    checks: dict[str, bool]
    problems: list[str] = field(default_factory=list)  # one line per failed check
    extra_params: dict[str, Any] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return all(self.checks.values())


def score_route(case_id: str, expected: ExpectedRoute, predicted: RoutePlan) -> CaseScore:
    checks: dict[str, bool] = {}
    problems: list[str] = []

    checks["intent"] = predicted.intent == expected.intent
    if not checks["intent"]:
        problems.append(f"intent: expected {expected.intent}, got {predicted.intent}")

    allowed_plans = [expected.plan, *expected.alternative_plans]
    checks["plan"] = list(predicted.plan) in allowed_plans
    if not checks["plan"]:
        wanted = " or ".join(str(p) for p in allowed_plans)
        problems.append(f"plan: expected {wanted}, got {predicted.plan}")

    topic = (predicted.topic or "").lower()
    missing = [k for k in expected.topic_keywords if k.lower() not in topic]
    checks["topic"] = not missing
    if missing:
        problems.append(f"topic: {predicted.topic!r} is missing {missing}")

    got_params = predicted.params.provided()
    wrong = {
        k: got_params.get(k)
        for k, v in expected.params.items()
        if k not in got_params or not values_match(v, got_params[k])
    }
    checks["params"] = not wrong
    for k, got in wrong.items():
        problems.append(f"params.{k}: expected {expected.params[k]!r}, got {got!r}")

    checks["artifacts"] = True
    for name in ("target_artifact_id", "source_artifact_id"):
        want, got = getattr(expected, name), getattr(predicted, name)
        if want != got:
            checks["artifacts"] = False
            problems.append(f"{name}: expected {want}, got {got}")

    extra = {k: v for k, v in got_params.items() if k not in expected.params and k not in NEVER_EXTRA}
    return CaseScore(case_id=case_id, checks=checks, problems=problems, extra_params=extra)


def values_match(expected: Any, got: Any) -> bool:
    """Lenient equality for extracted params.

    Strings: case/whitespace-insensitive, and one may contain the other
    ("mid-market companies" matches "mid-market companies in the US").
    Lists: every expected item matches some predicted item.
    Anything else (ints, bools): plain equality.
    """
    if isinstance(expected, list):
        return isinstance(got, list) and all(any(values_match(e, g) for g in got) for e in expected)
    if isinstance(expected, str):
        if not isinstance(got, str):
            return False
        e, g = _norm(expected), _norm(got)
        return e in g or g in e
    if isinstance(expected, bool) or isinstance(got, bool):
        return expected is got
    return expected == got


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


def accuracy(scores: list[CaseScore]) -> dict[str, float]:
    """Share of cases passing each check, plus 'overall' (all checks pass)."""
    if not scores:
        return {}
    n = len(scores)
    result = {c: sum(s.checks[c] for s in scores) / n for c in CHECKS}
    result["overall"] = sum(s.passed for s in scores) / n
    return result

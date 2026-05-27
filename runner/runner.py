from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any

from evallib.base import BaseEvaluator, EvalInput, EvalOutput


# Report types

@dataclass
class CaseReport:
    case_id: str
    prompt: str
    response: str
    outputs: list[EvalOutput]
    total_latency_ms: int

    @property
    def passed(self) -> bool:
        return all(o.passed for o in self.outputs)

    @property
    def score(self) -> float:
        if not self.outputs:
            return 0.0
        return sum(o.score for o in self.outputs) / len(self.outputs)

    @property
    def failed_evaluators(self) -> list[EvalOutput]:
        return [o for o in self.outputs if not o.passed]

    def summary(self) -> str:
        status = "PASS" if self.passed else "FAIL"
        return (
            f"[{status}] {self.case_id}  "
            f"score={self.score:.2f}  "
            f"latency={self.total_latency_ms}ms  "
            f"({len(self.outputs) - len(self.failed_evaluators)}/{len(self.outputs)} checks passed)"
        )


@dataclass
class EvalReport:
    """Aggregated results across all cases."""
    suite_name: str
    cases: list[CaseReport]
    total_latency_ms: int

    @property
    def total(self) -> int:
        return len(self.cases)

    @property
    def passed(self) -> int:
        return sum(1 for c in self.cases if c.passed)

    @property
    def failed(self) -> int:
        return self.total - self.passed

    @property
    def pass_rate(self) -> float:
        return self.passed / max(self.total, 1)

    @property
    def avg_score(self) -> float:
        if not self.cases:
            return 0.0
        return sum(c.score for c in self.cases) / len(self.cases)

    def summary(self) -> str:
        return (
            f"Suite '{self.suite_name}': "
            f"{self.passed}/{self.total} passed ({self.pass_rate:.0%})  "
            f"avg_score={self.avg_score:.2f}  "
            f"total_latency={self.total_latency_ms}ms"
        )

    def to_dict(self) -> dict:
        return {
            "suite_name": self.suite_name,
            "summary": {
                "total": self.total,
                "passed": self.passed,
                "failed": self.failed,
                "pass_rate": round(self.pass_rate, 4),
                "avg_score": round(self.avg_score, 4),
                "total_latency_ms": self.total_latency_ms,
            },
            "cases": [
                {
                    "case_id": c.case_id,
                    "passed": c.passed,
                    "score": round(c.score, 4),
                    "total_latency_ms": c.total_latency_ms,
                    "evaluators": [
                        {
                            "name": o.evaluator,
                            "passed": o.passed,
                            "score": o.score,
                            "reason": o.reason,
                            "latency_ms": o.latency_ms,
                            "metadata": o.metadata,
                        }
                        for o in c.outputs
                    ],
                }
                for c in self.cases
            ],
        }


# Runner

class EvalRunner:
    def __init__(
        self,
        evaluators: list[BaseEvaluator],
        suite_name: str = "default",
        parallel: bool = False,
        max_workers: int = 4,
    ):
        self.evaluators = evaluators
        self.suite_name = suite_name
        self.parallel = parallel
        self.max_workers = max_workers

    def run(
        self,
        prompt: str,
        response: str,
        context: dict | None = None,
        case_id: str = "case_0",
    ) -> EvalReport:
        """Convenience method to evaluate a single prompt/response pair."""
        return self.run_cases([{
            "case_id": case_id,
            "prompt": prompt,
            "response": response,
            "context": context or {},
        }])

    def run_cases(self, cases: list[dict]) -> EvalReport:
        """
        Evaluate a list of cases.

        Each case dict must have: prompt, response
        Optional keys: case_id, context
        """
        t0 = time.time()
        case_reports = []

        for i, case in enumerate(cases):
            input = EvalInput(
                prompt=case.get("prompt", ""),
                response=case.get("response", ""),
                context=case.get("context", {}),
            )
            case_id = case.get("case_id", f"case_{i}")
            case_report = self._run_case(input, case_id)
            case_reports.append(case_report)

        total_latency = round((time.time() - t0) * 1000)
        return EvalReport(
            suite_name=self.suite_name,
            cases=case_reports,
            total_latency_ms=total_latency,
        )

    def _run_case(self, input: EvalInput, case_id: str) -> CaseReport:
        t0 = time.time()

        if self.parallel and len(self.evaluators) > 1:
            outputs = self._run_parallel(input)
        else:
            outputs = [ev.evaluate(input) for ev in self.evaluators]

        total_latency = round((time.time() - t0) * 1000)
        return CaseReport(
            case_id=case_id,
            prompt=input.prompt,
            response=input.response,
            outputs=outputs,
            total_latency_ms=total_latency,
        )

    def _run_parallel(self, input: EvalInput) -> list[EvalOutput]:
        results: dict[int, EvalOutput] = {}
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = {
                executor.submit(ev.evaluate, input): i
                for i, ev in enumerate(self.evaluators)
            }
            for future in as_completed(futures):
                idx = futures[future]
                try:
                    results[idx] = future.result()
                except Exception as exc:
                    results[idx] = EvalOutput(
                        evaluator=self.evaluators[idx].name,
                        passed=False,
                        score=0.0,
                        reason=f"Evaluator raised exception: {exc}",
                    )
        return [results[i] for i in range(len(self.evaluators))]

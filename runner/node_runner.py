
from __future__ import annotations

import time
import traceback
from dataclasses import dataclass, field
from typing import Any, Callable

from evallib.base import BaseEvaluator, EvalInput
from evallib.runner.runner import CaseReport, EvalReport, EvalRunner


@dataclass
class NodeCase:
    case_id: str
    state: dict
    response_field: str = "content"
    context: dict = field(default_factory=dict)
    extra_evaluators: list[BaseEvaluator] = field(default_factory=list)


class NodeEvalSuite:

    def __init__(
        self,
        name: str,
        node: Callable[[dict], dict],
        evaluators: list[BaseEvaluator],
        verbose: bool = False,
    ):
        self.name = name
        self.node = node
        self.evaluators = evaluators
        self.verbose = verbose

    def run(self, cases: list[NodeCase], verbose: bool | None = None) -> EvalReport:
        show_detail = verbose if verbose is not None else self.verbose

        print(f"\n{'='*60}")
        print(f"  SUITE: {self.name.upper()}  ({len(cases)} cases)")
        print(f"{'='*60}")

        case_reports: list[CaseReport] = []

        for case in cases:
            print(f"  ▶ {case.case_id} ... calling node", end=" ", flush=True)
            t0 = time.time()

            try:
                node_output = self.node(case.state)
            except Exception as exc:
                latency = round((time.time() - t0) * 1000)
                print(f"✗  ERROR ({latency}ms): {exc}")
                if show_detail:
                    print(f"      {traceback.format_exc()}")
                # Produce a failed case report with no checks
                case_reports.append(CaseReport(
                    case_id=case.case_id,
                    prompt=case.case_id,
                    response="",
                    outputs=[],
                    total_latency_ms=latency,
                ))
                continue

            latency = round((time.time() - t0) * 1000)
            response = node_output.get(case.response_field, "") or ""
            node_error = node_output.get("error")

            # Merge suite evaluators + per-case extras
            all_evaluators = self.evaluators + case.extra_evaluators

            runner = EvalRunner(evaluators=all_evaluators, suite_name=self.name)
            eval_input = EvalInput(
                prompt=case.case_id,
                response=str(response) if not isinstance(response, str) else response,
                context={**case.context, "_node_output": node_output},
            )

            report = runner._run_case(eval_input, case.case_id)
            report.total_latency_ms += latency
            case_reports.append(report)

            icon = "✅" if report.passed and not node_error else "❌"
            print(f"{icon}  score={report.score:.2f}  ({latency}ms)")

            if show_detail or not report.passed or node_error:
                for ev_out in report.outputs:
                    s = "  ✓" if ev_out.passed else "  ✗"
                    print(f"      {s} [{ev_out.evaluator}] {ev_out.reason}")
                if node_error:
                    print(f"      ✗ [node_error] {node_error}")

        # Summary line
        total = len(case_reports)
        passed = sum(1 for r in case_reports if r.passed)
        avg = sum(r.score for r in case_reports) / max(total, 1)
        print(f"\n  {self.name.upper()}: {passed}/{total} passed  avg_score={avg:.2f}")

        return EvalReport(
            suite_name=self.name,
            cases=case_reports,
            total_latency_ms=sum(r.total_latency_ms for r in case_reports),
        )
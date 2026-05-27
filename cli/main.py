
from __future__ import annotations

import argparse
import json
import sys
import textwrap


def _print_report(report, verbose: bool = False):
    from evallib.runner.runner import EvalReport

    print(f"\n{'='*60}")
    print(f"  {report.summary()}")
    print(f"{'='*60}")

    for case in report.cases:
        icon = "✓" if case.passed else "✗"
        print(f"\n  {icon} {case.case_id}  score={case.score:.2f}  ({case.total_latency_ms}ms)")

        if not case.passed or verbose:
            for output in case.outputs:
                status = "  ✓" if output.passed else "  ✗"
                print(f"      {status} [{output.evaluator}] {output.reason}")
                if verbose and output.metadata:
                    for k, v in output.metadata.items():
                        print(f"           {k}: {v}")

    print()


def main():
    parser = argparse.ArgumentParser(
        description="evallib — run LLM evaluation suites",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""
        Examples:
          python -m evallib.cli.main --config eval.yaml
          python -m evallib.cli.main --config eval.yaml --verbose --output results.json
          python -m evallib.cli.main --config eval.yaml --skip-semantic
        """),
    )
    parser.add_argument("--config", required=True, help="Path to YAML config file")
    parser.add_argument("--verbose", action="store_true", help="Show all check details")
    parser.add_argument("--output", help="Save JSON report to this path")
    parser.add_argument(
        "--skip-semantic",
        action="store_true",
        help="Skip evaluators that require LLM calls (structural only)",
    )
    args = parser.parse_args()

    try:
        from evallib.config.loader import load_suite
        runner, cases = load_suite(args.config)
    except Exception as e:
        print(f"Error loading config: {e}", file=sys.stderr)
        sys.exit(1)

    if args.skip_semantic:
        from evallib.evaluators.semantic import (
            RelevanceEvaluator, FactualityEvaluator, CompletenessEvaluator,
            ToneEvaluator, HallucinationEvaluator, SafetyEvaluator,
            CustomCriterionEvaluator,
        )
        SEMANTIC_TYPES = (
            RelevanceEvaluator, FactualityEvaluator, CompletenessEvaluator,
            ToneEvaluator, HallucinationEvaluator, SafetyEvaluator,
            CustomCriterionEvaluator,
        )
        runner.evaluators = [e for e in runner.evaluators if not isinstance(e, SEMANTIC_TYPES)]
        print(f"Skipping semantic evaluators. Running {len(runner.evaluators)} structural evaluators.")

    if not cases:
        print("No cases defined in config — nothing to run.", file=sys.stderr)
        sys.exit(1)

    print(f"Running suite '{runner.suite_name}' — {len(cases)} cases, {len(runner.evaluators)} evaluators...")

    try:
        report = runner.run_cases(cases)
    except Exception as e:
        print(f"Error running eval: {e}", file=sys.stderr)
        sys.exit(1)

    _print_report(report, verbose=args.verbose)

    if args.output:
        with open(args.output, "w") as f:
            json.dump(report.to_dict(), f, indent=2, default=str)
        print(f"Results saved to {args.output}")

    sys.exit(0 if report.pass_rate == 1.0 else 1)


if __name__ == "__main__":
    main()

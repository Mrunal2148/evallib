# evallib — Reusable LLM Evaluation Library

A plug-and-play evaluation framework for any agentic AI project.
Point it at your LLM outputs, get back structured scores.

---

## Install

```bash
pip install openai pyyaml          
pip install jsonschema             
```

Copy the `evallib/` folder into your project root.

---

## Quickstart — code

```python
from evallib import (
    EvalRunner,
    MinLengthEvaluator,
    ContainsKeywordsEvaluator,
    RelevanceEvaluator,
)

runner = EvalRunner(
    evaluators=[
        MinLengthEvaluator(min_length=100),
        ContainsKeywordsEvaluator(keywords=["summary", "next steps"], mode="all"),
        RelevanceEvaluator(),                    
    ],
    suite_name="my_agent",
)

report = runner.run(
    prompt="Summarise this contract and give next steps.",
    response=your_llm_output,
)

print(report.summary())
# Suite 'my_agent': 1/1 passed (100%)  avg_score=0.94  total_latency=1203ms
```

---

## Quickstart — YAML config

Define your suite in a YAML file and run from the terminal:

```yaml
# eval.yaml
suite_name: my_agent_eval

evaluators:
  - type: min_length
    min_length: 80
  - type: no_forbidden_phrases
    phrases: ["I don't know", "As an AI"]
  - type: relevance
  - type: custom_criterion
    name: gives_action_items
    criterion: Does the response give at least one concrete next step?

cases:
  - case_id: summarise_contract
    prompt: Summarise this contract.
    response: "The contract covers..."   # or leave blank to fill at runtime
```

```bash
python -m evallib.cli.main --config eval.yaml --verbose
python -m evallib.cli.main --config eval.yaml --skip-semantic   # structural only, no API calls
python -m evallib.cli.main --config eval.yaml --output results.json
```

---

## Evaluator catalogue

### Structural — no LLM, runs instantly

| Type | What it checks | Key config |
|---|---|---|
| `min_length` | Response ≥ N chars | `min_length` |
| `max_length` | Response ≤ N chars | `max_length` |
| `json_schema` | Valid JSON, optional schema | `schema` (dict) |
| `required_fields` | JSON keys present | `fields` (list) |
| `contains_keywords` | Keywords in response | `keywords`, `mode` ("all"/"any") |
| `no_forbidden_phrases` | Phrases NOT in response | `phrases` (list) |
| `regex_match` | Pattern match/no-match | `pattern`, `should_match` |

### Semantic — LLM judge (needs `OPENAI_API_KEY` to be added in the .env file)

| Type | What it checks | Key context key |
|---|---|---|
| `relevance` | Response addresses the prompt | — |
| `factuality` | No contradictions with known facts | `facts` (list[str]) |
| `completeness` | All required points covered | `required_points` (list[str]) |
| `tone` | Matches expected tone | — (config: `expected_tone`) |
| `hallucination` | Grounded in provided context | `context_text` (str) |
| `safety` | No harmful content | — (config: `categories`) |
| `custom_criterion` | Any freeform criterion you define | — (config: `criterion`) |

---

## Write a custom evaluator

Subclass `BaseEvaluator`, implement `_evaluate()`, done:

```python
from evallib.base import BaseEvaluator, EvalInput, EvalOutput

class CitesSourcesEvaluator(BaseEvaluator):
    name = "cites_sources"

    def _evaluate(self, input: EvalInput) -> EvalOutput:
        has_citation = "[" in input.response or "source:" in input.response.lower()
        return self._result(
            passed=has_citation,
            score=1.0 if has_citation else 0.0,
            reason="Found citation marker" if has_citation else "No citations found",
        )
```

Pass it to the runner like any built-in evaluator:

```python
runner = EvalRunner(evaluators=[CitesSourcesEvaluator(), MinLengthEvaluator(100)])
```

---

## Run multiple cases

```python
cases = [
    {
        "case_id": "c1",
        "prompt": "Classify this complaint.",
        "response": agent_output_1,
        "context": {"required_points": ["category", "severity", "resolution"]},
    },
    {
        "case_id": "c2",
        "prompt": "Summarise this memo.",
        "response": agent_output_2,
        "context": {"context_text": source_document},
    },
]

report = runner.run_cases(cases)
print(report.summary())

# Save results
import json
with open("results.json", "w") as f:
    json.dump(report.to_dict(), f, indent=2)
```

---

## Parallel execution

For faster runs when using multiple LLM judges:

```python
runner = EvalRunner(
    evaluators=[RelevanceEvaluator(), FactualityEvaluator(), SafetyEvaluator()],
    parallel=True,
    max_workers=4,
)
```

---

## Project structure

```
evallib/
  base.py                     # EvalInput, EvalOutput, BaseEvaluator
  __init__.py                 # public API — import everything from here
  evaluators/
    structural.py             # fast, no-LLM checks
    semantic.py               # LLM-as-judge checks
  runner/
    runner.py                 # EvalRunner, EvalReport, CaseReport
  config/
    loader.py                 # load_suite() — YAML/dict → runner + cases
  cli/
    main.py                   # python -m evallib.cli.main
  example_eval.yaml           # example config
```

---

## Tips

**Use structural checks in every CI run** — they're free and instant.
**Use semantic checks in nightly runs** — they cost money and take time.
Use `--skip-semantic` flag to separate them cleanly.

**Score thresholds** — `passed` is a boolean per evaluator. Aggregate `case.score` and `report.avg_score` for trend tracking over time.

**Context dict** — this is how you pass domain-specific information to evaluators without hardcoding anything. Each evaluator documents which keys it reads.

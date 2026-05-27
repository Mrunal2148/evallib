

from __future__ import annotations

from typing import Any

from evallib.base import BaseEvaluator
from evallib.runner.runner import EvalRunner


# Evaluator registry

def _build_evaluator(spec: dict) -> BaseEvaluator:
    from evallib.evaluators.structural import (
        MinLengthEvaluator,
        MaxLengthEvaluator,
        JSONSchemaEvaluator,
        RequiredFieldsEvaluator,
        ContainsKeywordsEvaluator,
        NoForbiddenPhrasesEvaluator,
        RegexMatchEvaluator,
    )
    from evallib.evaluators.semantic import (
        RelevanceEvaluator,
        FactualityEvaluator,
        CompletenessEvaluator,
        ToneEvaluator,
        HallucinationEvaluator,
        SafetyEvaluator,
        CustomCriterionEvaluator,
    )

    REGISTRY: dict[str, type[BaseEvaluator]] = {
        # Structural
        "min_length": MinLengthEvaluator,
        "max_length": MaxLengthEvaluator,
        "json_schema": JSONSchemaEvaluator,
        "required_fields": RequiredFieldsEvaluator,
        "contains_keywords": ContainsKeywordsEvaluator,
        "no_forbidden_phrases": NoForbiddenPhrasesEvaluator,
        "regex_match": RegexMatchEvaluator,
        # Semantic
        "relevance": RelevanceEvaluator,
        "factuality": FactualityEvaluator,
        "completeness": CompletenessEvaluator,
        "tone": ToneEvaluator,
        "hallucination": HallucinationEvaluator,
        "safety": SafetyEvaluator,
        "custom_criterion": CustomCriterionEvaluator,
    }

    ev_type = spec.get("type")
    if not ev_type:
        raise ValueError(f"Evaluator spec missing 'type': {spec}")

    cls = REGISTRY.get(ev_type)
    if cls is None:
        raise ValueError(
            f"Unknown evaluator type '{ev_type}'. "
            f"Available: {sorted(REGISTRY.keys())}"
        )

    # Build kwargs — strip 'type' key, pass the rest
    kwargs = {k: v for k, v in spec.items() if k != "type"}
    return cls(**kwargs)


def load_suite(source: str | dict) -> tuple[EvalRunner, list[dict]]:
    if isinstance(source, str):
        try:
            import yaml
        except ImportError:
            raise ImportError("pyyaml required for YAML loading: pip install pyyaml")
        with open(source) as f:
            config = yaml.safe_load(f)
    else:
        config = source

    suite_name = config.get("suite_name", "unnamed_suite")
    parallel = config.get("parallel", False)
    max_workers = config.get("max_workers", 4)

    evaluator_specs = config.get("evaluators", [])
    if not evaluator_specs:
        raise ValueError("No evaluators defined in config")

    evaluators = [_build_evaluator(spec) for spec in evaluator_specs]

    runner = EvalRunner(
        evaluators=evaluators,
        suite_name=suite_name,
        parallel=parallel,
        max_workers=max_workers,
    )

    cases = config.get("cases", [])
    return runner, cases


def from_dict(config: dict) -> tuple[EvalRunner, list[dict]]:
    return load_suite(config)

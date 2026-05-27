from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


# Data contracts

@dataclass
class EvalInput:
    prompt: str
    response: str
    context: dict[str, Any] = field(default_factory=dict)


@dataclass
class EvalOutput:
    evaluator: str
    passed: bool
    score: float
    reason: str
    latency_ms: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if not 0.0 <= self.score <= 1.0:
            raise ValueError(f"score must be in [0.0, 1.0], got {self.score}")


# Base evaluator

class BaseEvaluator(ABC):
    name: str = "base_evaluator"

    def evaluate(self, input: EvalInput) -> EvalOutput:
        """Public entry point. Calls _evaluate() and injects latency."""
        t0 = time.time()
        result = self._evaluate(input)
        result.latency_ms = round((time.time() - t0) * 1000)
        return result

    @abstractmethod
    def _evaluate(self, input: EvalInput) -> EvalOutput:
        """Implement evaluation logic here."""

    def _result(
        self,
        passed: bool,
        score: float,
        reason: str,
        metadata: dict | None = None,
    ) -> EvalOutput:
        return EvalOutput(
            evaluator=self.name,
            passed=passed,
            score=score,
            reason=reason,
            metadata=metadata or {},
        )

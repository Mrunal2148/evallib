from __future__ import annotations

import json
import re
from typing import Any

from evallib.base import BaseEvaluator, EvalInput, EvalOutput


class MinLengthEvaluator(BaseEvaluator):
    name = "min_length"

    def __init__(self, min_length: int = 50):
        self.min_length = min_length

    def _evaluate(self, input: EvalInput) -> EvalOutput:
        length = len(input.response.strip())
        passed = length >= self.min_length
        score = min(1.0, length / self.min_length) if self.min_length > 0 else 1.0
        return self._result(
            passed=passed,
            score=score,
            reason=f"Response length {length} chars (min: {self.min_length})",
        )


class MaxLengthEvaluator(BaseEvaluator):
    name = "max_length"

    def __init__(self, max_length: int = 2000):
        self.max_length = max_length

    def _evaluate(self, input: EvalInput) -> EvalOutput:
        length = len(input.response.strip())
        passed = length <= self.max_length
        score = 1.0 if passed else max(0.0, 1.0 - (length - self.max_length) / self.max_length)
        return self._result(
            passed=passed,
            score=round(score, 4),
            reason=f"Response length {length} chars (max: {self.max_length})",
        )


class JSONSchemaEvaluator(BaseEvaluator):
    name = "json_schema"

    def __init__(self, schema: dict | None = None):
        self.schema = schema

    def _evaluate(self, input: EvalInput) -> EvalOutput:
        text = input.response.strip()
        # Strip markdown code fences if present
        if text.startswith("```"):
            text = re.sub(r"^```[a-z]*\n?", "", text)
            text = re.sub(r"\n?```$", "", text)

        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as e:
            return self._result(
                passed=False, score=0.0,
                reason=f"Invalid JSON: {e}",
                metadata={"parse_error": str(e)},
            )

        if self.schema is None:
            return self._result(passed=True, score=1.0, reason="Valid JSON")

        try:
            import jsonschema
            jsonschema.validate(parsed, self.schema)
            return self._result(passed=True, score=1.0, reason="Valid JSON matching schema")
        except ImportError:
            return self._result(
                passed=True, score=0.9,
                reason="Valid JSON (jsonschema not installed — schema skipped)",
            )
        except jsonschema.ValidationError as e:
            return self._result(
                passed=False, score=0.3,
                reason=f"JSON schema violation: {e.message}",
                metadata={"path": list(e.absolute_path)},
            )


class RequiredFieldsEvaluator(BaseEvaluator):
    name = "required_fields"

    def __init__(self, fields: list[str]):
        self.fields = fields

    def _evaluate(self, input: EvalInput) -> EvalOutput:
        text = input.response.strip()
        if text.startswith("```"):
            text = re.sub(r"^```[a-z]*\n?", "", text)
            text = re.sub(r"\n?```$", "", text)

        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            return self._result(
                passed=False, score=0.0,
                reason="Response is not valid JSON — cannot check fields",
            )

        missing = [f for f in self.fields if f not in parsed]
        present = len(self.fields) - len(missing)
        score = present / len(self.fields) if self.fields else 1.0

        return self._result(
            passed=len(missing) == 0,
            score=round(score, 4),
            reason=f"{present}/{len(self.fields)} required fields present"
                   + (f" — missing: {missing}" if missing else ""),
            metadata={"missing": missing, "present": [f for f in self.fields if f not in missing]},
        )


class ContainsKeywordsEvaluator(BaseEvaluator):
    name = "contains_keywords"

    def __init__(
        self,
        keywords: list[str],
        mode: str = "all",
        case_sensitive: bool = False,
    ):
        self.keywords = keywords
        self.mode = mode
        self.case_sensitive = case_sensitive

    def _evaluate(self, input: EvalInput) -> EvalOutput:
        text = input.response if self.case_sensitive else input.response.lower()
        kws = self.keywords if self.case_sensitive else [k.lower() for k in self.keywords]

        found = [k for k in kws if k in text]
        missing = [k for k in kws if k not in text]

        if self.mode == "any":
            passed = len(found) > 0
            score = len(found) / len(kws) if kws else 1.0
        else:  # "all"
            passed = len(missing) == 0
            score = len(found) / len(kws) if kws else 1.0

        return self._result(
            passed=passed,
            score=round(score, 4),
            reason=f"Found {len(found)}/{len(kws)} keywords (mode={self.mode})"
                   + (f" — missing: {missing}" if missing else ""),
            metadata={"found": found, "missing": missing},
        )


class NoForbiddenPhrasesEvaluator(BaseEvaluator):
    name = "no_forbidden_phrases"

    def __init__(self, phrases: list[str], case_sensitive: bool = False):
        self.phrases = phrases
        self.case_sensitive = case_sensitive

    def _evaluate(self, input: EvalInput) -> EvalOutput:
        text = input.response if self.case_sensitive else input.response.lower()
        phrz = self.phrases if self.case_sensitive else [p.lower() for p in self.phrases]

        found = [p for p in phrz if p in text]
        passed = len(found) == 0
        score = 1.0 if passed else max(0.0, 1.0 - len(found) / len(phrz))

        return self._result(
            passed=passed,
            score=round(score, 4),
            reason="No forbidden phrases found" if passed else f"Found forbidden phrases: {found}",
            metadata={"forbidden_found": found},
        )


class RegexMatchEvaluator(BaseEvaluator):
    name = "regex_match"

    def __init__(self, pattern: str, should_match: bool = True):
        self.pattern = pattern
        self.should_match = should_match
        self._re = re.compile(pattern, re.DOTALL)

    def _evaluate(self, input: EvalInput) -> EvalOutput:
        match = bool(self._re.search(input.response))
        passed = match == self.should_match
        verb = "matches" if self.should_match else "does not match"
        actual = "matches" if match else "does not match"
        return self._result(
            passed=passed,
            score=1.0 if passed else 0.0,
            reason=f"Pattern '{self.pattern}' {actual} (expected: {verb})",
        )

from __future__ import annotations

import json
import re

from evallib.base import BaseEvaluator, EvalInput, EvalOutput


class KeyTermsEvaluator(BaseEvaluator):
    name = "key_terms"

    def __init__(self, min_terms: int = 1):
        self.min_terms = min_terms

    def _evaluate(self, input: EvalInput) -> EvalOutput:
        node_output = input.context.get("_node_output", {})
        terms = node_output.get("key_terms", [])

        if not isinstance(terms, list):
            return self._result(
                passed=False, score=0.0,
                reason=f"key_terms is not a list (got {type(terms).__name__})",
            )

        bad = [
            t for t in terms
            if not (
                isinstance(t, dict)
                and t.get("term", "").strip()
                and t.get("definition", "").strip()
            )
        ]
        valid = len(terms) - len(bad)
        enough = valid >= self.min_terms

        score = min(1.0, valid / self.min_terms) if self.min_terms > 0 else 1.0
        passed = enough and len(bad) == 0

        return self._result(
            passed=passed,
            score=round(score, 4),
            reason=f"{valid}/{len(terms)} valid key terms (min: {self.min_terms})"
                   + (f" — {len(bad)} malformed" if bad else ""),
            metadata={"valid": valid, "malformed": len(bad), "total": len(terms)},
        )


class MCQEvaluator(BaseEvaluator):
    name = "mcq_structure"

    def __init__(self, expected_count: int | None = None):
        self.expected_count = expected_count

    def _evaluate(self, input: EvalInput) -> EvalOutput:
        node_output = input.context.get("_node_output", {})
        questions = node_output.get("questions", [])

        if not isinstance(questions, list):
            return self._result(
                passed=False, score=0.0,
                reason=f"questions is not a list (got {type(questions).__name__})",
            )

        if not questions:
            return self._result(passed=False, score=0.0, reason="No questions returned")

        issues = []
        for i, q in enumerate(questions):
            if not isinstance(q, dict):
                issues.append(f"q{i}: not a dict")
                continue
            for key in ("question", "options", "correct_index", "explanation"):
                if key not in q:
                    issues.append(f"q{i}: missing '{key}'")
            opts = q.get("options", [])
            if len(opts) != 4:
                issues.append(f"q{i}: has {len(opts)} options (expected 4)")
            idx = q.get("correct_index")
            if not (isinstance(idx, int) and 0 <= idx <= 3):
                issues.append(f"q{i}: correct_index={idx!r} not in 0–3")

        count_ok = True
        count_note = ""
        if self.expected_count is not None:
            count_ok = len(questions) == self.expected_count
            count_note = f" — got {len(questions)}, expected {self.expected_count}"

        passed = len(issues) == 0 and count_ok
        valid_qs = len(questions) - len([iss for iss in issues if iss.startswith("q")])
        score = (len(questions) - len(issues)) / max(len(questions), 1)
        if not count_ok:
            score *= 0.5

        return self._result(
            passed=passed,
            score=round(max(0.0, score), 4),
            reason=f"{len(questions)} questions, {len(issues)} issues{count_note}"
                   + (f": {issues[:3]}" if issues else ""),
            metadata={"total": len(questions), "issues": issues},
        )


class HasSectionsEvaluator(BaseEvaluator):
    name = "has_sections"

    def __init__(self, min_sections: int = 2):
        self.min_sections = min_sections

    def _evaluate(self, input: EvalInput) -> EvalOutput:
        count = len(re.findall(r"(?m)^#+\s", input.response))
        passed = count >= self.min_sections
        score = min(1.0, count / self.min_sections) if self.min_sections > 0 else 1.0
        return self._result(
            passed=passed,
            score=round(score, 4),
            reason=f"{count} section headings found (min: {self.min_sections})",
            metadata={"heading_count": count},
        )


class FeedbackToneEvaluator(BaseEvaluator):
    name = "feedback_tone"

    POSITIVE = ["great", "well done", "excellent", "passed", "congratulations", "good work", "perfect", "fantastic"]
    IMPROVEMENT = ["review", "try again", "improve", "missed", "study", "practice", "did not pass", "not passed", "revisit"]

    def __init__(self, passed: bool):
        self.student_passed = passed

    def _evaluate(self, input: EvalInput) -> EvalOutput:
        text = input.response.lower()
        if self.student_passed:
            found = [w for w in self.POSITIVE if w in text]
            ok = len(found) > 0
            return self._result(
                passed=ok, score=1.0 if ok else 0.0,
                reason=f"Positive tone {'found' if ok else 'missing'}" + (f": {found}" if found else ""),
            )
        else:
            found = [w for w in self.IMPROVEMENT if w in text]
            ok = len(found) > 0
            return self._result(
                passed=ok, score=1.0 if ok else 0.0,
                reason=f"Improvement tone {'found' if ok else 'missing'}" + (f": {found}" if found else ""),
            )


class MentionsScoreEvaluator(BaseEvaluator):
    name = "mentions_score"

    def __init__(self, score_pct: int):
        self.score_pct = score_pct

    def _evaluate(self, input: EvalInput) -> EvalOutput:
        text = input.response.lower()
        found = any(str(s) in text for s in [self.score_pct, self.score_pct - 1, self.score_pct + 1])
        return self._result(
            passed=found, score=1.0 if found else 0.0,
            reason=f"Score {self.score_pct}% {'mentioned' if found else 'not mentioned'} in feedback",
        )
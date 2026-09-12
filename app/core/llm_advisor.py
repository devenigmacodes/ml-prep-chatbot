"""
The LLM advisor is deliberately NOT the primary decision-maker — the rule
engine is. This module is only invoked for specific edge cases where a fixed
rule would be guessing, e.g.:
  - A column profiled as "categorical" but with high cardinality: one-hot,
    ordinal, frequency, or hashing encoding?
  - A column that looks like it could be an identifier OR a meaningful
    categorical (e.g. "zip_code") — drop it or keep it?
  - Ambiguous datetime columns — extract features, or drop entirely?
  - Conflicting signals (e.g. column profiled "numeric" but actually a
    disguised categorical, like a product code stored as an integer).

Calls are scoped tightly: one column + a short profile, never the whole
dataset, to keep this fast, cheap, and auditable.
"""
import json
from typing import Any, Dict, Optional

from app.config import settings

try:
    import anthropic
except ImportError:
    anthropic = None


class LLMAdvisor:
    def __init__(self):
        self.enabled = settings.LLM_ENABLED and anthropic is not None
        self._client = None
        if self.enabled:
            self._client = anthropic.Anthropic(api_key=settings.ANTHROPIC_API_KEY)

    def resolve_ambiguous_column(
        self,
        column_profile: Dict[str, Any],
        algorithm: str,
        task_type: Optional[str],
    ) -> Dict[str, Any]:
        """
        Returns a dict like:
        {"action": "drop" | "onehot" | "ordinal" | "frequency_encode" |
                    "extract_datetime_features" | "keep_as_is",
         "reason": "..."}
        Falls back to a safe deterministic default if the LLM is disabled
        or the call fails — this path must never crash the pipeline.
        """
        fallback = self._fallback(column_profile)

        if not self.enabled:
            return fallback

        prompt = self._build_prompt(column_profile, algorithm, task_type)

        try:
            response = self._client.messages.create(
                model=settings.LLM_MODEL,
                max_tokens=settings.LLM_MAX_TOKENS,
                system=(
                    "You are a data preprocessing advisor inside an automated ML "
                    "pipeline. You will be given a single column's profile and the "
                    "target algorithm. Respond with ONLY a JSON object, no prose, "
                    "no markdown fences: "
                    '{"action": "<one of: drop, onehot, ordinal, frequency_encode, '
                    'extract_datetime_features, keep_as_is>", "reason": "<one short sentence>"}'
                ),
                messages=[{"role": "user", "content": prompt}],
            )
            text = "".join(
                block.text for block in response.content if getattr(block, "type", "") == "text"
            ).strip()
            text = text.replace("```json", "").replace("```", "").strip()
            parsed = json.loads(text)
            if "action" not in parsed or "reason" not in parsed:
                return fallback
            return parsed
        except Exception:
            return fallback

    def _build_prompt(self, column_profile: Dict[str, Any], algorithm: str, task_type: Optional[str]) -> str:
        return (
            f"Algorithm: {algorithm}\n"
            f"Task type: {task_type or 'unspecified'}\n"
            f"Column profile: {json.dumps(column_profile, default=str)}\n\n"
            "Decide the best preprocessing action for this single column given "
            "the target algorithm."
        )

    @staticmethod
    def _fallback(column_profile: Dict[str, Any]) -> Dict[str, Any]:
        """Deterministic safety net if the LLM path is unavailable."""
        inferred = column_profile.get("inferred_type")
        if inferred == "identifier":
            return {"action": "drop", "reason": "Identifier columns carry no generalizable signal (fallback rule)."}
        if inferred == "datetime":
            return {"action": "extract_datetime_features", "reason": "Default to extracting year/month/day/weekday (fallback rule)."}
        if inferred == "categorical" and column_profile.get("cardinality_flag") == "high":
            return {"action": "frequency_encode", "reason": "High-cardinality categoricals default to frequency encoding to avoid dimensionality blowup (fallback rule)."}
        if inferred == "text":
            return {"action": "drop", "reason": "Free text needs NLP-specific handling outside this pipeline's scope (fallback rule)."}
        return {"action": "keep_as_is", "reason": "No ambiguity detected; default pass-through (fallback rule)."}


advisor = LLMAdvisor()

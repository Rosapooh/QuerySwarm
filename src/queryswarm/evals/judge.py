"""LLM-as-judge: grades an answer against the item's key points and a fixed rubric.

The judge is blind: it never learns which system produced the answer.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from .. import config
from ..gemini import GeminiLLM
from ..llm import LLM
from .dataset import EvalItem

SYSTEM = """You are a strict, impartial grader of AI answers.
You get a query, a list of key points a correct answer must contain, and an answer.

1. For EACH key point, in the given order, decide whether the answer covers it correctly.
   A point with a wrong number or a wrong fact is NOT covered. Numbers within the stated
   tolerance (or within 1% if none is given) count as correct.
2. Score the answer from 1 to 5 on:
   - correctness: no factual or calculation errors anywhere, including beyond the key points
   - completeness: answers every part of the query
   - clarity: well organised, concise, easy to act on
3. Give an overall score from 1 to 10.
Judge only the content. Ignore length unless it hurts clarity. Do not reward confident tone."""


class KeyPointCheck(BaseModel):
    point: str
    covered: bool
    note: str = Field(description="Brief justification, quoting the answer where possible.")


class Verdict(BaseModel):
    key_points: list[KeyPointCheck]
    correctness: int = Field(description="1-5")
    completeness: int = Field(description="1-5")
    clarity: int = Field(description="1-5")
    overall: int = Field(description="1-10")
    rationale: str

    def clamped(self) -> Verdict:
        def clamp(v: int, hi: int) -> int:
            return max(1, min(hi, v))

        return self.model_copy(
            update={
                "correctness": clamp(self.correctness, 5),
                "completeness": clamp(self.completeness, 5),
                "clarity": clamp(self.clarity, 5),
                "overall": clamp(self.overall, 10),
            }
        )

    def coverage(self, expected: int) -> float:
        """Share of key points covered, out of the number the item actually has."""
        covered = sum(k.covered for k in self.key_points[:expected])
        return covered / expected if expected else 0.0


class Judge:
    name = "judge"

    async def grade(self, item: EvalItem, answer: str, llm: LLM) -> Verdict:
        points = "\n".join(f"{i}. {p}" for i, p in enumerate(item.key_points, 1))
        prompt = f"Query:\n{item.query}\n\nKey points:\n{points}\n\nAnswer to grade:\n{answer}"
        verdict = await llm.parse(
            agent=self.name, system=SYSTEM, prompt=prompt, schema=Verdict, effort="high"
        )
        return verdict.clamped()


# Five levels per question, worst to best.
RUBRIC: dict[str, tuple[str, list[str]]] = {
    "correctness": (
        "How factually and numerically correct is the answer?",
        ["Mostly wrong", "Several errors", "One significant error", "Minor slips only", "No errors"],
    ),
    "completeness": (
        "How completely does the answer address every part of the query?",
        ["Barely", "Misses major parts", "Misses one part", "Misses minor details", "Covers everything"],
    ),
    "clarity": (
        "How clear, organised and concise is the answer?",
        ["Unusable", "Hard to follow", "Acceptable", "Clear", "Very clear and easy to act on"],
    ),
    "overall": (
        "Overall, how good is this answer, ignoring its length and confident tone?",
        ["Very poor", "Poor", "Adequate", "Good", "Excellent"],
    ),
}


class DecisionJudge:
    """Grades with a Gemini Decision model, which returns probabilities and scores instead of text.

    Blind like Judge, and a different model from the one that wrote the answer.
    """

    name = "judge"

    async def grade(self, item: EvalItem, answer: str, llm: GeminiLLM) -> Verdict:
        questions: dict[str, dict] = {
            f"point_{i}": {
                "type": "noul",
                "instructions": "Does the answer correctly cover this key point? A wrong number or fact "
                f"means no; numbers within 1% (or the stated tolerance) count as correct. Key point: {point}",
            }
            for i, point in enumerate(item.key_points)
        }
        for name, (question, levels) in RUBRIC.items():
            questions[name] = {"type": "score", "instructions": question, "criteria": levels}

        text = f"Query:\n{item.query}\n\nAnswer to grade:\n{answer}"
        answers = await llm.decide(agent=self.name, text=text, questions=questions)

        def scaled(name: str, top: int) -> int:
            """Map the expected level (0 to 4) onto 1..top."""
            return round(1 + answers[name]["score"] / 4 * (top - 1))

        points = []
        for i, point in enumerate(item.key_points):
            p = answers[f"point_{i}"]["noul"]
            points.append(KeyPointCheck(point=point, covered=p >= 0.5, note=f"P(covered)={p:.2f}"))
        return Verdict(
            key_points=points,
            correctness=scaled("correctness", 5),
            completeness=scaled("completeness", 5),
            clarity=scaled("clarity", 5),
            overall=scaled("overall", 10),
            rationale=f"Scored by {config.GEMINI_JUDGE_MODEL}, which gives no written explanation.",
        ).clamped()


def default_judge() -> Judge | DecisionJudge:
    return DecisionJudge() if config.PROVIDER == "gemini" else Judge()

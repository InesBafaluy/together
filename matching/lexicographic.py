"""Maximize coverage first and total pair score second."""

from collections.abc import Callable, Sequence

from model.candidates import CandidatePair

from .max_coverage import max_coverage_match


# Select the highest-scoring matching among those that match the most students.
def lexicographic_match(
    candidates: Sequence[CandidatePair],
    pair_score: Callable[[CandidatePair], int] | Sequence[Callable[[CandidatePair], int]],
) -> list[CandidatePair]:
    """Maximize coverage, then compare the sum of each score in the supplied order."""
    scores = (pair_score,) if callable(pair_score) else pair_score
    return max_coverage_match(candidates, score_functions=scores)

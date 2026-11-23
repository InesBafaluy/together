"""Maximize coverage first and total pair score second."""

from collections.abc import Callable, Sequence

from model.candidates import CandidatePair

from .max_coverage import max_coverage_match


# Select the highest-scoring matching among those that match the most students.
def lexicographic_match(
    candidates: Sequence[CandidatePair],
    pair_score: Callable[[CandidatePair], int],
) -> list[CandidatePair]:
    """Use a caller-supplied integer score for each candidate pair."""
    return max_coverage_match(candidates, pair_score=pair_score)

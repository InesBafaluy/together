"""Measure coverage and waiting time for a matching."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from model.candidates import CandidatePair
from model.users import TripRequest
from model.utility import waiting_time_score


@dataclass(frozen=True)
class MatchingMetrics:
    """Summarize outcomes for one algorithm on one batch of requests."""

    matched_students: int
    match_rate: float
    average_wait_minutes: float | None


# Measure how many students were matched and how long they waited.
def evaluate_matching(
    matches: Iterable[CandidatePair], requests_by_student: Mapping[str, TripRequest]
) -> MatchingMetrics:
    """Evaluate disjoint pairs against all requests in the batch."""
    matched_students = 0
    total_wait_seconds = 0
    for pair in matches:
        matched_students += len(pair.student_ids)
        # The score is negative because shorter waits are better. Undo that sign.
        total_wait_seconds -= waiting_time_score(pair, requests_by_student)

    # Coverage includes every request. Average wait uses only matched students.
    total_students = len(requests_by_student)
    match_rate = matched_students / total_students if total_students else 0.0
    average_wait = total_wait_seconds / matched_students / 60 if matched_students else None
    return MatchingMetrics(matched_students, match_rate, average_wait)

"""Measure coverage, time, and cost for a matching."""

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import timedelta
from math import ceil

from model.candidates import CandidatePair
from model.users import TripRequest
from model.utility import pickup_walk_start, waiting_time_score


@dataclass(frozen=True)
class MatchingMetrics:
    """Summarize outcomes for one algorithm on one batch of requests."""

    matched_students: int
    match_rate: float
    average_wait_minutes: float | None
    average_utility_euros: float | None = None
    average_itinerary_minutes: float | None = None
    average_fare_euros: float | None = None
    average_walk_minutes: float | None = None
    wait_samples_seconds: tuple[int, ...] = ()
    time_saved_samples_seconds: tuple[int, ...] = ()

    # Use the nearest-rank percentile across individual students.
    @property
    def p90_wait_minutes(self) -> float | None:
        samples = sorted(self.wait_samples_seconds)
        return samples[ceil(0.9 * len(samples)) - 1] / 60 if samples else None

    # Positive savings mean the student arrived earlier by sharing.
    @property
    def average_time_saved_minutes(self) -> float | None:
        samples = self.time_saved_samples_seconds
        return sum(samples) / len(samples) / 60 if samples else None

    # Count slower trips only among students who have a solo comparison.
    @property
    def slower_share(self) -> float | None:
        samples = self.time_saved_samples_seconds
        return sum(value < 0 for value in samples) / len(samples) if samples else None


@dataclass(frozen=True)
class PairOutcome:
    """Hold the fare, ride time, and utility totals for both students."""

    fare_cents: int
    ride_minutes: int
    utility_score: int
    itinerary_seconds: int | None = None
    time_saved_seconds: tuple[int, ...] = ()
    detour_seconds: int = 0


# Measure how many students were matched and how long they waited.
def evaluate_matching(
    matches: Iterable[CandidatePair], requests_by_student: Mapping[str, TripRequest],
    *,
    pair_outcome: Callable[[CandidatePair], PairOutcome] | None = None,
) -> MatchingMetrics:
    """Evaluate disjoint pairs against all requests in the batch."""
    matched_students = 0
    total_wait_seconds = 0
    total_walk_seconds = 0
    total_itinerary_seconds = 0
    total_fare_cents = 0
    total_utility_score = 0
    waits = []
    time_saved = []
    for pair in matches:
        matched_students += len(pair.student_ids)
        # The score is negative because shorter waits are better. Undo that sign.
        wait_seconds = -waiting_time_score(pair, requests_by_student)
        total_wait_seconds += wait_seconds
        waits.extend(
            (pair.departure_window[0] - pickup_walk_start(pair, requests_by_student[student]))
            // timedelta(seconds=1) - walk
            for student, walk in zip(pair.student_ids, pair.pickup_walk_seconds)
        )
        walk_seconds = sum(pair.pickup_walk_seconds)
        total_walk_seconds += walk_seconds
        if pair_outcome is not None:
            outcome = pair_outcome(pair)
            time_saved.extend(outcome.time_saved_seconds)
            itinerary_seconds = outcome.itinerary_seconds
            if itinerary_seconds is None:
                # Include time at the origin in total elapsed time, separately from pickup wait.
                itinerary_seconds = 60 * outcome.ride_minutes + sum(
                    (pair.departure_window[0] - requests_by_student[student].earliest_departure)
                    // timedelta(seconds=1) for student in pair.student_ids
                )
            total_itinerary_seconds += itinerary_seconds
            total_fare_cents += outcome.fare_cents
            total_utility_score += outcome.utility_score

    # Coverage includes every request. Average wait uses only matched students.
    total_students = len(requests_by_student)
    match_rate = matched_students / total_students if total_students else 0.0
    average_wait = total_wait_seconds / matched_students / 60 if matched_students else None
    average_walk = total_walk_seconds / matched_students / 60 if matched_students else None
    if not matched_students or pair_outcome is None:
        return MatchingMetrics(
            matched_students, match_rate, average_wait, average_walk_minutes=average_walk,
            wait_samples_seconds=tuple(waits),
        )
    return MatchingMetrics(
        matched_students,
        match_rate,
        average_wait,
        average_utility_euros=total_utility_score / 6000 / matched_students,
        average_itinerary_minutes=total_itinerary_seconds / 60 / matched_students,
        average_fare_euros=total_fare_cents / 100 / matched_students,
        average_walk_minutes=average_walk,
        wait_samples_seconds=tuple(waits),
        time_saved_samples_seconds=tuple(time_saved),
    )

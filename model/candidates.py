"""Find pairs with a shared departure window and an acceptable transport mode."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from itertools import combinations

from .feasibility import (
    shared_departure_window,
    shared_transport_modes,
    taxi_shares_fit_budgets,
)
from .users import TripRequest


@dataclass(frozen=True)
class CandidatePair:
    """Store a possible pair before checking its route and price."""

    student_ids: tuple[str, str]
    departure_window: tuple[datetime, datetime]
    transport_mode: str
    # Taxi shares follow student_ids in the same order. None means no priced split.
    taxi_shares_cents: tuple[int, int] | None = None


# Generate one preliminary candidate per pair and common transport mode.
def generate_candidate_pairs(
    requests: Sequence[TripRequest],
    *,
    taxi_fares_cents: Mapping[frozenset[str], int] | None = None,
) -> list[CandidatePair]:
    """Build options for one request per student, checking taxi quotes if supplied.

    With a fare mapping, taxi pairs need a quote and an affordable split.
    With no fare mapping, taxi pairs remain preliminary.
    """
    if len({request.student_id for request in requests}) != len(requests):
        raise ValueError("Provide at most one request per student.")

    candidates: list[CandidatePair] = []

    # combinations gives us A+B once, without also giving us B+A.
    for first, second in combinations(requests, 2):
        pair = (first, second)
        window = shared_departure_window(pair)
        if window is None:
            continue

        student_ids = (first.student_id, second.student_id)
        # Sort the set so the same inputs always produce the same option order.
        for mode in sorted(shared_transport_modes(pair)):
            taxi_shares = None
            if mode == "taxi" and taxi_fares_cents is not None:
                # A fare is for the pair, regardless of their order in requests.
                fare = taxi_fares_cents.get(frozenset(student_ids))
                if fare is None:
                    continue
                split = affordable_equal_taxi_split(first, second, fare)
                if split is None:
                    continue
                taxi_shares = (split[first.student_id], split[second.student_id])

            candidates.append(CandidatePair(student_ids, window, mode, taxi_shares))

    return candidates


# Split a quoted taxi fare between two students and keep it if both can pay.
def affordable_equal_taxi_split(
    first: TripRequest, second: TripRequest, fare_cents: int
) -> dict[str, int] | None:
    """Return each student's share in cents, or None if the split fails."""
    if type(fare_cents) is not int or fare_cents < 0:
        raise ValueError("The taxi fare must be a nonnegative integer in cents.")

    # Divide the fare into whole cents. An odd fare leaves one cent to assign.
    half, extra_cent = divmod(fare_cents, 2)
    shares = {first.student_id: half, second.student_id: half}

    # Try both ways to assign the extra cent before ruling out this split.
    shares[first.student_id] += extra_cent
    if taxi_shares_fit_budgets((first, second), shares):
        return shares

    if extra_cent:
        shares[first.student_id] -= extra_cent
        shares[second.student_id] += extra_cent
        if taxi_shares_fit_budgets((first, second), shares):
            return shares

    return None

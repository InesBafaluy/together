"""Find pairs with a shared departure window and an acceptable transport mode."""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from itertools import combinations

from .feasibility import shared_departure_window, shared_transport_modes
from .users import TripRequest


@dataclass(frozen=True)
class CandidatePair:
    """Store a possible pair before checking its route and price."""

    student_ids: tuple[str, str]
    departure_window: tuple[datetime, datetime]
    transport_mode: str


# Generate one preliminary candidate per pair and common transport mode.
def generate_candidate_pairs(requests: Sequence[TripRequest]) -> list[CandidatePair]:
    """Build options for a batch with one request per student."""
    if len({request.student_id for request in requests}) != len(requests):
        raise ValueError("Provide at most one request per student.")

    candidates: list[CandidatePair] = []

    # combinations gives us A+B once, without also giving us B+A.
    for first, second in combinations(requests, 2):
        pair = (first, second)
        window = shared_departure_window(pair)
        if window is None:
            continue

        # Sort the set so the same inputs always produce the same option order.
        for mode in sorted(shared_transport_modes(pair)):
            candidates.append(
                CandidatePair((first.student_id, second.student_id), window, mode)
            )

    return candidates

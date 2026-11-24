"""Score candidate pairs using fares, waiting time, and travel time."""

from collections.abc import Mapping
from datetime import timedelta

from .candidates import CandidatePair
from .meeting_points import MeetingPlan
from .users import TripRequest


# Score a pair by the combined wait from each student's earliest departure.
def waiting_time_score(
    candidate: CandidatePair, requests_by_student: Mapping[str, TripRequest]
) -> int:
    """Return the negative total wait in whole seconds for this candidate."""
    # Use the start of the shared window as the proposed departure time.
    departure, _ = candidate.departure_window
    total_wait = timedelta()

    for student_id, walk_seconds in zip(candidate.student_ids, candidate.pickup_walk_seconds):
        request = requests_by_student[student_id]
        # Count only the time spent waiting after arriving at the meeting point.
        arrival = request.earliest_departure + timedelta(seconds=walk_seconds)
        total_wait += departure - arrival

    # The matcher maximizes scores. A shorter wait gives a higher score.
    return -(total_wait // timedelta(seconds=1))


# Add both students' fare and time penalties, then negate the total for maximization.
def trip_utility_score(
    candidate: CandidatePair,
    requests_by_student: Mapping[str, TripRequest],
    *,
    fares_cents: tuple[int, int],
    travel_minutes: tuple[int, int],
    wait_cents_per_minute: int,
    travel_cents_per_minute: int,
) -> int:
    """Return negative generalized cost in units of one sixtieth of a cent.

    Fares and travel times follow the order of the candidate's student IDs.
    """
    inputs = (*fares_cents, *travel_minutes, wait_cents_per_minute, travel_cents_per_minute)
    if len(fares_cents) != 2 or len(travel_minutes) != 2:
        raise ValueError("Provide one fare and one travel time per student.")
    if any(type(value) is not int or value < 0 for value in inputs):
        raise ValueError("Fares, travel times, and weights must be nonnegative integers.")

    wait_seconds = -waiting_time_score(candidate, requests_by_student)
    travel_cost_cents = sum(travel_minutes) * travel_cents_per_minute

    # Scale everything by 60 to keep sub-minute waiting penalties as integers.
    total_cost = 60 * (sum(fares_cents) + travel_cost_cents)
    total_cost += wait_seconds * wait_cents_per_minute
    # Walking is travel time and uses the same per-minute weight as the ride.
    total_cost += sum(candidate.pickup_walk_seconds) * travel_cents_per_minute
    return -total_cost


# Score a routed transit trip using the full elapsed time and an extra solo-wait penalty.
def routed_transit_score(
    candidate: CandidatePair,
    *,
    plans: Mapping[CandidatePair, MeetingPlan],
    requests_by_student: Mapping[str, TripRequest],
    fare_cents_per_student: int,
    elapsed_cents_per_minute: int = 25,
    solo_wait_premium_cents_per_minute: int = 25,
) -> int:
    """Return negative generalized cost in units of one sixtieth of a cent."""
    plan = plans[candidate]
    elapsed_seconds = sum(
        (plan.comparison.shared.arrival - requests_by_student[student].earliest_departure)
        // timedelta(seconds=1)
        for student in candidate.student_ids
    )
    solo_wait_seconds = plan.solo_wait // timedelta(seconds=1)
    return -(
        len(candidate.student_ids) * fare_cents_per_student * 60
        + elapsed_cents_per_minute * elapsed_seconds
        + solo_wait_premium_cents_per_minute * solo_wait_seconds
    )

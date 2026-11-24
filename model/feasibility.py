"""Check the hard constraints for a proposed shared trip."""

from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta

from .users import TripRequest


# Check only the time each student waits at the pickup before the other arrives.
def pickup_wait_fits(
    first: TripRequest, second: TripRequest, first_arrival: datetime, second_arrival: datetime,
) -> bool:
    together = max(first_arrival, second_arrival)
    return all(
        request.max_pickup_wait_seconds is None
        or together - arrival <= timedelta(seconds=request.max_pickup_wait_seconds)
        for request, arrival in ((first, first_arrival), (second, second_arrival))
    )


# Find the range of times when everyone in the group can leave.
def shared_departure_window(
    requests: Sequence[TripRequest],
) -> tuple[datetime, datetime] | None:
    """Return the inclusive departure window shared by all requests, if any."""
    if not requests:
        raise ValueError("At least one trip request is required.")

    # Everyone must be ready before the group can leave.
    earliest = max(request.earliest_departure for request in requests)

    # The group must leave by the first deadline among its members.
    latest = min(request.latest_departure for request in requests)

    if earliest > latest:
        return None

    # Equal endpoints give the group exactly one possible departure time.
    return earliest, latest


# Find the transport modes that every student in the group would accept.
def shared_transport_modes(requests: Sequence[TripRequest]) -> set[str]:
    """Return the intersection of the students' acceptable modes."""
    if not requests:
        raise ValueError("At least one trip request is required.")

    # Start with the first student's modes, then keep only options each student allows.
    modes = set(requests[0].acceptable_modes)
    for request in requests[1:]:
        modes.intersection_update(request.acceptable_modes)
    return modes


# Check that each student would accept a taxi and can afford their proposed share.
def taxi_shares_fit_budgets(
    requests: Sequence[TripRequest], shares_by_student: Mapping[str, int]
) -> bool:
    """Check a proposed split with one nonnegative share in cents per student."""
    if not requests:
        raise ValueError("At least one trip request is required.")

    # Each student must appear once and have exactly one share in the proposed split.
    student_ids = {request.student_id for request in requests}
    if len(student_ids) != len(requests) or student_ids != shares_by_student.keys():
        raise ValueError("Provide exactly one taxi share per student in the group.")

    for request in requests:
        share = shares_by_student[request.student_id]
        if type(share) is not int or share < 0:
            raise ValueError("Taxi shares must be nonnegative integers in cents.")

    for request in requests:
        budget = request.max_taxi_share_cents
        # None means the student does not accept taxis. Equality is allowed.
        if budget is None or shares_by_student[request.student_id] > budget:
            return False
    return True

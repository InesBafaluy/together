"""Generate reusable transit candidates from routed meeting options."""

from collections.abc import Callable, Sequence
from functools import cache, partial
from itertools import combinations

from .candidates import CandidatePair
from .meeting_points import MeetingPlan, MeetingPoint, choose_meeting_point, halfway_point, nearby_venues
from .routing import Router
from .users import TripRequest, distance_metres


# Generate all eligible transit options once and retain their full routed itineraries.
def routed_options(
    requests: Sequence[TripRequest], route: Router, *, pickup_radius_m: int = 500,
    stations: Sequence[MeetingPoint] = (), station_limit_m: int = 200,
    on_rejection: Callable[[str, str, MeetingPoint, str], None] | None = None,
) -> dict[CandidatePair, MeetingPlan]:
    if pickup_radius_m < 0:
        raise ValueError("Pickup radius must be nonnegative.")
    if len({request.student_id for request in requests}) != len(requests):
        raise ValueError("Provide at most one request per student.")
    cached_route = cache(route)
    options: dict[CandidatePair, MeetingPlan] = {}

    for first, second in combinations(requests, 2):
        if not all("public_transport" in request.acceptable_modes for request in (first, second)):
            continue
        if first.destination != second.destination:
            continue
        if distance_metres(first.origin, second.origin) > pickup_radius_m:
            continue

        # Attach the student IDs to each meeting-point rejection for the caller.
        report_rejection = None
        if on_rejection is not None:
            report_rejection = partial(on_rejection, first.student_id, second.student_id)

        plans: list[MeetingPlan] = []
        choose_meeting_point(
            first, second, (*stations, *nearby_venues(first, second), halfway_point(first, second)),
            cached_route, station_limit_m=station_limit_m, on_feasible=plans.append,
            on_rejection=report_rejection,
        )
        # Retain the midpoint only when this pair has no viable named meeting spot.
        named_plans = [plan for plan in plans if not plan.point.is_midpoint]
        for plan in named_plans or plans:
            walks = plan.comparison.walks
            ready_together = max(walk.arrival for walk in walks)
            candidate = CandidatePair(
                (first.student_id, second.student_id),
                (ready_together, ready_together),
                "public_transport",
                pickup=plan.point.coordinates,
                pickup_walk_seconds=tuple(
                    int((walk.arrival - walk.departure).total_seconds()) for walk in walks
                ),
                pickup_name=plan.point.name,
            )
            options[candidate] = plan

    return options

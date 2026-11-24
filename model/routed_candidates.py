"""Generate reusable transit candidates from routed meeting options."""

from collections.abc import Callable, Sequence
from datetime import timedelta
from functools import cache, partial
from itertools import combinations

from .candidates import CandidatePair, affordable_equal_taxi_split
from .meeting_points import MeetingPlan, MeetingPoint, choose_meeting_point, halfway_point, nearby_venues
from .routing import Router
from .users import Coordinates, TripRequest, distance_metres


# Use the common boarding stop if close, or find where the two walking paths join.
def boarding_stop_meetup(
    first: TripRequest, second: TripRequest, route: Router, station_limit_m: int,
) -> MeetingPoint | None:
    solos = [route(r.origin, r.destination, r.earliest_departure, "transit", None)
             for r in (first, second)]
    if any(solo is None or solo.first_stop_coordinates is None for solo in solos):
        return None
    stop = solos[0].first_stop_coordinates
    if stop != solos[1].first_stop_coordinates:
        return None
    walks = [route(r.origin, stop, r.earliest_departure, "walk", None) for r in (first, second)]
    if any(walk is None or walk.distance_m is None for walk in walks):
        return None
    if all(walk.distance_m <= station_limit_m for walk in walks):
        legs = solos[0].transit_legs
        return MeetingPoint(legs[0].boarding_stop if legs else "Common boarding stop",
                            stop, is_station=True)
    if any(not walk.walk_path for walk in walks):
        return None
    second_path = set(walks[1].walk_path)
    for point in walks[0].walk_path:
        if point in second_path and distance_metres(point, stop) > 10:
            return MeetingPoint("On the walk to the boarding stop (public access unverified)",
                                point, is_midpoint=True)
    return None


# Generate all eligible transit options once and retain their full routed itineraries.
def routed_options(
    requests: Sequence[TripRequest], route: Router, *, pickup_radius_m: int = 500,
    stations: Sequence[MeetingPoint] = (), station_limit_m: int = 200,
    on_rejection: Callable[[str, str, str, MeetingPoint, str], None] | None = None,
    taxi_route: Router | None = None,
    taxi_fare: Callable[[Coordinates, Coordinates, timedelta, int], int] | None = None,
) -> dict[CandidatePair, MeetingPlan]:
    if pickup_radius_m < 0:
        raise ValueError("Pickup radius must be nonnegative.")
    if len({request.student_id for request in requests}) != len(requests):
        raise ValueError("Provide at most one request per student.")
    cached_route = cache(route)
    options: dict[CandidatePair, MeetingPlan] = {}

    for first, second in combinations(requests, 2):
        if first.destination != second.destination:
            continue
        if distance_metres(first.origin, second.origin) > pickup_radius_m:
            continue

        # Try named points first. Only seek a fallback when none works for this mode.
        venues = nearby_venues(first, second, radius_m=pickup_radius_m)
        for mode, router in (("transit", cached_route), ("taxi", taxi_route)):
            accepted = "public_transport" if mode == "transit" else mode
            if router is None or not all(accepted in r.acceptable_modes for r in (first, second)):
                continue
            # Tag the rejection so a venue tried in both modes gets two distinct explanations.
            report_rejection = (
                partial(on_rejection, first.student_id, second.student_id, accepted)
                if on_rejection is not None else None
            )
            plans: list[MeetingPlan] = []

            # Keep only pickup plans with an affordable split when a taxi fare applies.
            def collect(plan: MeetingPlan) -> None:
                shares = None
                ready = max(walk.arrival for walk in plan.comparison.walks)
                if mode == "taxi":
                    if taxi_fare is None:
                        return
                    shared = plan.comparison.shared
                    fare = taxi_fare(plan.point.coordinates, first.destination,
                                     shared.arrival - shared.departure, ready.hour)
                    split = affordable_equal_taxi_split(first, second, fare)
                    if split is None:
                        if report_rejection is not None:
                            report_rejection(
                                plan.point, f"€{fare / 100:.2f} cannot be split within the budgets "
                                f"of {first.student_id} (€{first.max_taxi_share_cents / 100:.2f}) "
                                f"and {second.student_id} (€{second.max_taxi_share_cents / 100:.2f}).",
                            )
                        return
                    shares = (split[first.student_id], split[second.student_id])
                else:
                    # The fallback must lead to the same stop both students were walking toward.
                    if plan.point.is_midpoint or (plan.point.is_station and plan.point not in stations):
                        solo = plan.comparison.solo[0]
                        if solo is None or plan.comparison.shared.first_stop_coordinates != solo.first_stop_coordinates:
                            if report_rejection is not None:
                                report_rejection(plan.point, "The shared route boards at a different stop.")
                            return
                candidate = CandidatePair(
                    (first.student_id, second.student_id), (ready, ready), accepted,
                    taxi_shares_cents=shares, pickup=plan.point.coordinates,
                    pickup_walk_seconds=tuple(
                        int((walk.arrival - walk.departure).total_seconds())
                        for walk in plan.comparison.walks
                    ),
                    pickup_name=plan.point.name,
                    pickup_walk_starts=tuple(walk.departure for walk in plan.comparison.walks),
                )
                options[candidate] = plan
                plans.append(plan)

            points = (*stations, *venues) if mode == "transit" else venues
            choose_meeting_point(first, second, points, router, station_limit_m=station_limit_m,
                                 on_feasible=collect, on_rejection=report_rejection, mode=mode)
            if plans:
                continue
            fallback = (boarding_stop_meetup(first, second, router, station_limit_m) if mode == "transit"
                        else halfway_point(first, second))
            if fallback is not None:
                choose_meeting_point(first, second, (fallback,), router, on_feasible=collect,
                                     station_limit_m=station_limit_m,
                                     on_rejection=report_rejection, mode=mode)
            elif report_rejection is not None:
                report_rejection(
                    MeetingPoint("On the walk to the boarding stop", first.origin),
                    "No suitable common boarding stop or shared walking point found.",
                )

    return options

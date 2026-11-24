"""Compare solo and shared journeys using a routing provider."""

from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import datetime, timedelta

from .feasibility import pickup_wait_fits, schedule_pickup_walks
from .users import Coordinates, TripRequest


@dataclass(frozen=True)
class TransitLeg:
    """One boarding and alighting on a scheduled transit service."""

    mode: str
    line: str | None
    boarding_stop: str
    alighting_stop: str
    departure: datetime
    arrival: datetime


@dataclass(frozen=True)
class Route:
    """A routed leg in local Paris time, with boarding time for transit."""

    departure: datetime
    arrival: datetime
    distance_m: int | None = None
    first_boarding: datetime | None = None
    transit_legs: tuple[TransitLeg, ...] = ()
    first_stop_coordinates: Coordinates | None = None
    walk_path: tuple[Coordinates, ...] = ()


Router = Callable[[Coordinates, Coordinates, datetime, str, datetime | None], Route | None]


@dataclass(frozen=True)
class RoutedComparison:
    """Store the two solo journeys, two pickup walks, and shared transit leg."""

    solo: tuple[Route | None, Route | None]
    walks: tuple[Route, Route]
    shared: Route


# Measure added journey time without including either student's wait before the meetup.
def travel_detour(request: TripRequest, walk: Route, shared: Route, solo: Route,
                  meetup: datetime) -> timedelta:
    shared_travel = walk.arrival - walk.departure + (shared.arrival - meetup)
    solo_travel = solo.arrival - request.earliest_departure
    return max(timedelta(), shared_travel - solo_travel)


# Route both students to a meeting point, then check the first shared transit service.
def compare_transit_pair(
    first: TripRequest, second: TripRequest, pickup: Coordinates, route: Router,
    *, on_rejection: Callable[[str], None] | None = None, mode: str = "transit",
) -> RoutedComparison | None:
    """Compare solo and shared trips for a common destination and proposed pickup."""
    if first.destination != second.destination:
        raise ValueError("This demo requires a shared destination.")

    # Report the first failed check to callers that request diagnostics.
    def reject(reason: str) -> None:
        if on_rejection is not None:
            on_rejection(reason)

    accepted_mode = "public_transport" if mode == "transit" else mode
    if any(accepted_mode not in request.acceptable_modes for request in (first, second)):
        return reject(f"Both students must accept {accepted_mode}.")

    first_walk = route(first.origin, pickup, first.earliest_departure, "walk", None)
    second_walk = route(second.origin, pickup, second.earliest_departure, "walk", None)
    if first_walk is None or second_walk is None:
        missing = first if first_walk is None else second
        return reject(f"PRIM found no walk to this point for student {missing.student_id}.")
    # Treat direct walking durations as constant over the requested start window.
    first_duration = first_walk.arrival - first_walk.departure
    second_duration = second_walk.arrival - second_walk.departure
    first_start, second_start = schedule_pickup_walks(first, second, (first_duration, second_duration))
    first_walk = replace(first_walk, departure=first_start, arrival=first_start + first_duration)
    second_walk = replace(second_walk, departure=second_start, arrival=second_start + second_duration)
    if not pickup_wait_fits(first, second, first_walk.arrival, second_walk.arrival):
        early = first if first_walk.arrival < second_walk.arrival else second
        wait = abs(first_walk.arrival - second_walk.arrival).total_seconds() / 60
        return reject(
            f"Student {early.student_id}: waits alone {wait:.1f} min, "
            f"personal limit {early.max_pickup_wait_seconds / 60:g} min."
        )

    for request, walk in ((first, first_walk), (second, second_walk)):
        limit = request.max_pickup_walk_m
        if limit is not None and (walk.distance_m is None or walk.distance_m > limit):
            distance = "unknown" if walk.distance_m is None else f"{walk.distance_m} m"
            return reject(f"Student {request.student_id}: walk {distance}, personal limit {limit} m.")

    # The pair can start the shared leg once both students have arrived.
    ready_together = max(first_walk.arrival, second_walk.arrival)
    deadline = min(first.latest_departure, second.latest_departure)
    if ready_together > deadline:
        return reject(f"Ready together at {ready_together:%H:%M:%S}, after the {deadline:%H:%M:%S} deadline.")
    shared = route(pickup, first.destination, ready_together, mode, deadline)
    if mode == "taxi" and (shared is None or shared.departure > deadline):
        return reject(f"No taxi pickup available by the {deadline:%H:%M:%S} deadline.")
    if shared is None or (mode == "transit" and (
        shared.first_boarding is None or shared.first_boarding > deadline
    )):
        if on_rejection is not None:
            later = route(pickup, first.destination, ready_together, "transit", None)
            if later is not None and later.first_boarding is not None:
                return reject(
                    f"No itinerary met the {deadline:%H:%M:%S} boarding deadline. "
                    f"Without it, PRIM returned boarding at {later.first_boarding:%H:%M:%S}."
                )
            return reject(f"PRIM returned no onward transit from {ready_together:%H:%M:%S}.")
        return None

    # Each solo baseline uses the same mode from the student’s origin and ready time.
    solo = (
        route(first.origin, first.destination, first.earliest_departure, mode, None),
        route(second.origin, second.destination, second.earliest_departure, mode, None),
    )
    # A personal detour cap needs a solo route to verify it for that student.
    for request, walk, baseline in zip((first, second), (first_walk, second_walk), solo):
        limit = request.max_detour_minutes
        if limit is None:
            continue
        if baseline is None:
            return reject(
                f"Student {request.student_id}: no solo route to verify the {limit} min detour limit."
            )
        detour = travel_detour(request, walk, shared, baseline, ready_together)
        if detour > timedelta(minutes=limit):
            return reject(
                f"Student {request.student_id}: detour {detour.total_seconds() / 60:.1f} min, "
                f"personal limit {limit} min."
            )
    return RoutedComparison(solo, (first_walk, second_walk), shared)

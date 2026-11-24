"""Compare solo and shared journeys using a routing provider."""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime

from .feasibility import pickup_wait_fits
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


Router = Callable[[Coordinates, Coordinates, datetime, str, datetime | None], Route | None]


@dataclass(frozen=True)
class RoutedComparison:
    """Store the two solo journeys, two pickup walks, and shared transit leg."""

    solo: tuple[Route | None, Route | None]
    walks: tuple[Route, Route]
    shared: Route


# Route both students to a meeting point, then check the first shared transit service.
def compare_transit_pair(
    first: TripRequest, second: TripRequest, pickup: Coordinates, route: Router
) -> RoutedComparison | None:
    """Compare two transit users with a common destination and a proposed pickup."""
    if first.destination != second.destination:
        raise ValueError("This demo requires a shared destination.")

    if any("public_transport" not in request.acceptable_modes for request in (first, second)):
        return None

    first_walk = route(first.origin, pickup, first.earliest_departure, "walk", None)
    second_walk = route(second.origin, pickup, second.earliest_departure, "walk", None)
    if first_walk is None or second_walk is None:
        return None
    if not pickup_wait_fits(first, second, first_walk.arrival, second_walk.arrival):
        return None

    for request, walk in ((first, first_walk), (second, second_walk)):
        limit = request.max_pickup_walk_m
        if limit is not None and (walk.distance_m is None or walk.distance_m > limit):
            return None

    # The pair can start the shared leg once both students have arrived.
    ready_together = max(first_walk.arrival, second_walk.arrival)
    deadline = min(first.latest_departure, second.latest_departure)
    if ready_together > deadline:
        return None
    shared = route(pickup, first.destination, ready_together, "transit", deadline)
    if shared is None or shared.first_boarding is None or shared.first_boarding > deadline:
        return None

    # Each solo baseline starts at the student's original location and ready time.
    solo = (
        route(first.origin, first.destination, first.earliest_departure, "transit", None),
        route(second.origin, second.destination, second.earliest_departure, "transit", None),
    )
    return RoutedComparison(solo, (first_walk, second_walk), shared)

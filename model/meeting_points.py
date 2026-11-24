"""Choose a transit meetup from a shortlist of public locations."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import timedelta
from functools import cache, partial

from .routing import RoutedComparison, Router, compare_transit_pair
from .users import Coordinates, TripRequest


@dataclass(frozen=True)
class MeetingPoint:
    """A named location supplied by the caller, such as a station entrance."""

    name: str
    coordinates: Coordinates
    is_station: bool = False


@dataclass(frozen=True)
class MeetingPlan:
    """The selected point, its routes, and the gap between walking arrivals."""

    point: MeetingPoint
    comparison: RoutedComparison
    solo_wait: timedelta


# Find the feasible location with the shortest estimated wait alone.
def choose_meeting_point(
    first: TripRequest,
    second: TripRequest,
    points: Iterable[MeetingPoint],
    route: Router,
    *,
    station_limit_m: int = 200,
    on_rejection: Callable[[MeetingPoint, str], None] | None = None,
) -> MeetingPlan | None:
    """Break ties in time spent alone by choosing the earlier shared arrival."""
    # Both solo routes are identical across points, so reuse their results.
    cached_route = cache(route)
    best: MeetingPlan | None = None
    best_rank = None
    for point in points:
        comparison = compare_transit_pair(
            first, second, point.coordinates, cached_route,
            on_rejection=partial(on_rejection, point) if on_rejection is not None else None,
        )
        if comparison is None:
            continue

        first_walk, second_walk = comparison.walks
        if point.is_station and any(
            walk.distance_m is None or walk.distance_m > station_limit_m
            for walk in comparison.walks
        ):
            if on_rejection is not None:
                distances = ", ".join(
                    f"{walk.distance_m} m" if walk.distance_m is not None else "unknown"
                    for walk in comparison.walks
                )
                on_rejection(point, f"Station walk limit is {station_limit_m} m each. Walks: {distances}.")
            continue
        solo_wait = abs(first_walk.arrival - second_walk.arrival)
        plan = MeetingPlan(point, comparison, solo_wait)
        # Prefer a usable nearby station. Otherwise compare supplied public spots.
        rank = (not point.is_station, solo_wait, comparison.shared.arrival)
        if best_rank is None or rank < best_rank:
            best = plan
            best_rank = rank

    return best

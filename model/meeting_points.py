"""Choose a transit meetup from a shortlist of public locations."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from csv import DictReader
from datetime import datetime, time, timedelta
from functools import cache, partial
from pathlib import Path


from .routing import RoutedComparison, Router, compare_transit_pair
from .users import Coordinates, TripRequest, distance_metres


@dataclass(frozen=True)
class MeetingPoint:
    """A named location supplied by the caller, such as a station entrance."""

    name: str
    coordinates: Coordinates
    is_station: bool = False
    is_midpoint: bool = False
    hours: tuple[str, ...] | None = None


@dataclass(frozen=True)
class MeetingPlan:
    """The selected point, its routes, and the gap between walking arrivals."""

    point: MeetingPoint
    comparison: RoutedComparison
    solo_wait: timedelta


CATALOG_PATH = Path(__file__).resolve().parents[1] / "data" / "meeting_venues.csv"


# Build the geographic halfway point as a fallback meetup.
def halfway_point(first: TripRequest, second: TripRequest) -> MeetingPoint:
    longitude_gap = (second.origin.longitude - first.origin.longitude + 180) % 360 - 180
    return MeetingPoint(
        "Halfway point (public access unverified)",
        Coordinates(
            (first.origin.latitude + second.origin.latitude) / 2,
            (first.origin.longitude + longitude_gap / 2 + 180) % 360 - 180,
        ),
        is_midpoint=True,
    )


# Load the venues that have coordinates and retain their published opening hours.
def load_meeting_venues(path: Path = CATALOG_PATH) -> list[MeetingPoint]:
    points = []
    with path.open(encoding="utf-8", newline="") as file:
        for row in DictReader(file):
            if not row["latitude"] or not row["longitude"]:
                continue
            coordinates = Coordinates(float(row["latitude"]), float(row["longitude"]))
            hours = tuple(row[day] for day in ("mon", "tue", "wed", "thu", "fri", "sat", "sun"))
            points.append(MeetingPoint(row["name"], coordinates, hours=hours))
    return points


# Shortlist venues before making any routing requests.
def nearby_venues(first: TripRequest, second: TripRequest, *, radius_m: int = 500) -> list[MeetingPoint]:
    return [
        point for point in load_meeting_venues()
        if all(
            distance_metres(request.origin, point.coordinates) <= min(
                radius_m, request.max_pickup_walk_m if request.max_pickup_walk_m is not None else radius_m
            )
            for request in (first, second)
        )
    ]


# Check that both arrivals fit inside one published opening interval.
def venue_open_for_meetup(
    hours: tuple[str, ...], first_arrival: datetime, second_arrival: datetime,
) -> bool:
    earlier, later = sorted((first_arrival, second_arrival))
    for date in (earlier.date(), earlier.date() - timedelta(days=1)):
        interval = hours[date.weekday()]
        if not interval or interval == "closed":
            continue
        opens, closes = (time.fromisoformat(value) for value in interval.split("-"))
        start = datetime.combine(date, opens)
        end = datetime.combine(date, closes)
        if end <= start:
            end += timedelta(days=1)
        if start <= earlier and later < end:
            return True
    return False


# Find the feasible location with the shortest estimated wait alone.
def choose_meeting_point(
    first: TripRequest,
    second: TripRequest,
    points: Iterable[MeetingPoint],
    route: Router,
    *,
    station_limit_m: int = 200,
    on_rejection: Callable[[MeetingPoint, str], None] | None = None,
    on_feasible: Callable[[MeetingPlan], None] | None = None,
    mode: str = "transit",
) -> MeetingPlan | None:
    """Break ties in time spent alone by choosing the earlier shared arrival."""
    # Both solo routes are identical across points, so reuse their results.
    cached_route = cache(route)
    best: MeetingPlan | None = None
    best_rank = None
    for point in points:
        comparison = compare_transit_pair(
            first, second, point.coordinates, cached_route, mode=mode,
            on_rejection=partial(on_rejection, point) if on_rejection is not None else None,
        )
        if comparison is None:
            continue

        first_walk, second_walk = comparison.walks
        if point.hours is not None and not venue_open_for_meetup(
            point.hours, first_walk.arrival, second_walk.arrival
        ):
            if on_rejection is not None:
                on_rejection(point, "Published hours do not cover both students’ arrivals.")
            continue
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
        if on_feasible is not None:
            on_feasible(plan)
        # Prefer nearby stations, then public venues, then the unverified midpoint.
        rank = (point.is_midpoint, not point.is_station, solo_wait, comparison.shared.arrival)
        if best_rank is None or rank < best_rank:
            best = plan
            best_rank = rank

    return best

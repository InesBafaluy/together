"""Describe one student's request to get home after a night out."""

from dataclasses import dataclass
from datetime import datetime
from math import asin, cos, radians, sin, sqrt


@dataclass(frozen=True)
class Coordinates:
    """Store a point as latitude and longitude in WGS 84 decimal degrees."""

    # Latitude measures north or south. Longitude measures east or west.
    latitude: float
    longitude: float

    # Validate the latitude and longitude when a point is created.
    def __post_init__(self) -> None:
        """Check that both coordinates are within their geographic bounds."""
        if not -90 <= self.latitude <= 90:
            raise ValueError("Latitude must be between -90 and 90 degrees.")
        if not -180 <= self.longitude <= 180:
            raise ValueError("Longitude must be between -180 and 180 degrees.")


@dataclass(frozen=True)
class TripRequest:
    """Store the information needed to evaluate a proposed shared trip."""

    # A stable identifier lets the matcher recognize the same student in two groups.
    student_id: str

    # Origin is the departure point. Destination is where the student wants to go.
    origin: Coordinates
    destination: Coordinates

    # Include the calendar date so a departure window can span midnight.
    earliest_departure: datetime
    latest_departure: datetime

    # Each listed mode is acceptable. An unlisted mode cannot be proposed.
    acceptable_modes: tuple[str, ...]

    # The student's share must be at or below this ceiling. €15 is 1500 cents.
    # None means taxi is not among the acceptable modes.
    max_taxi_share_cents: int | None

    # Optional personal limit for walking to the shared pickup, in metres.
    max_pickup_walk_m: int | None = None
    # Time spent alone at the pickup and extra time caused by a route detour.
    max_pickup_wait_seconds: int | None = None
    max_detour_minutes: int | None = None
    # A first choice is optional and must also be an acceptable mode.
    preferred_mode: str | None = None

    # None (or the ready time itself) means the student leaves at the exact ready time.
    latest_walk_departure: datetime | None = None

    # Validate the time window and taxi budget when a request is created.
    def __post_init__(self) -> None:
        """Reject invalid departure windows and inconsistent taxi budgets."""
        if self.latest_departure < self.earliest_departure:
            raise ValueError("Latest departure must be at or after earliest departure.")

        if self.latest_walk_departure is not None and not (
            self.earliest_departure <= self.latest_walk_departure <= self.latest_departure
        ):
            raise ValueError("The latest walk start must be between readiness and the boarding deadline.")

        for limit in (self.max_pickup_wait_seconds, self.max_detour_minutes):
            if limit is not None and (type(limit) is not int or limit < 0):
                raise ValueError("Wait and detour limits must be nonnegative integers.")

        if self.max_pickup_walk_m is not None and (
            type(self.max_pickup_walk_m) is not int or self.max_pickup_walk_m < 0
        ):
            raise ValueError("Pickup walking limit must be a nonnegative integer in metres.")

        if self.preferred_mode is not None and self.preferred_mode not in self.acceptable_modes:
            raise ValueError("Preferred mode must be acceptable.")

        accepts_taxi = "taxi" in self.acceptable_modes
        if accepts_taxi != (self.max_taxi_share_cents is not None):
            raise ValueError("Provide a taxi budget exactly when taxi is acceptable.")

        if self.max_taxi_share_cents is not None and (
            type(self.max_taxi_share_cents) is not int or self.max_taxi_share_cents < 0
        ):
            raise ValueError("Taxi budget must be a nonnegative integer in cents.")


# Estimate straight-line distance along the Earth's surface, in metres.
def distance_metres(first: Coordinates, second: Coordinates) -> float:
    first_lat = radians(first.latitude)
    second_lat = radians(second.latitude)
    longitude_gap = radians(second.longitude - first.longitude)
    haversine = (
        sin((second_lat - first_lat) / 2) ** 2
        + cos(first_lat) * cos(second_lat) * sin(longitude_gap / 2) ** 2
    )
    return 2 * 6_371_000 * asin(sqrt(min(1.0, haversine)))

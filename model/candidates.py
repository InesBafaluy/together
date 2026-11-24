"""Find pairs with a shared departure window and an acceptable transport mode."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from itertools import combinations
from math import ceil, isfinite

from .feasibility import (
    pickup_wait_fits,
    shared_transport_modes,
    taxi_shares_fit_budgets,
    schedule_pickup_walks,
)
from .meeting_points import MeetingPoint, venue_open_for_meetup
from .users import Coordinates, TripRequest, distance_metres


@dataclass(frozen=True)
class CandidatePair:
    """Store a possible pair before checking its route and price."""

    student_ids: tuple[str, str]
    departure_window: tuple[datetime, datetime]
    transport_mode: str
    # Taxi shares follow student_ids in the same order. None means no priced split.
    taxi_shares_cents: tuple[int, int] | None = None
    pickup: Coordinates | None = None
    # Walking times follow student_ids in the same order.
    pickup_walk_seconds: tuple[int, int] = (0, 0)
    pickup_name: str | None = None
    # Store the chosen starts separately from walking duration and pickup wait.
    pickup_walk_starts: tuple[datetime, datetime] | None = None


# Generate one preliminary candidate per pair and common transport mode.
def generate_candidate_pairs(
    requests: Sequence[TripRequest],
    *,
    taxi_fares_cents: Mapping[frozenset[str], int] | None = None,
    pickup_radius_m: float = 500,
    meeting_points: Sequence[MeetingPoint] = (),
) -> list[CandidatePair]:
    """Build options for one request per student, checking taxi quotes if supplied.

    With a fare mapping, taxi pairs need a quote and an affordable split.
    With no fare mapping, taxi pairs remain preliminary.
    This version requires a shared destination and estimates pickup walks at 1.25 m/s.
    """
    if not isfinite(pickup_radius_m) or pickup_radius_m < 0:
        raise ValueError("Pickup radius must be finite and nonnegative.")
    if len({request.student_id for request in requests}) != len(requests):
        raise ValueError("Provide at most one request per student.")

    candidates: list[CandidatePair] = []

    # combinations gives us A+B once, without also giving us B+A.
    for first, second in combinations(requests, 2):
        if first.destination != second.destination:
            continue
        if distance_metres(first.origin, second.origin) > pickup_radius_m:
            continue

        # Use the midpoint of the coordinates as a provisional meeting point.
        # Use the shorter longitude gap so the midpoint also works across ±180°.
        pickup = first.origin
        if first.origin != second.origin:
            longitude_gap = (second.origin.longitude - first.origin.longitude + 180) % 360 - 180
            pickup = Coordinates(
                (first.origin.latitude + second.origin.latitude) / 2,
                (first.origin.longitude + longitude_gap / 2 + 180) % 360 - 180,
            )

        # Keep the midpoint as a baseline and try each nearby catalog venue.
        for point in (MeetingPoint("Halfway point", pickup, is_midpoint=True), *meeting_points):
            if not point.is_midpoint and any(
                distance_metres(request.origin, point.coordinates) > min(
                    pickup_radius_m,
                    request.max_pickup_walk_m if request.max_pickup_walk_m is not None else pickup_radius_m,
                )
                for request in (first, second)
            ):
                continue
            first_walk = distance_metres(first.origin, point.coordinates)
            second_walk = distance_metres(second.origin, point.coordinates)
            if (
                first.max_pickup_walk_m is not None and first_walk > first.max_pickup_walk_m
            ) or (
                second.max_pickup_walk_m is not None and second_walk > second.max_pickup_walk_m
            ):
                continue

            # Both students must reach the pickup before the first departure deadline.
            first_seconds, second_seconds = ceil(first_walk / 1.25), ceil(second_walk / 1.25)
            durations = (timedelta(seconds=first_seconds), timedelta(seconds=second_seconds))
            # Estimated solo and shared rides have the same duration, so only the pickup walk adds travel.
            if any(request.max_detour_minutes is not None
                   and duration > timedelta(minutes=request.max_detour_minutes)
                   for request, duration in zip((first, second), durations)):
                continue
            starts = schedule_pickup_walks(first, second, durations)
            first_arrival, second_arrival = (start + duration for start, duration in zip(starts, durations))
            if not pickup_wait_fits(first, second, first_arrival, second_arrival):
                continue
            if point.hours is not None and not venue_open_for_meetup(
                point.hours, first_arrival, second_arrival
            ):
                continue
            earliest = max(first_arrival, second_arrival)
            latest = min(first.latest_departure, second.latest_departure)
            if earliest > latest:
                continue

            student_ids = (first.student_id, second.student_id)
            # Sort the set so the same inputs always produce the same option order.
            for mode in sorted(shared_transport_modes((first, second))):
                taxi_shares = None
                if mode == "taxi" and taxi_fares_cents is not None:
                    # A fare is for the pair, regardless of their order in requests.
                    fare = taxi_fares_cents.get(frozenset(student_ids))
                    if fare is None:
                        continue
                    split = affordable_equal_taxi_split(first, second, fare)
                    if split is None:
                        continue
                    taxi_shares = (split[first.student_id], split[second.student_id])

                candidates.append(
                    CandidatePair(
                        student_ids, (earliest, latest), mode, taxi_shares, point.coordinates,
                        (first_seconds, second_seconds), None if point.is_midpoint else point.name,
                        pickup_walk_starts=starts,
                    )
                )

    return candidates


# Split a quoted taxi fare between two students and keep it if both can pay.
def affordable_equal_taxi_split(
    first: TripRequest, second: TripRequest, fare_cents: int
) -> dict[str, int] | None:
    """Return each student's share in cents, or None if the split fails."""
    if type(fare_cents) is not int or fare_cents < 0:
        raise ValueError("The taxi fare must be a nonnegative integer in cents.")

    # Divide the fare into whole cents. An odd fare leaves one cent to assign.
    half, extra_cent = divmod(fare_cents, 2)
    shares = {first.student_id: half, second.student_id: half}

    # Try both ways to assign the extra cent before ruling out this split.
    shares[first.student_id] += extra_cent
    if taxi_shares_fit_budgets((first, second), shares):
        return shares

    if extra_cent:
        shares[first.student_id] -= extra_cent
        shares[second.student_id] += extra_cent
        if taxi_shares_fit_budgets((first, second), shares):
            return shares

    return None

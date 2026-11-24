"""Compare two solo journeys with one routed, shared transit trip."""

from argparse import ArgumentParser
from collections.abc import Sequence
from datetime import datetime, timedelta
from functools import partial
from json import dumps
from os import getenv
from urllib.parse import urlencode

from model.meeting_points import MeetingPlan, MeetingPoint, choose_meeting_point, halfway_point, nearby_venues
from model.prim import prim_route
from model.routing import Route
from model.users import Coordinates, TripRequest

from .config import STATION_MEETING_LIMIT_M


# Build an Uber handoff link from the demo's fictional trip coordinates.
def uber_link(student: TripRequest, client_id: str | None = None) -> str:
    params = {
        "pickup": dumps({"latitude": student.origin.latitude, "longitude": student.origin.longitude}),
        "drop[0]": dumps({
            "latitude": student.destination.latitude,
            "longitude": student.destination.longitude,
            "addressLine1": "École Polytechnique – Résidence Schaeffer, Building 80",
        }),
    }
    if client_id:
        params["client_id"] = client_id
    return f"https://m.uber.com/looking?{urlencode(params)}"


# Print the services in boarding order so solo and shared trips can be compared.
def print_transit_legs(route: Route) -> None:
    for leg in route.transit_legs:
        service = f"{leg.mode} {leg.line}" if leg.line else leg.mode
        print(
            f"  {service}: {leg.boarding_stop} ({leg.departure:%H:%M:%S})"
            f" → {leg.alighting_stop} ({leg.arrival:%H:%M:%S})"
        )


# Route fictional students via the same meeting point and print their time differences.
def run_demo(
    ready: datetime, token: str, points: Sequence[MeetingPoint] | None = None
) -> None:
    # Use the mapped location of Résidence Schaeffer, Building 80.
    campus = Coordinates(latitude=48.71093, longitude=2.21386)
    first = TripRequest(
        "A", Coordinates(48.8527, 2.3432), campus, ready,
        ready + timedelta(minutes=30), ("public_transport",), None, 500,
    )
    second_ready = ready + timedelta(minutes=4)
    second = TripRequest(
        "B", Coordinates(48.8541, 2.3451), campus, second_ready,
        second_ready + timedelta(minutes=30), ("public_transport",), None, 500,
    )
    if points is None:
        points = [
            MeetingPoint(
                "Saint-Michel–Notre-Dame area (example)", Coordinates(48.8535, 2.3443),
                is_station=True,
            ),
            *nearby_venues(first, second),
        ]
    midpoint = halfway_point(first, second)
    route = partial(prim_route, token=token)
    rejections: list[tuple[str, str]] = []
    options: list[MeetingPlan] = []

    # Collect the rejection reason for each meeting point.
    def record_rejection(point: MeetingPoint, reason: str) -> None:
        rejections.append((point.name, reason))

    plan = choose_meeting_point(
        first, second, (*points, midpoint), route,
        station_limit_m=STATION_MEETING_LIMIT_M,
        on_rejection=record_rejection,
        on_feasible=options.append,
    )
    print("Destination: École Polytechnique, Résidence Schaeffer, Building 80")
    print("Meeting-point comparison:")
    for option in options:
        walks = ", ".join(
            f"{(walk.arrival - walk.departure).total_seconds() / 60:.1f} min"
            for walk in option.comparison.walks
        )
        print(
            f"  {option.point.name}: walks A/B {walks}, "
            f"wait alone {option.solo_wait.total_seconds() / 60:.1f} min, "
            f"campus arrival {option.comparison.shared.arrival:%H:%M:%S}"
        )
    for name, reason in rejections:
        print(f"  {name}: rejected. {reason}")
    if plan is None:
        print("No meeting point meets both students' limits.")
        for student in (first, second):
            solo = route(student.origin, student.destination, student.earliest_departure, "transit")
            print(f"Student {student.student_id}, solo from {student.earliest_departure:%H:%M:%S}")
            if solo is None:
                print("  PRIM returned no solo transit itinerary.")
            else:
                if solo.first_boarding is not None and solo.first_boarding > student.latest_departure:
                    print(
                        f"  Later transit option. Boarding exceeds the student's "
                        f"{student.latest_departure:%H:%M:%S} deadline."
                    )
                print(f"  Arrival: {solo.arrival:%Y-%m-%d %H:%M:%S}")
                print_transit_legs(solo)
            if solo is None or (
                solo.first_boarding is not None and solo.first_boarding > student.latest_departure
            ):
                print("  If willing to take a taxi, check availability and fare in Uber:")
                print(f"  {uber_link(student, getenv('UBER_CLIENT_ID'))}")
        return

    result = plan.comparison
    print(f"Meeting point: {plan.point.name}")
    print(f"Estimated wait alone before both arrive: {plan.solo_wait.total_seconds() / 60:.1f} min")
    print(f"Shared arrival: {result.shared.arrival:%Y-%m-%d %H:%M}")
    print_transit_legs(result.shared)
    for student, walk, solo in zip((first, second), result.walks, result.solo):
        shared_minutes = (result.shared.arrival - student.earliest_departure).total_seconds() / 60
        walk_minutes = (walk.arrival - walk.departure).total_seconds() / 60
        print(f"{student.student_id}: walk {walk_minutes:.1f} min, shared {shared_minutes:.1f} min")
        if solo is None:
            print("  No solo transit itinerary available.")
            continue
        solo_minutes = (solo.arrival - student.earliest_departure).total_seconds() / 60
        print(f"  Solo {solo_minutes:.1f} min, shared minus solo {shared_minutes - solo_minutes:+.1f} min")
        print_transit_legs(solo)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("ready", help="Local Paris date/time, e.g. YYYY-MM-DDTHH:MM")
    parser.add_argument(
        "--meeting-point", action="append", nargs=3, metavar=("NAME", "LAT", "LON"),
        help="Add a public meeting spot. Repeat to compare multiple spots.",
    )
    parser.add_argument(
        "--station", action="append", nargs=3, metavar=("NAME", "LAT", "LON"),
        help="Add a station entrance or bus stop subject to the station walking limit.",
    )
    args = parser.parse_args()
    token = getenv("PRIM_API_KEY")
    if not token:
        parser.error("Set PRIM_API_KEY to your PRIM token.")
    try:
        points = [
            MeetingPoint(name, Coordinates(float(lat), float(lon)))
            for name, lat, lon in (args.meeting_point or [])
        ]
        points.extend(
            MeetingPoint(name, Coordinates(float(lat), float(lon)), is_station=True)
            for name, lat, lon in (args.station or [])
        )
        run_demo(datetime.fromisoformat(args.ready), token, points or None)
    except (ValueError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")

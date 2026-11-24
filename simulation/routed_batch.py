"""Compare matchers on one small batch of PRIM-routed campus transit trips."""

from argparse import ArgumentParser
from collections.abc import Sequence
from datetime import datetime, timedelta
from functools import partial
from os import getenv

from model.prim import prim_route
from model.routing import Router
from model.users import Coordinates, TripRequest

from .experiments import build_routed_plans, compare_matchers

CAMPUS = Coordinates(48.71093, 2.21386)


# Run the main comparison on a small, deliberately close set of students.
def run_batch(requests: Sequence[TripRequest], route: Router, *, pickup_radius_m: int = 500) -> None:
    plans = build_routed_plans(requests, route, pickup_radius_m=pickup_radius_m)
    print(f"Building 80: {len(requests)} requests, {len(plans)} feasible shared options")
    compare_matchers(list(requests), {}, plans=plans, show_routes=True)


# Generate closely spaced requests so the live demo can expose competing matches.
def demo_requests(ready: datetime, students: int) -> list[TripRequest]:
    return [
        TripRequest(
            f"S{index + 1}",
            Coordinates(48.8527 + index * 0.00018, 2.3432 + index * 0.00025),
            CAMPUS,
            ready + timedelta(minutes=index),
            ready + timedelta(minutes=index + 30),
            ("public_transport",),
            None,
            500,
        )
        for index in range(students)
    ]


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("ready", type=datetime.fromisoformat, help="Local Paris date/time.")
    parser.add_argument("--students", type=int, choices=range(4, 9), default=4)
    parser.add_argument("--pickup-radius", type=int, choices=(200, 500, 1000), default=500)
    args = parser.parse_args()
    token = getenv("PRIM_API_KEY")
    if not token:
        parser.error("Set PRIM_API_KEY to your PRIM token.")
    try:
        run_batch(
            demo_requests(args.ready, args.students), partial(prim_route, token=token),
            pickup_radius_m=args.pickup_radius,
        )
    except (ValueError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")

"""Compare matchers on one small batch of PRIM-routed campus transit trips."""

from argparse import ArgumentParser
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta
from functools import partial
from os import getenv

from matching.greedy import greedy_match
from matching.lexicographic import lexicographic_match
from matching.max_coverage import max_coverage_match
from model.candidates import CandidatePair
from model.meeting_points import MeetingPlan, MeetingPoint
from model.prim import prim_route
from model.routed_candidates import routed_options
from model.routing import Router
from model.users import Coordinates, TripRequest
from model.utility import routed_transit_score

from .config import STATION_MEETING_LIMIT_M
from .routed_demo import print_transit_legs

CAMPUS = Coordinates(48.71093, 2.21386)
STATION = MeetingPoint(
    "Saint-Michel–Notre-Dame area (example)", Coordinates(48.8535, 2.3443), is_station=True
)


# Compare the three matchers on the same routes and print solo-vs-shared outcomes.
def run_batch(requests: Sequence[TripRequest], route: Router, *, pickup_radius_m: int = 500) -> None:
    options = routed_options(
        requests, route, pickup_radius_m=pickup_radius_m,
        stations=(STATION,), station_limit_m=STATION_MEETING_LIMIT_M,
    )
    candidates = list(options)
    by_student = {request.student_id: request for request in requests}

    score = partial(
        routed_transit_score, plans=options, requests_by_student=by_student,
        fare_cents_per_student=300,
    )

    print(f"Building 80: {len(requests)} requests, {len(candidates)} feasible shared transit options")
    for label, matches in (
        ("Greedy", greedy_match(candidates)),
        ("Maximum coverage", max_coverage_match(candidates)),
        ("Lexicographic", lexicographic_match(candidates, score)),
    ):
        print(f"{label}: {2 * len(matches)}/{len(requests)} students matched")
        for candidate in matches:
            print_routed_match(candidate, options[candidate], by_student)


# Display one selected route, including each student's comparison with going alone.
def print_routed_match(
    candidate: CandidatePair, plan: MeetingPlan, by_student: Mapping[str, TripRequest],
) -> None:
    shared = plan.comparison.shared
    print(f"  {' + '.join(candidate.student_ids)} by {candidate.transport_mode} via {plan.point.name}")
    deadline = min(by_student[student].latest_departure for student in candidate.student_ids)
    print(f"  Wait alone: {plan.solo_wait.total_seconds() / 60:.1f} min")
    if candidate.taxi_shares_cents is None:
        print(f"  Shared boarding deadline: {deadline:%H:%M:%S}")
    else:
        shares = " / ".join(f"€{share / 100:.2f}" for share in candidate.taxi_shares_cents)
        print(f"  Simulated fare shares: {shares}")
    print(f"  Shared arrival: {shared.arrival:%Y-%m-%d %H:%M:%S}")
    print_transit_legs(shared)
    for student, walk, solo in zip(
        candidate.student_ids, plan.comparison.walks, plan.comparison.solo
    ):
        ready = by_student[student].earliest_departure
        shared_minutes = (shared.arrival - ready).total_seconds() / 60
        walk_minutes = (walk.arrival - walk.departure).total_seconds() / 60
        solo_summary = "no solo route found"
        if solo is not None:
            solo_minutes = (solo.arrival - ready).total_seconds() / 60
            solo_summary = (
                f"solo arrival {solo.arrival:%H:%M:%S}, "
                f"shared minus solo {shared_minutes - solo_minutes:+.1f} min"
            )
        print(f"    {student}: walk {walk_minutes:.1f} min, {solo_summary}")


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

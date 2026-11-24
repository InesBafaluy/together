"""Print routed trips for the simulation and its demos."""

from collections.abc import Mapping

from model.candidates import CandidatePair
from model.meeting_points import MeetingPlan
from model.routing import Route
from model.users import TripRequest


# Print the services in boarding order so solo and shared trips can be compared.
def print_transit_legs(route: Route) -> None:
    for leg in route.transit_legs:
        service = f"{leg.mode} {leg.line}" if leg.line else leg.mode
        print(
            f"  {service}: {leg.boarding_stop} ({leg.departure:%H:%M:%S})"
            f" → {leg.alighting_stop} ({leg.arrival:%H:%M:%S})"
        )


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
        print(
            f"    {student}: leave origin {walk.departure:%H:%M:%S}, "
            f"reach pickup {walk.arrival:%H:%M:%S}, walk {walk_minutes:.1f} min, {solo_summary}"
        )

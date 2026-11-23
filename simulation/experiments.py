"""Run a worked example from trip requests to student recommendations."""

from argparse import ArgumentParser
from datetime import datetime, timedelta
from itertools import combinations

from app.recommendations import build_student_options
from matching.greedy import greedy_match
from matching.max_coverage import max_coverage_match
from model.candidates import CandidatePair, generate_candidate_pairs
from model.users import Coordinates, TripRequest
from model.utility import trip_utility_score

from .generate_users import generate_requests
from .metrics import evaluate_matching


# Format a trip so the demo can show the students, mode, and departure window.
def describe_trip(candidate: CandidatePair, request: TripRequest) -> str:
    first, second = candidate.student_ids
    start, end = candidate.departure_window
    student_index = candidate.student_ids.index(request.student_id)
    walk_seconds = candidate.pickup_walk_seconds[student_index]
    # Waiting starts when the student reaches the pickup.
    arrival = request.earliest_departure + timedelta(seconds=walk_seconds)
    wait_seconds = (start - arrival) // timedelta(seconds=1)
    return (
        f"{first}+{second} by {candidate.transport_mode} "
        f"({start:%H:%M:%S}–{end:%H:%M:%S}), "
        f"walk {walk_seconds}s, wait {wait_seconds}s"
    )


# Compare the matchers and show what each fictional student would see in the app.
def run_demo(*, students: int | None = None, seed: int = 42) -> None:
    # Use four nearby fictional origins so the demo exercises the pickup logic.
    origin_a = Coordinates(latitude=48.8600, longitude=2.35)
    origin_b = Coordinates(latitude=48.8620, longitude=2.35)
    origin_c = Coordinates(latitude=48.8608, longitude=2.35)
    origin_d = Coordinates(latitude=48.8628, longitude=2.35)
    campus = Coordinates(latitude=48.71, longitude=2.21)
    midnight = datetime(2026, 11, 23)

    # A and B overlap for a taxi. C can only leave early, and D can only leave late.
    requests = [
        TripRequest("A", origin_a, campus, midnight.replace(minute=30),
                    midnight.replace(hour=1), ("taxi", "public_transport"), 1500),
        TripRequest("B", origin_b, campus, midnight.replace(minute=45),
                    midnight.replace(hour=1, minute=20), ("taxi", "public_transport"), 1800),
        TripRequest("C", origin_c, campus, midnight.replace(minute=35),
                    midnight.replace(minute=40), ("public_transport",), None),
        TripRequest("D", origin_d, campus, midnight.replace(hour=1, minute=5),
                    midnight.replace(hour=1, minute=15), ("public_transport",), None),
    ]
    # This is a fictional €30 total fare for the A+B taxi option.
    quotes = {frozenset({"A", "B"}): 3000}
    if students is not None:
        requests = generate_requests(students, seed=seed)
        # Use the same fictional total fare for every taxi pair in this scenario.
        taxi_users = [request for request in requests if "taxi" in request.acceptable_modes]
        quotes = {
            frozenset({first.student_id, second.student_id}): 3000
            for first, second in combinations(taxi_users, 2)
        }
        print(f"Synthetic scenario with {students} students and seed {seed}")

    candidates = generate_candidate_pairs(requests, taxi_fares_cents=quotes)
    requests_by_student = {request.student_id: request for request in requests}

    # Score a candidate using illustrative fares, durations, and time weights.
    def score(candidate: CandidatePair) -> int:
        if candidate.transport_mode == "taxi":
            fares = candidate.taxi_shares_cents
            if fares is None:
                raise ValueError("The demo requires a fare quote for every taxi option.")
            travel_minutes = (30, 30)
        else:
            fares = (300, 300)
            travel_minutes = (50, 50)

        return trip_utility_score(
            candidate,
            requests_by_student,
            fares_cents=fares,
            travel_minutes=travel_minutes,
            wait_cents_per_minute=50,
            travel_cents_per_minute=25,
        )

    views = build_student_options(candidates, score)

    # A recommendation appears under both students. Count each trip just once.
    recommendations = {
        options.recommended for options in views.values() if options.recommended is not None
    }

    for label, matches in (
        ("Greedy", greedy_match(candidates)),
        ("Maximum coverage", max_coverage_match(candidates)),
        ("Lexicographic", recommendations),
    ):
        metrics = evaluate_matching(matches, requests_by_student)
        wait = metrics.average_wait_minutes
        wait_label = "n/a" if wait is None else f"{wait:.2f} min"
        print(
            f"{label} matches {metrics.matched_students} students "
            f"({metrics.match_rate:.0%}). Average wait: {wait_label}."
        )

    print("\nRecommendations and alternatives")
    for student_id, options in views.items():
        request = requests_by_student[student_id]
        print(f"Student {student_id}")
        if options.recommended is not None:
            print(f"  Recommended: {describe_trip(options.recommended, request)}")
        for candidate in options.alternatives:
            print(f"  Alternative: {describe_trip(candidate, request)}")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--students", type=int, help="Generate a small batch of this size.")
    parser.add_argument("--seed", type=int, default=42, help="Seed for the generated batch.")
    args = parser.parse_args()
    if args.students is not None and args.students < 0:
        parser.error("--students must be nonnegative")
    run_demo(students=args.students, seed=args.seed)

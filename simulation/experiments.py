"""Run a worked example from trip requests to student recommendations."""

from argparse import ArgumentParser
from collections.abc import Callable
from datetime import datetime, timedelta
from itertools import combinations
from random import Random

from app.recommendations import StudentOptions, build_student_options
from matching.greedy import greedy_match
from matching.max_coverage import max_coverage_match
from model.candidates import CandidatePair, generate_candidate_pairs
from model.meeting_points import load_meeting_venues
from model.users import Coordinates, TripRequest
from model.utility import trip_utility_score

from .generate_users import generate_requests
from .metrics import MatchingMetrics, PairOutcome, evaluate_matching


# Format a trip so the demo can show the students, mode, and departure window.
def describe_trip(candidate: CandidatePair, request: TripRequest) -> str:
    first, second = candidate.student_ids
    start, end = candidate.departure_window
    student_index = candidate.student_ids.index(request.student_id)
    walk_seconds = candidate.pickup_walk_seconds[student_index]
    # Waiting starts when the student reaches the pickup.
    arrival = request.earliest_departure + timedelta(seconds=walk_seconds)
    wait_seconds = (start - arrival) // timedelta(seconds=1)
    pickup = f" via {candidate.pickup_name}" if candidate.pickup_name else ""
    return (
        f"{first}+{second} by {candidate.transport_mode}{pickup} "
        f"({start:%H:%M:%S}–{end:%H:%M:%S}), "
        f"walk {walk_seconds}s, wait {wait_seconds}s"
    )


# Generate a fictional batch and supply a €30 quote for each potential taxi pair.
def synthetic_scenario(
    students: int, seed: int
) -> tuple[list[TripRequest], dict[frozenset[str], int]]:
    requests = generate_requests(students, seed=seed)
    taxi_users = [request for request in requests if "taxi" in request.acceptable_modes]
    quotes = {
        frozenset({first.student_id, second.student_id}): 3000
        for first, second in combinations(taxi_users, 2)
    }
    return requests, quotes


# Evaluate all matchers on the same candidate options.
def compare_matchers(
    requests: list[TripRequest], quotes: dict[frozenset[str], int]
) -> tuple[dict[str, MatchingMetrics], dict[str, StudentOptions]]:
    candidates = generate_candidate_pairs(
        requests, taxi_fares_cents=quotes, meeting_points=load_meeting_venues(),
    )
    requests_by_student = {request.student_id: request for request in requests}

    # Use the same fictional fare and ride time for the objective and metrics.
    def outcome(candidate: CandidatePair) -> PairOutcome:
        if candidate.transport_mode == "taxi":
            fares = candidate.taxi_shares_cents
            if fares is None:
                raise ValueError("The demo requires a fare quote for every taxi option.")
            travel_minutes = (30, 30)
        else:
            fares = (300, 300)
            travel_minutes = (50, 50)

        utility = trip_utility_score(
            candidate,
            requests_by_student,
            fares_cents=fares,
            travel_minutes=travel_minutes,
            wait_cents_per_minute=50,
            travel_cents_per_minute=25,
        )
        return PairOutcome(sum(fares), sum(travel_minutes), utility)

    # Give the lexicographic matcher just the utility score for each candidate.
    def score(candidate: CandidatePair) -> int:
        return outcome(candidate).utility_score

    views = build_student_options(candidates, score)

    # A recommendation appears under both students. Count each trip just once.
    recommendations = {
        options.recommended for options in views.values() if options.recommended is not None
    }

    matchings = {
        "Greedy": greedy_match(candidates),
        "Maximum coverage": max_coverage_match(candidates),
        "Lexicographic": recommendations,
    }
    metrics = {
        label: evaluate_matching(matches, requests_by_student, pair_outcome=outcome)
        for label, matches in matchings.items()
    }
    return metrics, views


# Pool an average by giving each matched student the same weight across trials.
def pool_student_average(
    summaries: list[MatchingMetrics], value: Callable[[MatchingMetrics], float | None]
) -> float | None:
    total = 0.0
    students = 0
    for summary in summaries:
        average = value(summary)
        if average is not None:
            total += average * summary.matched_students
            students += summary.matched_students
    return total / students if students else None


# Format the per-student averages for both the single demo and batch output.
def describe_averages(metrics: MatchingMetrics) -> str:
    averages = (
        ("Wait", metrics.average_wait_minutes, " min"),
        ("Walk to pickup", metrics.average_walk_minutes, " min"),
        ("Itinerary", metrics.average_itinerary_minutes, " min"),
        ("Fare", metrics.average_fare_euros, " EUR"),
        ("Utility", metrics.average_utility_euros, " EUR-equivalent"),
    )
    return ", ".join(
        f"{label}: {value:.2f}{unit}" if value is not None else f"{label}: n/a"
        for label, value, unit in averages
    )


# Generate a fresh batch per trial and pool the results for each matcher.
def run_trials(*, students: int, trials: int, seed: int | None) -> dict[str, MatchingMetrics]:
    """Print the comparison and return pooled metrics keyed by matcher name."""
    if trials < 1:
        raise ValueError("Trial count must be positive.")

    random = Random(seed)
    results: dict[str, list[MatchingMetrics]] = {}
    for _ in range(trials):
        requests, quotes = synthetic_scenario(students, random.getrandbits(64))
        metrics, _ = compare_matchers(requests, quotes)
        for label, summary in metrics.items():
            results.setdefault(label, []).append(summary)

    print(f"{trials} trials with {students} students per trial (seed {seed})")
    pooled_metrics: dict[str, MatchingMetrics] = {}
    for label, summaries in results.items():
        matched = sum(summary.matched_students for summary in summaries)
        total_requests = students * trials
        match_rate = matched / total_requests if total_requests else 0.0
        pooled = MatchingMetrics(
            matched,
            match_rate,
            average_wait_minutes=pool_student_average(summaries, lambda m: m.average_wait_minutes),
            average_utility_euros=pool_student_average(summaries, lambda m: m.average_utility_euros),
            average_itinerary_minutes=pool_student_average(summaries, lambda m: m.average_itinerary_minutes),
            average_fare_euros=pool_student_average(summaries, lambda m: m.average_fare_euros),
            average_walk_minutes=pool_student_average(summaries, lambda m: m.average_walk_minutes),
        )
        pooled_metrics[label] = pooled
        print(
            f"{label}: {matched / trials:.2f} matched per trial "
            f"({match_rate:.1%}). {describe_averages(pooled)}."
        )
    return pooled_metrics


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
        requests, quotes = synthetic_scenario(students, seed)
        print(f"Synthetic scenario with {students} students and seed {seed}")

    metrics_by_method, views = compare_matchers(requests, quotes)
    requests_by_student = {request.student_id: request for request in requests}
    for label, metrics in metrics_by_method.items():
        print(
            f"{label} matches {metrics.matched_students} students "
            f"({metrics.match_rate:.0%}). {describe_averages(metrics)}."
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
    parser.add_argument("--seed", type=int, help="Make generated requests reproducible.")
    parser.add_argument("--trials", type=int, help="Compare the algorithms across this many batches.")
    args = parser.parse_args()
    if args.students is not None and args.students < 0:
        parser.error("--students must be nonnegative")
    if args.trials is not None:
        if args.trials < 1 or args.students is None:
            parser.error("--trials requires a positive trial count and --students")
        run_trials(students=args.students, trials=args.trials, seed=args.seed)
    else:
        run_demo(students=args.students, seed=42 if args.seed is None else args.seed)

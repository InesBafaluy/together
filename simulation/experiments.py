"""Run a worked example from trip requests to student recommendations."""

from argparse import ArgumentParser
from collections.abc import Callable
from datetime import datetime, timedelta
from functools import partial
from itertools import combinations
from os import getenv
from random import Random

from app.recommendations import StudentOptions, build_student_options
from matching.greedy import greedy_match
from matching.max_coverage import max_coverage_match
from model.candidates import CandidatePair, generate_candidate_pairs
from model.meeting_points import MeetingPlan, MeetingPoint, halfway_point, load_meeting_venues
from model.prim import prim_route
from model.routed_candidates import routed_options
from model.routing import Router
from model.taxi_fare import estimate_taxi_fare_cents
from model.users import Coordinates, TripRequest, distance_metres
from model.utility import routed_transit_score, trip_utility_score

from . import config
from .generate_users import generate_requests
from .metrics import MatchingMetrics, PairOutcome, evaluate_matching
from .routed_batch import STATION, print_routed_match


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


# Generate a fictional batch and estimate one total taxi fare per potential pair.
def synthetic_scenario(
    students: int, seed: int, start: datetime = datetime(2026, 11, 22, 20),
) -> tuple[list[TripRequest], dict[frozenset[str], int]]:
    requests = generate_requests(students, seed=seed, start=start)
    taxi_users = [request for request in requests if "taxi" in request.acceptable_modes]
    quotes = {}
    for first, second in combinations(taxi_users, 2):
        if first.destination != second.destination:
            continue
        # Use straight-line distance from the halfway pickup as a road-distance proxy.
        pickup = halfway_point(first, second).coordinates
        distance = distance_metres(pickup, first.destination)
        # Use the later student's ready time as a proxy for the pickup hour.
        pickup_hour = max(first.earliest_departure, second.earliest_departure).hour
        quotes[frozenset({first.student_id, second.student_id})] = estimate_taxi_fare_cents(
            distance,
            config.SYNTHETIC_TAXI_RIDE_MINUTES,
            base_fare_cents=config.TAXI_BASE_FARE_CENTS,
            cents_per_km=config.TAXI_CENTS_PER_KM,
            cents_per_minute=config.TAXI_CENTS_PER_MINUTE,
            fare_multiplier=config.TAXI_FARE_MULTIPLIERS_BY_HOUR.get(pickup_hour, 1.0),
        )
    return requests, quotes


# Evaluate all matchers on the same candidate options.
def compare_matchers(
    requests: list[TripRequest], quotes: dict[frozenset[str], int],
    *, plans: dict[CandidatePair, MeetingPlan] | None = None,
    pickup_radius_m: int = 500, show_routes: bool = False,
) -> tuple[dict[str, MatchingMetrics], dict[str, StudentOptions]]:
    candidates = list(plans) if plans is not None else generate_candidate_pairs(
        requests, taxi_fares_cents=quotes, meeting_points=load_meeting_venues(),
        pickup_radius_m=pickup_radius_m,
    )
    requests_by_student = {request.student_id: request for request in requests}

    # Use the same fictional fare and ride time for the objective and metrics.
    def outcome(candidate: CandidatePair) -> PairOutcome:
        if plans is not None:
            arrival = plans[candidate].comparison.shared.arrival
            elapsed = sum(
                (arrival - requests_by_student[student].earliest_departure) // timedelta(seconds=1)
                for student in candidate.student_ids
            )
            utility = routed_transit_score(
                candidate, plans=plans, requests_by_student=requests_by_student,
                fare_cents_per_student=300,
            )
            return PairOutcome(600, 0, utility, itinerary_seconds=elapsed)

        if candidate.transport_mode == "taxi":
            fares = candidate.taxi_shares_cents
            if fares is None:
                raise ValueError("The demo requires a fare quote for every taxi option.")
            travel_minutes = (config.SYNTHETIC_TAXI_RIDE_MINUTES,) * 2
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
    if show_routes and plans is not None:
        for label, matches in matchings.items():
            print(f"{label}: {len(matches)} selected trips")
            for candidate in sorted(matches, key=lambda pair: pair.student_ids):
                print_routed_match(candidate, plans[candidate], requests_by_student)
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
def run_trials(
    *, students: int, trials: int, seed: int | None,
    route: Router | None = None, start: datetime = datetime(2026, 11, 22, 20),
    pickup_radius_m: int = 500, show_routes: bool = False,
) -> dict[str, MatchingMetrics]:
    """Print the comparison and return pooled metrics keyed by matcher name."""
    if trials < 1:
        raise ValueError("Trial count must be positive.")

    rejections: list[str] = []

    # Keep the pair, meeting point, and reason together for the route report.
    def record_rejection(first: str, second: str, point: MeetingPoint, reason: str) -> None:
        rejections.append(f"  {first} + {second} via {point.name}: {reason}")

    random = Random(seed)
    results: dict[str, list[MatchingMetrics]] = {}
    for trial in range(trials):
        trial_seed = seed if trials == 1 and seed is not None else random.getrandbits(64)
        requests, quotes = synthetic_scenario(students, trial_seed, start)
        plans = None
        if route is not None:
            explain_routes = show_routes and trial == 0
            plans = routed_options(
                requests, route, stations=(STATION,), pickup_radius_m=pickup_radius_m,
                on_rejection=record_rejection if explain_routes else None,
            )
            print(f"Trial {trial + 1}: {len(requests)} requests, {len(plans)} routed transit options")
            if explain_routes and not plans:
                if rejections:
                    print("Rejected meeting points")
                    for rejection in rejections:
                        print(rejection)
                else:
                    print("No pairs reached meeting-point checks for public transport.")
        metrics, _ = compare_matchers(
            requests, quotes, plans=plans, pickup_radius_m=pickup_radius_m,
            show_routes=show_routes and trial == 0,
        )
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
    parser.add_argument("--routing", choices=("estimated", "prim"), default="estimated")
    parser.add_argument("--start", type=datetime.fromisoformat, help="Paris time anchoring the survey departure bands (normally 20:00).")
    parser.add_argument("--pickup-radius", type=int, choices=(200, 500, 1000), default=500)
    parser.add_argument("--show-routes", action="store_true", help="Show selected transit legs and solo comparisons for the first trial.")
    args = parser.parse_args()
    if args.students is not None and args.students < 0:
        parser.error("--students must be nonnegative")
    if args.trials is not None and (args.trials < 1 or args.students is None):
        parser.error("--trials requires a positive trial count and --students")
    route = None
    if args.routing == "prim":
        token = getenv("PRIM_API_KEY")
        if not token or args.start is None or args.students is None:
            parser.error("PRIM routing requires PRIM_API_KEY, --start, and --students.")
        route = partial(prim_route, token=token)
    if args.show_routes and route is None:
        parser.error("--show-routes requires --routing prim")
    if (args.trials is None and route is None and args.start is None and args.pickup_radius == 500):
        run_demo(students=args.students, seed=42 if args.seed is None else args.seed)
    elif args.students is not None:
        try:
            run_trials(
                students=args.students, trials=args.trials or 1, seed=args.seed,
                route=route, start=args.start or datetime(2026, 11, 22, 20),
                pickup_radius_m=args.pickup_radius, show_routes=args.show_routes,
            )
        except (RuntimeError, ValueError) as error:
            parser.exit(1, f"{error}\n")
    else:
        run_demo()

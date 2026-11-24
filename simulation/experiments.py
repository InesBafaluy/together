"""Run a worked example from trip requests to student recommendations."""

from argparse import ArgumentParser
from collections.abc import Callable, Sequence
from datetime import datetime, timedelta
from functools import cache, partial
from itertools import combinations
from os import getenv
from random import Random

from app.recommendations import StudentOptions, build_student_options
from matching.greedy import greedy_match
from matching.lexicographic import lexicographic_match
from model.candidates import CandidatePair, generate_candidate_pairs
from model.meeting_points import MeetingPlan, MeetingPoint, halfway_point, load_meeting_venues
from model.prim import prim_route
from model.routed_candidates import routed_options
from model.routing import Route, Router, travel_detour
from model.taxi_fare import estimate_taxi_fare_cents
from model.users import Coordinates, TripRequest, distance_metres
from model.utility import pickup_walk_start, trip_utility_score, waiting_time_score

from . import config
from .generate_users import generate_requests
from .metrics import MatchingMetrics, PairOutcome, evaluate_matching
from .route_output import print_routed_match

STATION = MeetingPoint(
    "Saint-Michel–Notre-Dame area (example)", Coordinates(48.8535, 2.3443), is_station=True
)


# Format a trip so the demo can show the students, mode, and departure window.
def describe_trip(candidate: CandidatePair, request: TripRequest) -> str:
    first, second = candidate.student_ids
    start, end = candidate.departure_window
    student_index = candidate.student_ids.index(request.student_id)
    walk_seconds = candidate.pickup_walk_seconds[student_index]
    # Waiting starts when the student reaches the pickup.
    walk_start = pickup_walk_start(candidate, request)
    arrival = walk_start + timedelta(seconds=walk_seconds)
    wait_seconds = (start - arrival) // timedelta(seconds=1)
    pickup = f" via {candidate.pickup_name}" if candidate.pickup_name else ""
    return (
        f"{first}+{second} by {candidate.transport_mode}{pickup} "
        f"({start:%H:%M:%S}–{end:%H:%M:%S}), "
        f"leave origin {walk_start:%H:%M:%S}, reach pickup {arrival:%H:%M:%S}, "
        f"walk {walk_seconds}s, pickup wait {wait_seconds}s"
    )


# Estimate the vehicle fare from the actual candidate pickup and its local hour.
def simulated_fare(pickup: Coordinates, destination: Coordinates, duration: timedelta, hour: int) -> int:
    return estimate_taxi_fare_cents(
        distance_metres(pickup, destination), duration.total_seconds() / 60,
        base_fare_cents=config.TAXI_BASE_FARE_CENTS,
        cents_per_km=config.TAXI_CENTS_PER_KM,
        cents_per_minute=config.TAXI_CENTS_PER_MINUTE,
        fare_multiplier=config.TAXI_FARE_MULTIPLIERS_BY_HOUR.get(hour, 1.0),
    )


# Use live walking routes and a simulated car journey for the taxi option.
def taxi_router(route: Router) -> Router:
    # Cache repeated walks and simulated drives within the batch.
    @cache
    def estimate(origin: Coordinates, destination: Coordinates, ready: datetime,
                 mode: str, deadline: datetime | None) -> Route | None:
        if mode == "walk":
            return route(origin, destination, ready, mode, deadline)
        return Route(ready, ready + timedelta(minutes=config.SYNTHETIC_TAXI_RIDE_MINUTES))

    return estimate


# Build routed transit and simulated taxi candidates using the same settings in all entry points.
def build_routed_plans(
    requests: Sequence[TripRequest], route: Router, *, pickup_radius_m: int = 500,
    stations: Sequence[MeetingPoint] = (STATION,),
    on_rejection: Callable[[str, str, str, MeetingPoint, str], None] | None = None,
) -> dict[CandidatePair, MeetingPlan]:
    return routed_options(
        requests, route, stations=stations, pickup_radius_m=pickup_radius_m,
        station_limit_m=config.STATION_MEETING_LIMIT_M, on_rejection=on_rejection,
        taxi_route=taxi_router(route), taxi_fare=simulated_fare,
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
        # Use the later student's ready time as a proxy for the pickup hour.
        pickup_hour = max(first.earliest_departure, second.earliest_departure).hour
        quotes[frozenset({first.student_id, second.student_id})] = simulated_fare(
            pickup, first.destination, timedelta(minutes=config.SYNTHETIC_TAXI_RIDE_MINUTES), pickup_hour,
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
    @cache
    def outcome(candidate: CandidatePair) -> PairOutcome:
        if plans is not None:
            comparison = plans[candidate].comparison
            arrival = comparison.shared.arrival
            elapsed = sum(
                (arrival - requests_by_student[student].earliest_departure) // timedelta(seconds=1)
                for student in candidate.student_ids
            )
            fare = sum(candidate.taxi_shares_cents or (300, 300))
            wait = -waiting_time_score(candidate, requests_by_student)
            utility = -(60 * fare + 25 * elapsed + 25 * wait)
            savings = tuple(
                (solo.arrival - arrival) // timedelta(seconds=1)
                for solo in comparison.solo if solo is not None
            )
            # Detour measures extra travel, excluding the wait at the pickup.
            detour_seconds = sum(
                travel_detour(requests_by_student[student], walk, comparison.shared,
                              solo, candidate.departure_window[0]).total_seconds()
                for student, walk, solo in zip(
                    candidate.student_ids, comparison.walks, comparison.solo
                ) if solo is not None
            )
            return PairOutcome(
                fare, 0, utility, itinerary_seconds=elapsed,
                time_saved_seconds=savings, detour_seconds=int(detour_seconds),
            )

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
        # The synthetic solo and shared rides use the same in-vehicle duration.
        # Only the walk and wait at pickup add time to the shared journey.
        departure = candidate.departure_window[0]
        savings = tuple(
            (requests_by_student[student].earliest_departure - departure)
            // timedelta(seconds=1)
            for student in candidate.student_ids
        )
        return PairOutcome(
            sum(fares), sum(travel_minutes), utility, time_saved_seconds=savings,
            detour_seconds=sum(candidate.pickup_walk_seconds),
        )

    # Score only a mode the two students both explicitly prefer.
    def consensus(candidate: CandidatePair) -> int:
        return int(all(
            requests_by_student[student].preferred_mode == candidate.transport_mode
            for student in candidate.student_ids
        ))

    # Hold coverage and consensus preference first for the app recommendation.
    views = build_student_options(candidates, (consensus, lambda pair: outcome(pair).utility_score))

    # Compare the six original policy orders on the same complete candidate set.
    # Maximize negative wait so shorter waits rank first.
    def wait(pair: CandidatePair) -> int:
        return waiting_time_score(pair, requests_by_student)

    # Maximize negative fare so cheaper assignments rank first.
    def fare(pair: CandidatePair) -> int:
        return -outcome(pair).fare_cents

    # Minimize extra travel compared with the same-mode solo baseline.
    def detour(pair: CandidatePair) -> int:
        return -outcome(pair).detour_seconds

    recommendation = list(dict.fromkeys(
        option.recommended for option in views.values() if option.recommended is not None
    ))
    matchings = {"Greedy": greedy_match(candidates)}
    for label, scores in (
        ("Coverage only", ()),
        ("Coverage, wait", (wait,)),
        ("Coverage, fare, wait", (fare, wait)),
        ("Coverage, wait, fare", (wait, fare)),
        ("Coverage, detour, wait", (detour, wait)),
        ("Coverage, utility", (lambda pair: outcome(pair).utility_score,)),
    ):
        matchings[label] = lexicographic_match(candidates, scores)
    matchings["Recommendation (coverage, preference, utility)"] = recommendation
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
    text = ", ".join(
        f"{label}: {value:.2f}{unit}" if value is not None else f"{label}: n/a"
        for label, value, unit in averages
    )
    saved = metrics.average_time_saved_minutes
    p90 = metrics.p90_wait_minutes
    slower = metrics.slower_share
    return text + ", " + ", ".join((
        f"P90 wait: {p90:.2f} min" if p90 is not None else "P90 wait: n/a",
        f"Time saved vs solo: {saved:+.2f} min" if saved is not None else "Time saved vs solo: n/a",
        f"Slower vs solo: {slower:.1%} ({len(metrics.time_saved_samples_seconds)} compared)"
        if slower is not None else "Slower vs solo: n/a",
    ))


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
    def record_rejection(first: str, second: str, mode: str, point: MeetingPoint, reason: str) -> None:
        rejections.append(f"  {first} + {second} · {mode.replace('_', ' ')} · {point.name} · {reason}")

    random = Random(seed)
    results: dict[str, list[MatchingMetrics]] = {}
    for trial in range(trials):
        trial_seed = seed if trials == 1 and seed is not None else random.getrandbits(64)
        plans = None
        if route is None:
            requests, quotes = synthetic_scenario(students, trial_seed, start)
        else:
            requests = generate_requests(students, seed=trial_seed, start=start)
            quotes = {}
            explain_routes = show_routes and trial == 0
            plans = build_routed_plans(
                requests, route, pickup_radius_m=pickup_radius_m,
                on_rejection=record_rejection if explain_routes else None,
            )
            taxis = sum(pair.transport_mode == "taxi" for pair in plans)
            print(f"Trial {trial + 1}: {len(requests)} requests, "
                  f"{len(plans) - taxis} routed transit options, {taxis} simulated taxi options")
            if explain_routes and rejections:
                print("Rejected meeting points")
                for rejection in rejections:
                    print(rejection)
            elif explain_routes and not plans:
                print("No pairs reached meeting-point checks.")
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
            wait_samples_seconds=tuple(value for m in summaries for value in m.wait_samples_seconds),
            time_saved_samples_seconds=tuple(value for m in summaries for value in m.time_saved_samples_seconds),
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
    parser.add_argument("--compare-radii", action="store_true", help="Run the same batches at 200, 500, and 1000 m.")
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
    if args.compare_radii and args.students is None:
        parser.error("--compare-radii requires --students")
    if args.show_routes and route is None:
        parser.error("--show-routes requires --routing prim")
    if (not args.compare_radii and args.trials is None and route is None and args.start is None and args.pickup_radius == 500):
        run_demo(students=args.students, seed=42 if args.seed is None else args.seed)
    elif args.students is not None:
        try:
            radii = (200, 500, 1000) if args.compare_radii else (args.pickup_radius,)
            seed = 42 if args.compare_radii and args.seed is None else args.seed
            # Reuse identical route queries across the radius sweep.
            router = cache(route) if route is not None and args.compare_radii else route
            for radius in radii:
                print(f"Pickup radius {radius} m")
                run_trials(
                    students=args.students, trials=args.trials or 1, seed=seed,
                    route=router, start=args.start or datetime(2026, 11, 22, 20),
                    pickup_radius_m=radius, show_routes=args.show_routes,
                )
        except (RuntimeError, ValueError) as error:
            parser.exit(1, f"{error}\n")
    else:
        run_demo()

"""Test unilateral misreports in Together's estimated-routing recommendation.

Run from the repository root:
    python -m market_design.03_strategy_proofness
"""

import csv
from argparse import ArgumentParser
from collections import defaultdict
from dataclasses import replace
from datetime import timedelta
from random import Random
from statistics import mean

from market_design.result_csv import result_csv
from model.meeting_points import halfway_point
from model.utility import pickup_walk_start
from model.users import distance_metres
from simulation.config import SYNTHETIC_TAXI_RIDE_MINUTES
from simulation.experiments import compare_matchers, simulated_fare, synthetic_scenario


def misreports(request):
    """Yield valid reports with one change, plus any dependent fields."""
    for mode in request.acceptable_modes:
        if mode != request.preferred_mode:
            yield "first-choice mode", replace(request, preferred_mode=mode)
    if request.preferred_mode is not None:
        yield "first-choice mode", replace(request, preferred_mode=None)

    if len(request.acceptable_modes) > 1:
        for mode in request.acceptable_modes:
            yield "hide an accepted mode", replace(
                request, acceptable_modes=(mode,),
                preferred_mode=request.preferred_mode if request.preferred_mode == mode else None,
                max_taxi_share_cents=request.max_taxi_share_cents if mode == "taxi" else None,
            )

    for minutes in (-15, -5, 5, 15):
        offset = timedelta(minutes=minutes)
        yield "shift departure window", replace(
            request,
            earliest_departure=request.earliest_departure + offset,
            latest_departure=request.latest_departure + offset,
            latest_walk_departure=(
                request.latest_walk_departure + offset
                if request.latest_walk_departure is not None else None
            ),
        )

    if request.max_pickup_wait_seconds is not None:
        for minutes in (0, 5, 10, 15, 20, 30):
            if 60 * minutes != request.max_pickup_wait_seconds:
                yield "pickup wait limit", replace(request, max_pickup_wait_seconds=60 * minutes)

    if request.max_taxi_share_cents is not None:
        for euros in (6, 10, 15, 20, 30, 40):
            if 100 * euros != request.max_taxi_share_cents:
                yield "taxi budget", replace(request, max_taxi_share_cents=100 * euros)


def solo_score(request):
    """Return best accepted solo utility in units of 1/60 cent."""
    costs = []
    if "public_transport" in request.acceptable_modes:
        costs.append(300 + 25 * 50)
    if "taxi" in request.acceptable_modes:
        ride = timedelta(minutes=SYNTHETIC_TAXI_RIDE_MINUTES)
        fare = simulated_fare(request.origin, request.destination, ride,
                              request.earliest_departure.hour)
        costs.append(fare + 25 * SYNTHETIC_TAXI_RIDE_MINUTES)
    return -60 * min(costs)


def realized_score(option, reported, truth, solo, bonus_cents):
    """Evaluate the offered trip with true constraints and a solo opt-out."""
    if option is None or option.transport_mode not in truth.acceptable_modes:
        return solo
    index = option.student_ids.index(truth.student_id)
    departure = option.departure_window[0]
    start = pickup_walk_start(option, reported)
    walk = option.pickup_walk_seconds[index]
    wait = (departure - start - timedelta(seconds=walk)).total_seconds()
    if (
        not truth.earliest_departure <= start <= (truth.latest_walk_departure or truth.earliest_departure)
        or departure > truth.latest_departure
        or wait < 0
        or (truth.max_pickup_wait_seconds is not None and wait > truth.max_pickup_wait_seconds)
        or (truth.max_detour_minutes is not None and walk > 60 * truth.max_detour_minutes)
        or (truth.max_pickup_walk_m is not None
            and distance_metres(truth.origin, option.pickup) > truth.max_pickup_walk_m)
    ):
        return solo

    fare, ride = 300, 50
    if option.transport_mode == "taxi":
        fare = option.taxi_shares_cents[index]
        if fare > truth.max_taxi_share_cents:
            return solo
        ride = SYNTHETIC_TAXI_RIDE_MINUTES

    shared = 60 * (bonus_cents - fare - 25 * ride) - 25 * walk - 50 * int(wait)
    return max(solo, shared)


def recommendations(requests, quotes):
    _, views = compare_matchers(requests, quotes, pickup_radius_m=500)
    return {student: view.recommended for student, view in views.items()}


def run_evening(request_count, seed, bonuses, gains, attempted):
    requests, quotes = synthetic_scenario(request_count, seed)
    truthful = recommendations(requests, quotes)
    for index, truth in enumerate(requests):
        if not truth.acceptable_modes:
            continue
        student = truth.student_id
        solo = solo_score(truth)
        baseline = {
            bonus: realized_score(truthful.get(student), truth, truth, solo, bonus)
            for bonus in bonuses
        }
        best = defaultdict(int)
        for field, report in misreports(truth):
            altered = requests.copy()
            altered[index] = report
            # Only departure shifts alter the time-dependent quote calculation.
            altered_quotes = quotes
            if field == "shift departure window":
                altered_quotes = quotes.copy()
                if "taxi" in truth.acceptable_modes:
                    for other in requests:
                        key = frozenset((student, other.student_id))
                        if key in quotes:
                            pickup = halfway_point(truth, other).coordinates
                            hour = max(report.earliest_departure, other.earliest_departure).hour
                            ride = timedelta(minutes=SYNTHETIC_TAXI_RIDE_MINUTES)
                            altered_quotes[key] = simulated_fare(pickup, truth.destination, ride, hour)
            proposed = recommendations(altered, altered_quotes).get(student)
            for bonus in bonuses:
                gain = realized_score(proposed, report, truth, solo, bonus) - baseline[bonus]
                attempted[bonus, field] += 1
                attempted[bonus, "any"] += 1
                best[bonus, field] = max(best[bonus, field], gain)

        for key, gain in best.items():
            gains[key].append(gain)
        for bonus in bonuses:
            gains[bonus, "any"].append(max(
                (gain for (value, _), gain in best.items() if value == bonus), default=0
            ))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--students", type=int, default=16)
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bonus-cents", type=int, nargs="+", default=[0, 200, 500])
    args = parser.parse_args()
    if args.students < 1 or args.trials < 1 or min(args.bonus_cents) < 0:
        parser.error("Use positive request and trial counts and nonnegative bonuses.")

    bonuses = tuple(dict.fromkeys(args.bonus_cents))
    rng = Random(args.seed)
    seeds = [args.seed] if args.trials == 1 else [rng.getrandbits(64) for _ in range(args.trials)]
    gains, attempted = defaultdict(list), defaultdict(int)
    for seed in seeds:
        run_evening(args.students, seed, bonuses, gains, attempted)

    with result_csv(__file__) as output:
        writer = csv.writer(output)
        writer.writerow(("bonus_eur", "field", "eligible_students", "reports_tested",
                         "students_with_gain", "gain_rate", "mean_positive_gain_eur", "max_gain_eur"))
        for (bonus, field), values in sorted(gains.items()):
            positive = [gain / 6000 for gain in values if gain > 0]
            writer.writerow((bonus / 100, field, len(values), attempted[bonus, field],
                             len(positive), len(positive) / len(values),
                             mean(positive) if positive else "", max(positive, default=0)))


if __name__ == "__main__":
    main()

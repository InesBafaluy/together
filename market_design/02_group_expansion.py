"""Measure coverage after filling seats in fixed recommended pairs.

Run from the repository root:
    python -m market_design.02_group_expansion --students 16 --trials 100 --seed 42
"""

import csv
from argparse import ArgumentParser
from datetime import timedelta
from functools import cache
from itertools import combinations
from math import ceil
from random import Random

from market_design._result_csv import result_csv
from model.feasibility import taxi_shares_fit_budgets
from model.meeting_points import load_meeting_venues, venue_open_for_meetup
from model.users import distance_metres
from simulation.experiments import compare_matchers, synthetic_scenario


PICKUP_RADIUS_M = 500


def can_join(request, pair, original, venue_hours):
    """Check a newcomer's compatibility with a fixed estimated trip."""
    departure = pair.departure_window[0]
    if (
        request.destination != original[0].destination
        or pair.transport_mode not in request.acceptable_modes
        or departure > request.latest_departure
        or any(distance_metres(request.origin, member.origin) > PICKUP_RADIUS_M
               for member in original)
    ):
        return False

    walk_m = distance_metres(request.origin, pair.pickup)
    walk_limit = PICKUP_RADIUS_M
    if request.max_pickup_walk_m is not None:
        walk_limit = min(walk_limit, request.max_pickup_walk_m)
    if walk_m > walk_limit:
        return False
    walk = timedelta(seconds=ceil(walk_m / 1.25))
    if request.max_detour_minutes is not None and walk > timedelta(minutes=request.max_detour_minutes):
        return False
    start = min(request.latest_walk_departure or request.earliest_departure, departure - walk)
    if start < request.earliest_departure:
        return False
    arrival = start + walk
    if (request.max_pickup_wait_seconds is not None
            and departure - arrival > timedelta(seconds=request.max_pickup_wait_seconds)):
        return False
    return venue_hours is None or venue_open_for_meetup(venue_hours, arrival, departure)


def affordable_group(pair, members):
    """Keep the original total taxi quote and divide it as evenly as cents allow."""
    if pair.transport_mode != "taxi":
        return True
    share, extra_cents = divmod(sum(pair.taxi_shares_cents), len(members))
    # Give residual cents to participants with the most budget headroom.
    by_budget = sorted(members, key=lambda member: member.max_taxi_share_cents, reverse=True)
    shares = {
        member.student_id: share + (index < extra_cents)
        for index, member in enumerate(by_budget)
    }
    return taxi_shares_fit_budgets(members, shares)


def eligible_additions(pair, original, unmatched, venue_hours):
    eligible = [request for request in unmatched if can_join(request, pair, original, venue_hours)]
    for size in (1, 2):
        for additions in combinations(eligible, size):
            if any(distance_metres(a.origin, b.origin) > PICKUP_RADIUS_M
                   for a, b in combinations(additions, 2)):
                continue
            if affordable_group(pair, (*original, *additions)):
                yield frozenset(member.student_id for member in additions)


def maximum_added(options_by_pair, extra_capacity):
    """Find the largest set of newcomers with one expansion per pair."""
    options = [
        tuple(group for group in groups if len(group) <= extra_capacity)
        for groups in options_by_pair
    ]
    options = [groups for groups in options if groups]

    @cache
    def solve(index, used):
        if index == len(options):
            return 0
        best = solve(index + 1, used)
        for group in options[index]:
            if group.isdisjoint(used):
                best = max(best, len(group) + solve(index + 1, used | group))
        return best

    return solve(0, frozenset())


def run_evening(students, seed, venues_by_pickup):
    requests, quotes = synthetic_scenario(students, seed)
    _, views = compare_matchers(requests, quotes, pickup_radius_m=PICKUP_RADIUS_M)
    pairs = list(dict.fromkeys(
        view.recommended for view in views.values() if view.recommended is not None
    ))
    matched = {student for pair in pairs for student in pair.student_ids}
    unmatched = [request for request in requests if request.student_id not in matched]
    by_id = {request.student_id: request for request in requests}

    options = [
        tuple(eligible_additions(
            pair, tuple(by_id[student] for student in pair.student_ids), unmatched,
            venues_by_pickup.get((pair.pickup_name, pair.pickup)),
        ))
        for pair in pairs
    ]
    baseline = len(matched)
    return (
        baseline,
        baseline + maximum_added(options, 1),
        baseline + maximum_added(options, 2),
    )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--students", type=int, default=16)
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.students < 1 or args.trials < 1:
        parser.error("--students and --trials must be positive.")

    venues = {(venue.name, venue.coordinates): venue.hours for venue in load_meeting_venues()}
    random = Random(args.seed)
    seeds = [args.seed] if args.trials == 1 else [random.getrandbits(64) for _ in range(args.trials)]
    results = [run_evening(args.students, seed, venues) for seed in seeds]
    matched_totals = [sum(counts) for counts in zip(*results)]
    total_requests = args.students * args.trials
    with result_csv(__file__) as output:
        writer = csv.writer(output)
        writer.writerow(("students_per_evening", "evenings", "seed", "extra_capacity",
                         "matched_requests", "total_requests", "match_rate", "added_matches"))
        for capacity, count in enumerate(matched_totals):
            writer.writerow((args.students, args.trials, args.seed, capacity, count,
                             total_requests, count / total_requests, count - matched_totals[0]))


if __name__ == "__main__":
    main()

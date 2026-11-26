"""Shared inputs and CSV runner for the three allocation property checks."""

import csv
from argparse import ArgumentParser
from collections import Counter
from random import Random

from market_design.result_csv import result_csv
from market_design.strategy_proofness import recommendation, shared_cost, solo_cost
from simulation.experiments import compare_matchers, synthetic_scenario


def utility(cost, bonus=0):
    # Estimated costs are integer multiples of 1/6000 euro. Use exact ties.
    return round((bonus - cost) * 6000) if cost is not None else float("-inf")


def evening_options(requests, quotes):
    _, views = compare_matchers(requests, quotes, pickup_radius_m=500)
    students = {request.student_id: request for request in requests}
    assigned = {sid: recommendation(views, student) for sid, student in students.items()}
    solo = {sid: utility(solo_cost(student)) for sid, student in students.items()}
    trips = dict.fromkeys(
        pair for view in views.values()
        for pair in (view.recommended, *view.alternatives) if pair is not None
    )
    costs = {
        pair: {sid: shared_cost(pair, students[sid]) for sid in pair.student_ids}
        for pair in trips
    }
    return assigned, solo, costs


def run(description, measure, script_path):
    parser = ArgumentParser(description=description)
    parser.add_argument("--students", type=int, default=16)
    parser.add_argument("--trials", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.students, args.trials) < 1:
        parser.error("Student and trial counts must be positive.")

    random = Random(args.seed)
    totals = {bonus: Counter() for bonus in (0, 2, 5, 10)}
    missing_solo = 0
    for _ in range(args.trials):
        seed = args.seed if args.trials == 1 else random.getrandbits(64)
        requests, quotes = synthetic_scenario(args.students, seed)
        assigned, solo, costs = evening_options(requests, quotes)
        missing_solo += sum(score == float("-inf") for score in solo.values())
        for bonus, counts in totals.items():
            shared = {
                pair: {sid: utility(cost, bonus) for sid, cost in scores.items()}
                for pair, scores in costs.items()
            }
            current = {
                sid: solo[sid] if pair is None else shared[pair][sid]
                for sid, pair in assigned.items()
            }
            counts.update(measure(assigned, solo, shared, current))

    with result_csv(script_path) as output:
        writer = csv.DictWriter(output, fieldnames=[
            "students_per_evening", "evenings", "seed", "companionship_euros",
            "requests_without_priced_solo", *next(iter(totals.values())),
        ])
        writer.writeheader()
        for bonus, counts in totals.items():
            writer.writerow({
                "students_per_evening": args.students, "evenings": args.trials,
                "seed": args.seed, "companionship_euros": bonus,
                "requests_without_priced_solo": missing_solo, **counts,
            })

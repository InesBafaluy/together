"""Test unilateral misreports in Together's estimated-routing recommendation.

Run from the repository root:
    python -m market_design.07_strategy_proofness

Rates use eligible student-evenings as the denominator. The same truthful
evenings are reused for every field. A successful deviation must pass the
student's original hard constraints and improve their modeled outcome.
"""

import csv
from argparse import ArgumentParser
from collections import defaultdict
from dataclasses import replace
from datetime import timedelta
from random import Random
from statistics import median

from market_design._result_csv import result_csv
from market_design._trip_utility import recommendation, shared_cost, solo_cost
from simulation.experiments import compare_matchers, synthetic_scenario


def misreports(student):
    """Yield distinct reports, changing only one preference at a time."""
    if len(student.acceptable_modes) > 1:
        for mode in student.acceptable_modes:
            if mode != student.preferred_mode:
                yield "preferred mode", replace(student, preferred_mode=mode)
        for hidden in student.acceptable_modes:
            remaining = tuple(mode for mode in student.acceptable_modes if mode != hidden)
            preferred = student.preferred_mode if student.preferred_mode in remaining else None
            budget = student.max_taxi_share_cents if "taxi" in remaining else None
            yield "hide a mode", replace(
                student, acceptable_modes=remaining, preferred_mode=preferred,
                max_taxi_share_cents=budget,
            )

    for field, label, steps in (
        ("max_taxi_share_cents", "taxi budget", (200, 500)),
        ("max_pickup_wait_seconds", "solo wait", (120, 300)),
    ):
        current = getattr(student, field)
        if current is not None:
            values = {max(0, current + sign * step) for step in steps for sign in (-1, 1)}
            for value in sorted(values - {current}):
                direction = "tighten" if value < current else "relax"
                yield f"{label}: {direction}", replace(student, **{field: value})

    ready = student.earliest_departure
    current = student.latest_walk_departure or ready
    values = {
        max(ready, min(student.latest_departure, current + timedelta(minutes=sign * step)))
        for step in (5, 10)
        for sign in (-1, 1)
    }
    for value in sorted(values - {current}):
        direction = "tighten" if value < current else "relax"
        yield f"walk-start flexibility: {direction}", replace(student, latest_walk_departure=value)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--students", type=int, default=16)
    parser.add_argument("--trials", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.students, args.trials) < 1:
        parser.error("Student and trial counts must be positive.")

    random = Random(args.seed)
    stats = defaultdict(lambda: defaultdict(list))
    bonuses = (0, 2, 5, 10)
    for _ in range(args.trials):
        seed = args.seed if args.trials == 1 else random.getrandbits(64)
        requests, quotes = synthetic_scenario(args.students, seed)
        _, truthful = compare_matchers(requests, quotes)
        for index, student in enumerate(requests):
            before = recommendation(truthful, student)
            baseline = shared_cost(before, student) if before else solo_cost(student)
            cases = defaultdict(list)
            for field, report in misreports(student):
                reports = requests.copy()
                reports[index] = report
                _, altered = compare_matchers(reports, quotes)
                after = recommendation(altered, student)
                cost = shared_cost(after, student) if after else solo_cost(student)
                cases[field].append((after, cost))

            for field, attempts in cases.items():
                row = stats[field]
                row["attempts"].append(len(attempts))
                row["infeasible"].append(any(after and cost is None for after, cost in attempts))
                row["new_match"].append(before is None and any(
                    after and cost is not None for after, cost in attempts
                ))
                # Compare costs within the same mode without assuming a solo utility.
                same_mode = [
                    baseline - cost for after, cost in attempts
                    if before and after and baseline is not None and cost is not None
                    and before.transport_mode == after.transport_mode
                ]
                row["same_mode_gain"].append(max([0.0, *same_mode]))
                for bonus in bonuses:
                    if baseline is None:
                        continue
                    gains = [
                        baseline - cost + bonus * (int(after is not None) - int(before is not None))
                        for after, cost in attempts if cost is not None
                    ]
                    if gains:
                        row[bonus].append(max([0.0, *gains]))

    with result_csv(__file__) as output:
        writer = csv.writer(output)
        writer.writerow([
            "students_per_evening", "evenings", "seed",
            "field", "eligible_students", "attempts", "infeasible_rate", "new_match_rate",
            "same_mode_cost_gain_rate", "companionship_euros", "comparable_students",
            "profitable_rate", "median_best_gain_euros",
        ])
        for field, row in stats.items():
            eligible = len(row["attempts"])
            for bonus in bonuses:
                gains = row[bonus]
                positive = [gain for gain in gains if gain > 1e-9]
                writer.writerow([
                    args.students, args.trials, args.seed,
                    field, eligible, sum(row["attempts"]), sum(row["infeasible"]) / eligible,
                    sum(row["new_match"]) / eligible,
                    sum(gain > 1e-9 for gain in row["same_mode_gain"]) / eligible, bonus,
                    len(gains), len(positive) / len(gains) if gains else "",
                    median(positive) if positive else "",
                ])


if __name__ == "__main__":
    main()

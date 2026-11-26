"""Compare Together's recommendation as requests per evening increase.

From the repository root, run:
    python -m market_design.01_market_thickness

Add --timing-plot execution_time.png to save a runtime chart (requires matplotlib).

For a smaller routing comparison, use --students 16 24 32 --trials 10
with the same seed and start for both --routing estimated and --routing prim.
PRIM requires PRIM_API_KEY and an explicit Paris local --start date and time.
The existing exact matcher can become expensive at larger request counts.
"""

import csv
from argparse import ArgumentParser
from datetime import datetime
from functools import partial
from math import sqrt
from os import getenv
from random import Random
from statistics import mean, stdev
from time import perf_counter

from market_design._result_csv import result_csv
from model.prim import prim_route
from simulation.experiments import build_routed_plans, compare_matchers, synthetic_scenario
from simulation.generate_users import generate_requests


RECOMMENDATION = "Recommendation (coverage, preference, utility)"
BASELINE_STUDENTS = 16
PICKUP_RADIUS_M = 500


def run_evening(students, seed, start, route):
    if route is None:
        requests, quotes = synthetic_scenario(students, seed, start)
        plans = None
    else:
        requests = generate_requests(students, seed=seed, start=start)
        quotes = {}
        plans = build_routed_plans(requests, route, pickup_radius_m=PICKUP_RADIUS_M)

    metrics, options = compare_matchers(
        requests, quotes, plans=plans, pickup_radius_m=PICKUP_RADIUS_M,
    )
    recommendation = metrics[RECOMMENDATION]
    matched = {
        student for student, view in options.items() if view.recommended is not None
    }
    baseline_cohort = requests[:BASELINE_STUDENTS]
    return (
        recommendation.match_rate,
        (students - len(options)) / students,
        (len(options) - len(matched)) / students,
        sum(request.student_id in matched for request in baseline_cohort) / BASELINE_STUDENTS
        if students >= BASELINE_STUDENTS else None,
        recommendation.wait_samples_seconds,
    )


def summarize(evenings):
    rates, no_partner, feasible_unmatched, cohort, waits = zip(*evenings)
    rate = mean(rates)
    margin = 1.96 * stdev(rates) / sqrt(len(rates)) if len(rates) > 1 else None
    wait_count = sum(len(samples) for samples in waits)
    return {
        "match_rate": rate,
        "match_rate_ci95_low": max(0.0, rate - margin) if margin is not None else None,
        "match_rate_ci95_high": min(1.0, rate + margin) if margin is not None else None,
        "no_feasible_partner_rate": mean(no_partner),
        "feasible_but_unmatched_rate": mean(feasible_unmatched),
        "first_16_match_rate": mean(cohort) if cohort[0] is not None else None,
        "matched_average_pickup_wait_minutes": (
            sum(sum(samples) for samples in waits) / wait_count / 60 if wait_count else None
        ),
    }


def plot_timings(rows, path, pyplot):
    rows = sorted(rows, key=lambda row: row["students_per_evening"])
    requests = [row["students_per_evening"] for row in rows]
    figure, axes = pyplot.subplots(figsize=(8, 4.5), layout="constrained")
    for column, label in (
        ("mean_execution_seconds", "Mean"),
        ("p95_execution_seconds", "95th percentile"),
    ):
        axes.plot(requests, [1000 * row[column] for row in rows], marker="o", label=label)
    axes.set(
        title=f"Together simulation runtime ({rows[0]['routing']} routing)",
        xlabel="Requests per simulated evening",
        ylabel="Execution time per evening (ms)",
        xticks=requests,
    )
    axes.grid(axis="y", alpha=0.25)
    axes.legend()
    figure.savefig(path, dpi=180)
    pyplot.close(figure)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--students", type=int, nargs="+", default=[8, 16, 24, 32])
    parser.add_argument("--trials", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--routing", choices=("estimated", "prim"), default="estimated")
    parser.add_argument("--start", type=datetime.fromisoformat)
    parser.add_argument("--timing-plot", help="Save a runtime chart to this image path.")
    args = parser.parse_args()
    if args.trials < 1 or min(args.students) < 1:
        parser.error("--trials and all --students values must be positive.")

    pyplot = None
    if args.timing_plot:
        try:
            from matplotlib import pyplot
        except ImportError:
            parser.error("--timing-plot requires matplotlib.")

    route = None
    if args.routing == "prim":
        token = getenv("PRIM_API_KEY")
        if not token or args.start is None:
            parser.error("PRIM requires PRIM_API_KEY and --start.")
        route = partial(prim_route, token=token)
    start = args.start or datetime(2026, 11, 22, 20)

    # Match the simulator's seed convention and reuse the same evenings at each size.
    random = Random(args.seed)
    seeds = [args.seed] if args.trials == 1 else [
        random.getrandbits(64) for _ in range(args.trials)
    ]
    with result_csv(__file__) as output:
        writer = None
        rows = []
        for students in args.students:
            evenings = []
            durations = []
            for seed in seeds:
                started = perf_counter()
                evening = run_evening(students, seed, start, route)
                durations.append(perf_counter() - started)
                evenings.append(evening)
            p95_index = (95 * len(durations) + 99) // 100 - 1
            summary = summarize(evenings)
            row = {
                "students_per_evening": students,
                "evenings": len(evenings),
                "seed": args.seed,
                "routing": args.routing,
                "start": start.isoformat(),
                "pickup_radius_m": PICKUP_RADIUS_M,
                **summary,
                "mean_execution_seconds": mean(durations),
                "p95_execution_seconds": sorted(durations)[p95_index],
            }
            if writer is None:
                writer = csv.DictWriter(output, fieldnames=list(row))
                writer.writeheader()
            rows.append(row)
            writer.writerow(row)
            output.flush()
    if pyplot is not None and args.timing_plot:
        plot_timings(rows, args.timing_plot, pyplot)


if __name__ == "__main__":
    main()

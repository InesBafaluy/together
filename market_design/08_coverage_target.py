"""Estimate how many requests per evening reach a target match rate.

Install NetworkX and run from the repository root:
    python -m market_design.08_coverage_target
"""

import csv
from argparse import ArgumentParser
from random import Random
from statistics import mean

from market_design._result_csv import result_csv
from simulation.experiments import (
    generate_candidate_pairs,
    load_meeting_venues,
    synthetic_scenario,
)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--students", type=int, nargs="+",
                        default=[32, 64, 96, 128, 192, 256, 384, 512, 768, 1024])
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--target", type=float, default=0.80)
    args = parser.parse_args()
    if args.trials < 1 or min(args.students) < 1:
        parser.error("Request counts and trial counts must be positive.")
    if not 0 < args.target <= 1:
        parser.error("--target must be greater than zero and at most one.")
    try:
        import networkx as nx
    except ImportError:
        parser.error("Install NetworkX with python -m pip install networkx.")

    random = Random(args.seed)
    seeds = [args.seed] if args.trials == 1 else [
        random.getrandbits(64) for _ in range(args.trials)
    ]
    venues = load_meeting_venues()
    with result_csv(__file__) as output:
        writer = csv.writer(output)
        writer.writerow(["students_per_evening", "evenings", "seed", "target", "match_rate",
                         "no_feasible_partner_rate", "target_reached"])
        for students in sorted(set(args.students)):
            rates = []
            no_partner_rates = []
            for seed in seeds:
                requests, quotes = synthetic_scenario(students, seed)
                candidates = generate_candidate_pairs(
                    requests, taxi_fares_cents=quotes, meeting_points=venues,
                    pickup_radius_m=500,
                )
                # One edge per compatible pair suffices when measuring coverage.
                graph = nx.Graph()
                graph.add_edges_from(candidate.student_ids for candidate in candidates)
                matching = nx.max_weight_matching(graph, maxcardinality=True)
                rates.append(2 * len(matching) / students)
                no_partner_rates.append((students - graph.number_of_nodes()) / students)
            match_rate = mean(rates)
            reached = match_rate >= args.target
            writer.writerow([students, args.trials, args.seed, args.target, match_rate,
                             mean(no_partner_rates), reached])
            output.flush()
            if reached:
                break


if __name__ == "__main__":
    main()

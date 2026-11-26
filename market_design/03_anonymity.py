"""Check whether student IDs or request order affect Together's recommendation.

Run from the repository root:
    python -m market_design.03_anonymity

The symmetric example goes to stderr and the simulation summary to CSV and stdout.
"""

import csv
import sys
from argparse import ArgumentParser
from collections import Counter
from dataclasses import replace
from itertools import permutations
from math import isclose
from random import Random

from market_design._result_csv import result_csv
from simulation.experiments import compare_matchers, synthetic_scenario


RECOMMENDATION = "Recommendation (coverage, preference, utility)"


def outcome(requests, quotes, original_ids):
    """Return the selected pairs in original IDs and their objective totals."""
    metrics, views = compare_matchers(requests, quotes, pickup_radius_m=500)
    by_id = {request.student_id: request for request in requests}
    selected = {
        view.recommended for view in views.values() if view.recommended is not None
    }
    pairs = {
        frozenset(original_ids[student] for student in pair.student_ids)
        for pair in selected
    }
    matched = set().union(*pairs)
    consensus = sum(
        all(by_id[student].preferred_mode == pair.transport_mode for student in pair.student_ids)
        for pair in selected
    )
    result = metrics[RECOMMENDATION]
    # The metrics expose mean utility per matched student. Recover the sum.
    utility = (result.average_utility_euros or 0) * result.matched_students
    return pairs, matched, consensus, utility


def relabel(requests, quotes, labels):
    new_ids = dict(zip((request.student_id for request in requests), labels))
    relabeled = [replace(request, student_id=new_ids[request.student_id]) for request in requests]
    moved_quotes = {
        frozenset(new_ids[student] for student in students): fare
        for students, fare in quotes.items()
    }
    original_ids = {new: old for old, new in new_ids.items()}
    return outcome(relabeled, moved_quotes, original_ids)


def compare(baseline, perturbed, counts):
    pairs, matched, consensus, utility = perturbed
    old_pairs, old_matched, old_consensus, old_utility = baseline
    same_objectives = (
        len(matched) == len(old_matched)
        and consensus == old_consensus
        and isclose(utility, old_utility, abs_tol=1e-9, rel_tol=0)
    )
    counts["comparisons"] += 1
    counts["pair_changes"] += pairs != old_pairs
    counts["matched_set_changes"] += matched != old_matched
    counts["matched_status_flips"] += len(matched ^ old_matched)
    counts["pair_changes_same_objectives"] += pairs != old_pairs and same_objectives
    counts["matched_set_changes_same_objectives"] += matched != old_matched and same_objectives
    counts["status_flips_same_objectives"] += len(matched ^ old_matched) if same_objectives else 0
    counts["objective_changes"] += not same_objectives


def symmetric_example():
    """Exhaust all label and row permutations in a three-way public transit tie."""
    template = synthetic_scenario(1, 42)[0][0]
    labels = ("A", "B", "C")
    requests = [
        replace(template, student_id=label, acceptable_modes=("public_transport",),
                preferred_mode="public_transport", max_taxi_share_cents=None)
        for label in labels
    ]
    identity = dict(zip(labels, labels))
    _, baseline, _, _ = outcome(requests, {}, identity)
    for name, outcomes in (
        ("student IDs", (relabel(requests, {}, order) for order in permutations(labels))),
        ("request rows", (outcome(order, {}, identity) for order in permutations(requests))),
    ):
        matched_counts = Counter()
        for _, matched, _, _ in outcomes:
            assert len(matched) == 2
            matched_counts.update(matched)
        counts = ", ".join(f"{label} {matched_counts[label]}/6" for label in labels)
        print(f"Symmetric example, permuting {name}: {counts}", file=sys.stderr)
    print(f"Symmetric example, original input: {', '.join(sorted(baseline))} matched", file=sys.stderr)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--students", type=int, default=16)
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--permutations", type=int, default=10, help="Shuffles per type per evening")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.students, args.trials, args.permutations) < 1:
        parser.error("Students, trials, and permutations must be positive.")

    symmetric_example()
    seed_rng = Random(args.seed)
    shuffle_rng = Random(f"anonymity:{args.seed}")
    results = {"student_ids": Counter(), "request_rows": Counter()}
    for _ in range(args.trials):
        seed = args.seed if args.trials == 1 else seed_rng.getrandbits(64)
        requests, quotes = synthetic_scenario(args.students, seed)
        identity = {request.student_id: request.student_id for request in requests}
        baseline = outcome(requests, quotes, identity)
        for _ in range(args.permutations):
            labels = list(identity)
            shuffle_rng.shuffle(labels)
            compare(baseline, relabel(requests, quotes, labels), results["student_ids"])

            rows = requests.copy()
            shuffle_rng.shuffle(rows)
            compare(baseline, outcome(rows, quotes, identity), results["request_rows"])

    fields = tuple(results["student_ids"])
    with result_csv(__file__) as output:
        writer = csv.writer(output)
        writer.writerow(("students_per_evening", "evenings", "seed", "permutations_per_evening",
                         "perturbation", *fields))
        for name, counts in results.items():
            writer.writerow((args.students, args.trials, args.seed, args.permutations,
                             name, *(counts[field] for field in fields)))


if __name__ == "__main__":
    main()

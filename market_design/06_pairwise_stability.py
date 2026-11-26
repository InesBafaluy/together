"""Count pairs that both strictly prefer the same feasible trip to their outcomes."""

from market_design._property_experiment import run


def measure(assigned, solo, shared, current):
    feasible_pairs = set()
    blocking_pairs = set()
    for scores in shared.values():
        pair = frozenset(scores)
        feasible_pairs.add(pair)
        if all(score > current[sid] for sid, score in scores.items()):
            blocking_pairs.add(pair)
    return {"feasible_pairs": len(feasible_pairs), "blocking_pairs": len(blocking_pairs),
            "evenings_with_blocking_pairs": int(bool(blocking_pairs))}


if __name__ == "__main__":
    run(__doc__, measure, __file__)

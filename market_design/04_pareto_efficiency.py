"""Check for a complete feasible reassignment that Pareto improves utility."""

from functools import cache

from market_design._property_experiment import run


def measure(assigned, solo, shared, current):
    # Index students so each option occupies one or two bits in the assignment.
    bits = {sid: 1 << index for index, sid in enumerate(assigned)}
    choices = {bit: [] for bit in bits.values()}
    options = [(bits[sid], {sid: score}) for sid, score in solo.items()]
    options.extend(
        (sum(bits[sid] for sid in scores), scores) for scores in shared.values()
    )
    for mask, scores in options:
        if all(score >= current[sid] for sid, score in scores.items()):
            gain = sum(score > current[sid] for sid, score in scores.items())
            for sid in scores:
                choices[bits[sid]].append((mask, gain))

    @cache
    def best(remaining):
        if not remaining:
            return 0
        first = remaining & -remaining
        return max(
            (gain + best(remaining ^ mask)
             for mask, gain in choices[first] if remaining & mask == mask),
            default=float("-inf"),
        )

    improved = best(sum(bits.values()))
    if improved < 0:
        raise RuntimeError("The truthful assignment must be feasible in the search.")
    return {"pareto_improvable_evenings": int(improved > 0),
            "max_improvable_students_total": improved}


if __name__ == "__main__":
    run(__doc__, measure, __file__)

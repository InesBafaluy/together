"""Compare each matched student's recommendation with their best priced solo trip."""

from market_design._property_experiment import run


def measure(assigned, solo, shared, current):
    matched = [sid for sid, pair in assigned.items() if pair is not None]
    comparable = [sid for sid in matched if solo[sid] != float("-inf")]
    prefer_solo = sum(solo[sid] > current[sid] for sid in comparable)
    return {"matched_students": len(matched), "matched_with_priced_solo": len(comparable),
            "matched_prefer_solo": prefer_solo, "evenings_with_solo_deviation": int(prefer_solo > 0)}


if __name__ == "__main__":
    run(__doc__, measure, __file__)

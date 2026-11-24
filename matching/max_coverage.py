"""Find a matching that covers the most students in a small batch."""

from collections.abc import Callable, Sequence
from functools import cache

from model.candidates import CandidatePair


# Compare all ways to choose disjoint pairs and return one with maximum coverage.
def max_coverage_match(
    candidates: Sequence[CandidatePair],
    *,
    pair_score: Callable[[CandidatePair], int] | None = None,
    score_functions: Sequence[Callable[[CandidatePair], int]] = (),
) -> list[CandidatePair]:
    """Maximize coverage, optionally breaking ties by total pair score."""
    # Index each option under both of its students so we can find their partners.
    options_by_student: dict[str, list[CandidatePair]] = {}
    for candidate in candidates:
        for student_id in candidate.student_ids:
            options_by_student.setdefault(student_id, []).append(candidate)

    objectives = (pair_score, *score_functions) if pair_score is not None else score_functions
    scores = {candidate: tuple(score(candidate) for score in objectives) for candidate in candidates}

    # Compare the totals over the entire assignment in priority order.
    def rank(matches: tuple[CandidatePair, ...]) -> tuple[int, ...]:
        return (len(matches), *(sum(scores[pair][i] for pair in matches) for i in range(len(objectives))))

    # Solve the remaining matching problem once for each set of available students.
    @cache
    def best_matching(available: frozenset[str]) -> tuple[CandidatePair, ...]:
        if not available:
            return ()

        # Pick one student. Either they go unmatched or they take one available partner.
        student_id = min(available)
        remaining = available - {student_id}
        best = best_matching(remaining)

        # Try every candidate pair involving this student. For each pair with
        # an available partner, call this function again with the students left
        # after removing both members of the pair. Combine the selected pair
        # with any matches that call returns. If the combined matching has more
        # pairs than the best found so far, make it the new best. At equal
        # coverage, a higher total pair score can also make it the new best.
        for candidate in options_by_student[student_id]:
            first_id, second_id = candidate.student_ids
            partner_id = second_id if first_id == student_id else first_id
            if partner_id not in remaining:
                continue

            # Remove both students before looking for more pairs.
            match = (candidate,) + best_matching(remaining - {partner_id})
            # Python compares the first tuple entries before looking at the second.
            if rank(match) > rank(best):
                best = match

        return best

    return list(best_matching(frozenset(options_by_student)))

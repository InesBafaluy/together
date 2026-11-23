"""Select non-overlapping candidate pairs in the order they are given."""

from collections.abc import Iterable

from model.candidates import CandidatePair


# Choose each candidate whose two students are still available.
def greedy_match(candidates: Iterable[CandidatePair]) -> list[CandidatePair]:
    """Select pairs from a list or other iterable of eligible candidates."""
    matches: list[CandidatePair] = []
    assigned_students: set[str] = set()

    for candidate in candidates:
        first_id, second_id = candidate.student_ids

        # One assigned student is enough to rule out this pair.
        if first_id in assigned_students or second_id in assigned_students:
            continue

        matches.append(candidate)
        assigned_students.update(candidate.student_ids)

    return matches

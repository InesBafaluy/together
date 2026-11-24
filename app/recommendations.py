"""Prepare recommendations and alternative trips for the app."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from matching.lexicographic import lexicographic_match
from model.candidates import CandidatePair


@dataclass(frozen=True)
class StudentOptions:
    """The trip recommended to one student and their other eligible options."""

    recommended: CandidatePair | None
    alternatives: tuple[CandidatePair, ...]


# Run the matcher once for the whole batch, then gather the options for each student.
def build_student_options(
    candidates: Sequence[CandidatePair],
    pair_score: Callable[[CandidatePair], int] | Sequence[Callable[[CandidatePair], int]],
) -> dict[str, StudentOptions]:
    """Return an options view for each student with at least one candidate."""
    recommended_by_student: dict[str, CandidatePair] = {}
    for candidate in lexicographic_match(candidates, pair_score):
        for student_id in candidate.student_ids:
            recommended_by_student[student_id] = candidate

    candidates_by_student: dict[str, list[CandidatePair]] = {}
    for candidate in candidates:
        for student_id in candidate.student_ids:
            candidates_by_student.setdefault(student_id, []).append(candidate)

    views: dict[str, StudentOptions] = {}
    for student_id, options in candidates_by_student.items():
        # An unmatched student can still have options that compete with other matches.
        recommended = recommended_by_student.get(student_id)
        alternatives = tuple(option for option in options if option != recommended)
        views[student_id] = StudentOptions(recommended, alternatives)
    return views

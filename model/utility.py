"""Score candidate pairs by how long students would wait to leave."""

from collections.abc import Mapping
from datetime import timedelta

from .candidates import CandidatePair
from .users import TripRequest


# Score a pair by the combined wait from each student's earliest departure.
def waiting_time_score(
    candidate: CandidatePair, requests_by_student: Mapping[str, TripRequest]
) -> int:
    """Return the negative total wait in whole seconds for this candidate."""
    # Use the start of the shared window as the proposed departure time.
    departure, _ = candidate.departure_window
    total_wait = timedelta()

    for student_id in candidate.student_ids:
        request = requests_by_student[student_id]
        total_wait += departure - request.earliest_departure

    # The matcher maximizes scores. A shorter wait gives a higher score.
    return -(total_wait // timedelta(seconds=1))

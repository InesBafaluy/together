"""Check the matchers on small assignments with known outcomes."""

from datetime import datetime
from unittest import TestCase

from matching.greedy import greedy_match
from matching.lexicographic import lexicographic_match
from model.candidates import CandidatePair


# Construct a candidate without routing so these tests isolate the matchers.
def pair(first: str, second: str, mode: str = "public_transport") -> CandidatePair:
    time = datetime(2026, 11, 24, 21)
    return CandidatePair((first, second), (time, time), mode)


class MatchingTests(TestCase):
    # Greedy takes the first option, but maximum coverage can match all four.
    def test_overlapping_pairs(self):
        middle, left, right = pair("B", "C"), pair("A", "B"), pair("C", "D")
        self.assertEqual(greedy_match([middle, left, right]), [middle])
        self.assertEqual(lexicographic_match([middle, left, right], ()), [left, right])

    # Prefer the first objective even when the second favors the other mode.
    # When the first ties, let the second score decide.
    def test_lexicographic_priority(self):
        transit = pair("A", "B")
        taxi = pair("A", "B", "taxi")
        fares = {transit: -300, taxi: -1500}
        waits = {transit: -20, taxi: 0}
        candidates = [transit, taxi]
        tied = dict.fromkeys(candidates, 0)
        self.assertEqual(
            lexicographic_match(candidates, (waits.__getitem__, fares.__getitem__)), [taxi]
        )
        self.assertEqual(
            lexicographic_match(candidates, (fares.__getitem__, waits.__getitem__)), [transit]
        )
        self.assertEqual(
            lexicographic_match(candidates, (tied.__getitem__, waits.__getitem__)), [taxi]
        )

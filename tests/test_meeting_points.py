"""Test meeting-point selection with predictable walking and transit times."""

from datetime import datetime, timedelta
from dataclasses import replace
from functools import partial
from unittest import TestCase

from model.meeting_points import MeetingPoint, choose_meeting_point
from model.routing import Route
from model.users import Coordinates, TripRequest


class MeetingPointTests(TestCase):
    # Create two students who become ready two minutes apart.
    def setUp(self):
        self.ready = datetime(2026, 11, 24, 23, 45)
        self.minute = timedelta(minutes=1)
        self.pickup = Coordinates(48.85, 2.34)
        self.other_pickup = Coordinates(48.85, 2.35)
        self.campus = Coordinates(48.71, 2.21)
        deadline = self.ready + 20 * self.minute
        self.first = TripRequest(
            "A", Coordinates(48.85, 2.33), self.campus, self.ready, deadline,
            ("public_transport",), None, 500,
        )
        self.second = TripRequest(
            "B", Coordinates(48.85, 2.36), self.campus, self.ready + 2 * self.minute,
            deadline, ("public_transport",), None, 500,
        )
        self.points = [
            MeetingPoint("Station entrance", self.pickup),
            MeetingPoint("Public venue", self.other_pickup),
        ]

    # Return fixed routes with configurable walks and a later arrival from the venue.
    def fake_route(
        self, origin, destination, ready, mode, deadline,
        *, venue_walk_minutes=5, walk_distance=200, boarding_delay=1,
    ):
        if mode == "walk":
            duration = 3
            if origin == self.first.origin and destination == self.other_pickup:
                duration = venue_walk_minutes
            return Route(ready, ready + duration * self.minute, walk_distance)

        duration = 40 if origin == self.other_pickup else 30
        return Route(
            ready, ready + duration * self.minute,
            first_boarding=ready + boarding_delay * self.minute,
        )

    # The venue wins because both students arrive together, even with a longer ride.
    def test_prefers_shorter_wait_alone(self):
        plan = choose_meeting_point(self.first, self.second, self.points, self.fake_route)
        self.assertIsNotNone(plan)
        self.assertEqual(plan.point, self.points[1])
        self.assertEqual(plan.solo_wait, timedelta())

    # At equal waits alone, the station wins because the shared trip arrives sooner.
    def test_breaks_wait_tie_by_shared_arrival(self):

        route = partial(self.fake_route, venue_walk_minutes=3)
        plan = choose_meeting_point(self.first, self.second, self.points[::-1], route)
        self.assertIsNotNone(plan)
        self.assertEqual(plan.point, self.points[0])
        self.assertEqual(plan.solo_wait, 2 * self.minute)

    # Reject routes beyond a student's walking limit or the shared boarding deadline.
    def test_rejects_infeasible_points(self):

        for limits in ({"walk_distance": 501}, {"boarding_delay": 30}):
            with self.subTest(limits=limits):
                route = partial(self.fake_route, **limits)
                self.assertIsNone(
                    choose_meeting_point(self.first, self.second, self.points, route)
                )

    # An empty shortlist produces no recommendation.
    def test_empty_shortlist(self):
        self.assertIsNone(
            choose_meeting_point(self.first, self.second, [], self.fake_route)
        )

    # A station at the threshold wins, but a longer walk needs a public fallback.
    def test_station_distance_threshold(self):
        points = [replace(self.points[0], is_station=True), self.points[1]]
        nearby = choose_meeting_point(self.first, self.second, points, self.fake_route)
        self.assertEqual(nearby.point, points[0])
        route = partial(self.fake_route, walk_distance=201)
        fallback = choose_meeting_point(self.first, self.second, points, route)
        self.assertEqual(fallback.point, points[1])

    # Only the early arrival uses their solo wait allowance.
    def test_pickup_wait_limit(self):
        first = replace(self.first, max_pickup_wait_seconds=60)
        second = replace(self.second, max_pickup_wait_seconds=0)
        self.assertIsNone(
            choose_meeting_point(first, second, self.points[:1], self.fake_route)
        )
        plan = choose_meeting_point(first, second, self.points, self.fake_route)
        self.assertEqual(plan.point, self.points[1])

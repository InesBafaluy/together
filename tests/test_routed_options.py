"""Check the routed simulation's two fallback paths without an API token."""

from datetime import datetime, timedelta
from unittest import TestCase
from unittest.mock import patch

from model.routed_candidates import routed_options
from model.routing import Route
from model.users import Coordinates, TripRequest
from simulation.experiments import compare_matchers, simulated_fare, taxi_router


class RoutedOptionsTests(TestCase):
    """Use fixed pedestrian paths so the test can verify the exact meeting point."""

    # Build two requests whose walks join before the boarding stop.
    def setUp(self):
        ready = datetime(2026, 11, 24, 21)
        self.join = Coordinates(48.852, 2.34)
        self.stop = Coordinates(48.855, 2.34)
        self.requests = [
            TripRequest(
                key, Coordinates(48.851, lon), Coordinates(48.71, 2.21),
                ready, ready + timedelta(minutes=30),
                ("taxi", "public_transport"), 4000, preferred_mode="taxi",
            )
            for key, lon in (("A", 2.34), ("B", 2.341))
        ]

    # Simulate PRIM returning a common boarding stop and a shared walk segment.
    def route(self, origin, destination, ready, mode, deadline):
        if mode == "walk":
            return Route(
                ready, ready + timedelta(minutes=4), distance_m=350,
                walk_path=(origin, self.join, destination),
            )
        return Route(
            ready, ready + timedelta(minutes=40),
            first_boarding=ready + timedelta(minutes=8), first_stop_coordinates=self.stop,
        )

    # Check the on-the-way coordinates, both mode options, and preference tie-break.
    @patch("model.routed_candidates.nearby_venues", return_value=[])
    def test_shared_walk_and_preferred_taxi(self, _venues):
        options = routed_options(
            self.requests, self.route, taxi_route=taxi_router(self.route), taxi_fare=simulated_fare,
        )
        transit = next(pair for pair in options if pair.transport_mode == "public_transport")
        self.assertEqual(transit.pickup, self.join)
        metrics, views = compare_matchers(self.requests, {}, plans=options)
        self.assertEqual(views["A"].recommended.transport_mode, "taxi")
        self.assertEqual(metrics["Coverage, fare, wait"].average_fare_euros, 3)
        self.assertEqual(metrics["Coverage, fare, wait"].average_time_saved_minutes, -4)
        self.assertEqual(metrics["Coverage, fare, wait"].slower_share, 1)

    # Keep an affordable midpoint taxi even when no transit trip is available.
    @patch("model.routed_candidates.nearby_venues", return_value=[])
    def test_taxi_fallback_without_transit(self, _venues):
        def walk_only(origin, destination, ready, mode, deadline):
            if mode == "walk":
                return self.route(origin, destination, ready, mode, deadline)
            return None

        options = routed_options(
            self.requests, walk_only, taxi_route=taxi_router(walk_only), taxi_fare=simulated_fare,
        )
        self.assertEqual(len(options), 1)
        taxi = next(iter(options))
        self.assertEqual(taxi.transport_mode, "taxi")
        self.assertIn("Halfway point", taxi.pickup_name)

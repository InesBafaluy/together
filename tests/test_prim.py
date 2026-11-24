"""Verify the PRIM request format and the interpretation of its responses."""

import json
from datetime import datetime, timedelta, timezone
from io import BytesIO
from os import getenv
from unittest import TestCase
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlsplit

from model.prim import DATE_FORMAT, prim_route
from model.users import Coordinates

ORIGIN = Coordinates(48.8527, 2.3432)
PICKUP = Coordinates(48.8535, 2.3443)
CAMPUS = Coordinates(48.7138, 2.2107)
READY = datetime(2026, 11, 24, 23, 45)


# Create a small response in Navitia's format without calling the service.
def journey(departure, arrival, *, walking):
    return {
        "departure_date_time": departure.strftime(DATE_FORMAT),
        "arrival_date_time": arrival.strftime(DATE_FORMAT),
        "distances": {"walking": 160},
        "sections": [{
            "type": "street_network" if walking else "public_transport",
            "departure_date_time": departure.strftime(DATE_FORMAT),
            "arrival_date_time": arrival.strftime(DATE_FORMAT),
            "from": {"name": "Saint-Michel Notre-Dame"},
            "to": {"name": "Lozère"},
            "display_informations": {"commercial_mode": "RER", "code": "B"},
        }],
    }


class PrimTests(TestCase):
    # Check the query parameters and read the walking distance from the response.
    def test_walking_request(self):
        payload = {"journeys": [journey(READY, READY + timedelta(minutes=3), walking=True)]}
        with patch("model.prim.urlopen", return_value=BytesIO(json.dumps(payload).encode())) as http:
            route = prim_route(ORIGIN, PICKUP, READY, "walk", token="mock-token")
        request = http.call_args.args[0]
        query = parse_qs(urlsplit(request.full_url).query)
        self.assertEqual(query["from"], ["2.3432;48.8527"])
        self.assertEqual(query["direct_path"], ["only"])
        self.assertEqual(request.get_header("Apikey"), "mock-token")
        self.assertIsNotNone(route)
        self.assertEqual(route.distance_m, 160)
        self.assertIsNone(route.first_boarding)

    # A faster route that boards after the deadline must be skipped.
    def test_transit_boarding_deadline_across_midnight(self):
        on_time = READY + timedelta(minutes=10)
        late = READY + timedelta(minutes=25)
        arrival = READY + timedelta(minutes=55)
        payload = {"journeys": [
            journey(late, READY + timedelta(minutes=45), walking=False),
            journey(on_time, arrival, walking=False),
        ]}
        with patch("model.prim.urlopen", return_value=BytesIO(json.dumps(payload).encode())):
            route = prim_route(
                PICKUP, CAMPUS, READY, "transit", READY + timedelta(minutes=20),
                token="mock-token",
            )
        self.assertIsNotNone(route)
        self.assertEqual(route.first_boarding, on_time)
        self.assertEqual(route.arrival, arrival)
        self.assertEqual(route.arrival.day, 25)
        leg, = route.transit_legs
        self.assertEqual((leg.mode, leg.line), ("RER", "B"))
        self.assertEqual((leg.boarding_stop, leg.alighting_stop), ("Saint-Michel Notre-Dame", "Lozère"))
        self.assertEqual((leg.departure, leg.arrival), (on_time, arrival))

    # Distinguish a rejected token from a valid request with no journey.
    def test_rejected_token(self):
        error = HTTPError("https://example.com", 401, "Unauthorized", {}, None)
        with patch("model.prim.urlopen", side_effect=error):
            with self.assertRaisesRegex(RuntimeError, "HTTP 401"):
                prim_route(PICKUP, CAMPUS, READY, "transit", token="mock-token")

    # Opt in to two real requests and check that both return usable routes.
    def test_live_walking_and_transit(self):
        if getenv("RUN_LIVE_PRIM") != "1":
            self.skipTest("Set RUN_LIVE_PRIM=1 to test against the real PRIM API.")
        token = getenv("PRIM_API_KEY")
        self.assertTrue(token, "Set PRIM_API_KEY before running the live check.")
        tomorrow = datetime.now(timezone.utc) + timedelta(days=1)
        ready = tomorrow.replace(hour=18, minute=0, second=0, microsecond=0, tzinfo=None)
        walk = prim_route(ORIGIN, PICKUP, ready, "walk", token=token)
        transit = prim_route(PICKUP, CAMPUS, ready, "transit", token=token)
        self.assertIsNotNone(walk)
        self.assertIsNotNone(walk.distance_m)
        self.assertGreater(walk.distance_m, 0)
        self.assertIsNotNone(transit)
        self.assertIsNotNone(transit.first_boarding)
        self.assertLessEqual(ready, transit.first_boarding)
        self.assertLess(transit.first_boarding, transit.arrival)

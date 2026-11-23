"""Generate fictional trip requests for experiments."""

from datetime import datetime, timedelta
from random import Random

from model.users import Coordinates, TripRequest


# Create reproducible requests with varied departure windows and taxi budgets.
def generate_requests(count: int, *, seed: int) -> list[TripRequest]:
    """Generate a small fictional batch using one shared origin and destination."""
    if count < 0:
        raise ValueError("Request count must be nonnegative.")

    random = Random(seed)
    start = datetime(2026, 11, 22, 23, 30)
    origin = Coordinates(latitude=48.86, longitude=2.35)
    campus = Coordinates(latitude=48.71, longitude=2.21)
    requests = []

    for index in range(count):
        # Pick when the student becomes ready and how long they can wait.
        earliest = start + timedelta(minutes=random.randrange(90))
        latest = earliest + timedelta(minutes=random.randint(5, 30))

        # Start with public transport. Half of students also consider a taxi.
        modes = ("public_transport",)
        taxi_budget = None
        if random.choice((True, False)):
            modes = ("public_transport", "taxi")
            taxi_budget = random.randint(10, 20) * 100

        requests.append(
            TripRequest(f"S{index + 1}", origin, campus, earliest, latest, modes, taxi_budget)
        )

    return requests

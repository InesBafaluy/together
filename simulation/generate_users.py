"""Generate fictional trip requests for experiments."""

from datetime import datetime, timedelta
from random import Random

from model.users import Coordinates, TripRequest


# Create reproducible requests with varied origins, departure windows, and budgets.
def generate_requests(count: int, *, seed: int) -> list[TripRequest]:
    """Generate fictional pickups around central Paris with one campus destination."""
    if count < 0:
        raise ValueError("Request count must be nonnegative.")

    random = Random(seed)
    # Use a separate stream so adding locations leaves the other draws reproducible.
    location_random = Random(f"pickup:{seed}")
    start = datetime(2026, 11, 22, 23, 30)
    campus = Coordinates(latitude=48.71, longitude=2.21)
    requests = []

    for index in range(count):
        # Sample an area roughly 890 m north–south by 880 m east–west.
        origin = Coordinates(
            latitude=48.86 + location_random.uniform(-0.004, 0.004),
            longitude=2.35 + location_random.uniform(-0.006, 0.006),
        )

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

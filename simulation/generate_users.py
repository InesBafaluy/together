"""Generate fictional campus-bound requests using aggregate survey inputs."""

from datetime import datetime, timedelta
from random import Random
from statistics import mean, stdev

from model.users import Coordinates, TripRequest

from . import config


# Draw a taxi budget from a Gaussian truncated to the configured price range.
def draw_taxi_budget(random: Random, centre: float, spread: float) -> int:
    lower, upper = config.TAXI_BUDGET_BOUNDS_EUROS
    if lower == upper:
        return round(lower * 100)
    if spread == 0:
        if not lower <= centre <= upper:
            raise ValueError("The fixed taxi budget falls outside its configured bounds.")
        return round(centre * 100)
    amount = random.gauss(centre, spread)
    while not lower <= amount <= upper:
        amount = random.gauss(centre, spread)
    return round(amount * 100)


# Sample fictional origins, departure times, and travel limits reproducibly.
def generate_requests(
    count: int, *, seed: int, start: datetime = datetime(2026, 11, 22, 20),
    campus: Coordinates = Coordinates(48.71093, 2.21386),
) -> list[TripRequest]:
    """Generate one small batch with a shared campus destination."""
    if count < 0:
        raise ValueError("Request count must be nonnegative.")

    random = Random(seed)
    preference_random = Random(f"preferences:{seed}")
    prices = [
        price for price, frequency in config.TAXI_BUDGET_COUNTS_EUROS.items()
        for _ in range(frequency)
    ]
    centre = mean(prices)
    spread = stdev(prices) if len(prices) > 1 else 0.0
    taxi_count = sum(n for modes, n in config.ACCEPTED_MODE_COUNTS.items() if "taxi" in modes)
    requests = []

    for index in range(count):
        latitude, longitude, _ = random.choices(
            config.DEPARTURE_ZONES, weights=[zone[2] for zone in config.DEPARTURE_ZONES]
        )[0]
        origin = Coordinates(
            latitude + random.uniform(-config.ORIGIN_LATITUDE_SPREAD, config.ORIGIN_LATITUDE_SPREAD),
            longitude + random.uniform(-config.ORIGIN_LONGITUDE_SPREAD, config.ORIGIN_LONGITUDE_SPREAD),
        )
        low, high, _ = random.choices(
            config.DEPARTURE_BANDS, weights=[band[2] for band in config.DEPARTURE_BANDS]
        )[0]
        ready = start + timedelta(minutes=random.randrange(low, high))
        modes = random.choices(
            tuple(config.ACCEPTED_MODE_COUNTS), weights=tuple(config.ACCEPTED_MODE_COUNTS.values())
        )[0]
        budget = None
        if "taxi" in modes:
            if random.randrange(taxi_count) < config.NO_TAXI_BUDGET_COUNT:
                modes = tuple(mode for mode in modes if mode != "taxi")
            else:
                budget = draw_taxi_budget(random, centre, spread)

        wait = random.choices(
            tuple(config.MAX_WAIT_COUNTS_MINUTES), weights=tuple(config.MAX_WAIT_COUNTS_MINUTES.values())
        )[0]
        detour = random.choices(
            tuple(config.MAX_DETOUR_COUNTS_MINUTES), weights=tuple(config.MAX_DETOUR_COUNTS_MINUTES.values())
        )[0]
        # The survey gives acceptable modes. Use a separate draw for first choices.
        preference = preference_random.choice(modes) if modes else None
        requests.append(TripRequest(
            f"S{index + 1}", origin, campus, ready,
            ready + timedelta(minutes=config.BOARDING_WINDOW_MINUTES), modes, budget,
            max_pickup_walk_m=config.MAX_PICKUP_WALK_M,
            max_pickup_wait_seconds=wait * 60, max_detour_minutes=detour, preferred_mode=preference,
            latest_walk_departure=ready + timedelta(minutes=config.WALK_DEPARTURE_FLEX_MINUTES),
        ))

    return requests

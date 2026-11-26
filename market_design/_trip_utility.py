"""Individual trip costs for estimated-routing market design studies."""

from datetime import timedelta

from model.utility import pickup_walk_start
from simulation.config import SYNTHETIC_TAXI_RIDE_MINUTES
from simulation.experiments import simulated_fare


def recommendation(views, student):
    options = views.get(student.student_id)
    return options.recommended if options is not None else None


def shared_cost(pair, student):
    """Return individual generalized cost in euros, or None if truly infeasible."""
    index = pair.student_ids.index(student.student_id)
    mode = pair.transport_mode
    start = pickup_walk_start(pair, student)
    departure = pair.departure_window[0]
    walk = pair.pickup_walk_seconds[index]
    wait = (departure - start).total_seconds() - walk
    if (
        mode not in student.acceptable_modes
        or not student.earliest_departure <= start <= (
            student.latest_walk_departure or student.earliest_departure
        )
        or departure > student.latest_departure
        or wait < 0
        or (student.max_pickup_wait_seconds is not None and wait > student.max_pickup_wait_seconds)
    ):
        return None

    if mode == "taxi":
        fare = pair.taxi_shares_cents[index]
        if fare > student.max_taxi_share_cents:
            return None
        ride = SYNTHETIC_TAXI_RIDE_MINUTES
    else:
        fare, ride = 300, 50
    return (fare + 25 * (ride + walk / 60) + 50 * wait / 60) / 100


def solo_cost(student):
    """Use the cheapest acceptable estimated solo mode within the taxi cap."""
    costs = []
    if "public_transport" in student.acceptable_modes:
        costs.append((300 + 25 * 50) / 100)
    if "taxi" in student.acceptable_modes:
        ride = SYNTHETIC_TAXI_RIDE_MINUTES
        fare = simulated_fare(
            student.origin, student.destination, timedelta(minutes=ride),
            student.earliest_departure.hour,
        )
        if fare <= student.max_taxi_share_cents:
            costs.append((fare + 25 * ride) / 100)
    return min(costs, default=None)

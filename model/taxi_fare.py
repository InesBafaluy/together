"""Estimate the total fare for a simulated taxi ride."""

from math import isfinite


# Add the ride charges, apply the pricing multiplier, and round to whole cents.
def estimate_taxi_fare_cents(
    distance_m: float,
    duration_minutes: float,
    *,
    base_fare_cents: int,
    cents_per_km: int,
    cents_per_minute: int,
    fare_multiplier: float = 1.0,
) -> int:
    """Return the fare for the whole vehicle before splitting it."""
    values = (
        distance_m, duration_minutes, base_fare_cents, cents_per_km,
        cents_per_minute, fare_multiplier,
    )
    if any(not isfinite(value) or value < 0 for value in values):
        raise ValueError("Distance, duration, fare rates, and multiplier must be finite and nonnegative.")

    distance_charge = (distance_m / 1000) * cents_per_km
    time_charge = duration_minutes * cents_per_minute
    subtotal = base_fare_cents + distance_charge + time_charge
    return round(subtotal * fare_multiplier)

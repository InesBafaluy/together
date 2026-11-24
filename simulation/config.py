"""Aggregate survey inputs and editable assumptions for the campus simulation."""

# 20 campus residents who reported an origin outside the campus zone.
# Each region uses a fictional sampling rectangle around one representative hub.
DEPARTURE_ZONES = (
    (48.860, 2.350, 10),  # Central Paris, 1st–4th.
    (48.851, 2.337, 6),   # Left Bank, 5th–7th.
    (48.892, 2.238, 2),   # Hauts-de-Seine, represented by La Défense.
    (48.879, 2.356, 1),   # Northern Paris, represented by Gare du Nord.
    (48.874, 2.296, 1),   # Western Paris, represented by Étoile.
)
ORIGIN_LATITUDE_SPREAD = 0.004
ORIGIN_LONGITUDE_SPREAD = 0.006

# Minutes after 20:00, using half-open intervals. Each respondent contributes
# one vote divided across their chosen bands. Weights are scaled by 12.
# The post-midnight boundaries are assumptions, independent of live timetables.
DEPARTURE_BANDS = (
    (0, 60, 39), (60, 120, 53), (120, 180, 41), (180, 240, 53),
    (240, 345, 44), (345, 420, 10),
)

# Collapse reported mode sets to the two modes the campus model can route.
# One taxi-accepting respondent reported that they would not pay for a taxi.
# Keep the compatible mode sets and resolve that conflict during sampling.
ACCEPTED_MODE_COUNTS = {
    ("public_transport", "taxi"): 14,
    ("taxi",): 4,
    ("public_transport",): 1,
    (): 1,
}
NO_TAXI_BUDGET_COUNT = 1
TAXI_BUDGET_COUNTS_EUROS = {6: 1, 10: 4, 15: 10, 20: 1, 30: 2, 40: 1}
TAXI_BUDGET_BOUNDS_EUROS = (6, 40)
MAX_WAIT_COUNTS_MINUTES = {0: 1, 5: 2, 10: 6, 15: 8, 20: 1, 30: 2}
# 25 minutes represents the open-ended survey answer "More than 20 minutes".
MAX_DETOUR_COUNTS_MINUTES = {0: 1, 5: 2, 10: 8, 15: 6, 20: 2, 25: 1}

# The boarding deadline is separate from the limit on waiting alone at a pickup.
BOARDING_WINDOW_MINUTES = 30
# Scenario assumption. Set to zero to make all generated departures exact.
WALK_DEPARTURE_FLEX_MINUTES = 5
# Personal walking cap, independent of the radius between the two origins.
MAX_PICKUP_WALK_M = 500
STATION_MEETING_LIMIT_M = 200

# Fictional taxi rates for the simulation, in cents. Duration is in-vehicle time.
TAXI_BASE_FARE_CENTS = 400
TAXI_CENTS_PER_KM = 85
TAXI_CENTS_PER_MINUTE = 25
SYNTHETIC_TAXI_RIDE_MINUTES = 30

# Calibrate a 20 km, 30-minute ride to about €50 from 01:00 to 01:59.
TAXI_FARE_MULTIPLIERS_BY_HOUR = {1: 1.75}

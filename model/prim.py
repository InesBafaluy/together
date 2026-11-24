"""Small standard-library client for the IDFM PRIM journey planner."""

import json
from datetime import datetime
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from .routing import Route, TransitLeg
from .users import Coordinates

JOURNEYS_URL = "https://prim.iledefrance-mobilites.fr/marketplace/v2/navitia/journeys"
DATE_FORMAT = "%Y%m%dT%H%M%S"


# Read the line, stops, and times for one public transport section.
def parse_transit_leg(section: dict) -> TransitLeg:
    info = section.get("display_informations", {})
    return TransitLeg(
        mode=info.get("commercial_mode") or info.get("physical_mode") or "Transit",
        line=info.get("code") or info.get("label") or info.get("name"),
        boarding_stop=section.get("from", {}).get("name") or "Unknown stop",
        alighting_stop=section.get("to", {}).get("name") or "Unknown stop",
        departure=datetime.strptime(section["departure_date_time"], DATE_FORMAT),
        arrival=datetime.strptime(section["arrival_date_time"], DATE_FORMAT),
    )


# Query PRIM for a pedestrian route or a scheduled public transport itinerary.
def prim_route(
    origin: Coordinates, destination: Coordinates, ready: datetime, mode: str,
    latest_boarding: datetime | None = None, *, token: str,
) -> Route | None:
    """Return the earliest arriving route among the options PRIM returns."""
    if mode not in ("walk", "transit"):
        raise ValueError("Route mode must be walk or transit.")
    if ready.tzinfo is not None:
        raise ValueError("Pass a local Paris date and time without an offset.")
    if mode == "walk" and origin == destination:
        return Route(ready, ready, distance_m=0)

    # Navitia takes longitude first, followed by latitude, separated by a semicolon.
    parameters = {
        "from": f"{origin.longitude};{origin.latitude}",
        "to": f"{destination.longitude};{destination.latitude}",
        "datetime": ready.strftime(DATE_FORMAT),
        "datetime_represents": "departure",
        "first_section_mode[]": "walking",
        "last_section_mode[]": "walking",
        "direct_path": "only" if mode == "walk" else "none",
    }
    request = Request(f"{JOURNEYS_URL}?{urlencode(parameters)}", headers={"apikey": token})
    try:
        with urlopen(request, timeout=15) as response:
            payload = json.load(response)
    except HTTPError as error:
        if error.code in (400, 404):
            try:
                payload = json.load(error)
            except ValueError:
                payload = {}
            if payload.get("error", {}).get("id") == "no_solution":
                return None
        raise RuntimeError(f"PRIM request failed (HTTP {error.code}).") from error
    except (URLError, TimeoutError) as error:
        raise RuntimeError("Could not connect to PRIM.") from error

    error = payload.get("error")
    if error:
        if error.get("id") == "no_solution":
            return None
        raise RuntimeError(f"PRIM returned an error: {error.get('id', 'unknown')}")

    routes = []
    for journey in payload.get("journeys", []):
        sections = journey["sections"]
        boarding = next(
            (leg for leg in sections if leg["type"] == "public_transport"), None
        )
        # Distinguish scheduled transit from a walking-only suggestion.
        if (mode == "transit") != (boarding is not None):
            continue
        departure = datetime.strptime(journey["departure_date_time"], DATE_FORMAT)
        if departure < ready:
            continue
        first_boarding = (
            datetime.strptime(boarding["departure_date_time"], DATE_FORMAT)
            if boarding is not None else None
        )
        if latest_boarding is not None and (
            first_boarding is None or first_boarding > latest_boarding
        ):
            continue
        # Read stop coordinates and walking geometry when supplied by PRIM.
        stop = (boarding or {}).get("from", {}).get("stop_point", {}).get("coord", {})
        path = tuple(
            Coordinates(float(lat), float(lon))
            for section in sections
            for lon, lat in (section.get("geojson") or {}).get("coordinates", [])
        ) if mode == "walk" else ()
        routes.append(
            Route(
                departure=departure,
                arrival=datetime.strptime(journey["arrival_date_time"], DATE_FORMAT),
                distance_m=journey.get("distances", {}).get("walking"),
                first_boarding=first_boarding,
                first_stop_coordinates=Coordinates(float(stop["lat"]), float(stop["lon"])) if stop else None,
                walk_path=path,
                transit_legs=tuple(
                    parse_transit_leg(section)
                    for section in sections
                    if section["type"] == "public_transport"
                ),
            )
        )
    return min(routes, key=lambda route: route.arrival, default=None)

"""Open an interactive map that runs the Together simulation when you press Simulate.

Run from the repository root:

    python -m simulation.visualize

Your browser opens a local page. Choose the settings, then press Simulate.
Each press calls this repository's own functions: synthetic_scenario() and
compare_matchers() for the estimated routing, or generate_requests(),
build_routed_plans() and compare_matchers() with PRIM routing. The map then
shows the pairs the main simulation selected and why the others were left out.

PRIM routing appears when PRIM_API_KEY is set, either in the terminal or in a
.env file at the repository root (one line: PRIM_API_KEY=your-key). Keep .env
out of Git by listing it in .gitignore.
Only the standard library is used. This file does not change any other module.
"""

import json
import multiprocessing
import os
import sys
import threading
import webbrowser
from argparse import ArgumentParser
from contextlib import contextmanager
from datetime import datetime, timedelta
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from collections.abc import Mapping, Sequence
from itertools import combinations
from math import ceil
from pathlib import Path

# Make the repository importable when this file is run directly
# (python simulation/visualize.py or an editor's Run button), not only with -m.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from matching.greedy import greedy_match  # noqa: E402
from model.candidates import affordable_equal_taxi_split, generate_candidate_pairs  # noqa: E402
from model.feasibility import pickup_wait_fits, schedule_pickup_walks, shared_transport_modes  # noqa: E402
from model.meeting_points import (  # noqa: E402
    MeetingPoint, halfway_point, load_meeting_venues, venue_open_for_meetup,
)
from model.prim import prim_route  # noqa: E402
from model.users import TripRequest, distance_metres  # noqa: E402

from simulation import config, experiments  # noqa: E402
from simulation.generate_users import generate_requests  # noqa: E402
from simulation.metrics import evaluate_matching  # noqa: E402

# Read NAME=value lines from .env in the repository root. A variable already set
# in the terminal wins, and values are never printed or sent to the page.
def load_env_file(path: Path = REPO_ROOT / ".env") -> list[str]:
    loaded: list[str] = []
    if not path.is_file():
        return loaded
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        name = name.strip().removeprefix("export ").strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        elif " #" in value:
            value = value.split(" #", 1)[0].rstrip()
        if name and value and name not in os.environ:
            os.environ[name] = value
            loaded.append(name)
    return loaded


# compare_matchers() prices estimated public transport at 50 minutes per student.
TRANSIT_RIDE_MINUTES = 50
# Pickup radii agreed for the comparison, as in the --pickup-radius option.
RADII = (200, 500, 1000)
# PRIM sends live requests for every pair, so keep those batches small.
MAX_STUDENTS = {"estimated": 100, "prim": 20}
# Seconds before a run is stopped. The exact matcher can take minutes on large batches.
TIME_LIMITS = {"estimated": 60, "prim": 600}
DEFAULTS = {
    "students": 16, "seed": 442, "start": "2026-11-22T20:00", "radius": 500, "routing": "estimated",
    "flex": config.WALK_DEPARTURE_FLEX_MINUTES, "window": config.BOARDING_WINDOW_MINUTES,
    "walk_cap": config.MAX_PICKUP_WALK_M,
}
# Keep fallback runs in this process one at a time, because they edit module constants.
RUN_LOCK = threading.Lock()


# Temporarily replace editable assumptions in simulation/config.py, then restore them.
@contextmanager
def scenario_settings(settings):
    values = {
        "WALK_DEPARTURE_FLEX_MINUTES": settings["flex"],
        "BOARDING_WINDOW_MINUTES": settings["window"],
        "MAX_PICKUP_WALK_M": settings["walk_cap"],
    }
    previous = {name: getattr(config, name) for name in values}
    try:
        for name, value in values.items():
            setattr(config, name, value)
        yield
    finally:
        for name, value in previous.items():
            setattr(config, name, value)


# Read the browser's settings, keep them within bounds and fill in defaults.
def read_settings(raw):
    def whole(name, low, high):
        value = int(raw.get(name, DEFAULTS[name]))
        if not low <= value <= high:
            raise ValueError(f"{name.replace('_', ' ').capitalize()} must be between {low} and {high}.")
        return value

    routing = raw.get("routing", "estimated")
    if routing not in MAX_STUDENTS:
        raise ValueError("Routing must be estimated or prim.")
    if routing == "prim" and not os.getenv("PRIM_API_KEY"):
        raise ValueError("Add PRIM_API_KEY to .env (or set it in the terminal), then restart the viewer to use PRIM.")
    settings = {
        "routing": routing,
        "students": whole("students", 2, MAX_STUDENTS[routing]),
        "seed": whole("seed", 0, 10**9),
        "radius": whole("radius", 0, 5000),
        "window": whole("window", 5, 120),
        "walk_cap": whole("walk_cap", 50, 3000),
        "start": datetime.fromisoformat(str(raw.get("start", DEFAULTS["start"]))).isoformat(timespec="minutes"),
    }
    if settings["radius"] not in RADII:
        raise ValueError("Pickup radius must be 200, 500 or 1000 m.")
    # The latest walk start must fall before the boarding deadline.
    settings["flex"] = min(whole("flex", 0, 60), settings["window"])
    return settings


# Run compare_matchers() and keep the pairs each policy selected.
def run_policies(requests, quotes, radius, plans=None):
    """compare_matchers() passes every policy's matching to evaluate_matching().

    Listening to those calls gives the selected pairs without copying the policy
    definitions, so the map always follows the main simulation.
    """
    selected = []
    evaluate = experiments.evaluate_matching

    def record(matches, requests_by_student, **options):
        matches = list(matches)
        selected.append(matches)
        return evaluate(matches, requests_by_student, **options)

    experiments.evaluate_matching = record
    try:
        metrics, _ = experiments.compare_matchers(requests, quotes, plans=plans, pickup_radius_m=radius)
    finally:
        experiments.evaluate_matching = evaluate
    # The metrics dictionary keeps the order in which the matchings were evaluated.
    return [(label, metrics[label], selected[index]) for index, label in enumerate(metrics)]


# ---------------------------------------------------------------------------
# Why a pair was not offered: the same checks as generate_candidate_pairs(),
# in the same order, reporting the first one that fails.
# ---------------------------------------------------------------------------

FEASIBLE = 8


# Name a set of modes in plain words, for example "public transport and taxi".
def names(modes: Sequence[str]) -> str:
    labels = {"public_transport": "public transport", "taxi": "taxi"}
    return " and ".join(labels.get(mode, mode) for mode in modes) or "no mode"


def euros(cents: int | None) -> str:
    return "an unknown amount" if cents is None else f"€{cents / 100:.2f}"


Explanation = tuple[int, str, str]


# Check one meeting point for a pair, in the order generate_candidate_pairs() uses.
def check_point(
    first: TripRequest, second: TripRequest, point: MeetingPoint, common: Sequence[str],
    quotes: Mapping[frozenset[str], int] | None,
) -> Explanation:
    a, b = first.student_id, second.student_id
    place = "the halfway point" if point.is_midpoint else point.name
    walks = (distance_metres(first.origin, point.coordinates), distance_metres(second.origin, point.coordinates))
    for request, walk in zip((first, second), walks):
        if request.max_pickup_walk_m is not None and walk > request.max_pickup_walk_m:
            return 2, "Walk too long", f"{request.student_id} would walk {walk:.0f} m to {place}, over the {request.max_pickup_walk_m} m cap."

    # Walks take straight-line distance at 1.25 m/s, rounded up to whole seconds.
    durations = (timedelta(seconds=ceil(walks[0] / 1.25)), timedelta(seconds=ceil(walks[1] / 1.25)))
    for request, duration in zip((first, second), durations):
        if request.max_detour_minutes is not None and duration > timedelta(minutes=request.max_detour_minutes):
            return 3, "Detour too long", f"{request.student_id}'s {duration.total_seconds() / 60:.1f} min walk to {place} is over a {request.max_detour_minutes} min detour limit."

    starts = schedule_pickup_walks(first, second, durations)
    first_arrival, second_arrival = starts[0] + durations[0], starts[1] + durations[1]
    together = max(first_arrival, second_arrival)
    if not pickup_wait_fits(first, second, first_arrival, second_arrival):
        waiter, other = (first, b) if first_arrival < second_arrival else (second, a)
        wait = (together - min(first_arrival, second_arrival)).total_seconds() / 60
        limit = (waiter.max_pickup_wait_seconds or 0) / 60
        return 4, "Wait alone too long", (
            f"{waiter.student_id} would wait alone {wait:.0f} min for {other} at {place} (limit {limit:g} min). "
            f"{a} is ready at {first.earliest_departure:%H:%M}, {b} at {second.earliest_departure:%H:%M}.")
    if point.hours is not None and not venue_open_for_meetup(point.hours, first_arrival, second_arrival):
        return 5, "Venue closed", f"{place} is closed when {a} and {b} would meet ({together:%H:%M})."
    deadline = min(first.latest_departure, second.latest_departure)
    if together > deadline:
        return 6, "After the deadline", f"{a} and {b} could only meet at {together:%H:%M}, after the {deadline:%H:%M} boarding deadline."
    if "public_transport" in common or quotes is None:
        return FEASIBLE, "Feasible", f"{a} and {b} can travel together from {place}."
    fare = quotes.get(frozenset((a, b)))
    if fare is None:
        return 7, "No taxi quote", f"There is no taxi quote for {a} and {b}."
    if affordable_equal_taxi_split(first, second, fare) is None:
        return 7, "Taxi over budget", (
            f"The {euros(fare)} taxi cannot be split within {a}'s {euros(first.max_taxi_share_cents)} "
            f"and {b}'s {euros(second.max_taxi_share_cents)} budgets.")
    return FEASIBLE, "Feasible", f"{a} and {b} can share a taxi from {place}."


# Return (how far the pair got, a short category, a sentence) for one pair of students.
def explain_pair(
    first: TripRequest, second: TripRequest, radius: float, venues: Sequence[MeetingPoint],
    quotes: Mapping[frozenset[str], int] | None,
) -> Explanation:
    a, b = first.student_id, second.student_id
    if first.destination != second.destination:
        return 0, "Different destination", f"{a} and {b} are going to different places."
    gap = distance_metres(first.origin, second.origin)
    if gap > radius:
        return 0, "Too far apart", f"{a} and {b} start {gap:.0f} m apart, beyond the {radius:g} m radius."
    common = sorted(shared_transport_modes((first, second)))
    if not common:
        return 1, "No shared mode", f"{a} accepts {names(first.acceptable_modes)}, {b} accepts {names(second.acceptable_modes)}."

    best: Explanation = (1, "No meeting point", f"No meeting point is within reach of both {a} and {b}.")
    for point in (halfway_point(first, second), *venues):
        # Catalog venues must be within the radius and each personal walking cap.
        if not point.is_midpoint and any(
            distance_metres(request.origin, point.coordinates) > min(
                radius, request.max_pickup_walk_m if request.max_pickup_walk_m is not None else radius)
            for request in (first, second)
        ):
            continue
        result = check_point(first, second, point, common, quotes)
        if result[0] > best[0]:
            best = result
        if best[0] == FEASIBLE:
            break
    return best


# Explain each unmatched student under one policy.
def unmatched_reasons(requests, matches, pair_reasons, radius):
    partner = {}
    for pair in matches:
        first, second = pair.student_ids
        partner[first], partner[second] = second, first
    reasons = {}
    for request in requests:
        student = request.student_id
        if student in partner:
            continue
        if not request.acceptable_modes:
            reasons[student] = {"category": "No accepted mode", "text": f"{student} accepts neither public transport nor taxi."}
            continue
        options = [(other.student_id, *pair_reasons[frozenset((student, other.student_id))])
                   for other in requests if other.student_id != student]
        feasible = [other for other, stage, *_ in options if stage == FEASIBLE]
        if feasible:
            taken = ", ".join(f"{other} went with {partner[other]}" for other in feasible if other in partner)
            reasons[student] = {"category": "Partners taken", "text": f"{student} could share with {', '.join(feasible)}, but under this method {taken}."}
            continue
        nearest = {other.student_id: distance_metres(request.origin, other.origin) for other in requests if other.student_id != student}
        # Report the pair that got furthest through the checks, then the closest one.
        other, stage, category, text = max(options, key=lambda option: (option[1], -nearest[option[0]]), default=(None, 0, "Alone", f"{student} is the only student."))
        if stage == 0 and other is not None:
            text = f"Nobody else starts within {radius} m of {student}; the nearest, {other}, is {nearest[other]:.0f} m away."
        reasons[student] = {"category": category, "text": text}
    return reasons


# ---------------------------------------------------------------------------
# One simulation, described for the page.
# ---------------------------------------------------------------------------

def simulate(settings, greedy_only_after=None):
    start = datetime.fromisoformat(settings["start"])
    radius = settings["radius"]
    notice = None
    with scenario_settings(settings):
        venues = load_meeting_venues()
        plans = None
        # PRIM's own reasons for rejected meeting points, keyed by pair.
        rejections: dict[frozenset[str], list[str]] = {}
        if settings["routing"] == "prim":
            requests = generate_requests(settings["students"], seed=settings["seed"], start=start)
            quotes = {}

            # Keep PRIM's own reason for each rejected meeting point.
            def record(first, second, mode, point, reason):
                rejections.setdefault(frozenset((first, second)), []).append(
                    f"{point.name} by {mode.replace('_', ' ')}: {reason}")

            route = partial(prim_route, token=os.environ["PRIM_API_KEY"])
            plans = experiments.build_routed_plans(requests, route, pickup_radius_m=radius, on_rejection=record)
            candidates = list(plans)
        else:
            requests, quotes = experiments.synthetic_scenario(settings["students"], settings["seed"], start)
            # The same call compare_matchers() makes, used here to draw the feasible pairs.
            candidates = generate_candidate_pairs(
                requests, taxi_fares_cents=quotes, meeting_points=venues, pickup_radius_m=radius)

        if greedy_only_after is not None:
            by_student = {request.student_id: request for request in requests}
            matches = greedy_match(candidates)
            policies = [("Greedy", evaluate_matching(matches, by_student), matches)]
            notice = (f"The exact methods did not finish within {greedy_only_after} s for "
                      f"{settings['students']} students, so only Greedy is shown. Fare, trip time and "
                      "utility need the exact run.")
        else:
            policies = run_policies(requests, quotes, radius, plans)

    # Explain every pair once; the reason only depends on the two students.
    offered = {frozenset(pair.student_ids) for pair in candidates}
    pair_reasons = {}
    for first, second in combinations(requests, 2):
        key = frozenset((first.student_id, second.student_id))
        if plans is None:
            pair_reasons[key] = explain_pair(first, second, radius, venues, quotes)[:3]
        elif key in offered:
            pair_reasons[key] = (FEASIBLE, "Feasible", "")
        else:
            stage, category, text = explain_pair(first, second, radius, venues, None)
            if stage >= 2:
                stage, category = 2, "No routed option"
                text = (rejections.get(key) or [f"PRIM found no shared option for {first.student_id} and {second.student_id}."])[0]
                text = f"{first.student_id} + {second.student_id} at {text}"
            pair_reasons[key] = (stage, category, text)

    # Send times as seconds after the chosen start so the page can show clock times.
    def seconds(moment):
        return int((moment - start).total_seconds()) if moment is not None else None

    ready = {request.student_id: request.earliest_departure for request in requests}

    def describe_pair(pair):
        starts = pair.pickup_walk_starts or tuple(ready[student] for student in pair.student_ids)
        ride = config.SYNTHETIC_TAXI_RIDE_MINUTES if pair.transport_mode == "taxi" else TRANSIT_RIDE_MINUTES
        described = {
            "ids": list(pair.student_ids), "mode": pair.transport_mode,
            "depart": seconds(pair.departure_window[0]),
            "arrive": seconds(pair.departure_window[0] + timedelta(minutes=ride)),
            "pickup": {"lat": pair.pickup.latitude, "lon": pair.pickup.longitude} if pair.pickup else None,
            "pickup_name": pair.pickup_name, "walk": list(pair.pickup_walk_seconds),
            "starts": [seconds(moment) for moment in starts],
            "shares": list(pair.taxi_shares_cents) if pair.taxi_shares_cents else None,
        }
        if plans is not None:
            comparison = plans[pair].comparison
            shared = comparison.shared
            described["arrive"] = seconds(shared.arrival)
            described["walk_paths"] = [[[c.latitude, c.longitude] for c in walk.walk_path] for walk in comparison.walks]
            described["legs"] = [{
                "mode": leg.mode, "line": leg.line, "from": leg.boarding_stop, "to": leg.alighting_stop,
                "dep": seconds(leg.departure), "arr": seconds(leg.arrival),
            } for leg in shared.transit_legs]
            stop = shared.first_stop_coordinates
            described["first_stop"] = {"lat": stop.latitude, "lon": stop.longitude} if stop else None
        return described

    campus = requests[0].destination if requests else None
    return {
        "settings": settings, "notice": notice,
        "start_seconds": start.hour * 3600 + start.minute * 60,
        "campus": {"lat": campus.latitude, "lon": campus.longitude} if campus else {"lat": 48.71093, "lon": 2.21386},
        "zones": [{"lat": lat, "lon": lon} for lat, lon, _ in config.DEPARTURE_ZONES],
        "zone_spread": [config.ORIGIN_LATITUDE_SPREAD, config.ORIGIN_LONGITUDE_SPREAD],
        "venues": [{"name": v.name, "lat": v.coordinates.latitude, "lon": v.coordinates.longitude} for v in venues],
        "requests": [{
            "id": r.student_id, "lat": r.origin.latitude, "lon": r.origin.longitude,
            "ready": seconds(r.earliest_departure), "deadline": seconds(r.latest_departure),
            "modes": list(r.acceptable_modes), "budget": r.max_taxi_share_cents,
            "wait_max": r.max_pickup_wait_seconds, "detour_max": r.max_detour_minutes,
            "walk_cap": r.max_pickup_walk_m, "pref": r.preferred_mode,
        } for r in requests],
        "candidate_pairs": sorted({tuple(pair.student_ids) for pair in candidates}),
        "policies": [{
            "label": label,
            "metrics": {
                "matched": summary.matched_students, "rate": summary.match_rate,
                "wait": summary.average_wait_minutes, "walk": summary.average_walk_minutes,
                "itinerary": summary.average_itinerary_minutes, "fare": summary.average_fare_euros,
                "utility": summary.average_utility_euros, "p90": summary.p90_wait_minutes,
            },
            "pairs": [describe_pair(pair) for pair in matches],
            "unmatched": unmatched_reasons(requests, matches, pair_reasons, radius),
        } for label, summary, matches in policies],
    }


# Run one simulation in a separate process so a slow batch can be stopped.
def run_in_child(connection, settings):
    try:
        connection.send({"result": simulate(settings)})
    except (ValueError, RuntimeError) as error:
        connection.send({"error": str(error)})
    except Exception as error:  # Report anything else to the page instead of failing silently.
        connection.send({"error": f"{type(error).__name__}: {error}"})
    finally:
        connection.close()


def run_with_time_limit(settings, limit):
    context = multiprocessing.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(target=run_in_child, args=(sender, settings), daemon=True)
    process.start()
    sender.close()
    try:
        if receiver.poll(limit):
            try:
                return receiver.recv()
            except EOFError:
                return {"error": "The simulation process stopped unexpectedly. Check the terminal for details."}
        return None
    finally:
        if process.is_alive():
            process.terminate()
        process.join(5)
        receiver.close()


# Serve the page and answer each Simulate press.
class Handler(BaseHTTPRequestHandler):
    time_limits = TIME_LIMITS

    def send(self, status, body, content_type):
        data = body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path.split("?")[0] in ("/", "/index.html"):
            page_defaults = {**DEFAULTS, "prim_available": bool(os.getenv("PRIM_API_KEY")),
                             "max_students": MAX_STUDENTS, "time_limits": self.time_limits}
            self.send(200, PAGE.replace("/*DEFAULTS*/{}", json.dumps(page_defaults)), "text/html; charset=utf-8")
        elif self.path == "/favicon.ico":
            self.send(204, "", "image/x-icon")
        else:
            self.send(404, "Not found", "text/plain; charset=utf-8")

    def do_POST(self):
        if self.path != "/simulate":
            return self.send(404, "Not found", "text/plain; charset=utf-8")
        try:
            length = int(self.headers.get("Content-Length", 0))
            settings = read_settings(json.loads(self.rfile.read(length) or b"{}"))
        except (ValueError, TypeError, json.JSONDecodeError) as error:
            return self.send(400, json.dumps({"error": str(error)}), "application/json")
        limit = self.time_limits[settings["routing"]]
        outcome = run_with_time_limit(settings, limit)
        if outcome is None and settings["routing"] == "estimated":
            # The exact matcher ran out of time: show the greedy baseline on the same students.
            with RUN_LOCK:
                outcome = {"result": simulate(settings, greedy_only_after=limit)}
        if outcome is None:
            return self.send(504, json.dumps({"error": f"PRIM routing did not finish within {limit} s. Try fewer students."}), "application/json")
        if "error" in outcome:
            return self.send(400, json.dumps(outcome), "application/json")
        self.send(200, json.dumps(outcome["result"]), "application/json")

    # Keep the terminal quiet; errors still reach the page.
    def log_message(self, format, *args):
        pass


PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>together — simulation</title>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:wght@400..700&family=Manrope:wght@600..800&display=swap">
<style>
:root{color-scheme:light;--navy:#071426;--line-navy:#24344f;--snow:#f5f7fa;--mist:#a7b7cc;--bg:#fafaf8;--surface:#fff;
  --ink:#111827;--body:#4b5563;--muted:#6b7280;--rule:#d9dde3;--accent:#1464FF;--taxi:#e2622c;--bar:#c9d0da;--chip:#eef2f8}
*{box-sizing:border-box;min-width:0}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 Inter,Arial,system-ui,sans-serif;-webkit-font-smoothing:antialiased}
h1,h3{font-family:Manrope,Arial,sans-serif;font-weight:800;margin:0}
button,select,input{font:inherit;color:inherit}
:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.top{background:var(--navy);color:var(--snow);padding:18px max(3vw,16px);display:flex;align-items:center;justify-content:space-between;gap:16px;flex-wrap:wrap}
.logo{display:flex;align-items:baseline;gap:1px;font:800 28px/1 Manrope,Arial,sans-serif;letter-spacing:-1px}
.logo svg{width:16px;height:21px;transform:translateY(1px)}
.top span{color:var(--mist);font-size:14px}
main{padding:28px max(3vw,16px) 40px;max-width:1520px;margin:0 auto}
.eyebrow{font-size:13px;font-weight:600;letter-spacing:2px;text-transform:uppercase;color:var(--accent);margin:0}
.intro{display:grid;gap:10px;margin-bottom:24px}
.intro h1{font-size:clamp(28px,3.4vw,44px);letter-spacing:-1px;line-height:1.08}
.intro p{color:var(--body);max-width:70ch;margin:0}
.sim{display:grid;grid-template-columns:268px minmax(0,1fr) 350px;gap:24px;align-items:start}
.panel{border-top:2px solid var(--ink);padding-top:16px}
.ctl{display:block;padding:8px 0}
.ctl-top{display:flex;justify-content:space-between;gap:10px;font-size:14px;color:var(--body)}
.ctl-top output{color:var(--ink);font-weight:600;font-variant-numeric:tabular-nums;white-space:nowrap}
.hint{font-size:12.5px;color:var(--muted);margin:4px 0 0;line-height:1.4}
input[type=range]{-webkit-appearance:none;appearance:none;width:100%;height:28px;background:transparent;margin:2px 0 0;cursor:pointer;--p:50%}
input[type=range]::-webkit-slider-runnable-track{height:4px;border-radius:4px;background:linear-gradient(90deg,var(--accent) var(--p),var(--rule) var(--p))}
input[type=range]::-moz-range-track{height:4px;border-radius:4px;background:linear-gradient(90deg,var(--accent) var(--p),var(--rule) var(--p))}
input[type=range]::-webkit-slider-thumb{-webkit-appearance:none;width:20px;height:20px;border-radius:50%;background:var(--accent);border:3px solid var(--bg);margin-top:-8px;box-shadow:0 0 0 1px var(--accent)}
input[type=range]::-moz-range-thumb{width:16px;height:16px;border-radius:50%;background:var(--accent);border:3px solid var(--bg)}
select,.field{width:100%;height:40px;margin-top:4px;padding:0 10px;border:1px solid var(--rule);border-radius:8px;background:var(--surface);font-size:15px}
.seg{display:flex;border:1px solid var(--rule);border-radius:10px;overflow:hidden;margin-top:6px}
.seg button{flex:1;min-height:38px;border:0;background:var(--surface);cursor:pointer;font-size:14px;font-variant-numeric:tabular-nums}
.seg button+button{border-left:1px solid var(--rule)}
.seg button[aria-pressed=true]{background:var(--chip);color:var(--accent);font-weight:700}
.seg button:disabled{color:#b4bac4;cursor:not-allowed}
.seed{display:grid;grid-template-columns:minmax(0,1fr) auto;gap:8px;align-items:end}
.btn{display:inline-flex;align-items:center;justify-content:center;gap:8px;min-height:40px;padding:0 14px;border-radius:10px;border:1px solid var(--rule);background:var(--surface);cursor:pointer;font-weight:600;font-size:14px;white-space:nowrap}
.btn svg{width:18px;height:18px}
.go{width:100%;min-height:52px;border:0;border-radius:10px;background:var(--accent);color:#fff;font:700 17px Manrope,Arial,sans-serif;cursor:pointer;display:flex;align-items:center;justify-content:center;gap:10px;margin-top:14px}
.go:hover{background:#0f56e0}.go[aria-busy=true]{opacity:.7;cursor:progress}
.go svg{width:18px;height:18px}
.error{color:#b42318;font-size:14px;margin:10px 0 0}
.mapbox{position:relative;background:var(--navy);border-radius:16px;height:clamp(540px,78vh,840px);overflow:hidden;box-shadow:0 30px 60px #0714262e}
.mapbox canvas{position:absolute;inset:0;width:100%;height:100%;display:block;cursor:grab;touch-action:pan-y}
.steps{position:absolute;top:14px;left:14px;right:64px;display:flex;flex-wrap:wrap;gap:5px;pointer-events:none}
.step{font-size:12px;color:var(--mist);background:#0b1d36cc;border:1px solid var(--line-navy);border-radius:999px;padding:5px 9px;transition:all .3s}
.step.on{color:#fff;border-color:#3d82ff;background:#1464ffcc}.step.done{color:var(--snow)}
.zoom{position:absolute;top:14px;right:14px;display:flex;flex-direction:column;gap:6px}
.zoom button{width:40px;height:40px;border-radius:10px;border:1px solid var(--line-navy);background:#0b1d36e6;color:var(--snow);cursor:pointer;font-size:18px;display:grid;place-items:center}
.zoom svg{width:18px;height:18px}
.legend{position:absolute;left:14px;bottom:22px;display:flex;flex-wrap:wrap;gap:6px 14px;max-width:calc(100% - 28px);padding:9px 12px;border-radius:10px;background:#0b1d36e6;border:1px solid var(--line-navy);font-size:12.5px;color:var(--mist);pointer-events:none}
.legend span{display:inline-flex;align-items:center;gap:6px;white-space:nowrap}
.legend i{width:10px;height:10px;border-radius:50%;display:inline-block;border:2px solid var(--snow)}
.counter{position:absolute;right:14px;bottom:70px;text-align:right;color:var(--snow);pointer-events:none}
.counter b{display:block;font:800 30px/1 Manrope,Arial,sans-serif}.counter span{font-size:12.5px;color:var(--mist)}
.attrib{position:absolute;right:8px;bottom:3px;font-size:10px;color:#6f819b}
.attrib a{color:#8fa3bf}
.card{position:absolute;left:50%;top:58px;transform:translateX(-50%);width:min(430px,calc(100% - 28px));background:#071426f2;border:1px solid var(--line-navy);border-radius:14px;padding:16px 18px;color:var(--snow);display:none;gap:12px}
.card.show{display:grid}.card p{color:var(--mist);font-size:15px;margin:0}.card strong{color:var(--snow)}
.card .row2{display:flex;gap:8px}.card .btn{flex:1;background:#1464FF;border-color:#1464FF;color:#fff}
.card .btn.ghost{background:transparent;border-color:var(--line-navy);color:var(--snow)}
.empty{position:absolute;inset:0;display:grid;place-items:center;pointer-events:none}
.empty p{color:var(--mist);font-size:16px;background:#0b1d36e6;border:1px solid var(--line-navy);border-radius:12px;padding:14px 18px;text-align:center;max-width:320px;margin:0}
.tiles{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px 18px;margin-top:12px}
.tile{border-top:1px solid var(--rule);padding-top:10px}
.tile span{display:block;font-size:13px;color:var(--muted)}
.tile b{display:block;font:800 26px/1.15 Manrope,Arial,sans-serif;letter-spacing:-.5px;margin-top:4px;font-variant-numeric:tabular-nums}
.tile em{display:block;font-style:normal;font-size:13px;color:var(--body)}
.tabs{display:flex;flex-wrap:wrap;gap:6px;margin:12px 0 10px}
.tabs button,.chip{border:1px solid var(--rule);background:var(--surface);border-radius:999px;padding:5px 11px;font-size:13px;cursor:pointer;min-height:32px}
.tabs button[aria-pressed=true],.chip[aria-pressed=true]{border-color:var(--accent);background:var(--chip);color:var(--accent);font-weight:600}
.row{display:grid;grid-template-columns:138px minmax(0,1fr) 70px;gap:10px;align-items:center;padding:6px;border-radius:8px;border:0;background:none;text-align:left;cursor:pointer;width:100%;font-size:13.5px}
.row:hover,.row.sel{background:var(--chip)}
.row .lab{color:var(--body);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.row .track{height:12px;position:relative}
.row .bar{position:absolute;left:0;top:0;bottom:0;border-radius:0 4px 4px 0;background:var(--bar);min-width:2px}
.row .val{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
.row.sel .lab{color:var(--ink);font-weight:700}.row.sel .bar{background:var(--accent)}
.list{max-height:320px;overflow:auto;margin-top:8px}
.item{display:grid;grid-template-columns:12px minmax(0,1fr) auto;gap:10px;padding:9px 2px;border-top:1px solid var(--rule);font-size:13.5px;cursor:pointer;background:none;border-left:0;border-right:0;border-bottom:0;text-align:left;width:100%}
.item:hover{background:var(--chip)}.item i{width:10px;height:10px;border-radius:50%;margin-top:5px}
.item i.hollow{border:2px solid var(--muted);background:none}
.item small{display:block;color:var(--muted);font-size:12.5px;line-height:1.4}
.chips{display:flex;flex-wrap:wrap;gap:6px;margin-top:10px}
.note{font-size:13px;color:var(--muted);margin:8px 0 0}
.notice{font-size:13.5px;color:var(--ink);background:#fff4ec;border:1px solid #f4c7ad;border-radius:10px;padding:10px 12px;margin-top:12px}
#tip{position:fixed;z-index:20;pointer-events:none;background:var(--navy);color:var(--snow);border:1px solid var(--line-navy);border-radius:10px;padding:10px 12px;font-size:13px;line-height:1.45;max-width:320px;box-shadow:0 10px 30px #0714264d;opacity:0;transition:opacity .12s}
#tip.show{opacity:1}#tip .m{color:var(--mist)}
@media (max-width:1240px){.sim{grid-template-columns:268px minmax(0,1fr)}.results{grid-column:1/-1;display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:24px}}
@media (max-width:800px){.sim{grid-template-columns:minmax(0,1fr)}.controls{order:2}.mapcol{order:1}.results{order:3;grid-template-columns:minmax(0,1fr)}.mapbox{height:clamp(460px,75vh,620px)}.counter{bottom:104px}.row{grid-template-columns:110px minmax(0,1fr) 64px}}
</style>
</head>
<body>
<div id="tip" role="status"></div>
<header class="top">
  <div class="logo">t<svg viewBox="0 0 100 130" aria-hidden="true"><path fill="#1464FF" fill-rule="evenodd" d="M50 130 C50 130 4 80 4 46 A46 46 0 0 1 96 46 C96 80 50 130 50 130 Z M50 27 A19 19 0 1 0 50 65 A19 19 0 1 0 50 27 Z"/></svg>gether</div>
  <span>Simulation viewer</span>
</header>
<main>
  <div class="intro">
    <p class="eyebrow">Live simulation</p>
    <h1>Run an evening in Paris.</h1>
    <p>Choose the settings and press Simulate. The simulation runs in Python, then the map shows who is matched, where they meet, how they get home, and why the others were left out.</p>
  </div>
  <div class="sim">
    <form class="controls panel" id="controls" onsubmit="return false" aria-label="Settings">
      <div class="ctl"><span class="ctl-top"><span>Routing</span></span><div class="seg" id="routing" role="group" aria-label="Routing"><button type="button" data-v="estimated">Estimated</button><button type="button" data-v="prim">PRIM</button></div><p class="hint" id="routing-hint"></p></div>
      <label class="ctl"><span class="ctl-top"><span>Students</span><output id="o-students"></output></span><input type="range" id="students" min="2" max="100" step="1"><p class="hint" id="students-hint"></p></label>
      <div class="ctl seed"><label><span class="ctl-top"><span>Seed</span></span><input class="field" type="number" id="seed" min="0" step="1"></label>
        <button class="btn" type="button" id="shuffle" title="Random seed" aria-label="Random seed"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M2 18h1.4c1.3 0 2.5-.6 3.3-1.7l6.1-8.6c.7-1.1 2-1.7 3.3-1.7H22"/><path d="m18 2 4 4-4 4"/><path d="M2 6h1.9c1.5 0 2.9.9 3.6 2.2"/><path d="M22 18h-5.9c-1.3 0-2.6-.7-3.3-1.8l-.5-.8"/><path d="m18 14 4 4-4 4"/></svg></button></div>
      <label class="ctl"><span class="ctl-top"><span>Evening starts</span></span><input class="field" type="datetime-local" id="start"></label>
      <div class="ctl"><span class="ctl-top"><span>Pickup radius</span></span><div class="seg" id="radius" role="group" aria-label="Pickup radius"><button type="button" data-v="200">200 m</button><button type="button" data-v="500">500 m</button><button type="button" data-v="1000">1 km</button></div></div>
      <label class="ctl"><span class="ctl-top"><span>Walking cap</span><output id="o-walk_cap"></output></span><input type="range" id="walk_cap" min="100" max="1000" step="50"></label>
      <label class="ctl"><span class="ctl-top"><span>Walk-start flexibility</span><output id="o-flex"></output></span><input type="range" id="flex" min="0" max="15" step="1"></label>
      <label class="ctl"><span class="ctl-top"><span>Boarding window</span><output id="o-window"></output></span><input type="range" id="window" min="10" max="60" step="5"></label>
      <label class="ctl"><span class="ctl-top"><span>Method on the map</span></span><select id="policy"></select></label>
      <label class="ctl"><span class="ctl-top"><span>Map</span></span><select id="mapstyle"><option value="dark">Dark streets (Stadia Maps)</option><option value="osm">OpenStreetMap</option><option value="outline">Simple outline (works offline)</option></select><p class="hint" id="map-hint"></p></label>
      <div class="ctl"><span class="ctl-top"><span>Animation speed</span></span><div class="seg" id="speed" role="group" aria-label="Animation speed"><button type="button" data-v="0.5">0.5×</button><button type="button" data-v="1" aria-pressed="true">1×</button><button type="button" data-v="2">2×</button></div></div>
      <button class="go" type="button" id="go"><svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><path d="M7 4.5v15l12-7.5z"/></svg><span>Simulate</span></button>
      <p class="error" id="error" role="alert"></p>
    </form>

    <div class="mapcol">
      <div class="mapbox" id="mapbox">
        <canvas id="map" role="img" aria-label="Map of Paris and the route to École Polytechnique"></canvas>
        <div class="empty" id="empty"><p>Choose the settings, then press Simulate.</p></div>
        <div class="steps" id="steps"><span class="step">1 · Requests</span><span class="step">2 · Feasible pairs</span><span class="step">3 · Matching</span><span class="step">4 · Meet up</span><span class="step">5 · Ride home</span></div>
        <div class="zoom"><button type="button" id="z-in" aria-label="Zoom in">+</button><button type="button" id="z-out" aria-label="Zoom out">−</button><button type="button" id="z-paris" aria-label="Show Paris"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"><circle cx="12" cy="12" r="3"/><path d="M12 2v4M12 18v4M2 12h4M18 12h4"/></svg></button><button type="button" id="z-all" aria-label="Show the whole trip"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M15 3h6v6M9 21H3v-6M21 3l-7 7M3 21l7-7"/></svg></button></div>
        <div class="card" id="card" role="status"></div>
        <div class="counter"><b id="count">0</b><span>home together</span></div>
        <div class="legend"><span><i style="background:#071426"></i>Waiting for a match</span><span><i style="background:#3d82ff"></i>Public transport</span><span><i style="background:#e86a35"></i>Taxi</span><span><i style="background:#071426;border-color:#52637d"></i>No match</span></div>
        <div class="attrib" id="attrib"></div>
      </div>
    </div>

    <aside class="results" aria-label="Results">
      <div class="panel"><h3>This batch</h3><div class="tiles" id="tiles"><p class="note">Results appear after the first simulation.</p></div><div id="notice"></div></div>
      <div class="panel" style="margin-top:26px"><h3>Methods</h3>
        <div class="tabs" id="tabs" role="group" aria-label="Metric"></div>
        <div id="rows"></div>
        <p class="note">Click a method to show it on the map.</p></div>
      <div class="panel" style="margin-top:26px"><h3 id="trips-title">Shared trips</h3><div class="list" id="trips"></div></div>
      <div class="panel" style="margin-top:26px"><h3 id="miss-title">Not matched</h3><div class="chips" id="miss-chips"></div><div class="list" id="miss"></div></div>
    </aside>
  </div>
</main>
<script>
{
const DEFAULTS = /*DEFAULTS*/{};
const $ = s => document.querySelector(s);
const esc = v => String(v).replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
const DAY = 86400, reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
const SHORT = {'Greedy': 'Greedy', 'Coverage only': 'Coverage only', 'Coverage, wait': 'Cov → wait', 'Coverage, fare, wait': 'Cov → fare → wait',
  'Coverage, wait, fare': 'Cov → wait → fare', 'Coverage, detour, wait': 'Cov → detour → wait', 'Coverage, utility': 'Cov → utility',
  'Recommendation (coverage, preference, utility)': 'Recommendation'};
const short = l => SHORT[l] || l;
const f1 = v => v == null ? '—' : v.toFixed(1);
let RUN = null, policy = 'Recommendation (coverage, preference, utility)', speed = 1, metric = 'matched', missFilter = null;
const S0 = {students: DEFAULTS.students, seed: DEFAULTS.seed, start: DEFAULTS.start, radius: DEFAULTS.radius, routing: DEFAULTS.routing, flex: DEFAULTS.flex, window: DEFAULTS.window, walk_cap: DEFAULTS.walk_cap};
const clock = t => { const d = (((t + (RUN ? RUN.start_seconds : 0)) % DAY) + DAY) % DAY; return String(Math.floor(d / 3600)).padStart(2, '0') + ':' + String(Math.floor(d % 3600 / 60)).padStart(2, '0'); };
const tip = $('#tip');
function showTip(html, x, y) {
  tip.innerHTML = html; tip.classList.add('show');
  const w = tip.offsetWidth, h = tip.offsetHeight;
  tip.style.left = Math.max(8, x + 14 + w > innerWidth - 8 ? x - w - 14 : x + 14) + 'px';
  tip.style.top = Math.max(8, y + 14 + h > innerHeight - 8 ? y - h - 14 : y + 14) + 'px';
}
const hideTip = () => tip.classList.remove('show');

/* ---------- settings ---------- */
const RANGES = {students: v => v, walk_cap: v => v + ' m', flex: v => v + ' min', window: v => v + ' min'};
const paint = el => el.style.setProperty('--p', ((el.value - el.min) / (el.max - el.min) * 100) + '%');
const segSet = (box, v) => { for (const b of box.children) b.setAttribute('aria-pressed', b.dataset.v === String(v)); };
function studentsHint() {
  const lim = DEFAULTS.time_limits[S0.routing];
  $('#students-hint').textContent = S0.routing === 'prim' ? `PRIM sends live requests for every pair, so batches stop at ${DEFAULTS.max_students.prim} students.`
    : S0.students > 40 ? `Large batch: the exact methods can take minutes. After ${lim} s they stop and Greedy is shown on the same students.` : '';
}
for (const [id, fmt] of Object.entries(RANGES)) {
  const el = $('#' + id); el.value = S0[id]; paint(el); $('#o-' + id).textContent = fmt(S0[id]);
  el.addEventListener('input', () => { S0[id] = +el.value; paint(el); $('#o-' + id).textContent = fmt(S0[id]); studentsHint(); });
}
function setRouting(v) {
  S0.routing = v; segSet($('#routing'), v);
  const el = $('#students'); el.max = DEFAULTS.max_students[v];
  if (S0.students > +el.max) { S0.students = +el.max; el.value = S0.students; $('#o-students').textContent = S0.students; }
  paint(el);
  $('#routing-hint').textContent = v === 'prim' ? 'Live walking and transit routes from PRIM. Pick a date its timetable covers.'
    : DEFAULTS.prim_available ? 'Straight-line walks at 1.25 m/s, 50 min transit, 30 min taxi.' : 'Straight-line walks at 1.25 m/s, 50 min transit, 30 min taxi. Add PRIM_API_KEY to .env and restart the viewer to enable PRIM.';
  studentsHint();
}
$('#routing [data-v=prim]').disabled = !DEFAULTS.prim_available;
$('#routing').addEventListener('click', e => { const b = e.target.closest('button'); if (b && !b.disabled) setRouting(b.dataset.v); });
setRouting(S0.routing);
$('#seed').value = S0.seed; $('#seed').addEventListener('change', e => { S0.seed = Math.max(0, Math.round(+e.target.value || 0)); e.target.value = S0.seed; });
$('#start').value = S0.start; $('#start').addEventListener('change', e => { if (e.target.value) S0.start = e.target.value.slice(0, 16); });
segSet($('#radius'), S0.radius);
$('#radius').addEventListener('click', e => { const b = e.target.closest('button'); if (b) { S0.radius = +b.dataset.v; segSet($('#radius'), S0.radius); } });
$('#speed').addEventListener('click', e => { const b = e.target.closest('button'); if (b) { speed = +b.dataset.v; segSet($('#speed'), b.dataset.v); } });
$('#shuffle').addEventListener('click', () => { S0.seed = Math.floor(Math.random() * 100000); $('#seed').value = S0.seed; simulate(); });
$('#policy').innerHTML = Object.keys(SHORT).map(l => `<option value="${esc(l)}">${esc(short(l))}</option>`).join('');
$('#policy').value = policy;
$('#policy').addEventListener('change', e => setPolicy(e.target.value));
$('#go').addEventListener('click', simulate);

/* ---------- call the Python simulation ---------- */
async function simulate() {
  const go = $('#go'); if (go.getAttribute('aria-busy') === 'true') return;
  go.setAttribute('aria-busy', 'true'); go.querySelector('span').textContent = S0.routing === 'prim' ? 'Asking PRIM…' : 'Running…'; $('#error').textContent = '';
  try {
    const res = await fetch('/simulate', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(S0)});
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || 'The simulation failed.');
    RUN = data;
    RUN.policyMap = Object.fromEntries(RUN.policies.map(p => [p.label, p]));
    if (!RUN.policyMap[policy]) policy = RUN.policies[RUN.policies.length - 1].label;
    $('#policy').innerHTML = RUN.policies.map(p => `<option value="${esc(p.label)}">${esc(short(p.label))}</option>`).join('');
    $('#policy').value = policy; missFilter = null;
    $('#empty').style.display = 'none';
    $('#notice').innerHTML = RUN.notice ? `<p class="notice">${esc(RUN.notice)}</p>` : '';
    setupGeo(); renderResults(); buildPlan(); play();
  } catch (err) {
    $('#error').textContent = err.message === 'Failed to fetch' ? 'Cannot reach the Python server. Is python -m simulation.visualize still running?' : err.message;
  } finally { go.removeAttribute('aria-busy'); go.querySelector('span').textContent = 'Simulate'; }
}
function setPolicy(label) {
  policy = label; $('#policy').value = label; missFilter = null;
  if (!RUN) return;
  renderResults(); buildPlan(); play(PH.C0);
}

/* ---------- results panel ---------- */
const METRICS = [
  ['matched', 'Matched', m => m.matched, (v, m) => `${v} · ${Math.round(m.rate * 100)}%`],
  ['wait', 'Wait alone', m => m.wait, v => v == null ? '—' : f1(v) + ' min'],
  ['fare', 'Fare', m => m.fare, v => v == null ? '—' : '€' + v.toFixed(2)],
  ['itinerary', 'Trip time', m => m.itinerary, v => v == null ? '—' : Math.round(v) + ' min'],
  ['utility', 'Utility', m => m.utility, v => v == null ? '—' : '−€' + Math.abs(v).toFixed(2)],
];
$('#tabs').innerHTML = METRICS.map(([k, l]) => `<button type="button" data-k="${k}" aria-pressed="${k === metric}">${l}</button>`).join('');
$('#tabs').addEventListener('click', e => { const b = e.target.closest('button'); if (!b) return; metric = b.dataset.k; for (const x of $('#tabs').children) x.setAttribute('aria-pressed', x === b); renderRows(); });
$('#rows').addEventListener('click', e => { const b = e.target.closest('.row'); if (b) setPolicy(b.dataset.p); });
$('#trips').addEventListener('click', e => { const b = e.target.closest('.item'); if (b) focusIds(b.dataset.k.split('|')); });
$('#miss').addEventListener('click', e => { const b = e.target.closest('.item'); if (b) focusIds([b.dataset.k]); });
$('#miss-chips').addEventListener('click', e => { const b = e.target.closest('.chip'); if (!b) return; missFilter = missFilter === b.dataset.c ? null : b.dataset.c; renderMissing(); });
function renderRows() {
  if (!RUN) return;
  const [, , get, fmt] = METRICS.find(m => m[0] === metric);
  const vals = RUN.policies.map(p => get(p.metrics)), max = Math.max(...vals.map(v => Math.abs(v || 0)), 1e-9);
  $('#rows').innerHTML = RUN.policies.map((p, i) => `<button type="button" class="row${p.label === policy ? ' sel' : ''}" data-p="${esc(p.label)}"><span class="lab">${esc(short(p.label))}</span><span class="track"><span class="bar" style="width:${(Math.abs(vals[i] || 0) / max * 100).toFixed(1)}%"></span></span><span class="val">${esc(fmt(vals[i], p.metrics))}</span></button>`).join('');
}
const legsText = c => c.legs && c.legs.length ? c.legs.map(l => `${l.mode}${l.line ? ' ' + l.line : ''} ${l.from} ${clock(l.dep)} → ${l.to} ${clock(l.arr)}`).join(' · ') : '';
function renderMissing() {
  const pol = RUN.policyMap[policy], miss = Object.entries(pol.unmatched || {});
  const counts = {};
  for (const [, r] of miss) counts[r.category] = (counts[r.category] || 0) + 1;
  $('#miss-title').textContent = `Not matched · ${miss.length} of ${RUN.requests.length}`;
  $('#miss-chips').innerHTML = Object.entries(counts).sort((a, b) => b[1] - a[1]).map(([c, n]) => `<button type="button" class="chip" data-c="${esc(c)}" aria-pressed="${missFilter === c}">${esc(c)} · ${n}</button>`).join('');
  const shown = miss.filter(([, r]) => !missFilter || r.category === missFilter).sort((a, b) => +a[0].slice(1) - +b[0].slice(1));
  $('#miss').innerHTML = shown.length ? shown.map(([id, r]) => `<button type="button" class="item" data-k="${esc(id)}"><i class="hollow"></i><span><b>${esc(id)}</b> · ${esc(r.category)}<small>${esc(r.text)}</small></span><span></span></button>`).join('') : '<p class="note">Everyone was matched.</p>';
}
function renderResults() {
  const pol = RUN.policyMap[policy], m = pol.metrics, n = RUN.requests.length;
  const taxi = pol.pairs.filter(c => c.mode === 'taxi').length;
  $('#tiles').innerHTML = [
    ['Students matched', `${m.matched} / ${n}`, short(policy)],
    ['Feasible pairs', String(RUN.candidate_pairs.length), `of ${n * (n - 1) / 2} possible`],
    ['Shared trips', String(pol.pairs.length), `${pol.pairs.length - taxi} public transport · ${taxi} taxi`],
    ['Average wait alone', m.wait == null ? '—' : f1(m.wait) + ' min', m.p90 == null ? 'no matches' : 'P90 ' + f1(m.p90) + ' min'],
  ].map(([l, v, s]) => `<div class="tile"><span>${esc(l)}</span><b>${esc(v)}</b><em>${esc(s)}</em></div>`).join('');
  renderRows();
  $('#trips-title').textContent = 'Shared trips · ' + short(policy);
  $('#trips').innerHTML = pol.pairs.length ? [...pol.pairs].sort((a, b) => a.depart - b.depart).map(c => {
    const w = [0, 1].map(k => c.depart - c.starts[k] - c.walk[k]);
    const how = c.mode === 'taxi' ? `Taxi · €${(c.shares[0] / 100).toFixed(2)} + €${(c.shares[1] / 100).toFixed(2)}` : 'Public transport';
    const legs = legsText(c);
    return `<button type="button" class="item" data-k="${esc(c.ids.join('|'))}"><i style="background:${c.mode === 'taxi' ? 'var(--taxi)' : 'var(--accent)'}"></i><span><b>${esc(c.ids.join(' + '))}</b> · ${esc(how)}<small>Meet at ${esc(c.pickup_name || 'the halfway point')} · walks ${f1(c.walk[0] / 60)} and ${f1(c.walk[1] / 60)} min · waits ${f1(w[0] / 60)} and ${f1(w[1] / 60)} min · home ${clock(c.arrive)}${legs ? '<br>' + esc(legs) : ''}</small></span><small>${clock(c.depart)}</small></button>`;
  }).join('') : '<p class="note">No pair passes every limit in this batch. Try a wider radius, more flexibility or more students.</p>';
  renderMissing();
}

/* ---------- map geometry ---------- */
const LAT0 = 48.80, KX = 111.32 * Math.cos(LAT0 * Math.PI / 180), KY = 110.57;
const P2 = (lat, lon) => ({x: (lon - 2.30) * KX, y: (LAT0 - lat) * KY});
const LL = p => ({lat: LAT0 - p.y / KY, lon: 2.30 + p.x / KX});
const poly = a => a.map(([la, lo]) => P2(la, lo));
const PERIPH = poly([[48.8780,2.2830],[48.8835,2.2880],[48.8860,2.2920],[48.8905,2.3010],[48.8945,2.3135],[48.8975,2.3290],[48.8995,2.3445],[48.8985,2.3590],[48.8985,2.3700],[48.8975,2.3860],[48.8880,2.3930],[48.8800,2.4010],[48.8770,2.4070],[48.8640,2.4105],[48.8530,2.4105],[48.8470,2.4105],[48.8350,2.4060],[48.8295,2.3990],[48.8290,2.3900],[48.8235,2.3790],[48.8215,2.3690],[48.8190,2.3595],[48.8165,2.3445],[48.8200,2.3340],[48.8230,2.3250],[48.8275,2.3050],[48.8320,2.2880],[48.8360,2.2740],[48.8380,2.2570],[48.8480,2.2565],[48.8530,2.2600],[48.8590,2.2690],[48.8660,2.2730],[48.8720,2.2770]]);
const SEINE = poly([[48.8130,2.4280],[48.8200,2.4130],[48.8270,2.3870],[48.8335,2.3790],[48.8385,2.3745],[48.8445,2.3665],[48.8490,2.3600],[48.8515,2.3540],[48.8545,2.3470],[48.8570,2.3420],[48.8585,2.3375],[48.8605,2.3290],[48.8640,2.3195],[48.8640,2.3110],[48.8640,2.3015],[48.8610,2.2950],[48.8570,2.2880],[48.8520,2.2810],[48.8465,2.2755],[48.8400,2.2690],[48.8350,2.2610],[48.8300,2.2500],[48.8260,2.2400],[48.8280,2.2310],[48.8360,2.2240],[48.8440,2.2195],[48.8550,2.2200],[48.8660,2.2240],[48.8760,2.2380],[48.8830,2.2520],[48.8880,2.2620],[48.8950,2.2760],[48.9020,2.2900],[48.9080,2.3050],[48.9150,2.3150]]);
const stations = a => a.map(([n, la, lo]) => ({n, ...P2(la, lo)}));
const RER_B = stations([['Gare du Nord',48.8809,2.3553],['Châtelet–Les Halles',48.8619,2.3470],['Saint-Michel',48.8534,2.3446],['Luxembourg',48.8462,2.3405],['Port-Royal',48.8406,2.3371],['Denfert-Rochereau',48.8338,2.3324],['Cité Universitaire',48.8211,2.3385],['Gentilly',48.8155,2.3413],['Laplace',48.8077,2.3354],['Arcueil–Cachan',48.7990,2.3277],['Bagneux',48.7928,2.3229],['Bourg-la-Reine',48.7801,2.3125],['Parc de Sceaux',48.7704,2.3093],['La Croix de Berny',48.7620,2.3048],['Antony',48.7547,2.3006],['Fontaine Michalon',48.7436,2.2911],['Les Baconnets',48.7390,2.2830],['Massy–Verrières',48.7344,2.2723],['Massy–Palaiseau',48.7255,2.2577],['Palaiseau',48.7175,2.2468],['Palaiseau–Villebon',48.7112,2.2378],['Lozère',48.7059,2.2196]]);
const RER_A = stations([['La Défense',48.8919,2.2380],['Charles de Gaulle–Étoile',48.8738,2.2950],['Auber',48.8723,2.3296],['Châtelet–Les Halles',48.8619,2.3470],['Gare de Lyon',48.8443,2.3740],['Nation',48.8483,2.3959]]);
const BUS = poly([[48.7255,2.2577],[48.7232,2.2470],[48.7196,2.2340],[48.7146,2.2236],[48.71093,2.21386]]);
const ROAD_N = {DEF:[48.8920,2.2370],NEU:[48.8855,2.2585],MAI:[48.8780,2.2830],ETO:[48.8738,2.2950],CON:[48.8656,2.3212],OPE:[48.8710,2.3320],GDN:[48.8800,2.3550],CHA:[48.8580,2.3470],SMI:[48.8530,2.3440],SGP:[48.8540,2.3330],INV:[48.8580,2.3130],TRO:[48.8628,2.2870],MTP:[48.8420,2.3210],DEN:[48.8340,2.3320],ITA:[48.8310,2.3555],POR:[48.8233,2.3254],PIT:[48.8190,2.3595],PVE:[48.8320,2.2880],PSC:[48.8378,2.2564],PSV:[48.8297,2.2309],SCL:[48.8440,2.2190],SUR:[48.8700,2.2260],A61:[48.8050,2.3360],A62:[48.7800,2.3400],A6B:[48.8000,2.3560],A6M:[48.7680,2.3460],WIS:[48.7420,2.3280],A10:[48.7290,2.2850],PAL:[48.7180,2.2500],N1:[48.8150,2.2240],VEL:[48.7840,2.2080],BIE:[48.7600,2.1950],SAC:[48.7330,2.1800],COR:[48.7180,2.1950],CAM:[48.71093,2.21386]};
const ROAD_E = 'DEF-NEU NEU-MAI MAI-ETO ETO-CON ETO-TRO TRO-INV CON-OPE OPE-GDN OPE-CHA CON-CHA CHA-GDN CHA-SMI SMI-SGP SGP-INV CON-INV INV-MTP SGP-MTP SMI-DEN MTP-DEN DEN-POR MTP-PVE TRO-PSC PVE-PSC PSC-PSV MAI-PSC SUR-DEF SUR-SCL SCL-PSV SMI-ITA DEN-ITA ITA-PIT POR-A61 A61-A62 A62-A6M PIT-A6B A6B-A6M A6M-WIS WIS-A10 A10-PAL PAL-CAM PSV-N1 N1-VEL VEL-BIE BIE-SAC SAC-COR COR-CAM'.split(' ').map(e => e.split('-'));
const RN = Object.fromEntries(Object.entries(ROAD_N).map(([k, [la, lo]]) => [k, P2(la, lo)]));
const ZONE_NAMES = ['Central Paris', 'Left Bank', 'La Défense', 'Gare du Nord', 'Étoile'];
let CAMPUS = P2(48.71093, 2.21386), VEN = [], ZONES = [];
function setupGeo() {
  CAMPUS = P2(RUN.campus.lat, RUN.campus.lon);
  VEN = RUN.venues.map(v => ({n: v.name, ...P2(v.lat, v.lon)}));
  const [dl, dn] = RUN.zone_spread;
  ZONES = RUN.zones.map((z, i) => ({n: RUN.zones.length === ZONE_NAMES.length ? ZONE_NAMES[i] : '', a: P2(z.lat + dl, z.lon - dn), b: P2(z.lat - dl, z.lon + dn)}));
}
const dist = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);
const lenOf = pts => pts.reduce((s, p, i) => i ? s + dist(pts[i - 1], p) : 0, 0);
function along(pts, d) {
  for (let i = 1; i < pts.length; i++) {
    const l = dist(pts[i - 1], pts[i]);
    if (d <= l || i === pts.length - 1) { const f = l ? Math.max(0, Math.min(1, d / l)) : 0; return {x: pts[i - 1].x + (pts[i].x - pts[i - 1].x) * f, y: pts[i - 1].y + (pts[i].y - pts[i - 1].y) * f, i}; }
    d -= l;
  }
  return {...pts[pts.length - 1], i: pts.length - 1};
}
// Illustrative road path to campus: shortest path on a small sketch of the network.
const ADJ = {}, DTO = {}, NEXT = {};
for (const [a, b] of ROAD_E) { (ADJ[a] ||= []).push(b); (ADJ[b] ||= []).push(a); }
(() => { const q = new Set(Object.keys(RN)); for (const k of q) DTO[k] = Infinity; DTO.CAM = 0;
  while (q.size) { let u = null; for (const k of q) if (u == null || DTO[k] < DTO[u]) u = k; q.delete(u);
    for (const v of ADJ[u] || []) { const nd = DTO[u] + dist(RN[u], RN[v]); if (nd < DTO[v]) { DTO[v] = nd; NEXT[v] = u; } } } })();
function taxiPath(p) {
  let best = null, bd = Infinity;
  for (const k of Object.keys(RN)) { const d = dist(p, RN[k]) * 1.3 + DTO[k]; if (d < bd) { bd = d; best = k; } }
  const pts = [p]; let k = best; while (k) { pts.push(k === 'CAM' ? CAMPUS : RN[k]); k = NEXT[k]; }
  return [{mode: 'taxi', pts}];
}
// Illustrative transit path: walk to the nearest RER station, ride to Massy–Palaiseau, then bus 91.06.
function transitPath(p, stop) {
  const boards = [...RER_A.slice(0, 4).map((s, i) => ({line: 'A', i, s})), ...RER_B.slice(0, 6).map((s, i) => ({line: 'B', i, s}))];
  const ref = stop || p;
  let b = boards[0]; for (const c of boards) if (dist(ref, c.s) < dist(ref, b.s)) b = c;
  const segs = [{mode: 'walk', pts: stop ? [p, stop, b.s] : [p, b.s]}];
  if (b.line === 'A' && b.i < 3) segs.push({mode: 'rer', pts: RER_A.slice(b.i, 4)});
  segs.push({mode: 'rer', pts: RER_B.slice(b.line === 'B' ? b.i : 1, 19)});
  segs.push({mode: 'bus', pts: [...BUS.slice(0, -1), CAMPUS]});
  return segs;
}
const SPEED = {walk: 0.9, rer: 7, bus: 3.2, taxi: 6};
function routeOf(segs, dur) { for (const s of segs) { s.len = lenOf(s.pts); s.w = s.len / SPEED[s.mode]; } return {segs, W: segs.reduce((a, s) => a + s.w, 0), dur}; }
function routeAt(r, f) {
  let w = Math.max(0, Math.min(1, f)) * r.W;
  for (let i = 0; i < r.segs.length; i++) { const s = r.segs[i]; if (w <= s.w || i === r.segs.length - 1) { const d = s.w ? Math.min(1, w / s.w) * s.len : 0; return {seg: i, d, pos: along(s.pts, d)}; } w -= s.w; }
}

/* ---------- canvas, camera and map tiles ---------- */
const box = $('#mapbox'), cv = $('#map'), ctx = cv.getContext('2d');
let VW = 0, VH = 0, DPR = 1, autoCam = true, viewMode = 'all', needDraw = true;
const cam = {x: 0, y: 0, s: 30}, target = {x: 0, y: 0, s: 30};
const S = p => ({x: (p.x - cam.x) * cam.s + VW / 2, y: (p.y - cam.y) * cam.s + VH / 2});
function bboxOf(pts, pad) { let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity; for (const p of pts) { x0 = Math.min(x0, p.x); y0 = Math.min(y0, p.y); x1 = Math.max(x1, p.x); y1 = Math.max(y1, p.y); } return {x0: x0 - pad, y0: y0 - pad, x1: x1 + pad, y1: y1 + pad}; }
function fitTo(b, instant) {
  if (!VW || !VH) return;
  const top = 64, bottom = 78;
  target.s = Math.min(220, (VW - 40) / Math.max(b.x1 - b.x0, 0.6), (VH - top - bottom) / Math.max(b.y1 - b.y0, 0.6));
  target.x = (b.x0 + b.x1) / 2; target.y = (b.y0 + b.y1) / 2 - (top - bottom) / 2 / target.s;
  if (instant) Object.assign(cam, target);
  needDraw = true;
}
const VIEW_ALL = () => bboxOf([P2(48.902, 2.236), P2(48.885, 2.372), CAMPUS, P2(48.705, 2.19)], 0.6);
const VIEW_PARIS = () => bboxOf(PLAN && PLAN.students.length ? PLAN.students.map(s => s.o) : [P2(48.895, 2.235), P2(48.845, 2.36)], 0.7);
function resize() { DPR = Math.min(2, devicePixelRatio || 1); VW = box.clientWidth; VH = box.clientHeight; cv.width = Math.round(VW * DPR); cv.height = Math.round(VH * DPR); if (autoCam) fitTo(viewMode === 'paris' ? VIEW_PARIS() : VIEW_ALL(), true); needDraw = true; }
new ResizeObserver(resize).observe(box);
// Street tiles drawn under the animation. Neither source needs an API key on your own computer:
// Stadia Maps allows keyless use from localhost, and OpenStreetMap allows light use with credit.
const OSM_CREDIT = '© <a href="https://www.openstreetmap.org/copyright" target="_blank" rel="noopener">OpenStreetMap</a> contributors';
const MAPS = {
  dark: {url: (z, x, y) => `https://tiles.stadiamaps.com/tiles/alidade_smooth_dark/${z}/${x}/${y}${DPR > 1 ? '@2x' : ''}.png`, max: 20, look: 'dark',
    credit: '© <a href="https://stadiamaps.com/" target="_blank" rel="noopener">Stadia Maps</a> · © <a href="https://openmaptiles.org/" target="_blank" rel="noopener">OpenMapTiles</a> · ' + OSM_CREDIT},
  osm: {url: (z, x, y) => `https://tile.openstreetmap.org/${z}/${x}/${y}.png`, max: 19, look: 'light', credit: OSM_CREDIT},
  outline: null,
};
let mapStyle = 'dark';
const tileCache = new Map(), tileStats = {dark: {ok: 0, failed: 0}, osm: {ok: 0, failed: 0}};
const lon2x = (lon, z) => (lon + 180) / 360 * 2 ** z;
const lat2y = (lat, z) => { const r = lat * Math.PI / 180; return (1 - Math.log(Math.tan(r) + 1 / Math.cos(r)) / Math.PI) / 2 * 2 ** z; };
const x2lon = (x, z) => x / 2 ** z * 360 - 180;
const y2lat = (y, z) => { const n = Math.PI - 2 * Math.PI * y / 2 ** z; return Math.atan(Math.sinh(n)) * 180 / Math.PI; };
function setMapStyle(style, automatic) {
  mapStyle = style; $('#mapstyle').value = style;
  const map = MAPS[style];
  $('#attrib').innerHTML = map ? map.credit : '';
  $('#map-hint').textContent = automatic ? 'The street map did not load, so the viewer switched map. Choose another one if this one is empty.' : '';
  needDraw = true;
}
function tileImage(style, z, x, y) {
  const key = style + '/' + z + '/' + x + '/' + y;
  let img = tileCache.get(key);
  if (!img) {
    img = new Image();
    const stats = tileStats[style];
    img.onload = () => { stats.ok++; needDraw = true; };
    img.onerror = () => {
      img.failed = true; stats.failed++; needDraw = true;
      // A source that refuses every tile is skipped: dark streets, then OpenStreetMap, then the outline.
      if (stats.ok === 0 && stats.failed >= 6 && mapStyle === style) setMapStyle(style === 'dark' ? 'osm' : 'outline', true);
    };
    img.src = MAPS[style].url(z, x, y);
    tileCache.set(key, img);
  }
  return img;
}
function drawTiles() {
  const map = MAPS[mapStyle];
  if (!map) return;
  const metresPerPixel = 1000 / cam.s;
  const z = Math.max(9, Math.min(map.max, 18, Math.round(Math.log2(156543.03 * Math.cos(LAT0 * Math.PI / 180) / metresPerPixel))));
  const nw = LL({x: cam.x - VW / 2 / cam.s, y: cam.y - VH / 2 / cam.s}), se = LL({x: cam.x + VW / 2 / cam.s, y: cam.y + VH / 2 / cam.s});
  const x0 = Math.floor(lon2x(nw.lon, z)), x1 = Math.floor(lon2x(se.lon, z)), y0 = Math.floor(lat2y(nw.lat, z)), y1 = Math.floor(lat2y(se.lat, z));
  if ((x1 - x0 + 1) * (y1 - y0 + 1) > 120) return;
  const drawn = [];
  for (let x = x0; x <= x1; x++) for (let y = y0; y <= y1; y++) {
    const a = S(P2(y2lat(y, z), x2lon(x, z))), b = S(P2(y2lat(y + 1, z), x2lon(x + 1, z)));
    const img = tileImage(mapStyle, z, x, y), rect = [a.x, a.y, b.x - a.x + 0.6, b.y - a.y + 0.6];
    if (img.complete && img.naturalWidth) { ctx.drawImage(img, ...rect); drawn.push(rect); }
    else {
      // Until a tile arrives, stretch the matching part of its parent tile if that one is loaded.
      const parent = tileCache.get(mapStyle + '/' + (z - 1) + '/' + (x >> 1) + '/' + (y >> 1));
      if (parent && parent.complete && parent.naturalWidth) { const w = parent.naturalWidth / 2; ctx.drawImage(parent, (x & 1) * w, (y & 1) * w, w, w, ...rect); drawn.push(rect); }
    }
  }
  if (!drawn.length) return;
  // Recolour the tiles with the deck's navy: lighten dark tiles, or invert light ones first.
  ctx.save(); ctx.beginPath(); for (const r of drawn) ctx.rect(...r); ctx.clip();
  if (map.look === 'light') {
    ctx.globalCompositeOperation = 'difference'; ctx.fillStyle = '#ffffff'; ctx.fillRect(0, 0, VW, VH);
    ctx.globalCompositeOperation = 'color'; ctx.fillStyle = '#123a73'; ctx.fillRect(0, 0, VW, VH);
    ctx.globalCompositeOperation = 'multiply'; ctx.fillStyle = '#b8c4d6'; ctx.fillRect(0, 0, VW, VH);
  } else {
    ctx.globalCompositeOperation = 'screen'; ctx.fillStyle = COL.navy; ctx.fillRect(0, 0, VW, VH);
  }
  ctx.restore();
}
$('#mapstyle').addEventListener('change', e => setMapStyle(e.target.value, false));
function zoomBy(f, cx = VW / 2, cy = VH / 2) {
  autoCam = false;
  const wx = (cx - VW / 2) / cam.s + cam.x, wy = (cy - VH / 2) / cam.s + cam.y, ns = Math.max(8, Math.min(900, cam.s * f));
  cam.x = wx - (cx - VW / 2) / ns; cam.y = wy - (cy - VH / 2) / ns; cam.s = ns; Object.assign(target, cam); needDraw = true;
}
$('#z-in').onclick = () => zoomBy(1.5); $('#z-out').onclick = () => zoomBy(1 / 1.5);
$('#z-paris').onclick = () => { autoCam = false; fitTo(VIEW_PARIS()); };
$('#z-all').onclick = () => { autoCam = false; fitTo(VIEW_ALL()); };
cv.addEventListener('wheel', e => { if (!(e.ctrlKey || e.metaKey)) return; e.preventDefault(); const r = cv.getBoundingClientRect(); zoomBy(e.deltaY < 0 ? 1.15 : 1 / 1.15, e.clientX - r.left, e.clientY - r.top); }, {passive: false});
let drag = null;
cv.addEventListener('pointerdown', e => { drag = {x: e.clientX, y: e.clientY, cx: cam.x, cy: cam.y, moved: false}; cv.setPointerCapture(e.pointerId); });
cv.addEventListener('pointerup', () => { drag = null; });
cv.addEventListener('pointermove', e => {
  const r = cv.getBoundingClientRect();
  if (drag) {
    const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
    if (Math.abs(dx) + Math.abs(dy) > 3) { drag.moved = true; autoCam = false; }
    if (drag.moved) { cam.x = drag.cx - dx / cam.s; cam.y = drag.cy - dy / cam.s; Object.assign(target, cam); needDraw = true; hideTip(); return; }
  }
  hover(e.clientX - r.left, e.clientY - r.top, e.clientX, e.clientY);
});
cv.addEventListener('pointerleave', () => { hideTip(); hoverId = null; needDraw = true; });

/* ---------- animation plan ---------- */
const COL = {transit: '#3d82ff', taxi: '#e86a35', snow: '#F5F7FA', navy: '#071426', dim: '#52637d'};
const PH = {A1: 1.1, C0: 1.3, C1: 2.3, M0: 2.5, M1: 3.5, W0: 3.7, W1: 7.4, R0: 8.2};
let PLAN = null, T = 0, playing = false, last = 0, hoverId = null, flash = null;
function buildPlan() {
  const pol = RUN.policyMap[policy];
  const students = RUN.requests.map((r, i) => ({r, i, o: P2(r.lat, r.lon), pair: null, k: 0}));
  const byId = new Map(students.map(s => [s.r.id, s]));
  // Animation seconds per ride, proportional to the model's ride time (50 min transit = 5.4 s).
  const dur = seconds => Math.max(2.5, Math.min(8, 5.4 * seconds / 3000));
  const pairs = [...pol.pairs].sort((a, b) => a.depart - b.depart).map(c => {
    const pk = c.pickup ? P2(c.pickup.lat, c.pickup.lon) : byId.get(c.ids[0]).o;
    const stop = c.first_stop ? P2(c.first_stop.lat, c.first_stop.lon) : null;
    const p = {c, pk, key: c.ids.join('|'), col: c.mode === 'taxi' ? COL.taxi : COL.transit,
      route: routeOf(c.mode === 'taxi' ? taxiPath(pk) : transitPath(pk, stop), dur(c.arrive - c.depart))};
    // With PRIM, each student walks the street path it returned; otherwise a straight line.
    p.walkPaths = c.ids.map((id, k) => {
      const s = byId.get(id), path = (c.walk_paths && c.walk_paths[k]) || [];
      return [s.o, ...path.map(([la, lo]) => P2(la, lo)), pk];
    });
    c.ids.forEach((id, k) => { const s = byId.get(id); s.pair = p; s.k = k; });
    return p;
  });
  // Everyone meets at W1; earlier steps keep the proportions of the real minutes.
  const span = Math.max(300, ...pairs.map(p => p.c.depart - Math.min(...p.c.starts)));
  const k = (PH.W1 - PH.W0) / span;
  for (const p of pairs) p.walkT = [0, 1].map(j => ({s: PH.W1 - (p.c.depart - p.c.starts[j]) * k, a: PH.W1 - (p.c.depart - p.c.starts[j] - p.c.walk[j]) * k}));
  const stag = Math.min(0.45, 3.2 / Math.max(1, pairs.length));
  pairs.forEach((p, i) => { p.t0 = PH.R0 + i * stag; p.t1 = p.t0 + p.route.dur; });
  const solo = students.filter(s => !s.pair);
  solo.forEach((s, i) => {
    const mode = s.r.pref || s.r.modes[0];
    s.solo = mode ? {route: routeOf(mode === 'taxi' ? taxiPath(s.o) : transitPath(s.o), dur(mode === 'taxi' ? 1800 : 3000)), t0: PH.R0 + 0.2 + i * Math.min(0.12, 1.5 / Math.max(1, solo.length))} : null;
    if (s.solo) s.solo.t1 = s.solo.t0 + s.solo.route.dur;
  });
  const edges = RUN.candidate_pairs.map(([a, b]) => [byId.get(a), byId.get(b)]).filter(e => e[0] && e[1]);
  const end = Math.max(PH.R0 + 1, ...pairs.map(p => p.t1), ...solo.filter(s => s.solo).map(s => s.solo.t1)) + 0.6;
  PLAN = {students, pairs, edges, end, byId, used: new Set(pol.pairs.map(c => c.pickup_name).filter(Boolean))};
}
function play(from = 0) {
  if (!PLAN) return;
  $('#card').classList.remove('show');
  autoCam = true; viewMode = 'paris'; fitTo(VIEW_PARIS(), from === 0);
  if (reduced) { T = PLAN.end; playing = false; viewMode = 'all'; fitTo(VIEW_ALL()); finish(); return; }
  T = from; playing = true; last = performance.now();
}
function focusIds(ids) {
  if (!PLAN) return;
  const pts = ids.map(id => PLAN.byId.get(id)).filter(Boolean).map(s => s.o);
  const pair = PLAN.pairs.find(p => p.key === ids.join('|'));
  if (pair) pts.push(pair.pk);
  if (!pts.length) return;
  flash = {ids, until: performance.now() + 2200}; autoCam = false; fitTo(bboxOf(pts, 0.5));
  box.scrollIntoView({behavior: reduced ? 'auto' : 'smooth', block: 'nearest'});
}
function setSteps() {
  const idx = T < PH.C0 ? 0 : T < PH.M0 ? 1 : T < PH.W0 ? 2 : T < PH.R0 ? 3 : 4, done = PLAN && T >= PLAN.end;
  [...$('#steps').children].forEach((el, i) => { el.classList.toggle('on', !done && playing && i === idx); el.classList.toggle('done', !!done || i < idx); });
}
function finish() {
  const pr = PLAN.pairs, n = PLAN.students.length, m = pr.length * 2, tx = pr.filter(p => p.c.mode === 'taxi').length;
  const parts = [pr.length - tx ? `${pr.length - tx} by public transport` : '', tx ? `${tx} by shared taxi` : ''].filter(Boolean).join(', ');
  $('#card').innerHTML = `<p><strong>${m} of ${n} students got home together</strong>${pr.length ? ` in ${pr.length} shared trip${pr.length > 1 ? 's' : ''} (${parts})` : ''}. ${n - m} travelled alone; the panel on the right says why.</p><p>Method: ${esc(short(policy))} · seed ${RUN.settings.seed} · ${RUN.settings.radius} m radius · ${RUN.settings.routing === 'prim' ? 'PRIM routing' : 'estimated routing'}</p><div class="row2"><button class="btn" type="button" id="replay">Replay</button><button class="btn ghost" type="button" id="explore">Explore the map</button></div>`;
  $('#card').classList.add('show');
  $('#replay').onclick = () => play(0);
  $('#explore').onclick = () => $('#card').classList.remove('show');
}
const ease = t => t < 0 ? 0 : t > 1 ? 1 : t * t * (3 - 2 * t);
function studentPos(s, t) {
  const p = s.pair;
  if (!p) {
    // Unmatched students travel alone, then reappear at their origin so they can be inspected.
    if (s.solo && t >= s.solo.t0 && t < PLAN.end) { const f = (t - s.solo.t0) / s.solo.route.dur; return f >= 1 ? null : {...routeAt(s.solo.route, ease(f)).pos, solo: true}; }
    return {...s.o};
  }
  const w = p.walkT[s.k], path = p.walkPaths[s.k];
  if (t < w.s) return {...s.o};
  if (t < w.a) return along(path, ease((t - w.s) / (w.a - w.s)) * lenOf(path));
  if (t < p.t0) return {...p.pk, waiting: t < PH.W1};
  return null;
}

/* ---------- drawing ---------- */
const PIN = new Path2D('M50 130 C50 130 4 80 4 46 A46 46 0 0 1 96 46 C96 80 50 130 50 130 Z M50 27 A19 19 0 1 0 50 65 A19 19 0 1 0 50 27 Z');
const ICONS = {
  rer: new Path2D('M8 3.1V7a4 4 0 0 0 8 0V3.1 M9 15l-1-1 M15 15l1-1 M9 19c-2.8 0-5-2.2-5-5v-4a8 8 0 0 1 16 0v4c0 2.8-2.2 5-5 5Z M8 19l-2 3 M16 19l2 3'),
  bus: new Path2D('M8 6v6 M15 6v6 M2 12h19.6 M18 18h3s.5-1.7.8-2.8c.1-.4.2-.8.2-1.2 0-.4-.1-.8-.2-1.2l-1.4-5C20.1 6.8 19.1 6 18 6H4a2 2 0 0 0-2 2v10h3 M9 18h5 M5 18a2 2 0 1 0 4 0a2 2 0 1 0-4 0 M14 18a2 2 0 1 0 4 0a2 2 0 1 0-4 0'),
  taxi: new Path2D('M19 17h2c.6 0 1-.4 1-1v-3c0-.9-.7-1.7-1.5-1.9C18.7 10.6 16 10 16 10s-1.3-1.4-2.2-2.3c-.5-.4-1.1-.7-1.8-.7H5c-.6 0-1.1.4-1.4.9l-1.4 2.9A3.7 3.7 0 0 0 2 12v4c0 .6.4 1 1 1h2 M9 17h6 M5 17a2 2 0 1 0 4 0a2 2 0 1 0-4 0 M15 17a2 2 0 1 0 4 0a2 2 0 1 0-4 0'),
};
function line(pts) { ctx.beginPath(); pts.forEach((p, i) => { const q = S(p); i ? ctx.lineTo(q.x, q.y) : ctx.moveTo(q.x, q.y); }); }
function partial(pts, f) { const d = lenOf(pts) * f, at = along(pts, d); return [...pts.slice(0, at.i), at]; }
function label(text, p, o = {}) {
  ctx.font = `${o.w || 500} ${o.size || 11}px Inter, Arial, sans-serif`; ctx.fillStyle = o.color || '#6f819b';
  ctx.textAlign = o.align || 'center'; ctx.textBaseline = 'middle';
  if (o.halo) { ctx.lineWidth = 3; ctx.strokeStyle = '#071426'; ctx.strokeText(text, p.x, p.y); }
  ctx.fillText(text, p.x, p.y);
}
let placed = [];
function softLabel(text, p, o = {}) {
  ctx.font = `${o.w || 500} ${o.size || 11}px Inter, Arial, sans-serif`;
  const w = ctx.measureText(text).width, h = (o.size || 11) + 4, x0 = o.align === 'left' ? p.x : p.x - w / 2;
  const r = [x0 - 2, p.y - h / 2, x0 + w + 2, p.y + h / 2];
  if (placed.some(q => r[0] < q[2] && r[2] > q[0] && r[1] < q[3] && r[3] > q[1])) return;
  placed.push(r); label(text, p, o);
}
function drawSketch(z) {
  // Hand-drawn outline of Paris, visible until the street tiles arrive (or if they cannot load).
  ctx.fillStyle = COL.navy; ctx.fillRect(0, 0, VW, VH);
  line(PERIPH); ctx.closePath(); ctx.fillStyle = '#0a1c35'; ctx.fill(); ctx.strokeStyle = '#22385a'; ctx.lineWidth = 2; ctx.stroke();
  line(SEINE); ctx.strokeStyle = '#13305a'; ctx.lineWidth = Math.max(3, 0.11 * z); ctx.stroke();
  ctx.strokeStyle = '#16294a'; ctx.lineWidth = Math.max(1.2, Math.min(3, z / 25)); for (const [a, b] of ROAD_E) { line([RN[a], RN[b]]); ctx.stroke(); }
  ctx.lineWidth = 2; ctx.strokeStyle = 'rgba(61,130,255,.32)'; line(RER_B); ctx.stroke();
  ctx.strokeStyle = 'rgba(167,183,204,.22)'; line(RER_A); ctx.stroke();
}
function drawBase() {
  const z = cam.s;
  ctx.lineJoin = 'round'; ctx.lineCap = 'round';
  // The sketch is always drawn first, so the map is never empty while tiles load or if they are blocked.
  drawSketch(z);
  drawTiles();
  const stats = tileStats[mapStyle];
  $('#attrib').style.display = stats && stats.ok ? '' : 'none';
  ctx.setLineDash([3, 4]); ctx.lineWidth = 1; ctx.strokeStyle = 'rgba(167,183,204,.35)';
  for (const zz of ZONES) { const a = S(zz.a), b = S(zz.b); ctx.strokeRect(a.x, a.y, b.x - a.x, b.y - a.y); if (z > 38 && zz.n) label(zz.n, {x: (a.x + b.x) / 2, y: a.y - 9}, {color: '#9fb1cb', halo: true}); }
  ctx.setLineDash([]);
  for (const v of VEN) {
    const q = S(v), used = PLAN && PLAN.used.has(v.n);
    ctx.save(); ctx.translate(q.x, q.y); ctx.rotate(Math.PI / 4); ctx.fillStyle = used ? '#f5f7fa' : 'rgba(245,247,250,.45)'; ctx.fillRect(-2.8, -2.8, 5.6, 5.6); ctx.restore();
    if (z > 110 || (used && z > 50)) label(v.n, {x: q.x + 7, y: q.y}, {color: used ? '#e3eaf5' : '#9fb1cb', size: 10.5, align: 'left', halo: true});
  }
  const cp = S(CAMPUS);
  ctx.save(); ctx.translate(cp.x - 11, cp.y - 29); ctx.scale(0.22, 0.22); ctx.fillStyle = '#1464FF'; ctx.fill(PIN, 'evenodd'); ctx.restore();
  label('École Polytechnique', {x: cp.x + 16, y: cp.y - 20}, {color: '#f5f7fa', size: 12.5, w: 700, align: 'left', halo: true});
  const km = z >= 120 ? 0.5 : z >= 60 ? 1 : z >= 25 ? 2 : 5, px = km * z;
  ctx.strokeStyle = '#8fa3bf'; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(VW - 20 - px, VH - 30); ctx.lineTo(VW - 20, VH - 30); ctx.stroke();
  label(km < 1 ? '500 m' : km + ' km', {x: VW - 20 - px / 2, y: VH - 40}, {color: '#9fb1cb', halo: true});
}
function dot(q, fill, stroke, r = 5.5, alpha = 1) { ctx.globalAlpha = alpha; ctx.beginPath(); ctx.arc(q.x, q.y, r, 0, 7); ctx.fillStyle = fill; ctx.fill(); ctx.lineWidth = 2; ctx.strokeStyle = stroke; ctx.stroke(); ctx.globalAlpha = 1; }
function badge(q, mode, col) {
  ctx.beginPath(); ctx.arc(q.x, q.y, 12.5, 0, 7); ctx.fillStyle = col; ctx.fill(); ctx.lineWidth = 2; ctx.strokeStyle = COL.snow; ctx.stroke();
  ctx.save(); ctx.translate(q.x - 8, q.y - 8.4); ctx.scale(2 / 3, 2 / 3); ctx.strokeStyle = '#fff'; ctx.lineWidth = 2.1; ctx.stroke(ICONS[mode]); ctx.restore();
}
function draw(now) {
  ctx.setTransform(DPR, 0, 0, DPR, 0, 0); drawBase();
  if (!PLAN) return;
  placed = [];
  const t = T;
  if (t >= PH.C0) {
    const f = ease((t - PH.C0) / (PH.C1 - PH.C0)), fade = t < PH.M1 ? 1 : Math.max(0.25, 1 - (t - PH.M1) / 1.2);
    ctx.lineWidth = 1; ctx.strokeStyle = `rgba(167,183,204,${0.5 * fade})`;
    for (const [a, b] of PLAN.edges) { const p = S(a.o), q = S({x: a.o.x + (b.o.x - a.o.x) * f, y: a.o.y + (b.o.y - a.o.y) * f}); ctx.beginPath(); ctx.moveTo(p.x, p.y); ctx.lineTo(q.x, q.y); ctx.stroke(); }
  }
  if (t >= PH.M0) {
    const f = ease((t - PH.M0) / (PH.M1 - PH.M0));
    for (const p of PLAN.pairs) {
      if (t >= p.t0) continue;
      ctx.globalAlpha = t < PH.W0 ? f : Math.max(0.45, 1 - (t - PH.W0) / 2); ctx.strokeStyle = p.col; ctx.lineWidth = 2.5; ctx.setLineDash(t >= PH.W0 ? [2, 5] : []);
      for (const path of p.walkPaths) { line(partial(path, f)); ctx.stroke(); }
      ctx.setLineDash([]); ctx.globalAlpha = 1;
      const pop = t < PH.M1 ? 0 : Math.min(1, (t - PH.M1 + 0.2) / 0.35), sc = pop < .6 ? pop / .6 * 1.3 : 1.3 - (pop - .6) / .4 * .3;
      const q = S(p.pk); ctx.beginPath(); ctx.arc(q.x, q.y, 7.5 * Math.max(0, sc), 0, 7); ctx.fillStyle = p.col; ctx.fill(); ctx.lineWidth = 2.5; ctx.strokeStyle = COL.snow; ctx.stroke();
      if (t >= PH.W0 && cam.s > 45) softLabel('meet ' + clock(p.c.depart), {x: q.x, y: q.y - 17}, {color: '#e3eaf5', w: 600, halo: true});
    }
  }
  let home = 0;
  for (const p of PLAN.pairs) {
    if (t < p.t0) continue;
    const f = (t - p.t0) / p.route.dur;
    if (f >= 1) { home += 2; continue; }
    const at = routeAt(p.route, ease(f));
    ctx.strokeStyle = p.col; ctx.globalAlpha = 0.8; ctx.lineWidth = 3;
    for (let i = 0; i <= at.seg; i++) { const s = p.route.segs[i]; ctx.setLineDash(s.mode === 'walk' ? [2, 5] : []); line(i < at.seg ? s.pts : [...s.pts.slice(0, at.pos.i), at.pos]); ctx.stroke(); }
    ctx.setLineDash([]); ctx.globalAlpha = 1;
    const seg = p.route.segs[at.seg], back = k => S(along(seg.pts, Math.max(0, at.d - k / cam.s))), q = S(at.pos);
    if (seg.mode === 'walk') { dot(back(0), p.col, COL.snow, 5); dot(back(9), p.col, COL.snow, 5); }
    else { dot(back(17), p.col, COL.snow, 4.5); dot(back(27), p.col, COL.snow, 4.5); badge(q, seg.mode, p.col); softLabel(clock(p.c.depart), {x: q.x + 18, y: q.y - 12}, {color: '#e3eaf5', size: 10.5, w: 600, align: 'left', halo: true}); }
  }
  const flashOn = flash && now < flash.until;
  for (const s of PLAN.students) {
    const appear = PH.A1 * s.i / Math.max(1, PLAN.students.length);
    if (t < appear) continue;
    const pos = studentPos(s, t); if (!pos) continue;
    const q = S(pos), pop = Math.min(1, (t - appear) / 0.25), r = 5.5 * (0.4 + 0.6 * pop);
    if (pos.solo) { dot(q, '#33445f', '#6b7d98', 3.5, .8); continue; }
    if (s.pair && t >= PH.M0) {
      dot(q, ease((t - PH.M0) / (PH.M1 - PH.M0)) > .5 ? s.pair.col : COL.navy, COL.snow, r);
      if (pos.waiting && t > s.pair.walkT[s.k].a + 0.05) { const ph = (now / 600) % 1; ctx.beginPath(); ctx.arc(q.x, q.y, 7 + ph * 9, 0, 7); ctx.strokeStyle = `rgba(245,247,250,${0.75 * (1 - ph)})`; ctx.lineWidth = 2; ctx.stroke(); }
    } else if (!s.pair && t >= PH.M0) dot(q, COL.navy, '#7a8ba5', r, 0.95);
    else dot(q, COL.navy, COL.snow, r);
    if (hoverId === s.r.id || (flashOn && flash.ids.includes(s.r.id))) { ctx.beginPath(); ctx.arc(q.x, q.y, 11, 0, 7); ctx.strokeStyle = '#fff'; ctx.lineWidth = 1.5; ctx.stroke(); }
    if (cam.s > 85 || (flashOn && flash.ids.includes(s.r.id))) softLabel(s.r.id, {x: q.x, y: q.y + 15}, {color: '#c8d4e6', size: 10.5, w: 600, halo: true});
  }
  $('#count').textContent = home;
}
function loop(now) {
  const dt = Math.min(0.05, (now - last) / 1000); last = now;
  if (playing) {
    T += dt * speed;
    if (T >= PH.R0 - 0.5 && viewMode !== 'all' && autoCam) { viewMode = 'all'; fitTo(VIEW_ALL()); }
    if (T >= PLAN.end) { T = PLAN.end; playing = false; finish(); }
    setSteps(); needDraw = true;
  }
  if (VW && (Math.abs(cam.s - target.s) / target.s > 0.002 || Math.abs(cam.x - target.x) > 0.002 || Math.abs(cam.y - target.y) > 0.002)) {
    // Move the visible rectangle so the previous view stays in sight while zooming out.
    const k = 1 - Math.exp(-dt * 2.6), rect = c => [c.x - VW / 2 / c.s, c.y - VH / 2 / c.s, c.x + VW / 2 / c.s, c.y + VH / 2 / c.s];
    const a = rect(cam), b = rect(target), r = a.map((v, i) => v + (b[i] - v) * k);
    cam.s = VW / (r[2] - r[0]); cam.x = (r[0] + r[2]) / 2; cam.y = (r[1] + r[3]) / 2; needDraw = true;
  }
  if ((flash && now < flash.until + 100) || (PLAN && T > PH.W0 && T < PH.R0 + 2)) needDraw = true;
  if (needDraw && VW) { draw(now); needDraw = false; }
  requestAnimationFrame(loop);
}
function hover(mx, my, cx, cy) {
  if (!PLAN) return;
  let best = null, bd = 14;
  for (const s of PLAN.students) { const pos = studentPos(s, T); if (!pos) continue; const q = S(pos), d = Math.hypot(q.x - mx, q.y - my); if (d < bd) { bd = d; best = s; } }
  for (const p of PLAN.pairs) { if (T < p.t0 || T >= p.t1) continue; const q = S(routeAt(p.route, ease((T - p.t0) / p.route.dur)).pos), d = Math.hypot(q.x - mx, q.y - my); if (d < bd) { bd = d; best = {vehicle: p}; } }
  if (!best) { if (hoverId) { hoverId = null; needDraw = true; } return hideTip(); }
  if (best.vehicle) { const c = best.vehicle.c, legs = legsText(c); return showTip(`<b>${esc(c.ids.join(' + '))}</b><br>${c.mode === 'taxi' ? 'Shared taxi' : 'Public transport'} · leaves ${clock(c.depart)} · home ${clock(c.arrive)}${legs ? '<br><span class="m">' + esc(legs) + '</span>' : ''}`, cx, cy); }
  hoverId = best.r.id; needDraw = true;
  const r = best.r, p = best.pair, mode = m => m === 'taxi' ? 'taxi' : 'public transport';
  let h = `<b>${esc(r.id)}</b><br>Ready ${clock(r.ready)} · boards by ${clock(r.deadline)}<br><span class="m">Accepts ${r.modes.length ? r.modes.map(mode).join(' and ') : 'neither mode'}${r.pref ? ' · prefers ' + mode(r.pref) : ''}${r.budget != null ? ' · budget €' + (r.budget / 100).toFixed(2) : ''}</span><br><span class="m">Waits alone ≤ ${r.wait_max / 60} min · detour ≤ ${r.detour_max} min · walks ≤ ${r.walk_cap} m</span>`;
  if (p) { const c = p.c, k = best.k, w = c.depart - c.starts[k] - c.walk[k]; h += `<br><b>With ${esc(c.ids[1 - k])}</b> by ${c.mode === 'taxi' ? 'taxi, pays €' + (c.shares[k] / 100).toFixed(2) : 'public transport'}<br><span class="m">Leaves ${clock(c.starts[k])}, walks ${f1(c.walk[k] / 60)} min, waits ${f1(w / 60)} min</span>`; }
  else { const why = (RUN.policyMap[policy].unmatched || {})[r.id]; h += `<br><b>Not matched${why ? ': ' + esc(why.category) : ''}</b>${why ? '<br><span class="m">' + esc(why.text) + '</span>' : ''}`; }
  showTip(h, cx, cy);
}
setMapStyle('dark', false);
requestAnimationFrame(t => { last = t; loop(t); });
if (document.fonts) document.fonts.ready.then(() => { needDraw = true; });
}
</script>
</body>
</html>
"""


def main():
    parser = ArgumentParser(description="Open the Together simulation viewer in your browser.")
    parser.add_argument("--port", type=int, default=8765, help="Local port for the page (default 8765).")
    parser.add_argument("--no-browser", action="store_true", help="Print the address without opening a browser.")
    parser.add_argument("--time-limit", type=int, help="Seconds before a run is stopped (default 60, or 600 with PRIM).")
    args = parser.parse_args()
    loaded = load_env_file()
    if loaded:
        print(f"Read {', '.join(loaded)} from {REPO_ROOT / '.env'}")
    if args.time_limit:
        Handler.time_limits = {routing: args.time_limit for routing in TIME_LIMITS}
    server = None
    for port in range(args.port, args.port + 20):
        try:
            server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
            break
        except OSError:
            continue
    if server is None:
        parser.exit(1, f"Ports {args.port} to {args.port + 19} are all in use. Try --port with another number.\n")
    url = f"http://127.0.0.1:{server.server_port}/"
    print(f"Together simulation viewer: {url}  (press Ctrl+C to stop)")
    print("PRIM routing: " + ("available" if os.getenv("PRIM_API_KEY") else "off (add PRIM_API_KEY to .env to enable)"))
    if not args.no_browser:
        threading.Timer(0.5, webbrowser.open, (url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
    
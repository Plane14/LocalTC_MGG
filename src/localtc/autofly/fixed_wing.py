"""Fixed-wing gate-to-gate autonomous flight, adapted to LocalTC's architecture.

The radio remains LocalTC's copilot/ATC engine: this controller reads the clearances and assignments the engine
has actually given, and flies them. The aircraft-specific work goes through the cross-simulator FlightDirector;
no MeridianATC engine or session object is involved.
"""

from __future__ import annotations

import logging
import math
import random
import re
from dataclasses import dataclass, field
from enum import StrEnum
from types import SimpleNamespace

from localtc.atc_core.airport import gates as stands
from localtc.atc_core.airport.geometry import AirportGeometry, RunwayEndGeometry
from localtc.atc_core.airport.taxi_route import TaxiGraph, TaxiRoute
from localtc.atc_core.region import region_for
from localtc.atc_core.route import TOD_NM_PER_1000FT
from localtc.autofly.control import Pid
from localtc.autofly.gains import fixed_wing_gains
from localtc.autofly.fms_sync import route_fixes, sync_direct
from localtc.autofly.performance import Performance
from localtc.autofly.powerplant import cooling_for, ice_kit_for, limits_for
from localtc.autofly.stall import StallSample, StallState, monitor as monitor_stall, recovery_command
from localtc.autofly.upset import UpsetConfig, UpsetKind, UpsetSample, UpsetState, compute_upset_command, monitor_upset
from localtc.sim_api.geo import angle_diff, bearing_deg, haversine_nm, unit

def percent_thresholds(text: str) -> list[float]:
    """Numeric or written turbine-percent thresholds in one checklist line, in their written order."""
    low = text.lower()
    found = []
    for match in re.finditer(r"(\d+(?:\.\d+)?)(?:\s*[-–]\s*\d+(?:\.\d+)?)?\s*(?:%|percent)", low):
        found.append((match.start(), float(match.group(1))))
    normalized = re.sub(r"[^a-z0-9%]+", " ", low.replace("-", " "))
    words = {
        "ten": 10.0, "twelve": 12.0, "thirteen": 13.0, "fifteen": 15.0, "twenty": 20.0,
        "twenty five": 25.0, "forty": 40.0, "forty five": 45.0, "fifty": 50.0,
        "fifty one": 51.0, "fifty two": 52.0, "fifty six": 56.0, "sixty": 60.0,
        "sixty three": 63.0, "sixty five": 65.0,
    }
    phrases = sorted(words, key=len, reverse=True)
    pattern = r"\b(" + "|".join(re.escape(x) for x in phrases) + r")\s*(?:percent|%)\b"
    for match in re.finditer(pattern, normalized):
        found.append((match.start(), words[match.group(1)]))
    return [value for _pos, value in sorted(found)]


log = logging.getLogger(__name__)


class AutonomousPhase(StrEnum):
    INIT = "init"
    PREFLIGHT = "preflight"
    PUSHBACK = "pushback"
    TAXI_OUT = "taxi_out"
    HOLDING_SHORT = "holding_short"
    LINE_UP = "line_up"
    TAKEOFF = "takeoff"
    CLIMB = "climb"
    CRUISE = "cruise"
    DESCENT = "descent"
    APPROACH = "approach"
    LANDING = "landing"
    GO_AROUND = "go_around"
    TAXI_IN = "taxi_in"
    PARKED = "parked"
    SHUTDOWN = "shutdown"
    CHAIN_NEXT = "chain_next"
    COMPLETE = "complete"
    ERROR = "error"


@dataclass
class FlightContext:
    """Everything one control tick needs, owned by the service."""

    own: object
    systems: object | None
    identity: object | None
    engine: object | None
    traffic: tuple = ()
    control: str = "managed"
    use_autopilot: bool = True
    ground: object | None = None
    want: object | None = None  # flight-deck radio want callback: want(name, sim_time)
    navaids: dict | None = None  # (ident, runway) -> NavaidData, fetched through the sim bridge
    checklists: dict[str, str] | None = None  # checklist id -> latest copilot checklist status
    checklist_cards: dict[str, tuple[str, tuple[dict, ...]]] | None = None  # checklist id -> phase and rendered lines
    checklist_phase_cards: dict[str, dict[str, str]] | None = None  # converted phase -> checklist id -> status
    sim: str = ""  # which bridge is connected ("msfs" / "xplane"); empty = unknown
    sim_fms: object | None = None  # the simulator's own loaded flight plan, where its bridge can read it


_CHECKLIST_PHASE = {
    "preflight": "cockpit_prep", "before_start": "before_start", "engine_start": "before_start",
    "after_start": "after_start", "taxi": "taxi", "before_takeoff": "line_up",
    "before_landing": "approach", "shutdown": "parking", "securing": "securing",
}
_CHECKLIST_ORDER = ("preflight", "before_start", "engine_start", "after_start", "taxi", "before_takeoff",
                    "before_landing", "shutdown", "securing")


def checklist_status(ctx: FlightContext, name: str) -> str:
    """The latest runner status for one source checklist, independent of the phase its conversion shares."""
    statuses = ctx.checklists or {}
    if name in statuses:
        return statuses[name]
    phase = _CHECKLIST_PHASE.get(name, name)
    cards = (ctx.checklist_phase_cards or {}).get(phase, {})
    if name in cards:
        return cards[name]
    return statuses.get(phase, "")  # legacy tests/hand-built contexts keyed a single card by its phase


def _checklist_lines(ctx: FlightContext, name: str) -> tuple[dict, ...]:
    cards = ctx.checklist_cards or {}
    if name in cards:
        return cards[name][1]
    phase = _CHECKLIST_PHASE.get(name, name)
    matches = [lines for key, (card_phase, lines) in cards.items() if card_phase == phase and key == name]
    return matches[0] if matches else ()


def checklist_open_items(ctx: FlightContext, name: str) -> bool:
    """Whether the completed card still has skipped/waved/open disagreement items the gates must not credit."""
    for line in _checklist_lines(ctx, name):
        if line.get("open") or line.get("why") or line.get("result") in ("skipped", "waved"):
            return True
    return False


def checklist_ready(controller, ctx: FlightContext, name: str, t: float, timeout: float = 45.0) -> bool:
    """Whether a flight phase may treat the named card as complete.

    Completion with open items is not readiness. With no copilot checklist evidence at all the controller does not
    trap a flight forever on an aircraft that simply has no card: the established forty-five second fallback is kept.
    """
    status = checklist_status(ctx, name)
    if status == "completed":
        return not checklist_open_items(ctx, name)
    if status:
        return False
    if name in _CHECKLIST_ORDER:
        later = _CHECKLIST_ORDER[_CHECKLIST_ORDER.index(name) + 1:]
        if any(checklist_status(ctx, one) == "completed" for one in later):
            return True  # a later card in the ordered flow could not have run if this one existed and was skipped
    waits = getattr(controller.state, "checklist_waits", None)
    if waits is None:
        waits = controller.state.checklist_waits = {}
    legacy = getattr(controller.state, "checklist_wait_t", -1e9)
    first = waits.get(name, legacy if legacy >= 0.0 else None)
    if first is None:
        waits[name] = t
        return False
    return t - first >= timeout


def checklists_ready(controller, ctx: FlightContext, t: float, *names: str) -> bool:
    # Every card's no-evidence fallback clock starts together; a generator inside all() would start the second only
    # after the first had timed out and double a missing book's delay.
    results = [checklist_ready(controller, ctx, name, t) for name in names if name]
    return all(results)


def shutdown_cutoff_allowed(controller, ctx: FlightContext, t: float) -> bool:
    """Whether the shutdown card has reached the step at which the controller may help with fuel cutoff."""
    if checklist_ready(controller, ctx, "shutdown", t):
        return True
    status = checklist_status(ctx, "shutdown")
    if not status:
        return False
    lines = _checklist_lines(ctx, "shutdown")
    pending = next((line for line in lines if not line.get("result")), None)
    if pending is None:
        return status == "completed"
    challenge = str(pending.get("challenge", "")).lower()
    response = str(pending.get("response", "")).lower()
    text = f"{challenge} {response}"
    if (("cooldown" in text or "cool down" in text) and not re.search(r"cut\s*-?\s*off|cutoff", text)):
        return False
    if re.search(r"cut\s*-?\s*off|cutoff|shut\s*-?\s*down", text):
        return True
    if re.search(r"\b(start|fuel control|condition)\s+levers?\b", text):
        return True
    if "mixture" in challenge and re.search(r"off|idle|cut", response):
        return True
    return bool(re.search(r"\b(magnetos?|ignition)\b", challenge) and re.search(r"\boff\b", response))


@dataclass
class ChainPlan:
    origin: str
    destination: str
    cruise_ft: int
    rules: str = "IFR"
    distance_nm: float = 0.0


@dataclass
class FixedWingState:
    phase: AutonomousPhase = AutonomousPhase.INIT
    phase_t: float = 0.0
    detail: str = ""
    taxi_route: TaxiRoute | None = None
    taxi_points: list[tuple[float, float]] = field(default_factory=list)
    taxi_index: int = 0
    taxi_in_route: TaxiRoute | None = None
    taxi_in_points: list[tuple[float, float]] = field(default_factory=list)
    taxi_in_index: int = 0
    vacating: bool = False
    runway_end: RunwayEndGeometry | None = None
    approach_end: RunwayEndGeometry | None = None
    cruise_ft: float = 0.0
    route_index: int = 0
    route_destination: str = ""
    route_amended: bool = False
    hold_segment: str = ""
    hold_segment_t: float = 0.0
    hold_entry: str = ""
    procedure_key: str = ""
    checklist_wait_t: float = -1e9
    checklist_waits: dict[str, float] = field(default_factory=dict)
    shutdown_cutoff_t: float = 0.0
    intercept_altitude_ft: float = 0.0
    procedure_points: list[tuple[float, float, str]] = field(default_factory=list)
    procedure_index: int = 0
    procedure_leg_t: float = -1e9
    procedure_leg_start: tuple[float, float] | None = None
    procedure_hold_key: str = ""
    reversal_stage: str = ""
    reversal_t: float = 0.0
    navaid_requested: dict[tuple[str, str], float] = field(default_factory=dict)
    nav_tuned: str = ""
    nav_tune_t: float = -1e9
    apr_pressed: bool = False
    circle_active: bool = False
    circle_done: bool = False
    circle_points: list[tuple[float, float]] = field(default_factory=list)
    circle_index: int = 0
    circle_segment_t: float = 0.0
    upset: UpsetState = field(default_factory=UpsetState)
    stall: StallState = field(default_factory=StallState)
    wind_z_hist: list[tuple[float, float]] = field(default_factory=list)
    fms_initial_done: bool = False
    fms_vector_heading: float | None = None
    route_target_ident: str = ""
    windshear_since: float = 0.0
    turbulence_until: float = 0.0
    upset_spoilers: bool = False
    ap_tried_t: float = 0.0
    manual_flight: bool = False
    rotate_at: float = 0.0
    gear_up: bool = False
    flaps_takeoff: bool = False
    engine_start_sent: bool = False
    engine_prepare_sent: bool = False
    apu_start_sent: bool = False
    apu_start_t: float = 0.0
    apu_bleed_sent: bool = False
    engine_start_t: float = 0.0
    shutdown_t: float = 0.0
    engine_start_retries: int = 0
    engines_seen: int = 0
    start_engine: int = 0
    started_engines: set[int] = field(default_factory=set)
    start_stage: str = ""
    start_stage_t: float = 0.0
    start_baseline_count: int = 0
    start_rest_until: float = 0.0
    start_crank_cmd_t: float = -1e9
    start_motor_ready_t: float = -1e9
    fuel_checked: bool = False
    fuel_request_t: float = 0.0
    xpdr_alt_t: float = -1e9
    xpdr_code_t: float = -1e9
    altimeter_t: float = -1e9
    icing_on: bool = False
    carb_heat_on: bool = False
    anti_ice_on: bool = False
    pitot_ice_on: bool = False
    ice_warned: bool = False
    imc_since: float = 0.0
    ifr_pickup_sent: bool = False
    ifr_pickup_t: float = -1e9
    convective_hold_t: float = -1e9
    cowl_open: float = -1.0
    mixture_leaned: bool = False
    mixture_setting: float = 1.0
    limit_cap: float = 1.0
    limit_over_since: dict[tuple[str, bool], float] = field(default_factory=dict)
    limit_clean_t: float = 0.0
    limit_step_t: float = 0.0
    engine_limit_detail: str = ""
    fuel_transfer_t: float = -1e9
    fuel_selector_switch_t: dict[int, float] = field(default_factory=dict)
    takeoff_power_t: float = -1e9
    configured: str = ""
    terrain_agl_ft: float = 0.0
    terrain_agl_t: float = -1e9
    terrain_close_since: float = -1e9
    go_arounds: int = 0
    weather_go_arounds: int = 0
    weather_divert_sent: bool = False
    go_around_started_t: float = -1e9
    missed_altitude_ft: float = 0.0
    reversed: bool = False
    stopped_since: float = 0.0
    shutdown_sent: bool = False
    push_started: bool = False
    chocks_off: bool = False  # the chocks were found on and taken off: at parking they go back on
    push_started_t: float = 0.0
    push_start_lat: float = 0.0
    push_start_lon: float = 0.0
    push_stop_sent: bool = False
    push_stop_t: float = 0.0
    push_gsx_seen: bool = False
    preflight_shutdown_sent: bool = False
    gpu_disconnect_sent: bool = False
    push_direction: str = "straight"
    push_target_heading: float = -1.0
    push_capture: bool = False
    chain_waiting_since: float = 0.0
    chain_leg: int = 1
    last_destinations: list[str] = field(default_factory=list)


def signed_diff(a: float, b: float) -> float:
    """Signed shortest angular difference a-b, degrees."""
    return (a - b + 180.0) % 360.0 - 180.0


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


_GS_BAND_EDGES = (8.0, 16.0, 26.0, 45.0, 80.0)


def _gs_band(gs: float) -> int:
    """The groundspeed band a learned steering authority is kept against, 0-5."""
    band = 0
    for edge in _GS_BAND_EDGES:
        if gs >= edge:
            band += 1
    return band


def _yaw_rate_cap(gs: float) -> float:
    """The fastest turn the taxi steering may order, deg/s: brisk at walking pace, gentle once rolling."""
    if gs <= 8.0:
        return 15.0
    if gs >= 26.0:
        return 6.0
    return 15.0 - (gs - 8.0) * 0.5


def _nws_fade(gs: float) -> float:
    """How much of the demanded tiller the nosewheel still gets at this groundspeed: all of it at taxi
    pace, none once the rudder is the authority (20-70 kt fade, the transports' tiller schedule)."""
    if gs <= 20.0:
        return 1.0
    if gs >= 70.0:
        return 0.0
    return 1.0 - (gs - 20.0) / 50.0


_CASTORING_TYPES = frozenset({
    "SR20", "SR22", "SR22T", "SF50", "AA1", "AA1A", "AA1B", "AA1C", "AA5", "AA5A", "AA5B",
    "C162", "DA20", "COL3", "COL4", "MCR4", "ERCO",
})
_CASTORING_TITLES = (
    "cirrus", "vision jet", "sf50", "sf-50", "yankee", "traveler", "cheetah", "grumman tiger",
    "aa-5", "skycatcher", "katana", "ercoupe", "columbia", "castering", "castoring",
)


def _is_castoring(identity) -> bool:
    """Whether this aeroplane's nosewheel swivels instead of steers: the type table then the title answer,
    the way MeridianATC's tailwheel table classifies them."""
    code = str(getattr(identity, "atc_model", "") or "").strip().upper()
    if code in _CASTORING_TYPES:
        return True
    title = " ".join(str(getattr(identity, "title", "") or "").lower().split())
    return any(fragment in title for fragment in _CASTORING_TITLES)


def course_intercept_reached(start: tuple[float, float], own, course1_true: float,
                             end: tuple[float, float], course2_true: float) -> bool:
    """Whether the aircraft has passed the planar intersection of two published course lines.

    ``start`` is where the intercept leg began; ``end`` anchors the line being intercepted. This is deliberately the
    intersection of infinite procedure course lines, not proximity to the terminating fix: CI/VI terminate at the
    intercept itself, often miles before the next fix.
    """
    scale = 60.0 * math.cos(math.radians(start[0]))
    qx = (end[1] - start[1]) * scale
    qy = (end[0] - start[0]) * 60.0
    x = (own.lon - start[1]) * scale
    y = (own.lat - start[0]) * 60.0
    u1x, u1y = math.sin(math.radians(course1_true)), math.cos(math.radians(course1_true))
    u2x, u2y = math.sin(math.radians(course2_true)), math.cos(math.radians(course2_true))
    det = u1x * u2y - u1y * u2x
    if abs(det) < 0.01:  # nearly parallel: there is no useful intercept terminator to measure
        return False
    along_first = (qx * u2y - qy * u2x) / det
    progress = x * u1x + y * u1y
    return along_first >= -0.5 and progress >= along_first - 0.2


def end_along_across(end: RunwayEndGeometry, xy: tuple[float, float]) -> tuple[float, float]:
    """Meters along/across a runway direction (right positive), whichever of the runway's two ends it is."""
    ux, uy = unit(end.heading_true)
    dx, dy = xy[0] - end.runway.center[0], xy[1] - end.runway.center[1]
    return dx * ux + dy * uy, dx * uy - dy * ux


def aircraft_type_code(identity) -> str:
    """The ICAO-ish designator the performance and fuel tables key on.

    MSFS's ``ATC TYPE`` is often the marketing type ("Cessna") while ``ATC MODEL`` carries the designator ("C172");
    X-Plane profiles vary the other way. Prefer a short alphanumeric designator, then the model.
    """
    if identity is None:
        return ""
    first = str(getattr(identity, "atc_type", "") or "").strip().upper()
    model = str(getattr(identity, "atc_model", "") or "").strip().upper()
    if 2 <= len(first) <= 5 and first.isalnum():
        return first
    if 2 <= len(model) <= 5 and model.isalnum():
        return model
    return first or model


def clearance_ok(engine, kind: str) -> bool:
    """The copilot has the clearance and read it back correctly, or the field has nobody whose clearance it is.

    At an untowered strip the pilots announce and decide themselves. Requiring a tower/ground clearance there is not
    caution; it is a state machine waiting forever for a controller the airport does not have.
    """
    if engine is None:
        return False
    clearance = engine.state.clearances.get(kind)
    if clearance is not None:
        return clearance.readback in ("correct", "none")
    staffed = getattr(engine, "_staffed", None)
    flight = getattr(engine.state, "flight", None)
    if not callable(staffed) or flight is None:
        return False
    try:
        if kind in ("pushback", "taxi"):
            return not staffed(flight.origin, "ground", "tower")
        if kind in ("takeoff", "line_up"):
            return not staffed(flight.origin, "tower")
        if kind in ("landing", "taxi_in"):
            return not staffed(flight.destination, "tower")
    except Exception:
        return False
    return False


def assigned_altitude(engine, cruise_ft: float) -> float:
    if engine is not None:
        a = engine.state.assignments
        if a.altitude_ft:
            return float(a.altitude_ft)
        if a.cruise_ft:
            return float(a.cruise_ft)
    return cruise_ft


class FixedWingFlight:
    """One fixed-wing leg. A chained leg is a fresh instance with the chain bookkeeping carried over."""

    def __init__(self, director, perf: Performance, *, control: str = "managed") -> None:
        self.director = director
        self.perf = perf
        self.control = control
        self.gains = fixed_wing_gains(perf)
        self.throttle_pid = Pid(self.gains.throttle)
        self.taxi_pid = Pid(self.gains.taxi)
        self.steer_pid = Pid(self.gains.steer)
        self.rotation_pid = Pid(self.gains.rotation)
        self.flare_pid = Pid(self.gains.flare)
        self.vertical_pid = Pid(self.gains.vertical)
        self.state = FixedWingState()
        self._last_t: float | None = None

    def _transition(self, phase: AutonomousPhase, t: float, detail: str = "") -> None:
        if self.state.phase != phase:
            log.info("Autonomous fixed-wing: %s%s", phase, f" ({detail})" if detail else "")
        self.state.phase = phase
        self.state.phase_t = t
        self.state.detail = detail
        if phase is AutonomousPhase.GO_AROUND:
            self.state.go_around_started_t = t

    def _geometry(self, ctx: FlightContext, icao: str | None) -> AirportGeometry | None:
        if not icao or ctx.engine is None:
            return None
        geometry = getattr(ctx.engine, "geometry", None)
        return geometry(icao) if callable(geometry) else None

    def _flight(self, ctx: FlightContext):
        return ctx.engine.state.flight if ctx.engine is not None else None

    def _assignments(self, ctx: FlightContext):
        return ctx.engine.state.assignments if ctx.engine is not None else None

    def _cruise(self, ctx: FlightContext) -> float:
        if self.state.cruise_ft:
            return self.state.cruise_ft
        flight = self._flight(ctx)
        configured = float(flight.cruise_ft or 0) if flight is not None else 0.0
        if configured <= 0 and ctx.engine is not None:
            configured = float(getattr(ctx.engine.cfg, "cruise_ft", 0) or 0)
        self.state.cruise_ft = configured or self.perf.cruise_ft or min(self.perf.ceiling_ft or 35000.0, 35000.0)
        return self.state.cruise_ft

    def _path_points(self, graph: TaxiGraph, route: TaxiRoute) -> list[tuple[float, float]]:
        out = []
        for node in route.nodes:
            xy = graph.positions.get(node)
            if xy is not None:
                out.append(graph.geometry.frame.to_latlon(*xy))
        return out

    def _select_departure_end(self, ctx: FlightContext, geo: AirportGeometry):
        """ATC's departure runway, or the into-wind runway the pilot chooses at a field with nobody to assign one."""
        a = self._assignments(ctx)
        if a is not None and a.departure_runway:
            return geo.end(a.departure_runway), str(a.departure_runway)
        staffed = getattr(ctx.engine, "_staffed", None) if ctx.engine is not None else None
        flight = self._flight(ctx)
        try:
            has_control = callable(staffed) and staffed(flight.origin if flight is not None else None, "ground", "tower")
        except Exception:
            has_control = True
        if has_control or not geo.ends:
            return None, ""
        required = self._takeoff_required_m(ctx, getattr(getattr(geo, "airport", None), "elev_ft", 0.0))
        candidates = [end for end in geo.ends
                      if not required or getattr(end.runway.runway, "length_m", 0.0) >= required]
        if not candidates:
            self.state.detail = "no runway here is long enough for this aircraft"
            return None, ""
        # Into wind first; a few degrees of wind angle are traded away for materially longer pavement.
        def score(end) -> float:
            length = getattr(end.runway.runway, "length_m", 0.0)
            return abs(angle_diff(end.heading_true, ctx.own.wind_dir_true)) - min(20.0, length / 500.0)

        end = min(candidates, key=score)
        return end, end.ident

    def _prepare_taxi_out(self, ctx: FlightContext, t: float) -> bool:
        if self.state.taxi_points:
            return True
        flight = self._flight(ctx)
        geo = self._geometry(ctx, flight.origin if flight is not None else None)
        if geo is None:
            self.state.detail = "waiting for the airport and taxi clearance"
            return False
        end, runway_ident = self._select_departure_end(ctx, geo)
        if end is None:
            self.state.detail = "waiting for the airport and taxi clearance"
            return False
        if runway_ident and end.ident != runway_ident:
            self.state.detail = f"runway {runway_ident} is not in the airport data"
            return False
        graph = TaxiGraph(geo)
        route = graph.departure_route(ctx.own.lat, ctx.own.lon, end, heading=ctx.own.hdg_true)
        if route is None or not (points := self._path_points(graph, route)):
            self.state.detail = "no taxi route to the runway"
            return False
        self.state.taxi_route = route
        self.state.taxi_points = points
        self.state.taxi_index = 0
        self.state.runway_end = end
        self.state.detail = f"taxiing to runway {end.ident}"
        log.info("Autonomous taxi-out: %s, %.0f m", route.via, route.length_m)
        return True

    def _ground_traffic_ahead(self, ctx: FlightContext) -> object | None:
        """Aircraft close ahead on the pavement. A taxi clearance is not a clearance through another fuselage."""
        own = ctx.own
        for target in ctx.traffic or ():
            if not getattr(target, "on_ground", False):
                continue
            dist_m = haversine_nm(own.lat, own.lon, target.lat, target.lon) * 1852.0
            if dist_m > 85.0:
                continue
            bearing = bearing_deg(own.lat, own.lon, target.lat, target.lon)
            if abs(angle_diff(bearing, own.hdg_true)) < 28.0:
                return target
        return None

    def _reset_steer_memory(self) -> None:
        """Clear the hand-flown steering memory a replaced route would otherwise inherit: stale pedal slew,
        a held turn commitment, the rate filter and the authority-measurement streak."""
        self._steer_pedal = 0.0
        self._steer_want = None
        self._turn_commit = 0
        self._turn_rate_dps = None
        self._steer_hdg = None
        self._steer_hdg_at = 0.0
        self._steer_dt = 0.2
        self._pedal_streak = 0

    def _yaw_authority_at(self, gs: float) -> float:
        """Degrees/s of yaw per unit of pedal at this groundspeed: the band's learned figure, the nearest
        band's where it has none, and a middling default until any band has evidence."""
        bands = getattr(self, "_yaw_auth_bands", None) or {}
        band = _gs_band(gs)
        got = bands.get(band)
        if got is None:
            for off in range(1, 6):
                got = bands.get(band - off) or bands.get(band + off)
                if got is not None:
                    break
        if not got or got < 5.0:
            got = 30.0
        return float(got)

    @staticmethod
    def _brake_turn(castor: bool, direct_castor: bool, commit: int, turn: float, rejoining: bool) -> bool:
        """Whether the inside wheel joins the steering this tick: a brake-steered castor always, a real
        corner or a committed reversal on any gear. A direct-steered castor is the exception -- the
        override flies its wheel, and a dragged inside brake was the weave."""
        return bool(commit) or turn > 45.0 or rejoining or (castor and not direct_castor)

    async def _taxi_brakes(self, base: float, pedal: float, gs: float, *, helping: bool) -> None:
        """The symmetric speed brake plus the inside wheel a commanded turn is steered with -- a rolling
        turn's tool only: braked on the inside wheel at a standstill it is a chock, not a pivot."""
        if not helping or gs < 1.0 or gs >= 28.0 or abs(pedal) <= 0.35:
            await self.director.brakes(base)
            return
        fade = 1.0 if gs <= 10.0 else max(0.0, 1.0 - (gs - 10.0) / 18.0)
        amount = min(0.45, abs(pedal) - 0.35) * fade
        add_l, add_r = (0.0, amount) if pedal > 0.0 else (amount, 0.0)
        left = min(1.0, base + add_l)
        right = min(1.0, base + add_r)
        diff = abs(add_r - add_l)
        if diff > 0.0 and max(left, right) >= 1.0:
            # The additive side is clamped inside the pedal travel; when the clamp erases the difference
            # the outside wheel comes off by it instead.
            if add_r > add_l:
                left = max(0.0, min(left, 1.0 - diff))
            else:
                right = max(0.0, min(right, 1.0 - diff))
        await self.director.brakes_split(left, right)

    async def _follow_points(self, ctx: FlightContext, points: list[tuple[float, float]], index: int,
                             target_kt: float, dt: float, *, final_m: float = 15.0) -> tuple[int, bool]:
        """Taxi along lat/lon points; returns (new index, at the end)."""
        own = ctx.own
        if not points:
            await self.director.throttle(0.0)
            await self.director.brakes(0.7)
            return index, True
        index = max(0, min(index, len(points) - 1))
        while index < len(points) - 1 and haversine_nm(own.lat, own.lon, *points[index]) * 1852.0 < max(18.0, own.gs_kt * 1.8):
            index += 1
        target = points[index]
        dist_m = haversine_nm(own.lat, own.lon, *target) * 1852.0
        final_dist_m = haversine_nm(own.lat, own.lon, *points[-1]) * 1852.0
        at_end = index == len(points) - 1 and dist_m < final_m
        # Steer onto the taxi line, not at the next point: the leg's heading corrected by the cross-track
        # distance converges onto the pavement; chasing the point alone weaves either side of it.
        prev = points[index - 1] if index > 0 else None
        off_m = 0.0
        if prev is not None and haversine_nm(prev[0], prev[1], *target) * 1852.0 > 8.0:
            leg = bearing_deg(prev[0], prev[1], *target)
            xte_m = (haversine_nm(prev[0], prev[1], own.lat, own.lon) * 1852.0
                     * math.sin(math.radians(signed_diff(bearing_deg(prev[0], prev[1], own.lat, own.lon), leg))))
            off_m = abs(xte_m)
            desired = leg - clamp(math.degrees(math.atan2(xte_m, 30.0)), -40.0, 40.0)
        else:
            desired = bearing_deg(own.lat, own.lon, *target)
        # A fresh route's steering memory starts empty: a slew mid-stride is a swerve it never asked for.
        # (The line-up caller rebuilds an identical point list each tick, so the comparison is by value.)
        route_key = (len(points), points[0], points[-1])
        if route_key != getattr(self, "_follow_route", None):
            self._follow_route = route_key
            self._reset_steer_memory()
        # The pursuit's ask arrives a share at a time: a target that teleports between legs -- the
        # nearest-point pick ping-ponging where two taxiway edges sit close -- slams the wheel stop to
        # stop if taken whole, while a small jump is a real correction (MeridianATC's pursuit lesson).
        prev_want = getattr(self, "_steer_want", None)
        if prev_want is not None:
            jump = signed_diff(desired, prev_want)
            step = min(abs(jump), max(10.0, 0.45 * abs(jump)))
            desired = (prev_want + step if jump >= 0.0 else prev_want - step) % 360.0
        self._steer_want = desired
        err = signed_diff(desired, own.hdg_true)
        turn = abs(err)
        # A near-reversal commits to the side the first big error showed: at ~180 degrees out a degree of
        # wobble flips which way is "shorter", and a loop free to re-pick pivots in place.
        commit = getattr(self, "_turn_commit", 0)
        if commit and turn < 60.0:
            commit = 0
        if not commit and turn > 150.0:
            commit = 1 if err > 0.0 else -1
        self._turn_commit = commit
        if commit:
            err = math.copysign(max(60.0, turn), commit)
        # The measured yaw rate on the frame's own stamp: the loop ticks on ownship frames, so the frame
        # time is the cadence the steering actually damps against.
        last_hdg = getattr(self, "_steer_hdg", None)
        last_at = getattr(self, "_steer_hdg_at", 0.0)
        raw_rate = 0.0
        dt_steer = own.t - last_at if last_at else 0.0
        if last_hdg is not None and 0.02 < dt_steer < 1.5:
            self._steer_dt = dt_steer
            raw_rate = clamp(signed_diff(own.hdg_true, last_hdg) / dt_steer, -90.0, 90.0)
        self._steer_hdg, self._steer_hdg_at = own.hdg_true, own.t
        rate = raw_rate if getattr(self, "_turn_rate_dps", None) is None \
            else 0.5 * self._turn_rate_dps + 0.5 * raw_rate
        self._turn_rate_dps = rate
        gs = own.gs_kt
        castor = _is_castoring(ctx.identity)
        # A free-castering nosewheel: X-Plane's wheel-steer override reaches the castered strut, so the
        # direct write flies it; on MSFS the same event's castoring behaviour is unproven, and the
        # conservative answer there is the inside wheel brake.
        direct_castor = castor and gs < 25.0 and getattr(ctx, "sim", "") != "msfs"
        # Speed: corners are taken at the rate the steering can make them, a rejoin at walking pace, a
        # weave is slowed out of before it feeds the next reversal, and a yaw already swinging gets no
        # more power to swing with.
        want_kt = 0.0 if at_end or final_dist_m < 18.0 else target_kt
        rejoining = off_m > 15.0
        if rejoining:
            want_kt = min(want_kt, 5.0)
        if final_dist_m < 90.0:
            want_kt = min(want_kt, max(4.0, final_dist_m / 12.0))
        if turn > 20.0:
            want_kt = min(want_kt, max(4.0, target_kt * (1.0 - (turn - 20.0) / 80.0)))
        if turn > 90.0:
            want_kt = min(want_kt, 2.5)
        if castor:
            # A castered nosewheel has no tiller authority to trade against speed: the inside brake is
            # both steering and drag, and adding taxi speed through a sharp turn is what pivots the
            # airframe around the braked wheel. But a genuinely tight castering turn must keep rolling --
            # the pull-away lurch from a standstill overshoots the walking pace it was started for.
            turning = bool(commit) or turn > 8.0 or abs(rate) > 2.0
            big_turn = bool(commit) or turn > 30.0
            if turning or big_turn:
                want_kt = min(want_kt, 5.0 if big_turn else 3.0)
                if big_turn and want_kt > 0.0:
                    want_kt = max(want_kt, 3.0)
            else:
                want_kt = min(want_kt, 7.0)
        if gs > 6.0 and abs(rate) > 6.0 and turn > 8.0:
            want_kt = min(want_kt, 4.0)
        swinging = abs(rate) > 10.0 and (turn > 8.0 or commit)
        if swinging:
            want_kt = min(want_kt, 2.0)
        # The steering law is a rate servo, not a bare proportional write: the led error asks for a yaw
        # rate -- capped at a brisk taxi turn -- and the pedal answers the difference between the rate
        # wanted and the rate measured, divided by the authority this model has actually demonstrated
        # at this groundspeed. Proportional wheel writes are the weave the apron showed.
        authority = self._yaw_authority_at(gs)
        limit = max(0.15, 0.5 - gs * 0.012) if gs < 35.0 else 0.15
        if direct_castor and gs < 8.0:
            # On the direct-steer path the castered wheel is the whole low-speed steering effector:
            # walking pace is where a caster's angle is cheapest, so most of the travel is the turn's own.
            limit = max(limit, 0.70 - gs * 0.04)
        rate_cap = _yaw_rate_cap(gs)
        rate_cap = min(rate_cap, max(2.0, authority * limit * 0.9))
        demand = 1.3 if rejoining or turn > 45.0 else (0.8 if turn < 5.0 and off_m < 4.0 else 1.0)
        horizon = max(0.5, min(1.5, 1.5 * getattr(self, "_steer_dt", 0.2)))
        want_rate = clamp((err - rate * horizon) / 4.0
                          * max(0.6, min(1.35, demand * (1.2 if commit else 1.0))),
                          -rate_cap, rate_cap)
        if castor and gs < 25.0 and (
                (rate * want_rate > 0.0 and abs(rate) > abs(want_rate) + 1e-6)
                or (rate * want_rate <= 0.0 and abs(rate) > 4.0)):
            # The nose is already outrunning the asked turn: a castered wheel overswings where a steered
            # strut damps itself, so the demand becomes pure damping.
            rate_need = want_rate - rate
        elif castor and gs < 25.0 and getattr(ctx, "sim", "") == "msfs":
            # Brake-steered castoring is an acceleration input, not an angle to hold: once the measured
            # swing is the asked rate the inside pedal must come off or the pivot winds past the heading.
            rate_need = want_rate - rate
        else:
            rate_need = 1.5 * want_rate - 0.5 * rate
        pedal = clamp(rate_need / authority, -0.5, 0.5)
        if pedal * err > 0.0:
            pedal += clamp(err * 0.015, -0.3, 0.3)
        pedal = clamp(pedal, -limit, limit)
        if not (commit or turn >= 45.0 or (turn >= 20.0 and gs < 8.0)):
            # Straight and gently curved taxiway does not take large nosewheel angles; a walking-pace
            # error past twenty degrees is the corner itself, not tracking.
            tracking_cap = max(0.08, min(limit, 0.07 + min(30.0, turn) * 0.004))
            if gs > 8.0:
                tracking_cap = min(tracking_cap, max(0.09, 0.24 - (gs - 8.0) * 0.008))
            pedal = clamp(pedal, -tracking_cap, tracking_cap)
        if castor and gs < 8.0 and not direct_castor:
            # Rudder in a powered low-speed brake-steered turn is a second steering input on top of the
            # inside brake -- rudder plus the minimum differential braking, not pedal against a wheel.
            pedal = clamp(pedal, -0.30, 0.30)
        if turn < (3.0 if castor and gs < 8.0 else 1.5) \
                and abs(rate) < (1.5 if castor and gs < 8.0 else 1.0):
            pedal = 0.0
            rate_need = 0.0
        if want_kt > 0.0 and gs < 1.5:
            breakaway_limit = 0.20 + 0.20 * gs / 1.5
            pedal = clamp(pedal, -breakaway_limit, breakaway_limit)
        # The wheel is walked to the answer; backing off and reversing are the swing's arrest and get
        # the quicker walk. The step is for Meridian's own cadence (~0.2 s), scaled by the frame's.
        prev_pedal = getattr(self, "_steer_pedal", 0.0)
        step = pedal - prev_pedal
        slew = 0.15 * max(0.25, min(5.0, getattr(self, "_steer_dt", 0.2) / 0.2))
        slew *= 3.0 if pedal * prev_pedal < 0.0 or abs(pedal) < abs(prev_pedal) else 1.0
        pedal = prev_pedal + clamp(step, -slew, slew)
        # What this model's steering answers for a unit of pedal is learned per groundspeed band: the
        # apron's figure, steered at rollout speed, is the weave rather than the answer.
        streak = getattr(self, "_pedal_streak", 0)
        streak = streak + 1 if prev_pedal and (pedal > 0.0) == (prev_pedal > 0.0) else 0
        self._pedal_streak = streak
        if abs(prev_pedal) >= 0.15 and abs(rate) >= 3.0 and gs >= 1.0 \
                and streak >= 2 and rate * prev_pedal > 0.0:
            sample = abs(rate) / abs(prev_pedal)
            if 5.0 <= sample <= 50.0 and abs(rate) <= 45.0:
                band = _gs_band(gs)
                bands = getattr(self, "_yaw_auth_bands", None)
                if bands is None:
                    bands = self._yaw_auth_bands = {}
                bands[band] = sample if bands.get(band, 0.0) <= 0.0 else 0.5 * bands[band] + 0.5 * sample
        self._steer_pedal = pedal
        await self.director.rudder(pedal, own.t)
        await self.director.steering(pedal * _nws_fade(gs), own.t)
        if (blocked := self._ground_traffic_ahead(ctx)) is not None:
            await self.director.throttle(0.0)
            await self.director.brakes(0.7)
            self._taxi_braking = True
            self.taxi_pid.reset(0.08)
            self._no_roll_since = None
            self.state.detail = f"holding for traffic ahead ({getattr(blocked, 'atc_id', '') or 'aircraft'})"
            return index, False
        over = gs - want_kt
        # Once braking for speed it holds until nearly on target; alternating brake and throttle around the
        # boundary is the other half of a drunk-looking taxi.
        self._taxi_braking = want_kt <= 0.1 or over > 2.0 or (getattr(self, "_taxi_braking", False) and over > 0.5)
        if self._taxi_braking:
            await self.director.throttle(0.0)
            brake = clamp(over / 10.0, 0.0, 0.75) if gs > 1.0 else (0.5 if at_end else 0.0)
            await self._taxi_brakes(brake, pedal, gs, helping=self._brake_turn(castor, direct_castor, commit, turn, rejoining))
            self.taxi_pid.reset(0.08)
        else:
            await self._taxi_brakes(0.0, pedal, gs, helping=self._brake_turn(castor, direct_castor, commit, turn, rejoining))
            if swinging:
                # Power fed into an already fast yaw is the energy the next reversal uses.
                await self.director.throttle(0.0)
                self.taxi_pid.reset(0.08)
            else:
                lever = self.taxi_pid.update(want_kt - gs, dt, measurement=gs)
                await self.director.throttle(lever)
        if want_kt > 0.0 and gs < 0.5 and not self._taxi_braking and not swinging:
            # Power asked, nothing rolling: chocks or a tied-down stand read exactly like this -- the
            # controller's own "throttle a third open, airframe standing still". The chock command is
            # tried once more, then the flight stops rather than sit holding full power against them.
            since = getattr(self, "_no_roll_since", None)
            self._no_roll_since = own.t if since is None else since
            if own.t - self._no_roll_since > 12.0 and not getattr(self, "_no_roll_retry", False):
                self._no_roll_retry = True
                await self.director.send("CHOCKS_OFF", force=True)
                self.state.chocks_off = self.state.chocks_off or bool(getattr(own, "chocked", False))
                self.state.detail = "not moving - checking the chocks again"
            elif own.t - self._no_roll_since > 40.0:
                self._transition(AutonomousPhase.ERROR, own.t,
                                 "power came up and the aircraft never moved - still chocked or tied down")
        else:
            self._no_roll_since = None
            self._no_roll_retry = False
        return index, at_end

    def _needs_pushback(self, ctx: FlightContext) -> bool | None:
        """Nose-in at a gate, as the radio copilot decides it; None while the airport data is not there."""
        flight = self._flight(ctx)
        geo = self._geometry(ctx, flight.origin if flight is not None else None)
        if geo is None or ctx.engine is None:
            return None
        try:
            gate = stands.parked_at(geo, ctx.own.lat, ctx.own.lon, ctx.engine._real_gates(geo.icao))
        except Exception:
            gate = None
        return gate is not None and gate.word == "gate"

    def _planned_distance_nm(self, ctx: FlightContext) -> float:
        """The leg's planning distance where the loaded airport or route data can say it (0: unknown)."""
        flight = self._flight(ctx)
        if flight is None or not flight.origin or not flight.destination:
            return 0.0
        origin = self._geometry(ctx, flight.origin)
        destination = self._geometry(ctx, flight.destination)
        if origin is not None and destination is not None:
            return haversine_nm(origin.airport.lat, origin.airport.lon, destination.airport.lat, destination.airport.lon)
        route = getattr(ctx.engine, "route", None) if ctx.engine is not None else None
        fixes = list(route.fixes) if route is not None else []
        if len(fixes) >= 2:
            return sum(haversine_nm(a.lat, a.lon, b.lat, b.lon) for a, b in zip(fixes, fixes[1:]))
        return 0.0

    async def _fuel_for_departure(self, ctx: FlightContext, t: float) -> bool:
        """True once departure fuel is sufficient or unknowable; false while fuelling or after a refusal."""
        if self.state.fuel_checked:
            return True
        own = ctx.own
        distance = self._planned_distance_nm(ctx)
        type_code = aircraft_type_code(ctx.identity)
        if not distance or not type_code or own.fuel_lb is None:
            self.state.fuel_checked = True
            return True
        from localtc.efb.perf import LB_PER_KG, aircraft as efb_aircraft, fuel_plan

        kind = efb_aircraft(type_code)
        if kind is None:
            self.state.fuel_checked = True
            return True
        plan = fuel_plan(kind, distance)
        target = plan.block_kg * LB_PER_KG
        required = (plan.required_kg or plan.block_kg) * LB_PER_KG
        capacity = float(getattr(ctx.systems, "fuel_capacity_lb", 0.0) or 0.0) if ctx.systems is not None else 0.0
        # FuelPlan.block is capped at the published tank volume for display. The uncapped requirement is what decides
        # whether the leg can be signed for at all; otherwise an impossible long leg would be "planned" with full tanks.
        if required > kind.fuel_max_kg * LB_PER_KG + 1.0 or (capacity > 0.0 and required > capacity + 1.0):
            self._transition(AutonomousPhase.ERROR, t, "the flight is beyond the aircraft's fuel capacity")
            return False
        if own.fuel_lb >= target - 100.0:
            self.state.fuel_checked = True
            return True
        if not self.state.fuel_request_t:
            await self.director.refuel(target, ctx.systems)
            self.state.fuel_request_t = t
            self.state.detail = "fuelling for the flight"
            return False
        if t - self.state.fuel_request_t < 8.0:
            self.state.detail = "fuelling for the flight"
            return False
        if own.fuel_lb >= target - 150.0:
            self.state.fuel_checked = True
            return True
        self._transition(AutonomousPhase.ERROR, t, "not enough fuel for the flight")
        return False

    async def _prepare_engine_start(self, ctx: FlightContext) -> None:
        """The lever positions a pilot sets before the starter, by the aircraft's engine class."""
        if self.state.engine_prepare_sent:
            return
        kind = int(getattr(ctx.systems, "engine_type", -1) or -1) if ctx.systems is not None else -1
        if kind in (0, 5):  # piston, or the turboprop whose condition lever rides the mixture channel
            await self.director.mixture(1.0)
            await self.director.prop_pitch(1.0)
        await self.director.throttle(0.08 if kind == 0 else 0.0)
        self.state.engine_prepare_sent = True

    @staticmethod
    def _engine_spool(systems, engine: int, *, core: bool) -> float:
        values = systems.engine_n2_pct if core else systems.engine_n1_pct
        if not values:
            return 0.0
        i = max(0, min(len(values) - 1, engine - 1))
        return float(values[i] or 0.0)

    @staticmethod
    def _jet_start_profile(identity) -> tuple[float, float]:
        """(fuel-introduction N2, starter-cut N2) for the airframe's published jet procedure."""
        code = aircraft_type_code(identity).upper()
        title = str(getattr(identity, "title", "") or "").lower()
        if code.startswith(("A3", "A2")) or "airbus" in title or "toliss" in title or "inibuilds" in title:
            return 0.0, 50.0
        if code.startswith(("B46", "RJ")) or "bae 146" in title or "avro" in title:
            return 10.0, 45.0
        if code.startswith(("B73", "B38", "B39")) or "737" in title:
            return 25.0, 56.0
        if code.startswith(("B744", "B747", "B748")) or "747" in title:
            return 20.0, 50.0
        if code.startswith("SF50") or "vision sf50" in title or "vision jet" in title:
            return 20.0, 54.0
        if code.startswith(("CL", "BD")) or "challenger" in title or "global" in title:
            return 0.0, 45.0
        return 20.0, 40.0

    @staticmethod
    def _card_engine(text: str) -> int:
        words = re.search(r"\bengine\s+(one|two|three|four|1|2|3|4)\b", text.lower())
        if words:
            value = words.group(1)
            return int(value) if value.isdigit() else {"one": 1, "two": 2, "three": 3, "four": 4}[value]
        numbered = re.search(r"\b(?:engine|eng|starter|ignition|fuel)\s*#?\s*([1-4])\b", text.lower())
        return int(numbered.group(1)) if numbered else 1

    def _card_start_spool(self, ctx: FlightContext, engine: int) -> str:
        """"n1" or "n2" when the aircraft's start card says which spool its thresholds are written in."""
        for phase, lines in (ctx.checklist_cards or {}).values():
            if phase not in ("before_start", "engine_start", "after_start") and "start" not in phase:
                continue
            for line in lines or ():
                text = f"{line.get('challenge', '')} {line.get('response', '')}"
                low = text.lower()
                if not percent_thresholds(text) or self._card_engine(text) != engine:
                    continue
                if re.search(r"\bn\s*1\b|\bn1\b", low):
                    return "n1"
                if re.search(r"\bn\s*2\b|\bn2\b|\bng\b", low):
                    return "n2"
        return ""

    def _card_motoring_requirement(self, ctx: FlightContext, engine: int) -> tuple[float, float]:
        """(spool percent, seconds) when the aircraft's card requires dry motoring before fuel."""
        for phase, lines in (ctx.checklist_cards or {}).values():
            if phase not in ("before_start", "engine_start", "after_start") and "start" not in phase:
                continue
            for line in lines or ():
                text = f"{line.get('challenge', '')} {line.get('response', '')}"
                low = text.lower()
                if "motor" not in low or self._card_engine(text) != engine:
                    continue
                percents = percent_thresholds(text)
                seconds = 0.0
                match = re.search(r"\b(\d+(?:\.\d+)?)\s*(?:second|sec)s?\b", low)
                if match:
                    seconds = float(match.group(1))
                else:
                    words = re.search(r"\b(five|ten|fifteen|twenty|thirty|sixty)\s*(?:second|sec)s?\b", low)
                    if words:
                        seconds = {"five": 5.0, "ten": 10.0, "fifteen": 15.0, "twenty": 20.0, "thirty": 30.0, "sixty": 60.0}[words.group(1)]
                return (percents[0] if percents else 0.0), seconds
        return 0.0, 0.0

    def _card_start_thresholds(self, ctx: FlightContext, engine: int) -> tuple[float, float]:
        """(fuel-introduction, starter-cut) percentages written in the aircraft's rendered start checklist.

        The normal fallback remains the type table. Only lines that explicitly belong to the start procedure and to
        this engine override it; a generic percentage elsewhere in a before-start card must never retime the engine.
        """
        introduce = cut = 0.0
        for phase, lines in (ctx.checklist_cards or {}).values():
            if phase not in ("before_start", "engine_start", "after_start") and "start" not in phase:
                continue
            for line in lines or ():
                text = f"{line.get('challenge', '')} {line.get('response', '')}"
                low = text.lower()
                values = percent_thresholds(text)
                if not values or not re.search(
                        r"start|starter|ignition|condition lever|fuel (?:lever|control|flow)|engine master|start lever|hp cock", low):
                    continue
                if self._card_engine(text) != engine:
                    continue
                completion = bool(re.search(r"\b(?:cutout|cut\s*off|cutoff|off|release(?:d)?|extinguished|disengaged?)\b", low))
                if completion:
                    cut = values[-1]
                elif not introduce:
                    introduce = values[0]
        return introduce, cut

    def _start_order(self, ctx: FlightContext, count: int, kind: int) -> list[int]:
        """The checklist's first explicitly numbered start engine where the card names one, then the type habit."""
        preferred = 0
        for phase, lines in (ctx.checklist_cards or {}).values():
            if phase not in ("before_start", "engine_start", "after_start") and "start" not in phase:
                continue
            for line in lines or ():
                text = f"{line.get('challenge', '')} {line.get('response', '')}".lower()
                if not re.search(r"start|starter|ignition|condition lever|fuel lever|master", text):
                    continue
                explicit = re.search(r"\bengine\s+(one|two|three|four|1|2|3|4)\b", text) \
                    or re.search(r"\b(?:engine|eng|starter|ignition|fuel)\s*#?\s*([1-4])\b", text)
                if explicit:
                    value = explicit.group(1)
                    preferred = int(value) if value.isdigit() else {"one": 1, "two": 2, "three": 3, "four": 4}[value]
                    break
            if preferred:
                break
        order = self._engine_start_order(count, kind, ctx.identity)
        if preferred in order:
            order.remove(preferred)
            return [preferred] + order
        return order

    @classmethod
    def _engine_start_order(cls, count: int, kind: int, identity) -> list[int]:
        """The first engine by the type's procedure; transport twins commonly start the right side first."""
        code = aircraft_type_code(identity).upper()
        title = str(getattr(identity, "title", "") or "").lower()
        ascending = kind == 0 or (kind == 1 and (code.startswith(("B73", "B38", "B39")) or "737" in title))
        return list(range(1, count + 1)) if ascending else list(range(count, 0, -1))

    @staticmethod
    def _all_running(ctx: FlightContext) -> bool:
        """Every engine running: ``own.engine_running`` alone is any one of them on a twin."""
        systems = ctx.systems
        count = max(1, int(getattr(systems, "engine_count", 1) or 1)) if systems is not None else 1
        if count <= 1:
            return bool(ctx.own.engine_running)
        return systems is not None and int(systems.engines_running or 0) >= count

    @staticmethod
    def _engine_appears_running(systems, engine: int) -> bool:
        """Per-engine evidence that an engine is already alive, where the model publishes it."""
        index = max(0, min(15, engine - 1))
        if systems.engine_rpm and index < len(systems.engine_rpm) and systems.engine_rpm[index] > 300.0:
            return True
        if systems.engine_n1_pct and index < len(systems.engine_n1_pct) and systems.engine_n1_pct[index] >= 40.0:
            return True
        if systems.engine_n2_pct and index < len(systems.engine_n2_pct) and systems.engine_n2_pct[index] >= 40.0:
            return True
        return False

    async def _run_engine_start(self, ctx: FlightContext, t: float) -> bool:
        """Crank one engine at a time, introduce fuel at its spool-up gate and cut the starter when it lights.

        This is the aircraft-class procedure Meridian carries in its autonomous start state machine, adapted to the
        controls LocalTC can move in either simulator. A piston uses mixture-rich/magnetos/starter; a turboprop uses
        its condition lever at low idle after motoring; a jet opens the fuel valve only once the core is turning.
        Where the sim does not publish N1/N2, conservative elapsed-time gates are the fallback rather than another
        blind AUTO_START toggle. True while a start is still in progress.
        """
        systems = ctx.systems
        if systems is None:
            return False
        count = max(1, int(systems.engine_count or 1))
        running = int(systems.engines_running or 0)
        if running >= count or (count == 1 and ctx.own.engine_running):
            if self.state.start_engine:
                await self.director.starter(self.state.start_engine, False)
            await self.director.throttle(0.0)  # the piston start crack is start power, not idle
            self.state.start_engine = 0
            self.state.start_stage = ""
            return False
        kind = int(systems.engine_type if systems.engine_type is not None else -1)
        if kind not in (0, 1, 5):
            return False  # helicopters, electrics and unknown engine models keep the simulator's automatic start
        if t < self.state.start_rest_until:
            self.state.detail = "resting the starter"
            return True
        if self.state.start_engine <= 0:
            order = self._start_order(ctx, count, kind)
            remaining = [idx for idx in order if idx not in self.state.started_engines]
            if len(self.state.started_engines) < running:
                # Joined with part of the start already done: per-engine telemetry says which ones, where it can.
                for idx in order:
                    if len(self.state.started_engines) >= running:
                        break
                    if self._engine_appears_running(systems, idx) or len(order) == count == 1:
                        self.state.started_engines.add(idx)
                remaining = [idx for idx in order if idx not in self.state.started_engines]
            if not remaining:
                return False
            self.state.start_engine = remaining[0]
            self.state.start_stage = "prepare"
            self.state.start_stage_t = t
            self.state.start_baseline_count = running
        engine = self.state.start_engine
        stage = self.state.start_stage
        elapsed = t - self.state.start_stage_t
        core = self._engine_spool(systems, engine, core=True)
        fan = self._engine_spool(systems, engine, core=False)
        index = max(0, min(15, engine - 1))
        if kind == 0:
            measured_light = bool(systems.engine_rpm and index < len(systems.engine_rpm)
                                  and systems.engine_rpm[index] > 300.0)
        else:
            # N2 motoring is not combustion. Where the combustion flag/count is weak, the fan reaching forty
            # per cent is the turbine light-off evidence; the gas producer alone is still only the starter's work.
            measured_light = bool(systems.engine_n1_pct and index < len(systems.engine_n1_pct)
                                  and systems.engine_n1_pct[index] >= 40.0)
        lit = running > self.state.start_baseline_count or (count == 1 and ctx.own.engine_running) or measured_light
        if stage == "prepare":
            # C172-style cold start: avionics protected while the starter loads the bus, throttle cracked, mixture
            # initially idle cut-off, then a short pump-on prime. On types without a pump/primer the writes are inert
            # but the order remains the published one. Turbines only protect the bus and place their levers here.
            await self.director.avionics(False)
            if kind == 0:
                await self.director.throttle_engine(engine, 0.25)
                await self.director.fuel_selector_open(engine)
                await self.director.fuel_pump(engine, True)
                await self.director.mixture_engine(engine, 0.0)
                if elapsed >= 0.5:
                    self.state.start_stage = "prime"
                    self.state.start_stage_t = t
                return True
            await self.director.throttle(0.0)
            if kind == 5:
                await self.director.prop_pitch(1.0)
                await self.director.turbine_ignition(engine, True)
                await self.director.condition_engine(engine, 0.0)  # condition/cutoff before motoring
            else:
                await self.director.turbine_ignition(engine, True)
                await self.director.fuel_valve(engine, False)
            await self.director.starter(engine, True)
            self.state.start_crank_cmd_t = t
            self.state.start_motor_ready_t = -1.0
            self.state.start_stage = "crank"
            self.state.start_stage_t = t
            return True
        if stage == "prime":
            await self.director.fuel_pump(engine, True)
            await self.director.mixture_engine(engine, 1.0)
            if elapsed >= 3.0:
                await self.director.mixture_engine(engine, 0.0)
                await self.director.fuel_pump(engine, False)
                self.state.start_stage = "crank_ready"
                self.state.start_stage_t = t
            return True
        if stage == "crank_ready":
            await self.director.mixture_engine(engine, 0.0)
            await self.director.fuel_pump(engine, False)
            if elapsed >= 0.5:
                await self.director.magnetos(True)
                await self.director.starter(engine, True)
                self.state.start_crank_cmd_t = t
                self.state.start_stage = "crank"
                self.state.start_stage_t = t
            return True
        if stage == "crank":
            if t - self.state.start_crank_cmd_t >= 1.5:
                await self.director.starter(engine, True)
                self.state.start_crank_cmd_t = t
            if kind == 0:
                # A piston has no N1/N2 gate: crank until the combustion count changes, with a starter duty cycle.
                introduce = True
            elif kind == 5:
                card_fuel_at, _card_cut = self._card_start_thresholds(ctx, engine)
                fuel_at = card_fuel_at or 12.0
                spool = self._card_start_spool(ctx, engine)
                measured = fan if spool != "n2" else core
                have_spool = bool(systems.engine_n1_pct if spool != "n2" else systems.engine_n2_pct)
                introduce = measured >= fuel_at if have_spool else elapsed >= max(1.0, fuel_at * 0.8)
            else:
                fuel_at, _starter_cut = self._jet_start_profile(ctx.identity)
                card_fuel_at, _card_cut = self._card_start_thresholds(ctx, engine)
                fuel_at = card_fuel_at or fuel_at
                spool = self._card_start_spool(ctx, engine)
                if spool == "n1":
                    motoring = fan
                    spool_known = bool(systems.engine_n1_pct)
                elif spool == "n2":
                    motoring = core
                    spool_known = bool(systems.engine_n2_pct)
                else:
                    motoring = max(core, fan * 0.8)
                    spool_known = bool(systems.engine_n1_pct or systems.engine_n2_pct)
                introduce = (fuel_at <= 0.0 or motoring >= fuel_at) if spool_known else elapsed >= max(1.0, fuel_at * 0.6)
            if kind in (1, 5):
                motor_at, motor_seconds = self._card_motoring_requirement(ctx, engine)
                if motor_seconds:
                    measured = max(core, fan * 0.8)
                    if not motor_at:
                        motored_for = elapsed
                    elif measured >= motor_at:
                        if self.state.start_motor_ready_t < 0.0:
                            self.state.start_motor_ready_t = t
                        motored_for = t - self.state.start_motor_ready_t
                    else:
                        motored_for = 0.0
                    introduce = introduce and motored_for >= motor_seconds
            if lit and kind != 0:
                await self.director.starter(engine, False)
                self.state.start_stage = "stabilize"
                self.state.start_stage_t = t
                return True
            if kind == 0:
                await self.director.throttle_engine(engine, 0.25)
                rpm = 0.0
                if systems.engine_rpm:
                    rpm = float(systems.engine_rpm[max(0, min(len(systems.engine_rpm) - 1, engine - 1))] or 0.0)
                if lit or rpm > 300.0:
                    self.state.start_stage = "enrich"
                    self.state.start_stage_t = t
                    return True
                # Twelve seconds cranking then twenty-four resting is the ordinary starter duty cycle; continuous
                # cranking only flattens the battery.
                if elapsed > 12.0:
                    await self.director.starter(engine, False)
                    self.state.engine_start_retries += 1
                    if self.state.engine_start_retries >= 4:
                        await self.director.avionics(True)
                        self._transition(AutonomousPhase.ERROR, t, "the engine would not fire after several honest start attempts")
                        return True
                    self.state.start_stage = "prepare"
                    self.state.start_rest_until = t + 24.0
                    self.state.start_stage_t = t
                return True
            if introduce:
                if kind == 5:
                    await self.director.condition_engine(engine, 0.5)  # condition lever low idle
                else:
                    await self.director.fuel_valve(engine, True)
                self.state.start_stage = "fuel"
                self.state.start_stage_t = t
                return True
            if elapsed > 35.0:
                await self.director.starter(engine, False)
                self.state.engine_start_retries += 1
                if self.state.engine_start_retries >= 3:
                    await self.director.avionics(True)
                    self._transition(AutonomousPhase.ERROR, t, "the starter could not motor the engine")
                    return True
                if kind == 5:
                    await self.director.turbine_ignition(engine, False)
                    await self.director.condition_engine(engine, 0.0)
                elif kind == 1:
                    await self.director.turbine_ignition(engine, False)
                    await self.director.fuel_valve(engine, False)
                self.state.start_stage = "prepare"
                self.state.start_rest_until = t + 60.0  # the ordinary 30 s on / 60 s off starter duty cycle
            return True
        if stage == "enrich":
            # Smoothly means staged here rather than one instantaneous write. The starter is released as the engine
            # catches, then the bus comes back once it is no longer carrying the cranking load.
            await self.director.mixture_engine(engine, 0.5 if elapsed < 0.5 else 1.0)
            await self.director.magnetos(True)
            await self.director.starter(engine, False)
            if elapsed >= 1.0:
                await self.director.avionics(True)
            if elapsed >= 3.0:
                self.state.started_engines.add(engine)
                self.state.start_engine = 0
                self.state.start_stage = ""
                self.state.engine_start_retries = 0
            return True
        if stage == "fuel":
            spool = self._card_start_spool(ctx, engine)
            if kind == 1 and spool == "n1":
                cut_spool = fan
            elif spool == "n2":
                cut_spool = core
            else:
                cut_spool = core if kind == 1 and core else fan
            _card_fuel, card_cut = self._card_start_thresholds(ctx, engine)
            starter_cut = card_cut or (self._jet_start_profile(ctx.identity)[1] if kind == 1 else 50.0)
            if lit or cut_spool >= starter_cut or elapsed >= 25.0:
                await self.director.starter(engine, False)
                self.state.start_stage = "stabilize"
                self.state.start_stage_t = t
            return True
        if stage == "stabilize":
            if lit or elapsed >= 8.0:
                if lit:
                    await self.director.starter(engine, False)
                    if kind in (1, 5):
                        await self.director.turbine_ignition(engine, False)
                    await self.director.avionics(True)
                    self.state.started_engines.add(engine)
                    self.state.start_engine = 0
                    self.state.start_stage = ""
                    self.state.engine_start_retries = 0
                    return True  # the next tick starts the next engine
                if fan < 20.0 and core < 20.0 and elapsed >= 8.0:
                    self.state.engine_start_retries += 1
                    if self.state.engine_start_retries >= 3:
                        # Some airline aircraft do not map their start levers to the stock fuel-valve events at all.
                        # After the real procedure has honestly failed, the sim's automatic start is the compatibility
                        # fallback; it is not the first choice because it hides fuel/starter timing and is a toggle in
                        # several models.
                        await self.director.engine_start()
                        self.state.start_stage = "auto"
                        self.state.start_stage_t = t
                        return True
                    if kind == 5:
                        await self.director.turbine_ignition(engine, False)
                        await self.director.mixture_engine(engine, 0.0)
                    elif kind == 1:
                        await self.director.turbine_ignition(engine, False)
                        await self.director.fuel_valve(engine, False)
                    await self.director.starter(engine, False)
                    self.state.start_stage = "prepare"
                    self.state.start_rest_until = t + 60.0
                    self.state.start_stage_t = t
                else:
                    # Spooled but the combustion flag is unreliable in this model; treat stabilized rpm as the start.
                    await self.director.avionics(True)
                    self.state.started_engines.add(engine)
                    self.state.start_engine = 0
                    self.state.start_stage = ""
                    self.state.engine_start_retries = 0
            return True
        if stage == "auto":
            if lit:
                await self.director.starter(engine, False)
                await self.director.avionics(True)
                self.state.started_engines.add(engine)
                self.state.start_engine = 0
                self.state.start_stage = ""
                self.state.engine_start_retries = 0
            elif elapsed > 35.0:
                await self.director.avionics(True)
                self._transition(AutonomousPhase.ERROR, t, "an engine failed to start")
            return True
        return True

    async def _manage_apu_start(self, ctx: FlightContext, t: float) -> None:
        """An airliner's APU and bleed before engine start, through the aircraft profile where it has its own buttons."""
        systems = ctx.systems
        if systems is None or not systems.jet:
            return
        if not self.state.apu_start_sent:
            await self.director.apu_start()
            self.state.apu_start_sent = True
            self.state.apu_start_t = t
        if not self.state.apu_bleed_sent and (systems.apu_pct >= 0.95 or t - self.state.apu_start_t > 18.0):
            await self.director.apu_bleed(True)
            self.state.apu_bleed_sent = True

    def _before_start_checklist_ready(self, ctx: FlightContext, t: float) -> bool:
        """Engines are started after the aircraft's real preflight and before-start cards, where it has them.

        An active or held automatic checklist is authoritative: the first officer waits even if that takes minutes.
        With no checklist event at all (an aircraft with no real checklist on this PC), autonomous operation falls
        back after a bounded wait rather than silently skipping the discipline or parking forever.
        """
        return checklists_ready(self, ctx, t, "preflight", "before_start")

    def _engine_start_checklists_ready(self, ctx: FlightContext, t: float) -> bool:
        """Whether the start card and the after-start flow have finished before the aircraft may taxi away."""
        return checklists_ready(self, ctx, t, "engine_start", "after_start")

    def _ifr_required_on_departure(self, ctx: FlightContext) -> bool:
        """Whether the leg cannot honestly leave VFR: transport operation, or the exact field below control-zone VMC."""
        flight = self._flight(ctx)
        if flight is None or (getattr(flight, "rules", "") or "").upper() != "VFR":
            return False
        systems = ctx.systems
        engine_type = int(getattr(systems, "engine_type", -1) if systems is not None else -1)
        engine_count = int(getattr(systems, "engine_count", 1) if systems is not None else 1)
        jet = bool(getattr(systems, "jet", False)) if systems is not None else bool(getattr(self.perf, "jet", False))
        if jet or self.perf.rotate_kt >= 130.0 or (engine_count > 1 and engine_type in (1, 5)):
            return True
        origin = (getattr(flight, "origin", "") or "").upper()
        if not origin:
            return False
        from localtc.autofly.vmc import vmc_at

        return not vmc_at(ctx.engine, origin, ctx.own.t)

    def _convective_at_origin(self, ctx: FlightContext) -> bool:
        flight = self._flight(ctx)
        origin = (getattr(flight, "origin", "") or "").upper() if flight is not None else ""
        if not origin:
            return False
        from localtc.autofly.vmc import convective_at

        return convective_at(ctx.engine, origin, ctx.own.t)

    async def _preflight(self, ctx: FlightContext, t: float) -> None:
        own = ctx.own
        if not own.on_ground:
            # Started in the air: take over as an enroute flight, cold-start or not.
            self._transition(AutonomousPhase.CRUISE, t, "joined in flight")
            return
        if self._convective_at_origin(ctx):
            if self.state.convective_hold_t < -1e8:
                self.state.convective_hold_t = t
            if t - self.state.convective_hold_t >= 1200.0:
                self._transition(AutonomousPhase.ERROR, t, "thunderstorm over the field for twenty minutes")
                return
            self.state.detail = "holding departure: thunderstorm at the field"
            return
        self.state.convective_hold_t = -1e9
        if self._ifr_required_on_departure(ctx):
            if self.state.ifr_pickup_sent and t - self.state.ifr_pickup_t >= 30.0:
                self.state.ifr_pickup_sent = False  # an unanswered request is re-asked, not silently abandoned
            if not self.state.ifr_pickup_sent and callable(ctx.want):
                self.state.ifr_pickup_sent = True
                self.state.ifr_pickup_t = t
                ctx.want("ifr", t)
            self.state.detail = "picking up IFR before departure"
            return
        systems = ctx.systems
        if systems is not None and not systems.battery:
            await self.director.battery(True)
        await self.director.avionics(True)
        await self.director.nav_lights(True)
        await self.director.beacon(True)
        await self.director.seatbelt(True)
        await self.director.pitot_heat(True)
        await self.director.yaw_damper(True)
        await self._ground_brake(ctx, True, t)
        await self._manage_apu_start(ctx, t)
        if not await self._fuel_for_departure(ctx, t):
            return
        pushback = self._needs_pushback(ctx)
        if pushback is None:
            self.state.detail = "checking the stand"
            return
        if pushback:
            if own.engine_running:
                # Gates are pushed with the engines off. A sim flight loaded with them already running is shut down
                # first rather than pushed live, then started again when the tug is clear.
                if not self.state.preflight_shutdown_sent:
                    await self.director.engine_shutdown()
                    self.state.preflight_shutdown_sent = True
                    self.state.shutdown_t = t
                elif t - self.state.shutdown_t > 30.0:
                    self._transition(AutonomousPhase.ERROR, t, "the engines did not shut down for pushback")
                    return
                elif t - self.state.shutdown_t > 8.0:
                    kind = int(getattr(systems, "engine_type", -1) or -1) if systems is not None else -1
                    if kind in (0, 5):
                        await self.director.throttle(0.0)
                        await self.director.mixture(0.0)
                self.state.detail = "shutting down for pushback"
                return
            self._transition(AutonomousPhase.PUSHBACK, t, "ready for pushback")
            return
        if not self._all_running(ctx):
            if not self._before_start_checklist_ready(ctx, t):
                self.state.detail = "running the before-start checklist"
                return
            if t - self.state.phase_t > 2.0 and not self.state.engine_start_sent:
                await self._prepare_engine_start(ctx)
                if not await self._run_engine_start(ctx, t):
                    await self.director.engine_start()
                self.state.engine_start_sent = True
                self.state.engine_start_t = t
            elif self.state.engine_start_sent:
                if await self._run_engine_start(ctx, t):
                    self.state.detail = "starting the engines"
                    return
                if t - self.state.engine_start_t > 35.0:
                    # The first command can be swallowed by a model still loading its electrical system. Try sparingly;
                    # repeated AUTO_STARTs are a toggle on some aircraft, not a held starter.
                    if self.state.engine_start_retries >= 2:
                        self._transition(AutonomousPhase.ERROR, t, "the engines did not start")
                        return
                    self.state.engine_start_retries += 1
                    self.state.engine_start_sent = False
                    self.state.engine_start_t = t
            self.state.detail = "starting the engines"
            return
        await self.director.throttle(0.0)
        if not self._engine_start_checklists_ready(ctx, t):
            self.state.detail = "running the engine-start and after-start checklists"
            return
        pushback = self._needs_pushback(ctx)
        if pushback is None:
            self.state.detail = "checking the stand"
            return
        if pushback:
            self._transition(AutonomousPhase.PUSHBACK, t, "ready for pushback")
        else:
            self._transition(AutonomousPhase.TAXI_OUT, t, "engines running")

    def _brief_pushback(self, ctx: FlightContext, t: float) -> None:
        """The push's nose direction and release heading, from ATC's tail direction and the first taxi leg."""
        tail = (getattr(ctx.engine, "cleared_tail", "") or "").lower() if ctx.engine is not None else ""
        self.state.push_direction = {"left": "nose_right", "right": "nose_left"}.get(tail, "straight")
        self.state.push_target_heading = -1.0
        self.state.push_capture = False
        if self.state.push_direction == "straight" or not self._prepare_taxi_out(ctx, t):
            return
        # A gate's first taxi node can be the stand itself; the release heading is the first real leg outward.
        for point in self.state.taxi_points:
            if haversine_nm(ctx.own.lat, ctx.own.lon, *point) * 1852.0 >= 18.0:
                self.state.push_target_heading = bearing_deg(ctx.own.lat, ctx.own.lon, *point)
                break
        if self.state.push_direction == "straight" and self.state.push_target_heading >= 0.0:
            turn = signed_diff(self.state.push_target_heading, ctx.own.hdg_true)
            if abs(turn) >= 20.0:
                # ATC often says only "pushback approved"; the first real taxi leg is then the best evidence of
                # which way the nose has to end up.
                self.state.push_direction = "nose_right" if turn > 0.0 else "nose_left"

    def _tug_guidance(self, heading: float) -> float | None:
        """MSFS's instantaneous tug heading for the briefed nose turn (MeridianATC's inverse feedback law)."""
        if self.state.push_direction not in ("nose_left", "nose_right") or self.state.push_target_heading < 0.0:
            return None
        current = heading % 360.0
        target = self.state.push_target_heading % 360.0
        shortest = signed_diff(target, current)
        if self.state.push_direction == "nose_right":
            remaining = (target - current) % 360.0
        else:
            remaining = -((current - target) % 360.0)
        if not self.state.push_capture and abs(remaining) <= 45.0:
            self.state.push_capture = True
        if self.state.push_capture:
            remaining = shortest
        if abs(remaining) <= 2.0:
            return current
        return (current - clamp(remaining, -45.0, 45.0)) % 360.0

    async def _pushback(self, ctx: FlightContext, t: float) -> None:
        """Push through the ground crew where it exists; otherwise steer the simulators' stock tug by geometry."""
        own = ctx.own
        ground = ctx.ground
        adapter = getattr(ground, "adapter", None)
        ground_state = getattr(adapter, "state", None) if adapter is not None else None
        use_ground = ground_state is not None and ground_state.connected and ground_state.running \
            and hasattr(ground, "from_phone") and getattr(adapter, "name", "") != "standalone"
        # The standalone adapter marks every service "completed" after eight seconds because the sim reports no
        # progress. Treating that as a completed push would taxi away with the stock tug still attached, so without
        # GSX the geometric stock-tug controller below owns the push instead.
        service = getattr(ground_state, "services", {}).get("Departure") if use_ground else None
        if self.state.push_started and service is not None and service.active:
            # Only activity after this leg's request is evidence. A stale "completed" left over from the previous
            # turnaround must not satisfy the new push in the first tick.
            self.state.push_gsx_seen = True
        if not clearance_ok(ctx.engine, "pushback") and not self.state.push_started:
            await self.director.throttle(0.0)
            await self._ground_brake(ctx, True, t)
            self.state.detail = "waiting for the pushback clearance"
            return
        if not self.state.push_started:
            if use_ground:
                active = [s for s in getattr(ground_state, "services", {}).values()
                          if s.active and s.id != "Departure"]
                if active:
                    if len(active) == 1 and active[0].id == "GPU":
                        # External power is disconnected before the tug moves; passenger and servicing vehicles are
                        # waited out, not cancelled halfway through the flight's real turnaround.
                        if not self.state.gpu_disconnect_sent:
                            await ground.from_phone("off", service="GPU")
                            self.state.gpu_disconnect_sent = True
                        self.state.detail = "disconnecting ground power before pushback"
                    else:
                        self.state.detail = "waiting for the ramp services before pushback"
                    return
            self._brief_pushback(ctx, t)
            self.state.push_started = True
            # Chocks off before the tug is asked to move: against them a push stalls exactly as if the
            # brake were still set, and the crew waits on momentum that never comes. The command is a
            # no-op where the sim never put them on; the flag -- the reinstall owed at the stand -- is
            # owed only where chocks were really seen. Sent once per leg: the director's de-dup spans
            # the chain's controllers.
            if not getattr(self, "_chocks_sent", False):
                self._chocks_sent = True
                await self.director.send("CHOCKS_OFF", force=True)
            self.state.chocks_off = self.state.chocks_off or bool(getattr(own, "chocked", False))
            self.state.push_started_t = t
            self.state.push_start_lat, self.state.push_start_lon = own.lat, own.lon
            await self.director.throttle(0.0)
            if use_ground:
                # The ramp crew owns GSX's direction question, its retries and its end-of-push dialogue. This is the
                # same call the companion app's push button makes, not a second tug implementation.
                await ground.from_phone("push", direction=self.state.push_direction)
                self.state.detail = "pushback requested from the ground crew"
            else:
                await self.director.pushback_start(self.state.push_direction)
                self.state.detail = "pushback tug called"
            return
        # The parking brake comes off once the tug has had time to take the nosewheel. Attachment telemetry is
        # inconsistent across aircraft and simulators, so displacement below remains the real test.
        brake_delay = 8.0 if use_ground else 3.0
        if t - self.state.push_started_t > brake_delay and not self.state.push_stop_sent:
            await self._ground_brake(ctx, False, t)
        await self._trap_release_done(t)  # a trap release's press lets go once the pawl has had its moment
        if use_ground:
            if not self.state.push_gsx_seen and t - self.state.push_started_t >= 45.0:
                self._transition(AutonomousPhase.ERROR, t, "the ground crew could not start the pushback")
                return
            if self.state.push_gsx_seen and service is not None and not service.active:
                if own.gs_kt < 0.5:
                    await self._ground_brake(ctx, True, t)
                    self._transition(AutonomousPhase.TAXI_OUT, t, "pushback complete")
                    return
                self.state.detail = "pushback complete, stopping"
                return
            self.state.detail = "pushing back"
            return
        moved_m = haversine_nm(own.lat, own.lon, self.state.push_start_lat, self.state.push_start_lon) * 1852.0
        if not self.state.push_stop_sent and moved_m > 0.5:
            guidance = self._tug_guidance(own.hdg_true)
            if guidance is not None:
                await self.director.tug_heading(guidance)
        heading_error = abs(signed_diff(self.state.push_target_heading, own.hdg_true)) \
            if self.state.push_target_heading >= 0.0 else 0.0
        aligned = self.state.push_direction == "straight" or heading_error <= 8.0
        long_enough = moved_m >= (22.0 if aligned else 35.0)
        timeout = t - self.state.push_started_t >= 40.0
        if timeout and moved_m < 0.5:
            # MSFS's stop is the same toggle as its start. Sending it after a tug that never moved can be the command
            # that starts the push, so a stock push that never takes is an error rather than a blind second toggle.
            self._transition(AutonomousPhase.ERROR, t, "the pushback tug never moved the aircraft")
            return
        if not self.state.push_stop_sent and ((aligned and long_enough) or timeout):
            await self.director.pushback_stop()
            self.state.push_stop_sent = True
            self.state.push_stop_t = t
            self.state.detail = "pushback complete, setting the brake"
            return
        if self.state.push_stop_sent and (own.gs_kt < 0.5 or t - self.state.push_stop_t > 5.0):
            await self._ground_brake(ctx, True, t)
            self._transition(AutonomousPhase.TAXI_OUT, t, "pushback complete")
            return
        if not self.state.push_stop_sent:
            self.state.detail = "pushing back"

    def _uncleared_crossing(self, ctx: FlightContext, geo: AirportGeometry | None) -> str:
        """A runway on ATC's taxi route close ahead and not yet cleared across ("" none).

        The engine marks a crossing in ``_crossed`` when it clears it, not only after the far side. That naming is
        awkward, but it is exactly the state the autonomous aircraft needs: do not roll through an active runway
        while ground is still deciding whether tower owns the crossing.
        """
        engine = ctx.engine
        if engine is None or geo is None:
            return ""
        planned = list(getattr(engine, "_crossings", ()) or ())
        cleared = set(getattr(engine, "_crossed", ()) or ())
        conditions = getattr(engine, "conditions", None)
        todo = []
        for name in planned:
            taken_back = conditions is not None and conditions.active("cross_after", name) is not None
            if name not in cleared or taken_back:
                todo.append(name)
        if not todo:
            return ""
        xy = geo.xy(ctx.own.lat, ctx.own.lon)
        for strip in geo.runways:
            if strip.name not in todo:
                continue
            if strip.contains(xy, 2.0):
                return ""  # already on it: stopping on the runway is worse than finishing the crossing
            if strip.distance_to(xy) < 70.0:
                return strip.name
        return ""

    async def _hold_short_of_crossing(self, runway: str, t: float) -> None:
        await self.director.throttle(0.0)
        await self.director.brakes(0.7)
        await self.director.steering(0.0, t)
        self.state.detail = f"holding short of runway {runway}, waiting to cross"

    async def _ground_brake(self, ctx: FlightContext, on: bool, t: float) -> None:
        """Set the holding brake -- or, on a trapped-pressure hydraulic aeroplane (King Air, Baron), hold the toe
        brakes instead. The handle is a ratchet nothing outside can release: it is never set. Its release is the
        pedals themselves -- pressed over the trapped pressure (the pawl trips, as on the real aeroplane), held
        till ``_trap_release_until`` and let go by the next tick's ``_trap_release_done``."""
        if ctx.own is not None and ctx.own.parking_brake_trap:
            if on:
                self._trap_held = True
                await self.director.brakes(0.6)
            else:
                if getattr(self, "_trap_held", True) or not getattr(self, "_trap_released", False):
                    # Pressed over the trapped pressure -- the pawl trips, as on the real aeroplane -- held till
                    # _trap_release_until, then let go. Once per hold, not every tick the phase asks for it.
                    await self.director.brakes(0.6)
                    self._trap_release_until = t + 0.8
                    self._trap_released = True
                    self._trap_held = False
            await self.director.parking_brake(False)
            return
        await self.director.parking_brake(on)

    async def _trap_release_done(self, t: float) -> bool:
        """A trapped-pressure release's press has been held long enough: let the pedals go."""
        if not getattr(self, "_trap_release_until", 0.0) or t < self._trap_release_until:
            return False
        self._trap_release_until = 0.0
        await self.director.brakes(0.0)
        return True

    async def _taxi_out(self, ctx: FlightContext, t: float, dt: float) -> None:
        if not self._all_running(ctx):
            # The gate push is made cold; the start comes once the aircraft is stopped and the tug is clear.
            await self.director.throttle(0.0)
            await self._ground_brake(ctx, True, t)
            if not self._before_start_checklist_ready(ctx, t):
                # The card belongs before the start even when the cold push came first: a gate pushed before the
                # checklist was ready may not have its engines lit merely because the tug has cleared.
                self.state.detail = "running the before-start checklist"
                return
            if not self.state.engine_start_sent:
                await self._prepare_engine_start(ctx)
                if not await self._run_engine_start(ctx, t):
                    await self.director.engine_start()
                self.state.engine_start_sent = True
                self.state.engine_start_t = t
            elif await self._run_engine_start(ctx, t):
                self.state.detail = "starting the engines after pushback"
                return
            elif t - self.state.engine_start_t > 35.0:
                if self.state.engine_start_retries >= 2:
                    self._transition(AutonomousPhase.ERROR, t, "the engines did not start after pushback")
                    return
                self.state.engine_start_retries += 1
                self.state.engine_start_sent = False
            self.state.detail = "starting the engines after pushback"
            return
        if not self._engine_start_checklists_ready(ctx, t):
            await self.director.throttle(0.0)
            await self._ground_brake(ctx, True, t)
            self.state.detail = "running the engine-start and after-start checklists"
            return
        if not clearance_ok(ctx.engine, "taxi"):
            self.state.detail = "waiting for the taxi clearance readback"
            await self.director.throttle(0.0)
            return
        if not self._prepare_taxi_out(ctx, t):
            await self.director.throttle(0.0)
            return
        # A powerout leaves the stand on its own wheels: chocks off before the brake is. Sent once per
        # leg (the director's de-dup spans controllers); the flag records only chocks that were really on.
        if not getattr(self, "_chocks_sent", False):
            self._chocks_sent = True
            await self.director.send("CHOCKS_OFF", force=True)
        self.state.chocks_off = self.state.chocks_off or bool(getattr(ctx.own, "chocked", False))
        await self._ground_brake(ctx, False, t)
        if getattr(self, "_trap_release_until", 0.0) and not await self._trap_release_done(t):
            # The trap-release press is still on the pedals: nothing moves while the pawl trips.
            await self.director.throttle(0.0)
            self.state.detail = "releasing the brakes"
            return
        await self.director.taxi_light(True)
        flight = self._flight(ctx)
        geo = self._geometry(ctx, flight.origin if flight is not None else None)
        if crossing := self._uncleared_crossing(ctx, geo):
            await self._hold_short_of_crossing(crossing, t)
            return
        index, done = await self._follow_points(ctx, self.state.taxi_points, self.state.taxi_index,
                                                self.perf.taxi_kt, dt)
        self.state.taxi_index = index
        if done:
            await self.director.throttle(0.0)
            await self.director.brakes(0.7)
            self._transition(AutonomousPhase.HOLDING_SHORT, t, f"holding short of {self.state.runway_end.ident}")

    async def _holding_short(self, ctx: FlightContext, t: float) -> None:
        await self.director.throttle(0.0)
        await self.director.brakes(0.65)
        if not (clearance_ok(ctx.engine, "takeoff") or clearance_ok(ctx.engine, "line_up")):
            self.state.detail = "holding short, waiting for tower"
            return
        end = self.state.runway_end
        if end is not None and (wind := self._runway_wind_bad(ctx, end.heading_true)):
            self.state.detail = f"holding short: {wind}"
            return
        if not checklists_ready(self, ctx, t, "taxi", "before_takeoff"):
            self.state.detail = "holding short, running the before-takeoff checklist"
            return
        self._transition(AutonomousPhase.LINE_UP, t, "lining up")

    def _lineup_points(self, geo: AirportGeometry, end: RunwayEndGeometry) -> list[tuple[float, float]]:
        ux, uy = unit(end.heading_true)
        threshold = end.threshold
        points = [threshold, (threshold[0] + ux * 160.0, threshold[1] + uy * 160.0)]
        return [geo.frame.to_latlon(*xy) for xy in points]

    def _runway_wind_bad(self, ctx: FlightContext, heading_true: float) -> str:
        """Why the runway wind is outside the class limit, or "". The sim publishes direction as where it comes from."""
        own = ctx.own
        if not own.wind_kt or not own.wind_dir_true:
            return ""
        diff = math.radians(angle_diff(own.wind_dir_true, heading_true))
        head = math.cos(diff) * own.wind_kt
        cross = abs(math.sin(diff) * own.wind_kt)
        max_cross = 12.0 if self.perf.rotate_kt < 90.0 else 20.0 if self.perf.rotate_kt < 130.0 else 30.0
        max_tail = 5.0 if self.perf.rotate_kt < 90.0 else 10.0
        if cross > max_cross:
            return f"crosswind {cross:.0f} kt exceeds the aircraft limit"
        if -head > max_tail:
            return f"tailwind {-head:.0f} kt exceeds the aircraft limit"
        return ""

    def _runway_traffic(self, ctx: FlightContext, geo: AirportGeometry | None, end: RunwayEndGeometry | None) -> object | None:
        """Ground traffic physically on the runway ahead (None when the strip is clear or unknown)."""
        if geo is None or end is None:
            return None
        for target in ctx.traffic or ():
            if not getattr(target, "on_ground", False):
                continue
            try:
                xy = geo.xy(target.lat, target.lon)
            except Exception:
                continue
            if end.runway.contains(xy, 4.0):
                return target
        return None

    async def _line_up(self, ctx: FlightContext, t: float, dt: float) -> None:
        flight = self._flight(ctx)
        geo = self._geometry(ctx, flight.origin if flight is not None else None)
        end = self.state.runway_end
        if geo is None or end is None:
            self._transition(AutonomousPhase.ERROR, t, "the departure runway was lost")
            return
        points = self._lineup_points(geo, end)
        await self.director.strobe(True)
        await self.director.landing_lights(True)
        _, done = await self._follow_points(ctx, points, 1, min(10.0, self.perf.taxi_kt), dt, final_m=30.0)
        xy = geo.xy(ctx.own.lat, ctx.own.lon)
        aligned = angle_diff(ctx.own.hdg_true, end.heading_true) < 8.0 and abs(end_along_across(end, xy)[1]) < 12.0
        if (done and aligned) or (end.runway.contains(xy, 5.0) and aligned and ctx.own.gs_kt < 3.0):
            await self.director.throttle(0.0)
            await self.director.brakes(0.85)
            await self.director.steering(0.0, t)
            traffic = self._runway_traffic(ctx, geo, end)
            if traffic is not None and ctx.own.gs_kt < 3.0:
                # A takeoff/line-up clearance does not make another fuselage transparent. Hold position and let ATC's
                # own runway-occupancy logic sort the traffic out.
                self.state.detail = f"runway occupied by {getattr(traffic, 'atc_id', '') or 'traffic'}"
            elif self._convective_at_origin(ctx):
                self.state.detail = "holding departure: thunderstorm at the field"
            elif clearance_ok(ctx.engine, "takeoff"):
                self._transition(AutonomousPhase.TAKEOFF, t, "cleared for takeoff")
            else:
                self.state.detail = "lined up, waiting for takeoff clearance"

    async def _takeoff(self, ctx: FlightContext, t: float, dt: float) -> None:
        own = ctx.own
        end = self.state.runway_end
        if end is None:
            self._transition(AutonomousPhase.ERROR, t, "no departure runway")
            return
        if not self.state.flaps_takeoff:
            flaps = self.perf.takeoff_flaps if self.perf.takeoff_flaps >= 0.0 else 0.35
            await self.director.flaps(flaps)
            await self.director.spoilers_armed(True)
            await self.director.autobrake(0)
            self.state.flaps_takeoff = True
        geo = self._geometry(ctx, (self._flight(ctx).origin if self._flight(ctx) is not None else None))
        if own.on_ground:
            # Some MSFS models never report per-engine combustion. The ownship fallback includes N1/RPM, so use
            # that conservative all-engines-out evidence rather than rejecting a healthy takeoff on a bad gauge.
            engines_now = int(getattr(ctx.systems, "engines_running", 0) or 0) if ctx.systems is not None \
                else (1 if own.engine_running else 0)
            self.state.engines_seen = max(self.state.engines_seen, engines_now)
            engine_count = int(getattr(ctx.systems, "engine_count", 0) or 0) if ctx.systems is not None else 0
            partial_loss = self.state.engines_seen > 0 and engines_now < self.state.engines_seen \
                if engine_count > 1 else False
            engine_failed = not own.engine_running or partial_loss
            not_flying_speed = own.ias_kt < max(30.0, self.perf.rotate_kt - 5.0)
            runway_short = False
            if geo is not None and not_flying_speed:
                along = end_along_across(end, geo.xy(own.lat, own.lon))[0]
                remaining = end.runway.runway.length_m / 2.0 - along
                # The decision is accelerate-stop, not a fixed fraction of pavement: can the aircraft still stop in
                # the runway ahead with two seconds of recognition time and a margin for the model's brakes?
                speed_ms = max(0.0, own.gs_kt or own.ias_kt) * 0.514444
                brake_ms2 = max(1.0, self.perf.braking_kt_s * 0.514444)
                stop_m = speed_ms * 2.0 + speed_ms * speed_ms / (2.0 * brake_ms2)
                runway_short = remaining < max(80.0, stop_m * 1.15)
            if engine_failed and not_flying_speed and not runway_short:
                # Before the accelerate-stop decision speed the correct answer to a dead engine is the rejected
                # takeoff. Once the runway ahead can no longer absorb the stop, that decision point has passed and
                # continuing is the lesser evil even if rotation speed is still a few knots away.
                await self.director.throttle(0.0)
                await self.director.brakes(1.0)
                await self.director.spoilers(True)
                self._transition(AutonomousPhase.ERROR, t,
                                 "takeoff rejected: engine failure" if engine_failed else "takeoff rejected: runway remaining")
                return
        await self.director.brakes(0.0)
        if self.state.takeoff_power_t < 0:
            self.state.takeoff_power_t = t
        await self.director.throttle(1.0)
        err = signed_diff(end.heading_true, own.hdg_true)
        correction = 0.0
        if geo is not None:
            across = end_along_across(end, geo.xy(own.lat, own.lon))[1]
            correction = clamp(across * 0.5, -12.0, 12.0)
        directional = clamp((err - correction) / 30.0, -0.7, 0.7)
        if own.on_ground:
            await self.director.steering(directional * (0.9 if own.gs_kt < 45 else 0.2), t)
            await self.director.rudder(directional * (0.25 if own.gs_kt < 45 else 0.75), t)
            if own.ias_kt >= max(35.0, self.perf.rotate_kt):
                if not self.state.rotate_at:
                    self.state.rotate_at = t
                    self.rotation_pid.reset(0.0)
                # Rotation is a rate coming alive, then a positive climb. Positive elevator is a pull.
                want_vs = 500.0 if t - self.state.rotate_at < 4.0 else max(900.0, self.perf.climb_fpm * 0.65)
                pull = self.rotation_pid.update(want_vs - own.vs_fpm, dt, measurement=own.vs_fpm)
                await self.director.elevator(clamp(pull, -0.05, 0.65), t)
            else:
                await self.director.elevator(0.0, t)
        else:
            await self.director.steering(0.0, t)
            await self.director.rudder(clamp(err / 50.0, -0.25, 0.25), t)
            want_vs = max(1000.0, self.perf.climb_fpm * 0.7)
            pull = self.rotation_pid.update(want_vs - own.vs_fpm, dt, measurement=own.vs_fpm)
            await self.director.elevator(clamp(pull, -0.05, 0.55), t)
            if not self.state.gear_up and own.vs_fpm > 200.0 and own.alt_agl_ft > 30.0:
                await self.director.gear(False)
                self.state.gear_up = True
            if own.alt_agl_ft > 400.0:
                await self.director.elevator(0.0, t)
                self._transition(AutonomousPhase.CLIMB, t, "positive climb")

    def _takeoff_required_m(self, ctx: FlightContext, elevation_ft: float = 0.0) -> float:
        """The type's takeoff roll corrected for density altitude, with the same 15% planning margin throughout."""
        base = self.perf.takeoff_m * 1.15 if self.perf.takeoff_m else 0.0
        if not base:
            return 0.0
        own = ctx.own
        pressure_ft = elevation_ft + max(-1000.0, (29.92 - (own.altimeter_setting_inhg or own.altimeter_inhg or 29.92)) * 1000.0)
        isa_c = 15.0 - 0.001981 * pressure_ft
        oat = own.temperature_c if own.temperature_c is not None else isa_c
        density_ft = pressure_ft + 120.0 * (oat - isa_c)
        return base * max(1.0, 1.0 + max(0.0, density_ft) * 0.00008)

    def _route_target(self, ctx: FlightContext) -> tuple[float, float, str, int] | None:
        flight = self._flight(ctx)
        if flight is None or not flight.destination:
            return None
        if self.state.route_destination != flight.destination:
            # A diversion (or any amendment) makes every fix sequence decision for the old destination meaningless.
            self.state.route_amended = bool(self.state.route_destination)
            self.state.route_destination = flight.destination
            self.state.route_index = 0
        fixes = route_fixes(ctx)
        meaningful = [] if self.state.route_amended else [
            f for f in fixes if f.ident.upper() not in ("TOC", "TOD")
            and not (len(f.ident) == 4 and f.ident.isalpha())]  # airport endpoints, not enroute fixes
        state = getattr(ctx.engine, "state", None) if ctx.engine is not None else None
        direct_issue = (state.issued.get("common.direct") if state is not None else None)
        direct_fix = str(getattr(direct_issue, "slots", {}).get("fix", "") or "").upper() if direct_issue is not None else ""
        if direct_fix:
            direct_index = next((i for i, f in enumerate(meaningful) if f.ident.upper() == direct_fix), -1)
            if direct_index >= self.state.route_index and direct_index >= 0:
                fix = meaningful[direct_index]
                if haversine_nm(ctx.own.lat, ctx.own.lon, fix.lat, fix.lon) > 2.5:
                    # A direct clearance cuts the filed legs honestly: steer at that fix, then resume the route
                    # after it rather than returning to the fix the shortcut removed.
                    return fix.lat, fix.lon, fix.ident, int(getattr(fix, "alt_ft", 0) or 0)
                self.state.route_index = direct_index + 1
            elif direct_index < 0:
                # ATC renders "direct to the airport" as the airport's spoken name rather than the route's ICAO
                # endpoint. It validates every other direct against a fix of the flight, so an unmatched direct
                # here is the destination, not a licence to keep flying the legs it replaced.
                geo = self._geometry(ctx, flight.destination)
                if geo is not None and haversine_nm(ctx.own.lat, ctx.own.lon, geo.airport.lat, geo.airport.lon) > 2.5:
                    return geo.airport.lat, geo.airport.lon, flight.destination, 0
        while self.state.route_index < len(meaningful):
            fix = meaningful[self.state.route_index]
            if haversine_nm(ctx.own.lat, ctx.own.lon, fix.lat, fix.lon) > 2.5:
                return fix.lat, fix.lon, fix.ident, int(getattr(fix, "alt_ft", 0) or 0)
            self.state.route_index += 1
        geo = self._geometry(ctx, flight.destination)
        if geo is not None:
            return geo.airport.lat, geo.airport.lon, flight.destination, 0
        return None

    def _hold_heading(self, ctx: FlightContext, hold, t: float) -> float:
        """The next holding-pattern heading, shared with rotorcraft so both fly the same timed racetrack."""
        from localtc.autofly.holds import timed_hold_heading
        return timed_hold_heading(self.state, ctx.own, hold, t)

    def _targets(self, ctx: FlightContext, phase: AutonomousPhase) -> tuple[float, float, float, tuple[float, float, str, int] | None]:
        a = self._assignments(ctx)
        cruise = self._cruise(ctx)
        altitude = assigned_altitude(ctx.engine, cruise)
        if phase is AutonomousPhase.DESCENT and not (a is not None and a.altitude_ft):
            # Without a lower clearance yet, still fly the 3-degree profile toward the destination rather than
            # levelling at the cruise altitude until the last minute. ATC's lower assignment wins the moment it exists.
            flight = self._flight(ctx)
            geo = self._geometry(ctx, flight.destination if flight is not None else None)
            field_elev = getattr(getattr(geo, "airport", None), "elev_ft", 0.0)
            profile = field_elev + max(3000.0, self._destination_distance(ctx) / TOD_NM_PER_1000FT * 1000.0)
            altitude = min(cruise, profile)
        speed = float(a.speed_kt or 0) if a is not None else 0.0
        if speed <= 0.0:
            speed = {AutonomousPhase.CLIMB: self.perf.climb_kt, AutonomousPhase.CRUISE: self.perf.cruise_kt,
                     AutonomousPhase.DESCENT: min(self.perf.cruise_kt, 240.0),
                     AutonomousPhase.APPROACH: self.perf.approach_kt}.get(phase, self.perf.cruise_kt)
        systems = ctx.systems
        if phase in (AutonomousPhase.CLIMB, AutonomousPhase.CRUISE, AutonomousPhase.DESCENT):
            # Turbulence penetration is a speed reduction before the airframe's G envelope becomes the problem.
            # Ten knots of vertical air movement is a thousand feet a minute; keep the reduced speed briefly after
            # the draft rather than oscillating in and out of it on every telemetry frame.
            if abs(ctx.own.wind_y_kt) >= 10.0:
                self.state.turbulence_until = ctx.own.t + 30.0
            rough = (ctx.own.t < self.state.turbulence_until or
                     (systems is not None and (systems.g_force < 0.65 or systems.g_force > 1.35)))
            if rough:
                speed = min(speed, max(self.perf.approach_kt + 20.0, self.perf.cruise_kt * 0.75))
        target = self._route_target(ctx)
        if target is not None and target[3] > 0 and not (a is not None and a.altitude_ft):
            # The filed SID/STAR/profile altitude is the autonomous vertical path unless the controller clears
            # something else. Airport endpoints carry zero and impose nothing.
            altitude = min(cruise, float(target[3])) if phase is not AutonomousPhase.DESCENT else float(target[3])
        heading = float(a.heading) if a is not None and a.heading is not None else -1.0
        if heading < 0.0 and target is not None:
            heading = bearing_deg(ctx.own.lat, ctx.own.lon, target[0], target[1])
            heading = self._weather_deviation_heading(ctx, heading, target)
        return altitude, speed, heading, target

    def _weather_deviation_heading(self, ctx: FlightContext, heading: float, target) -> float:
        """An approved weather deviation, as a parallel offset from the direct-to-fix course.

        ATC's amendment carries the side and angle and the fix to rejoin at. Inside the last fifteen miles the
        deviation is spent and the direct course is flown; a controller's explicit vector always overrides it.
        """
        if target is None or ctx.engine is None or (self._assignments(ctx) is not None and self._assignments(ctx).heading is not None):
            return heading
        amendments = getattr(ctx.engine, "amendments", ())
        deviation = next((a for a in reversed(amendments)
                          if getattr(a, "kind", "") == "deviation" and getattr(a, "state", "") == "active"), None)
        if deviation is None:
            return heading
        if deviation.fix and target[2].upper() != deviation.fix.upper() and haversine_nm(ctx.own.lat, ctx.own.lon, target[0], target[1]) < 20.0:
            return heading
        if haversine_nm(ctx.own.lat, ctx.own.lon, target[0], target[1]) < 15.0:
            return heading
        degrees = float(deviation.degrees or 20)
        if deviation.side == "left":
            return (heading - degrees) % 360.0
        if deviation.side == "either":
            # The approval is either side. Without a hazard polygon in the aircraft controller, right is the
            # consistent procedural deviation rather than a random side changing with noise.
            return (heading + degrees) % 360.0
        return (heading + degrees) % 360.0

    def _traffic_avoidance(self, ctx: FlightContext) -> tuple[float, float, str]:
        """A small see-and-avoid deviation: (heading offset, speed offset, what for).

        The controller's separation is the first line. This is the pilot's last one, computed as closest point of
        approach rather than as a raw distance bubble; it is deliberately inhibited low, where a wrong large turn is
        more dangerous than the traffic picture this simple model can resolve.
        """
        own = ctx.own
        if own.on_ground or own.gs_kt < 60.0 or own.alt_agl_ft < 1500.0:
            return 0.0, 0.0, ""
        ovx = math.sin(math.radians(own.hdg_true)) * own.gs_kt
        ovy = math.cos(math.radians(own.hdg_true)) * own.gs_kt
        best = None
        for target in ctx.traffic or ():
            if getattr(target, "on_ground", True) or getattr(target, "gs_kt", 0.0) < 40.0:
                continue
            if abs(float(getattr(target, "alt_ft", 0.0)) - own.alt_indicated_ft) > 700.0:
                continue
            dist = haversine_nm(own.lat, own.lon, target.lat, target.lon)
            if dist > 5.0:
                continue
            bearing = math.radians(bearing_deg(own.lat, own.lon, target.lat, target.lon))
            rx, ry = math.sin(bearing) * dist, math.cos(bearing) * dist
            tvx = math.sin(math.radians(target.hdg_true)) * target.gs_kt
            tvy = math.cos(math.radians(target.hdg_true)) * target.gs_kt
            rvx, rvy = tvx - ovx, tvy - ovy
            closing2 = rvx * rvx + rvy * rvy
            if closing2 < 1.0:
                continue
            cpa_t_h = max(0.0, -(rx * rvx + ry * rvy) / closing2)
            cpa_x, cpa_y = rx + rvx * cpa_t_h, ry + rvy * cpa_t_h
            cpa_nm = math.hypot(cpa_x, cpa_y)
            cpa_s = cpa_t_h * 3600.0
            if cpa_s <= 75.0 and cpa_nm < 0.8 and (best is None or cpa_s < best[0]):
                best = (cpa_s, cpa_nm, target, dist)
        if best is None:
            return 0.0, 0.0, ""
        cpa_s, cpa_nm, target, dist = best
        bearing_to = bearing_deg(own.lat, own.lon, target.lat, target.lon)
        relative = angle_diff(bearing_to, own.hdg_true)
        same_direction = abs(angle_diff(target.hdg_true, own.hdg_true)) < 35.0
        if same_direction and abs(relative) < 30.0:
            return 0.0, -25.0, f"separating from traffic ahead ({target.atc_id or 'traffic'})"
        # Collision-avoidance practice is consistent here: a head-on or converging aeroplane alters to the right.
        # A direction chosen from a noisy bearing can turn into the conflict; the procedural side cannot.
        return 35.0, 0.0, f"deviating right for traffic ({target.atc_id or 'traffic'})"

    async def _manual_enroute(self, ctx: FlightContext, t: float, dt: float, altitude: float, speed: float,
                              heading: float, *, allow_low: bool = False) -> None:
        own = ctx.own
        if not allow_low and own.alt_agl_ft < 800.0:
            ground_elev = own.alt_indicated_ft - own.alt_agl_ft
            altitude = max(altitude, ground_elev + 1200.0)
        upset = abs(own.bank_deg) > 60.0 or abs(own.pitch_deg) > 28.0
        if upset:
            # The upset recovery is not a navigation mode: wings first, nose away from the extreme, energy second.
            # MeridianATC treats this as a separate recovery law; here it deliberately preempts the route loop.
            await self.director.aileron(clamp((0.0 - own.bank_deg) * 0.035, -0.55, 0.55), t)
            elevator = 0.28 if own.pitch_deg < -20.0 else -0.22 if own.pitch_deg > 24.0 else 0.0
            await self.director.elevator(elevator, t)
            await self.director.throttle(0.75 if own.pitch_deg < -10.0 else 0.25)
            await self.director.rudder(0.0, t)
            self.state.detail = "recovering the aircraft"
            return
        hdg_err = signed_diff(heading, own.hdg_true)
        max_bank = self.perf.max_bank_deg or (25.0 if self.perf.turn_rate <= 3.5 else 30.0)
        want_bank = clamp(hdg_err * 0.8, -max_bank, max_bank)
        aileron = clamp((want_bank - own.bank_deg) * 0.03, -0.4, 0.4)
        await self.director.aileron(aileron, t)
        await self.director.rudder(clamp(hdg_err / 90.0, -0.12, 0.12), t)
        if abs(own.alt_indicated_ft - altitude) < 150.0:
            want_vs = clamp((altitude - own.alt_indicated_ft) * 2.0, -250.0, 250.0)
        else:
            want_vs = clamp((altitude - own.alt_indicated_ft) * 3.0, -self.perf.descend_fpm, self.perf.climb_fpm)
        elev = self.rotation_pid.update(want_vs - own.vs_fpm, dt, measurement=own.vs_fpm)
        lever = self.throttle_pid.update(speed - own.ias_kt, dt, measurement=own.ias_kt)
        systems = ctx.systems
        if systems is not None:
            # Structural load is a hard boundary on the vertical loop: do not pull further into positive g or push
            # further into negative g, whichever envelope the aircraft class declares.
            if self.perf.pos_g and systems.g_force > self.perf.pos_g - 0.15:
                elev = min(elev, 0.0)
            if self.perf.neg_g and systems.g_force < self.perf.neg_g + 0.15:
                elev = max(elev, 0.0)
        stall_speed = float(getattr(systems, "vs1_kt", 0.0) or 0.0) if systems is not None else 0.0
        if systems is not None and (systems.stall_warning or (stall_speed and own.ias_kt < stall_speed + 4.0)):
            # Stall protection beats the altitude loop: nose down, power in, wings level enough to unload the wing.
            elev = min(elev, -0.14)
            lever = max(lever, 0.9)
            await self.director.aileron(clamp((0.0 - own.bank_deg) * 0.025, -0.25, 0.25), t)
        elif systems is not None and (systems.overspeed_warning or (systems.vmo_kt and own.ias_kt > systems.vmo_kt - 3.0)):
            lever = min(lever, 0.15)
            elev = max(elev, 0.08)
        elevator_cmd = clamp(elev, -0.35, 0.45)
        await self.director.elevator(elevator_cmd, t)
        await self.director.throttle(lever)

    async def _fly_enroute(self, ctx: FlightContext, t: float, dt: float, phase: AutonomousPhase) -> None:
        own = ctx.own
        altitude, speed, heading, _target = self._targets(ctx, phase)
        self.state.route_target_ident = _target[2] if _target is not None else ""
        a = self._assignments(ctx)
        vector = float(a.heading) if a is not None and a.heading is not None else None
        # The first wingborne NAV leg starts from where the aeroplane is, not back overhead the departure field;
        # each later ATC vector rewrites the box direct to the leg it will rejoin, as MeridianATC does.
        await sync_direct(ctx, self.director, self.state, vector=vector,
                          initial=phase in (AutonomousPhase.CLIMB, AutonomousPhase.CRUISE))
        hold = getattr(ctx.engine, "hold", None) if ctx.engine is not None else None
        holding_active = hold is not None and getattr(hold, "state", "") in ("cleared", "entering", "holding")
        if holding_active:
            heading = self._hold_heading(ctx, hold, t)
            altitude = float(hold.altitude_ft or altitude)
            speed = min(speed, float(getattr(hold, "tas_kt", 0.0) or speed))
            self.state.detail = f"holding at {hold.fix}"
        elif self.state.hold_segment:
            self.state.hold_segment = ""
        avoid_hdg, avoid_speed, avoid_why = self._traffic_avoidance(ctx)
        if avoid_hdg or avoid_speed:
            heading = (heading + avoid_hdg) % 360.0
            speed = max(self.perf.approach_kt, speed + avoid_speed)
            self.state.detail = avoid_why
        elif not holding_active and (not (a is not None and a.heading is not None)) and own.gs_kt > 40.0 and own.track_true_deg:
            # Route legs are courses, not headings. Correct for drift a little at a time; a vector assigned by ATC
            # remains a heading exactly as the controller means it. A collision deviation is a heading, not a course.
            drift = clamp(signed_diff(heading, own.track_true_deg) * 0.65, -25.0, 25.0)
            heading = (own.hdg_true + drift) % 360.0
        if phase in (AutonomousPhase.CLIMB, AutonomousPhase.CRUISE, AutonomousPhase.DESCENT) and own.alt_agl_ft < 800.0:
            altitude = max(altitude, own.alt_indicated_ft - own.alt_agl_ft + 1200.0)
        use_ap = ctx.use_autopilot and not self.state.manual_flight
        systems = ctx.systems
        if use_ap:
            if not self.state.ap_tried_t:
                self.state.ap_tried_t = t
                await self.director.autopilot(True)
            await self.director.heading(heading)
            await self.director.altitude(altitude)
            await self.director.speed(speed)
            if abs(own.alt_indicated_ft - altitude) > 250.0:
                vs = clamp((altitude - own.alt_indicated_ft) * 4.0, -self.perf.descend_fpm, self.perf.climb_fpm)
                await self.director.vertical_speed(vs)
            else:
                await self.director.altitude_hold()
            if systems is not None and not systems.athr_armed:
                # Most light aircraft have no autothrottle. The autopilot can still fly the pitch and roll modes,
                # but energy remains the first officer's hand on the throttle.
                lever = self.throttle_pid.update(speed - own.ias_kt, dt, measurement=own.ias_kt)
                await self.director.throttle(lever)
            if t - self.state.ap_tried_t > 5.0 and systems is not None and not systems.ap_master:
                log.info("Autonomous flight: aircraft autopilot did not engage; hand-flying the axes")
                self.state.manual_flight = True
                self.throttle_pid.reset(0.5)
        if self.state.manual_flight or not use_ap:
            if systems is not None and systems.ap_master:
                # Direct control means the first officer's axes, not a tug-of-war with a servo already on them.
                await self.director.autopilot(False)
            await self._manual_enroute(ctx, t, dt, altitude, speed, heading)

        # Flaps and gear are cleaned up by airspeed and height, not by a timer.
        if phase in (AutonomousPhase.CLIMB, AutonomousPhase.CRUISE) and own.alt_agl_ft > 1200.0:
            if ctx.systems is not None and ctx.systems.flaps_pct > 2.0 and own.ias_kt > self.perf.rotate_kt + 20.0:
                await self.director.flaps(0.0)
            if ctx.systems is not None and ctx.systems.gear_pct > 0.2 and own.vs_fpm > 200.0:
                await self.director.gear(False)

    def _destination_distance(self, ctx: FlightContext) -> float:
        flight = self._flight(ctx)
        if flight is None or not flight.destination:
            return math.inf
        geo = self._geometry(ctx, flight.destination)
        if geo is None:
            return math.inf
        return haversine_nm(ctx.own.lat, ctx.own.lon, geo.airport.lat, geo.airport.lon)

    async def _climb(self, ctx: FlightContext, t: float, dt: float) -> None:
        await self._fly_enroute(ctx, t, dt, AutonomousPhase.CLIMB)
        cruise = assigned_altitude(ctx.engine, self._cruise(ctx))
        if abs(ctx.own.alt_indicated_ft - cruise) < 500.0 or ctx.own.alt_indicated_ft >= cruise - 200.0:
            self._transition(AutonomousPhase.CRUISE, t, "level in the cruise")
        elif self._destination_distance(ctx) < max(35.0, (cruise / 1000.0) * TOD_NM_PER_1000FT):
            self._transition(AutonomousPhase.DESCENT, t, "top of descent")

    async def _cruise(self, ctx: FlightContext, t: float, dt: float) -> None:
        await self._fly_enroute(ctx, t, dt, AutonomousPhase.CRUISE)
        flight = self._flight(ctx)
        geo = self._geometry(ctx, flight.destination if flight is not None else None)
        dist = self._destination_distance(ctx)
        cruise = self._cruise(ctx)
        field_elev = geo.airport.elev_ft if geo is not None else 0.0
        descent_nm = max(30.0, (cruise - field_elev) / 1000.0 * TOD_NM_PER_1000FT)
        route = getattr(ctx.engine, "route", None) if ctx.engine is not None else None
        if route:
            descent_nm = max(descent_nm, route.descent_distance_nm(
                geo.airport.lat if geo else ctx.own.lat, geo.airport.lon if geo else ctx.own.lon, int(cruise), field_elev))
        a = self._assignments(ctx)
        lower_cleared = a is not None and a.altitude_ft and a.altitude_ft < cruise - 800.0
        if dist < descent_nm or lower_cleared:
            self._transition(AutonomousPhase.DESCENT, t, "descending")

    async def _descent(self, ctx: FlightContext, t: float, dt: float) -> None:
        await self._fly_enroute(ctx, t, dt, AutonomousPhase.DESCENT)
        if self._destination_distance(ctx) < 28.0 or clearance_ok(ctx.engine, "approach"):
            self._transition(AutonomousPhase.APPROACH, t, "joining the approach")

    def _approach_runway(self, ctx: FlightContext) -> RunwayEndGeometry | None:
        if self.state.approach_end is not None:
            return self.state.approach_end
        flight = self._flight(ctx)
        geo = self._geometry(ctx, flight.destination if flight is not None else None)
        if geo is None:
            return None
        a = self._assignments(ctx)
        ident = a.arrival_runway if a is not None else None
        end = geo.end(ident) if ident else None
        required = self._takeoff_required_m(ctx, geo.airport.elev_ft if geo is not None else 0.0) * 0.75
        if end is not None and required and getattr(end.runway.runway, "length_m", 0.0) < required:
            # A clearance onto pavement the aircraft cannot use is not a safer answer than refusing the approach.
            self.state.detail = f"runway {end.ident} is too short for this aircraft"
            return None
        if end is None:
            candidates = [e for e in geo.ends if not required or getattr(e.runway.runway, "length_m", 0.0) >= required]
            # Calm-wind/into-wind fallback: the end whose final points closest into the surface wind.
            wind = ctx.own.wind_dir_true
            end = min(candidates, key=lambda e: angle_diff(e.heading_true, wind)) if candidates else None
        self.state.approach_end = end
        return end

    def _select_approach_route(self, ctx: FlightContext, end: RunwayEndGeometry):
        """The cleared instrument procedure's navdata route, or None."""
        a = self._assignments(ctx)
        display = (a.approach or "") if a is not None else ""
        if not display or "VISUAL" in display.upper():
            return None
        from localtc.atc_core.values import Approach

        wanted = Approach.parse(display)
        if wanted is None or wanted.circling and not wanted.runway:
            return None
        flight = self._flight(ctx)
        routes = (getattr(ctx.engine, "_approach_routes", {}).get((flight.destination or "").upper(), ())
                  if ctx.engine is not None and flight is not None else ())
        if not routes:
            return None
        families = {
            "ILS": ("ils",), "LOC": ("localizer",), "LOC/DME": ("localizer",), "LDA": ("lda",), "SDF": ("sdf",),
            "LOC BC": ("backcourse",), "RNAV": ("rnav", "gps"), "RNP": ("rnav",), "VOR": ("vor", "vordme"),
            "VOR/DME": ("vordme", "vor"), "NDB": ("ndb", "ndbdme"), "NDB/DME": ("ndbdme", "ndb"),
        }
        family = families.get(wanted.kind.upper(), (wanted.kind.lower(),))
        runway = (wanted.runway or end.ident).upper()
        matches = [r for r in routes if r.kind in family and (not r.runway or r.runway.upper() == runway)]
        if wanted.suffix:
            exact = [r for r in matches if not r.suffix or r.suffix.upper() == wanted.suffix.upper()]
            matches = exact or matches
        return matches[0] if matches else None

    def _select_procedure(self, ctx: FlightContext, end: RunwayEndGeometry) -> list[tuple[float, float, str]]:
        """The cleared instrument procedure's transition/final fixes from the sim's navdata, or none.

        The airport cache carries which procedures exist; ``ApproachesData`` carries where their fixes actually are.
        A visual clearance deliberately has no procedure here. When the navdata has no transition for the aircraft's
        position, the final legs still beat an invented straight line drawn without reference to the published path.
        """
        route = self._select_approach_route(ctx, end)
        if route is None:
            return []
        own = ctx.own
        best: list = []
        best_score = math.inf
        for transition in route.transitions:
            points = list(transition)
            positioned = [f for f in points if f.lat is not None and f.lon is not None]
            if not positioned:
                continue
            score = haversine_nm(own.lat, own.lon, positioned[0].lat, positioned[0].lon)
            if score < best_score:
                best, best_score = points, score
        final = list(route.final)
        chosen = list(best) if best and best_score < 45.0 else []
        if final and (not chosen or chosen[-1].ident != final[0].ident):
            chosen.extend(final)
        elif final:
            chosen.extend(final[1:])
        out, seen = [], set()
        for fix in chosen:
            key = (round(fix.lat or 0.0, 5), round(fix.lon or 0.0, 5), fix.ident, getattr(fix, "leg_type", 0))
            if key not in seen:
                seen.add(key)
                out.append((fix.lat, fix.lon, fix.ident, fix))
        return out

    def _select_missed(self, ctx: FlightContext, end: RunwayEndGeometry) -> list[tuple[float, float, str]]:
        """The published missed-approach legs of the cleared procedure, in the same point shape as its final."""
        route = self._select_approach_route(ctx, end)
        if route is None or not route.missed:
            return []
        return [(fix.lat, fix.lon, fix.ident, fix) for fix in route.missed]

    def _procedure_fix_crossed(self, ctx: FlightContext, point, dist: float) -> bool:
        """Whether the active procedure fix may sequence: fly-by early enough to turn, fly-over only once crossed/passed."""
        fix = point[3] if len(point) > 3 else None
        if fix is None or not getattr(fix, "fly_over", False):
            return dist < 1.2
        bearing = bearing_deg(ctx.own.lat, ctx.own.lon, point[0], point[1])
        passed = abs(signed_diff(bearing, ctx.own.track_true_deg or ctx.own.hdg_true)) > 105.0 and dist < 2.0
        return dist < 0.25 or passed

    def _procedure_target(self, ctx: FlightContext, end: RunwayEndGeometry, *, missed: bool = False) -> tuple[float, float, str] | None:
        """The next unpublished-shape fix of the cleared procedure, advanced as the aircraft reaches it."""
        a = self._assignments(ctx)
        key = "|".join(((a.approach or "") if a is not None else "", end.ident)) + ("|missed" if missed else "")
        if key != self.state.procedure_key:
            self.state.procedure_key = key
            self.state.procedure_points = self._select_procedure(ctx, end)
            self.state.procedure_index = 0
            self.state.procedure_leg_t = -1e9
            self.state.procedure_leg_start = None
            self.state.reversal_stage = ""
            self.state.reversal_t = 0.0
            self.state.procedure_hold_key = ""
            if self.state.procedure_points:
                # Join at the nearest point still useful rather than unconditionally backtracking to the IAF.
                positioned = [i for i, p in enumerate(self.state.procedure_points) if p[0] is not None and p[1] is not None]
                self.state.procedure_index = min(
                    positioned or range(len(self.state.procedure_points)),
                    key=lambda i: haversine_nm(ctx.own.lat, ctx.own.lon, *self.state.procedure_points[i][:2])
                    if self.state.procedure_points[i][0] is not None else math.inf)
        points = self.state.procedure_points
        while self.state.procedure_index < len(points) - 1:
            point = points[self.state.procedure_index]
            fix = point[3] if len(point) > 3 else None
            leg_type = getattr(fix, "leg_type", 0) if fix is not None else 0
            target_alt = float(getattr(fix, "alt1_ft", 0) or 0.0)
            if leg_type in (2, 19) or (leg_type == 8 and target_alt):  # CA/FA/VA: altitude-terminated where coded
                if target_alt and abs(ctx.own.alt_indicated_ft - target_alt) < 150.0:
                    self.state.procedure_index += 1
                    self.state.procedure_leg_t = ctx.own.t
                    self.state.procedure_leg_start = (ctx.own.lat, ctx.own.lon)
                    continue
                break
            track_from_fix = leg_type in (9, 10, 11) or (leg_type == 8 and not float(getattr(fix, "alt1_ft", 0) or 0.0))
            if point[0] is None or point[1] is None or track_from_fix:
                # Time/distance terminators common in missed approaches have no endpoint to steer at. They are still
                # real procedure legs: fly their published course (below) and sequence only when their own terminator
                # has expired. FA/FC/FD/FM database coordinates are the fix the track leaves, not the terminator, so
                # steering at them would turn the aeroplane back onto its own origin. A manual/vector terminator
                # without a published time is not invented: it holds its
                # heading until ATC vectors supersede the procedure. Radial/intercept terminators need navaid geometry
                # the cache does not yet carry; those keep a conservative one-minute fallback rather than trapping forever.
                if self.state.procedure_leg_t < 0 or self.state.procedure_leg_start is None:
                    self.state.procedure_leg_t = ctx.own.t
                    self.state.procedure_leg_start = (ctx.own.lat, ctx.own.lon)
                elapsed = ctx.own.t - self.state.procedure_leg_t
                done = False
                if leg_type in (11, 22):  # FM/VM: time-terminated only when the record actually carries a time
                    minutes = float(getattr(fix, "route_distance_m", 0.0) or 0.0) if getattr(fix, "route_minutes", False) else 0.0
                    done = bool(minutes) and elapsed >= max(20.0, minutes * 60.0)
                elif leg_type in (5, 21):  # CI/VI: terminate where the published course intercepts the next CF course line
                    done = False
                    if self.state.procedure_index + 1 < len(points) and self.state.procedure_leg_start is not None:
                        following = points[self.state.procedure_index + 1]
                        next_fix = following[3] if len(following) > 3 else None
                        next_course = float(getattr(next_fix, "course_deg", 0.0) or 0.0) if next_fix is not None else 0.0
                        if (following[0] is not None and following[1] is not None and next_course
                                and getattr(next_fix, "leg_type", 0) == 4 and getattr(fix, "course_deg", 0.0)):
                            course1 = float(fix.course_deg) + (0.0 if getattr(fix, "course_true", False) else (ctx.own.magvar or 0.0))
                            course2 = next_course + (0.0 if getattr(next_fix, "course_true", False) else (ctx.own.magvar or 0.0))
                            done = elapsed >= 5.0 and course_intercept_reached(
                                self.state.procedure_leg_start, ctx.own, course1, (following[0], following[1]), course2)
                    if not done and elapsed >= 120.0:
                        done = True  # the line may be absent or nearly parallel; never trap the rest of the procedure
                elif leg_type in (6, 23):  # CR/VR: terminate on the coded radial of the recommended navaid
                    center_lat, center_lon = getattr(fix, "arc_center_lat", None), getattr(fix, "arc_center_lon", None)
                    theta = float(getattr(fix, "theta_deg", 0.0) or 0.0)
                    if center_lat is not None and center_lon is not None and theta:
                        radial = bearing_deg(center_lat, center_lon, ctx.own.lat, ctx.own.lon)
                        target = (theta + (ctx.own.magvar or 0.0)) % 360.0
                        done = elapsed >= 5.0 and abs(signed_diff(radial, target)) <= 2.5
                    else:
                        done = elapsed >= 90.0
                elif leg_type in (3, 8, 9, 10, 20):  # CD/FA/FC/FD/VD: distance-terminated, or the fallback without altitude
                    metres = float(getattr(fix, "route_distance_m", 0.0) or 0.0)
                    start = self.state.procedure_leg_start
                    if metres and start is not None:
                        done = haversine_nm(start[0], start[1], ctx.own.lat, ctx.own.lon) * 1852.0 >= metres
                    else:
                        done = elapsed >= 60.0
                else:
                    done = elapsed >= 60.0
                if done:
                    self.state.procedure_index += 1
                    self.state.procedure_leg_t = ctx.own.t
                    self.state.procedure_leg_start = (ctx.own.lat, ctx.own.lon)
                    continue
                break
            dist = haversine_nm(ctx.own.lat, ctx.own.lon, point[0], point[1])
            if leg_type in (12, 14):  # HA/HM: the procedure's own hold, terminated by altitude or manually
                hold_key = f"{key}:{self.state.procedure_index}"
                if self.state.procedure_hold_key != hold_key:
                    self.state.procedure_hold_key = hold_key
                    self.state.hold_segment = ""
                    self.state.hold_segment_t = ctx.own.t
                if leg_type == 12:
                    target_alt = float(getattr(fix, "alt1_ft", 0) or 0.0)
                    if target_alt and abs(ctx.own.alt_indicated_ft - target_alt) < 150.0:
                        self.state.procedure_index += 1
                        self.state.procedure_leg_t = ctx.own.t
                        self.state.procedure_leg_start = (ctx.own.lat, ctx.own.lon)
                        self.state.procedure_hold_key = ""
                        self.state.hold_segment = ""
                        continue
                break
            reversal = leg_type in (13, 16)
            if reversal and self.state.reversal_stage != "done":
                break
            if not self._procedure_fix_crossed(ctx, point, dist):
                break
            self.state.procedure_index += 1
            self.state.procedure_leg_t = ctx.own.t
            self.state.procedure_leg_start = (ctx.own.lat, ctx.own.lon)
            self.state.procedure_hold_key = ""
            self.state.hold_segment = ""
        if self.state.procedure_index >= len(points):
            return None
        lat, lon, ident = points[self.state.procedure_index][:3]
        if lat is None or lon is None:
            return points[self.state.procedure_index]
        # The final legs end at the runway/missed-approach point. Once there the centreline controller owns the aircraft.
        dist_final = haversine_nm(ctx.own.lat, ctx.own.lon, lat, lon)
        if self.state.procedure_index < len(points) - 1:
            return points[self.state.procedure_index]
        return points[self.state.procedure_index] if dist_final > 0.25 else None

    def _rf_arc_heading(self, ctx: FlightContext, procedure) -> float | None:
        """Tangent steering on an RF/AF constant-radius arc, with radial correction back onto its published radius."""
        fix = procedure[3] if len(procedure) > 3 else None
        leg_type = getattr(fix, "leg_type", 0) if fix is not None else 0
        if fix is None or leg_type not in (1, 17) or fix.arc_center_lat is None or fix.arc_center_lon is None:
            return None
        own = ctx.own
        center_lat, center_lon = fix.arc_center_lat, fix.arc_center_lon
        # RF carries its exact arc radius in thousandths of a mile. AF's constant radius is the terminating fix's
        # rho from the recommended DME/VOR. Geometry from rounded endpoint coordinates is only a fallback.
        radius_nm = float(getattr(fix, "arc_radius_nm", 0.0) or 0.0) if leg_type == 17 else float(getattr(fix, "rho_nm", 0.0) or 0.0)
        if not radius_nm:
            radius_nm = haversine_nm(center_lat, center_lon, procedure[0], procedure[1])
        dist_nm = haversine_nm(center_lat, center_lon, own.lat, own.lon)
        if radius_nm < 0.05 or dist_nm < 0.02:
            return None
        direction = getattr(fix, "turn_direction", 0)
        if direction not in (1, 2) and self.state.procedure_index > 0:
            previous = self.state.procedure_points[self.state.procedure_index - 1]
            before = bearing_deg(center_lat, center_lon, previous[0], previous[1])
            after = bearing_deg(center_lat, center_lon, procedure[0], procedure[1])
            direction = 2 if signed_diff(after, before) >= 0.0 else 1
        right = direction != 1  # unknown/either defaults to the usual right-turn interpretation rather than reversal
        radial = bearing_deg(center_lat, center_lon, own.lat, own.lon)
        tangent = (radial + (90.0 if right else -90.0)) % 360.0
        # Positive radial error is outside the arc. For a right turn the centre is on the right; for a left turn,
        # on the left. Treat one mile ahead as the correction triangle, capped so the tangent remains dominant.
        radial_error = dist_nm - radius_nm
        correction = clamp(math.degrees(math.atan2(radial_error, 1.0)), -30.0, 30.0)
        return (tangent + (correction if right else -correction)) % 360.0

    def _procedure_reversal_heading(self, ctx: FlightContext, procedure, direct: float, magvar: float = 0.0) -> float | None:
        """A simplified HF/PI course reversal: cross the fix, fly the published outbound minute, then rejoin inbound.

        Navdata gives the reversal leg but not the drawn protected shape. The deterministic core is what the
        procedure requires: do not sequence the fix while flying the wrong way; reverse course outside the final;
        rejoin the inbound course before the terminator is allowed to sequence. Already-aligned arrivals skip it.
        """
        fix = procedure[3] if len(procedure) > 3 else None
        if fix is None or getattr(fix, "leg_type", 0) not in (13, 16):
            return None
        own = ctx.own
        dist = haversine_nm(own.lat, own.lon, procedure[0], procedure[1])
        idx = self.state.procedure_index
        if idx + 1 < len(self.state.procedure_points):
            nxt = self.state.procedure_points[idx + 1]
            inbound = bearing_deg(procedure[0], procedure[1], nxt[0], nxt[1])
        else:
            inbound = float(getattr(fix, "course_deg", 0.0) or direct)
            if getattr(fix, "course_deg", 0.0) and not getattr(fix, "course_true", False):
                inbound += magvar
        track = own.track_true_deg or own.hdg_true
        aligned = abs(signed_diff(track, inbound)) < 70.0
        stage = self.state.reversal_stage
        if not stage:
            bearing = bearing_deg(own.lat, own.lon, procedure[0], procedure[1])
            passed = abs(signed_diff(bearing, track)) > 105.0 and dist < 2.0
            if dist < 0.35 or passed:
                if aligned:
                    self.state.reversal_stage = "done"
                    return direct
                self.state.reversal_stage = "outbound"
                self.state.reversal_t = own.t
                return (inbound + 180.0) % 360.0
            return direct
        if stage == "done":
            return None
        outbound = (inbound + 180.0) % 360.0
        elapsed = own.t - self.state.reversal_t
        if stage == "outbound":
            # Route distance is the published leg length where present; otherwise one minute, as a light-aircraft
            # procedure turn/holding course reversal is flown. Clamp improbable database values to a useful pattern.
            speed = max(70.0, own.gs_kt or own.tas_kt or self.perf.approach_kt)
            if getattr(fix, "route_minutes", False) and getattr(fix, "route_distance_m", 0.0) > 0.0:
                duration = clamp(fix.route_distance_m * 60.0, 35.0, 120.0)
            elif getattr(fix, "route_distance_m", 0.0) > 500.0:
                duration = clamp(fix.route_distance_m / 1852.0 / speed * 3600.0, 35.0, 120.0)
            else:
                duration = 60.0
            if elapsed < duration and dist < 4.5:
                return outbound
            self.state.reversal_stage = "return"
            self.state.reversal_t = own.t
            stage = "return"
        if stage == "return":
            # Aim at a point two miles down the inbound course rather than the fix itself: steering straight back
            # to the fix approaches the final at a large angle, while this point captures the inbound line first.
            lat = procedure[0] + math.cos(math.radians(inbound)) * 2.0 / 60.0
            lon_scale = 60.0 * max(0.2, math.cos(math.radians(procedure[0])))
            lon = procedure[1] + math.sin(math.radians(inbound)) * 2.0 / lon_scale
            capture = bearing_deg(own.lat, own.lon, lat, lon)
            east = ((own.lon - procedure[1] + 540.0) % 360.0 - 180.0) * 60.0 * math.cos(math.radians(procedure[0]))
            north = (own.lat - procedure[0]) * 60.0
            ux, uy = math.sin(math.radians(inbound)), math.cos(math.radians(inbound))
            cross = east * uy - north * ux
            if dist < 3.0 and (abs(cross) < 0.5 or abs(signed_diff(capture, inbound)) < 25.0):
                self.state.reversal_stage = "inbound"
                self.state.reversal_t = own.t
                stage = "inbound"
            else:
                return capture
        if stage == "inbound":
            east = ((own.lon - procedure[1] + 540.0) % 360.0 - 180.0) * 60.0 * math.cos(math.radians(procedure[0]))
            north = (own.lat - procedure[0]) * 60.0
            ux, uy = math.sin(math.radians(inbound)), math.cos(math.radians(inbound))
            cross = east * uy - north * ux
            heading = (inbound + clamp(-cross * 8.0, -30.0, 30.0)) % 360.0
            bearing = bearing_deg(own.lat, own.lon, procedure[0], procedure[1])
            passed = abs(signed_diff(bearing, track)) > 105.0 and dist < 2.0
            if (dist < 0.8 or passed) and abs(signed_diff(track, inbound)) < 70.0:
                self.state.reversal_stage = "done"
            elif dist > 4.5 and elapsed > 30.0:
                self.state.reversal_stage = "outbound"
                self.state.reversal_t = own.t
                return outbound
            return heading
        return direct

    def _procedure_heading(self, ctx: FlightContext, procedure, magvar: float = 0.0) -> float:
        """Steer the active published leg rather than merely pointing at its end fix.

        Procedure transitions and finals can pass beside one another, so progress is monotonic in
        ``_procedure_target``. Within a leg this closes cross-track error onto the previous-fix-to-end-fix course;
        fly-by turn anticipation is deliberately modest because excessive cutting can leave protected airspace.
        """
        own = ctx.own
        direct = bearing_deg(own.lat, own.lon, procedure[0], procedure[1]) if procedure[0] is not None and procedure[1] is not None else own.hdg_true
        fix = procedure[3] if len(procedure) > 3 else None
        if fix is not None and getattr(fix, "leg_type", 0) in (12, 14) and procedure[0] is not None and procedure[1] is not None:
            from types import SimpleNamespace
            from localtc.autofly.holds import timed_hold_heading

            course = float(getattr(fix, "course_deg", 0.0) or 0.0)
            if course and not getattr(fix, "course_true", False):
                course += magvar
            minutes = float(getattr(fix, "route_distance_m", 0.0) or 0.0) if getattr(fix, "route_minutes", False) else 0.0
            hold = SimpleNamespace(lat=procedure[0], lon=procedure[1], inbound_true=course % 360.0,
                                   turn="left" if getattr(fix, "turn_direction", 0) == 1 else "right",
                                   leg_min=minutes or 1.0)
            return timed_hold_heading(self.state, own, hold, own.t)
        reversal = self._procedure_reversal_heading(ctx, procedure, direct, magvar)
        if reversal is not None:
            return reversal
        rf = self._rf_arc_heading(ctx, procedure)
        if rf is not None:
            return rf
        idx = self.state.procedure_index
        fix = procedure[3] if len(procedure) > 3 else None
        if fix is not None and getattr(fix, "leg_type", 0) in (2, 3, 5, 6, 9, 10, 11, 19, 20, 21, 22, 23)                 and getattr(fix, "course_deg", 0.0):
            course = float(fix.course_deg) + (0.0 if getattr(fix, "course_true", False) else magvar)
            return course % 360.0
        if procedure[0] is None or procedure[1] is None or idx <= 0 or idx >= len(self.state.procedure_points):
            return direct
        previous = self.state.procedure_points[idx - 1]
        if fix is not None and getattr(fix, "leg_type", 0) == 4 and getattr(fix, "course_deg", 0.0):
            # CF is a published course to the fix, not necessarily the great-circle line implied by rounded fix positions.
            course = float(fix.course_deg) + (0.0 if getattr(fix, "course_true", False) else magvar)
        else:
            course = bearing_deg(previous[0], previous[1], procedure[0], procedure[1])
        if fix is not None and getattr(fix, "leg_type", 0) == 4 and getattr(fix, "course_deg", 0.0):
            # CF's course line is anchored at the terminating fix. Measuring cross-track from the previous fix
            # instead flies a parallel line whenever the two fixes are not already exactly on the published course.
            east = ((own.lon - procedure[1] + 540.0) % 360.0 - 180.0) * 60.0 * math.cos(math.radians(procedure[0]))
            north = (own.lat - procedure[0]) * 60.0
            ux, uy = math.sin(math.radians(course)), math.cos(math.radians(course))
            along = east * ux + north * uy  # negative before the fix on the published course
            cross = east * uy - north * ux  # positive right of it
            if along > 1.0:
                return direct  # past the fix but not yet sequenced: do not steer backward onto the line
            correction = clamp(-cross * 8.0, -35.0, 35.0)
            return (course + correction) % 360.0
        # Cross-track in nautical miles, positive right of the track between this leg's endpoint fixes.
        leg_len = max(0.1, haversine_nm(previous[0], previous[1], procedure[0], procedure[1]))
        along_prev = haversine_nm(previous[0], previous[1], own.lat, own.lon)
        bearing_prev = bearing_deg(previous[0], previous[1], own.lat, own.lon)
        cross = along_prev * math.sin(math.radians(signed_diff(bearing_prev, course)))
        if along_prev > leg_len + 2.0:
            return direct  # already past the end fix but not yet sequenced: don't steer backward onto the line
        correction = clamp(-cross * 8.0, -35.0, 35.0)
        return (course + correction) % 360.0

    def _final_geometry(self, geo: AirportGeometry, end: RunwayEndGeometry, own) -> tuple[float, float]:
        xy = geo.xy(own.lat, own.lon)
        ux, uy = unit(end.heading_true)
        dx, dy = xy[0] - end.threshold[0], xy[1] - end.threshold[1]
        along = dx * ux + dy * uy  # negative before the threshold, meters
        across = dx * uy - dy * ux  # right of the final, meters
        return along, across

    @staticmethod
    def _circle_clearance(ctx: FlightContext):
        from localtc.atc_core.values import Approach

        a = ctx.engine.state.assignments if ctx.engine is not None else None
        approach = Approach.parse((a.approach or "") if a is not None else "")
        return approach if approach is not None and approach.circling else None

    def _build_circle(self, ctx: FlightContext, geo: AirportGeometry, end: RunwayEndGeometry,
                      approach) -> list[tuple[float, float]]:
        """A protected visual rectangle to the landing runway, as lat/lon vertices.

        Simulator navdata does not carry the charted visual manoeuvring area. This is the generic circling circuit:
        the side ATC restricted (or the side the aircraft is already on), downwind inside the category area, a
        shallow base-to-final intercept, then the landing runway centreline.
        """
        ux, uy = unit(end.heading_true)
        rx, ry = uy, -ux  # right of the landing direction in the local east/north frame
        tx, ty = end.threshold
        own_xy = geo.xy(ctx.own.lat, ctx.own.lon)
        dx, dy = own_xy[0] - tx, own_xy[1] - ty
        across = dx * uy - dy * ux
        side_sign = 1.0 if across >= 0.0 else -1.0
        if approach.circle_pattern == "left":
            side_sign = -1.0
        elif approach.circle_pattern == "right":
            side_sign = 1.0
        bearing = {"north": 0.0, "east": 90.0, "south": 180.0, "west": 270.0}.get(approach.circle_side)
        if bearing is not None:
            side_sign = 1.0 if math.sin(math.radians(bearing - end.heading_true)) > 0.0 else -1.0
        from localtc.atc_core.airport.approaches import CIRCLING_RADIUS_NM

        vat = self.perf.touchdown_kt or self.perf.approach_kt
        cat = "A" if vat <= 90.0 else "B" if vat <= 120.0 else "C" if vat <= 140.0 else "D"
        radius_nm = CIRCLING_RADIUS_NM[cat]
        offset_m = min(1.0 * 1852.0, radius_nm * 0.7 * 1852.0)
        base_out_m = min(3.0 * 1852.0, max(2.2 * 1852.0, (radius_nm + 0.9) * 1852.0))
        downwind_m = min(2.5 * 1852.0, max(1.0 * 1852.0, (radius_nm - 0.2) * 1852.0))

        def point(along_m: float, side_m: float) -> tuple[float, float]:
            # Positive along is beyond the threshold in the landing direction; negative is out on final.
            xy = (tx + ux * along_m + rx * side_m, ty + uy * along_m + ry * side_m)
            return geo.frame.to_latlon(*xy)

        return [point(downwind_m, side_sign * offset_m),
                point(-base_out_m - 2.0 * 1852.0, side_sign * offset_m * 0.5),
                point(-base_out_m, 0.0),
                point(0.0, 0.0)]

    def _circle_target(self, ctx: FlightContext, t: float) -> tuple[float, float] | None:
        """The active circling vertex; sequence it when reached, passed abeam, or clearly inside the turn circle."""
        path = self.state.circle_points
        if not path:
            return None
        idx = min(self.state.circle_index, len(path) - 1)
        target = path[idx]
        dist = haversine_nm(ctx.own.lat, ctx.own.lon, *target)
        if idx != getattr(self, "_last_circle_index", None):
            self._last_circle_index = idx
            self.state.circle_segment_t = t
        elapsed = t - self.state.circle_segment_t
        if elapsed > 12.0 and dist < 0.45:
            idx += 1
        elif elapsed > 12.0 and dist < 1.4:
            bearing = bearing_deg(ctx.own.lat, ctx.own.lon, *target)
            if abs(signed_diff(bearing, ctx.own.track_true_deg or ctx.own.hdg_true)) > 100.0:
                idx += 1
        elif elapsed > 110.0:
            idx += 1
        if idx != self.state.circle_index:
            self.state.circle_index = min(idx, len(path) - 1)
            self.state.circle_segment_t = t
        return path[self.state.circle_index]

    def _approach_minima(self, ctx: FlightContext) -> tuple[float, float]:
        """Height above touchdown and required visibility for the cleared approach, as ATC's own minima tables define them."""
        from localtc.atc_core.airport.approaches import CIRCLING, MINIMA
        from localtc.atc_core.values import Approach

        a = self._assignments(ctx)
        display = (a.approach or "") if a is not None else ""
        approach = Approach.parse(display)
        if approach is None or approach.kind == "VISUAL":
            return 0.0, 0.0
        if approach.circling:
            vat = self.perf.touchdown_kt or self.perf.approach_kt
            cat = "A" if vat <= 90.0 else "B" if vat <= 120.0 else "C" if vat <= 140.0 else "D"
            minima = CIRCLING[cat]
        else:
            key = (approach.minima or approach.kind).upper()
            minima = MINIMA.get(key) or MINIMA.get(approach.kind.upper()) or MINIMA["ILS"]
        return float(minima.height_ft), float(minima.visibility_sm)

    @staticmethod
    def _approach_has_glidepath(ctx: FlightContext) -> bool:
        from localtc.atc_core.values import Approach

        a = ctx.engine.state.assignments if ctx.engine is not None else None
        approach = Approach.parse((a.approach or "") if a is not None else "")
        if approach is None:
            return True
        key = (approach.minima or approach.kind).upper()
        return key in ("ILS", "RNP", "LPV", "LNAV/VNAV")

    @staticmethod
    def _runway_environment_visible(ctx: FlightContext, visibility_sm: float) -> bool:
        """Whether the aircraft's own weather sample can plausibly be visual reference at minima.

        There is no machine-readable "runway in sight". In cloud at the decision point is never it; visibility is
        measured at the aircraft and unknown visibility is treated as adequate, as the rest of LocalTC's weather logic does.
        """
        own = ctx.own
        if own.in_cloud:
            return False
        if visibility_sm and own.visibility_m is not None and own.visibility_m / 1609.344 < visibility_sm:
            return False
        return True

    async def _ils_navaid(self, ctx: FlightContext, end: RunwayEndGeometry, t: float) -> object | None:
        """The runway's localizer facility, fetched from navdata and tuned on NAV1 once.

        Geometric final guidance remains the fallback. The autopilot's own APR/LOC modes are used only when the
        radio readback proves NAV1 is on this runway's facility; otherwise a stale frequency's needles would be
        more dangerous than no needles at all.
        """
        if not end.ils_ident:
            return None
        a = self._assignments(ctx)
        display = (a.approach or "") if a is not None else ""
        if display and not any(word in display.upper() for word in ("ILS", "LOC", "LDA", "SDF")):
            return None
        key = (end.ils_ident.upper(), end.ident.upper())
        navaids = ctx.navaids or {}
        nav = navaids.get(key) or navaids.get((end.ils_ident.upper(), ""))
        if nav is not None and nav.freq_mhz:
            tuned = float(getattr(ctx.systems, "nav1_mhz", 0.0) or 0.0) if ctx.systems is not None else 0.0
            if abs(tuned - nav.freq_mhz) > 0.005 and t - self.state.nav_tune_t >= 10.0:
                await self.director.nav1(nav.freq_mhz)
                self.state.nav_tune_t = t
                self.state.nav_tuned = key[0] + key[1]
            return nav
        if t - self.state.navaid_requested.get(key, -1e9) >= 10.0:
            self.state.navaid_requested[key] = t
            from localtc.sim_api.commands import RequestNavaid

            flight = self._flight(ctx)
            await self.director.send_command(RequestNavaid(ident=end.ils_ident.upper(), region=end.ils_region,
                                                           kind="vor", runway=end.ident,
                                                           airport=(flight.destination or "") if flight is not None else ""))
        return None

    @staticmethod
    def _ils_ready(ctx: FlightContext, nav: object | None) -> tuple[bool, bool]:
        """(localizer, glideslope) trustworthy on the tuned station."""
        if nav is None or ctx.systems is None or not nav.freq_mhz:
            return False, False
        tuned = float(getattr(ctx.systems, "nav1_mhz", 0.0) or 0.0)
        if not tuned or abs(tuned - nav.freq_mhz) > 0.005:
            return False, False
        loc = bool(ctx.systems.loc_received)
        gs = bool(ctx.systems.gs_received)
        return loc, gs

    async def _approach(self, ctx: FlightContext, t: float, dt: float) -> None:
        own = ctx.own
        flight = self._flight(ctx)
        geo = self._geometry(ctx, flight.destination if flight is not None else None)
        end = self._approach_runway(ctx)
        if geo is None or end is None:
            self.state.detail = "waiting for destination runway data"
            return
        circle = self._circle_clearance(ctx)
        land_end = end
        if circle is not None and circle.runway:
            land_end = geo.end(circle.runway) or end
        in_visual_circle = circle is not None and (self.state.circle_active or self.state.circle_done)
        # Before the visual manoeuvre the aeroplane is still on the instrument approach's own final; inside or after
        # it, the landing runway owns the centreline. Those are different runways on a circle-to-land clearance.
        guidance_end = land_end if in_visual_circle else end
        along, across = self._final_geometry(geo, guidance_end, own)
        dist_m = max(100.0, -along)
        runway_elev0 = end.runway.runway.elev_ft or geo.airport.elev_ft
        circle_minima_h, _circle_minima_vis = self._approach_minima(ctx)
        if circle is not None and not self.state.circle_active and not self.state.circle_done:
            height0 = own.alt_indicated_ft - runway_elev0
            near_circle = dist_m < 3.0 * 1852.0 and height0 <= circle_minima_h + 100.0
            if (near_circle or dist_m < 1.5 * 1852.0) and t - self.state.go_around_started_t >= 180.0:
                self.state.circle_active = True
                self.state.circle_points = self._build_circle(ctx, geo, land_end, circle)
                self.state.circle_index = 0
                # The rectangle is charted in the landing runway's frame, but the aeroplane reaches the manoeuvre
                # where it reaches it. Join at the latest vertex still broadly ahead rather than flying back to
                # vertex zero and making a fifteen-mile rectangle out of a visual circle.
                track0 = own.track_true_deg or own.hdg_true
                best = 0
                for i in range(1, max(1, len(self.state.circle_points) - 1)):
                    bearing = bearing_deg(own.lat, own.lon, *self.state.circle_points[i])
                    if abs(signed_diff(bearing, track0)) <= 120.0:
                        best = i
                self.state.circle_index = max(0, best - 1)
                self.state.circle_segment_t = t
        navaid = None if in_visual_circle else await self._ils_navaid(ctx, guidance_end, t)
        loc_live, gs_live = self._ils_ready(ctx, navaid)
        a0 = self._assignments(ctx)
        approach_name = ((a0.approach or "") if a0 is not None else "").upper()
        back_course = "BC" in approach_name or "BACK" in approach_name
        localizer_approach = not back_course and (any(word in approach_name for word in ("ILS", "LOC", "LDA", "SDF"))
                                                  or not approach_name)
        precision_ils = "ILS" in approach_name or (navaid is not None and getattr(navaid, "kind", "") == "ils")
        coupled_ils = precision_ils and loc_live and gs_live and localizer_approach
        coupled_loc = (not coupled_ils) and loc_live and localizer_approach
        # Join a 7 nm final. A published transition/final in navdata is flown first; outside it, fly to the
        # intercept; inside it, track the centreline.
        intercept_m = 7.0 * 1852.0
        procedure = None if in_visual_circle else self._procedure_target(ctx, guidance_end)
        circle_target = self._circle_target(ctx, t) if self.state.circle_active else None
        if circle_target is not None:
            land_along0, land_across0 = self._final_geometry(geo, land_end, own)
            on_circle_final = self.state.circle_index >= len(self.state.circle_points) - 1
            if on_circle_final:
                # The last leg is the runway centreline, not pursuit of a point at/near the threshold that sits inside
                # the turn circle. Correct displacement continuously and let the final gate take over when aligned.
                correction = math.degrees(math.atan2(-land_across0, 750.0))
                heading = (land_end.heading_true + clamp(correction, -30.0, 30.0)) % 360.0
            else:
                heading = bearing_deg(own.lat, own.lon, *circle_target)
            self.state.detail = "circling to land"
            # Once the base-to-final vertex is reached and the landing final is genuinely joined, the normal
            # centreline/path controller sees the landing runway home. Merely crossing the line while turning is not final.
            land_along, land_across = self._final_geometry(geo, land_end, own)
            if (self.state.circle_index >= len(self.state.circle_points) - 1 and land_along < -500.0
                    and abs(land_across) < 1500.0
                    and abs(signed_diff(land_end.heading_true, own.track_true_deg or own.hdg_true)) < 45.0
                    and abs(own.bank_deg) < 15.0):
                self.state.circle_active = False
                self.state.circle_done = True
                self.state.circle_points = []
        elif procedure is not None and (along < -intercept_m * 0.75 or abs(across) > 1500.0):
            heading = self._procedure_heading(ctx, procedure, float(getattr(geo.airport, "magvar", 0.0) or 0.0))
            self.state.detail = f"flying the procedure to {procedure[2]}"
        elif along < -intercept_m * 1.15 or abs(across) > 5000.0:
            ux, uy = unit(guidance_end.heading_true)
            point = (guidance_end.threshold[0] - ux * intercept_m, guidance_end.threshold[1] - uy * intercept_m)
            lat, lon = geo.frame.to_latlon(*point)
            heading = bearing_deg(own.lat, own.lon, lat, lon)
        else:
            correction = math.degrees(math.atan2(-across, dist_m))
            heading = (guidance_end.heading_true + clamp(correction, -35.0, 35.0)) % 360.0
        if own.gs_kt > 40.0 and own.track_true_deg:
            drift = clamp(signed_diff(heading, own.track_true_deg) * 0.65, -20.0, 20.0)
            heading = (own.hdg_true + drift) % 360.0
        runway_elev = guidance_end.runway.runway.elev_ft or geo.airport.elev_ft
        early_minima_h, early_minima_vis = self._approach_minima(ctx)
        glide_deg = next((float(p[3].vertical_angle_deg) for p in reversed(self.state.procedure_points)
                          if len(p) > 3 and getattr(p[3], "vertical_angle_deg", 0.0) > 0.5), 3.0)
        path_alt = runway_elev + dist_m / 1852.0 * 6076.12 * math.tan(math.radians(glide_deg)) + 50.0
        a = self._assignments(ctx)
        cleared_alt = float(a.altitude_ft or 0) if a is not None else 0.0
        altitude = max(path_alt, cleared_alt) if cleared_alt and along < -intercept_m else path_alt
        loc_dev = abs(ctx.systems.loc_deviation) if ctx.systems is not None else 127
        track = own.track_true_deg or own.hdg_true
        established = (loc_live and loc_dev <= 45) or (loc_live and abs(across) < 1500.0
                                                          and abs(signed_diff(guidance_end.heading_true, track)) < 35.0)
        vectored = a is not None and a.heading is not None
        if vectored and localizer_approach and not established and along < -1.0:
            # On a vectored ILS the cleared altitude is kept until the localizer is actually established; only then
            # does the glideslope/path become the vertical reference. This is the difference between an ILS intercept
            # and simply descending on a computed line whenever final is ahead.
            if not self.state.intercept_altitude_ft:
                self.state.intercept_altitude_ft = max(cleared_alt, own.alt_indicated_ft)
            altitude = max(altitude, self.state.intercept_altitude_ft)
        if self.state.circle_active:
            # The rectangle is visual manoeuvring at its MDA. Once the final vertex has been sequenced the runway
            # is in sight and the descent resumes on the ordinary path; holding the MDA then crosses the threshold high.
            if self.state.circle_index < len(self.state.circle_points) - 1:
                # The manoeuvring legs are flown at the circling MDA, not on the straight-in three-degree line.
                # Taking max() here climbed the aeroplane away from the visual pattern merely because a runway-
                # projected path several miles out mathematically sat above the MDA.
                altitude = runway_elev0 + circle_minima_h
        elif (early_minima_h and not self._approach_has_glidepath(ctx) and dist_m < 4.0 * 1852.0
              and not self._runway_environment_visible(ctx, early_minima_vis)):
            # A non-precision MDA is a floor until the runway environment is actually in sight. The missed-approach
            # decision below still goes around at it; this prevents the computed three-degree line from dipping
            # underneath the MDA in the mile before that decision.
            altitude = max(altitude, runway_elev + early_minima_h)
        if procedure is not None and len(procedure) > 3:
            fix = procedure[3]
            fix_dist_m = haversine_nm(own.lat, own.lon, procedure[0], procedure[1]) * 1852.0
            if getattr(fix, "altitude", "") and getattr(fix, "alt1_ft", 0):
                kind = fix.altitude
                # Constraints belong at their fix, not twenty miles before it. Project a three-degree line back
                # from the fix constraint: far out the aircraft may continue descending, and at the fix the floor/
                # ceiling tightens exactly to the published value. This keeps stepdowns continuous instead of the
                # old level-off-then-dive shape.
                slope_ft = fix_dist_m / 1852.0 * 318.0
                floor_at_fix = float(fix.alt1_ft)
                ceiling_at_fix = 0.0
                if kind in ("at", "at_or_above"):
                    floor_at_fix = float(fix.alt1_ft)
                elif kind == "between":
                    floor_at_fix = float(fix.alt2_ft or fix.alt1_ft)
                    ceiling_at_fix = float(fix.alt1_ft)
                elif kind == "at_or_below":
                    ceiling_at_fix = float(fix.alt1_ft)
                if kind == "at":
                    constrained = float(fix.alt1_ft) + slope_ft
                    altitude = max(altitude, constrained - 100.0)
                    altitude = min(altitude, constrained + 100.0)
                else:
                    if floor_at_fix and kind in ("at_or_above", "between"):
                        altitude = max(altitude, floor_at_fix + slope_ft)
                    if ceiling_at_fix:
                        altitude = min(altitude, ceiling_at_fix + slope_ft + 100.0)
        vapp = self._vapp(ctx)
        speed = vapp + (15.0 if dist_m > 5.0 * 1852.0 else 5.0)
        if procedure is not None and len(procedure) > 3 and getattr(procedure[3], "speed_kt", 0):
            speed = min(speed, float(procedure[3].speed_kt))
        if dist_m < 10 * 1852.0 and self.perf.flap_max_kt:
            # The aircraft's published flap-extension ceiling is a hard limit, not a target to notice after the fact.
            speed = max(vapp, min(speed, self.perf.flap_max_kt - 5.0))
        if ctx.use_autopilot and not self.state.manual_flight:
            if coupled_ils:
                # True ILS execution: the tuned localizer/glideslope owns lateral and vertical guidance. Speed is
                # still ours; rewriting heading or vertical speed here would fight the mode the needles are flying.
                await self.director.approach_mode()
                self.state.detail = "coupled to the ILS"
            elif coupled_loc:
                # A localizer/LDA/SDF has no safe vertical needle: LOC/NAV laterally, the computed path vertically.
                await self.director.nav_mode()
                self.state.detail = "coupled to the localizer"
            else:
                await self.director.heading(heading)
            await self.director.speed(speed)
            if not coupled_ils:
                await self.director.altitude(max(runway_elev + 400.0, altitude))
                want_vs = clamp((altitude - own.alt_indicated_ft) * 4.0, -1300.0, 500.0)
                await self.director.vertical_speed(want_vs)
            if ctx.systems is not None and not ctx.systems.athr_armed:
                lever = self.throttle_pid.update(speed - own.ias_kt, dt, measurement=own.ias_kt)
                await self.director.throttle(lever)
            if t - self.state.ap_tried_t > 2.5 and ctx.systems is not None and not ctx.systems.ap_master:
                self.state.manual_flight = True
                self.throttle_pid.reset(0.35)
        else:
            await self._manual_enroute(ctx, t, dt, altitude, speed, heading, allow_low=True)

        # Configure by distance and speed, in the order a crew does. A package-published flap ceiling is not crossed
        # for the schedule: the speed target above comes down first, then the surfaces move. In a circle the schedule
        # is the visual pattern's, not the instrument final's: approach flap and gear in the rectangle, landing drag
        # only once the final is being joined.
        flaps_allowed = not self.perf.flap_max_kt or own.ias_kt <= self.perf.flap_max_kt
        gear_allowed = not self.perf.gear_max_kt or own.ias_kt <= self.perf.gear_max_kt
        if self.state.circle_active:
            if self.state.configured in ("", "initial") and flaps_allowed:
                await self.director.flaps(0.35)
                self.state.configured = "circle_initial"
            gear_down = ctx.systems is not None and (ctx.systems.gear_pct >= 99.0 or 0.99 <= ctx.systems.gear_pct <= 1.01)
            if self.state.configured in ("circle_initial", "gear") and gear_allowed and not gear_down:
                await self.director.gear(True)
            land_dist_m = haversine_nm(own.lat, own.lon, *geo.frame.to_latlon(*land_end.threshold)) * 1852.0
            final_stage = (self.state.circle_index >= len(self.state.circle_points) - 1 or
                           (self.state.circle_index >= len(self.state.circle_points) - 2 and land_dist_m < 3.0 * 1852.0))
            if final_stage and self.state.configured != "landing" and flaps_allowed:
                await self.director.flaps(self.perf.landing_flaps or 1.0)
                if gear_allowed and not gear_down:
                    await self.director.gear(True)
                await self.director.spoilers_armed(True)
                await self.director.autobrake(2)
                await self.director.landing_lights(True)
                self.state.configured = "landing"
        else:
            if dist_m < 10 * 1852.0 and self.state.configured == "" and flaps_allowed:
                await self.director.flaps(0.35)
                self.state.configured = "initial"
            if dist_m < 7 * 1852.0 and self.state.configured in ("", "initial") and flaps_allowed:
                await self.director.flaps(0.65)
                if gear_allowed:
                    await self.director.gear(True)
                self.state.configured = "gear"
            if dist_m < 5 * 1852.0 and self.state.configured in ("", "initial", "gear") and flaps_allowed:
                await self.director.flaps(self.perf.landing_flaps or 1.0)
                gear_down = ctx.systems is not None and (ctx.systems.gear_pct >= 99.0 or 0.99 <= ctx.systems.gear_pct <= 1.01)
                if gear_allowed and not gear_down:
                    await self.director.gear(True)
                await self.director.spoilers_armed(True)
                await self.director.autobrake(2)
                await self.director.landing_lights(True)
                self.state.configured = "landing"

        minima_h, minima_vis = self._approach_minima(ctx)
        height_above_runway = own.alt_indicated_ft - runway_elev
        at_minima = minima_h and dist_m < 2.8 * 1852.0 and height_above_runway <= minima_h + 25.0
        no_visual = at_minima and (not self._runway_environment_visible(ctx, minima_vis) or self._weather_below_minima(ctx))
        unstable = self._unstable_approach(own, across, path_alt, vapp)
        runway_traffic = self._runway_traffic(ctx, geo, end) if dist_m < 2.5 * 1852.0 and own.alt_agl_ft < 800.0 else None
        no_clearance = dist_m < 3.0 * 1852.0 and not clearance_ok(ctx.engine, "landing")
        terrain = self._terrain_closing_fast(ctx, t, dist_m)
        before_landing_ready = checklist_ready(self, ctx, "before_landing", t)
        checklist_low = (0.0 < own.alt_agl_ft < 300.0 and not before_landing_ready
                         and not self.state.circle_active and not self.state.circle_done)
        if unstable or no_clearance or runway_traffic is not None or no_visual or terrain or checklist_low:
            self.state.go_arounds += 1
            if no_visual:
                self.state.weather_go_arounds += 1
            if callable(ctx.want):
                ctx.want("go_around", t)
            self._transition(AutonomousPhase.GO_AROUND, t,
                             "runway occupied" if runway_traffic is not None
                             else "no landing clearance" if no_clearance
                             else "before-landing checklist incomplete" if checklist_low
                             else "no visual reference at minima" if no_visual
                             else "terrain closing faster than the descent" if terrain else "approach not stable")
            return
        if not before_landing_ready and own.alt_agl_ft < 500.0:
            self.state.detail = "running the before-landing checklist"
        if (before_landing_ready
                and (own.alt_agl_ft < 80.0 or (ctx.systems is not None and 0.0 < ctx.systems.radio_height_ft < 70.0))):
            self._transition(AutonomousPhase.LANDING, t, "flare")

    def _unstable_approach(self, own, across_m: float, path_alt_ft: float, vapp_kt: float) -> bool:
        """The stabilized-approach gate below a thousand feet: position, energy, sink and bank together."""
        if own.alt_agl_ft >= 1000.0:
            return False
        sink_limit = 1000.0 if self.perf.rotate_kt < 130.0 else 1200.0
        bank_limit = 15.0 if own.alt_agl_ft < 500.0 else 25.0
        lateral_limit = 150.0 if own.alt_agl_ft < 500.0 else 260.0
        path_limit = 150.0 if own.alt_agl_ft < 500.0 else 350.0
        speed_limit = 15.0 if own.alt_agl_ft < 500.0 else 25.0
        return (abs(across_m) > lateral_limit or abs(own.alt_indicated_ft - path_alt_ft) > path_limit
                or own.ias_kt > vapp_kt + speed_limit or own.vs_fpm < -sink_limit or abs(own.bank_deg) > bank_limit)

    def _terrain_closing_fast(self, ctx: FlightContext, t: float, dist_m: float) -> bool:
        """Rising terrain on a non-visual final: ground closure persistently faster than the aircraft's descent."""
        own = ctx.own
        visual = self.state.circle_active or self.state.circle_done
        if visual or own.on_ground or own.alt_agl_ft <= 0.0 or own.alt_agl_ft >= 1000.0 or dist_m > 5.0 * 1852.0:
            self.state.terrain_close_since = -1e9
            self.state.terrain_agl_t = -1e9
            return False
        previous_t = self.state.terrain_agl_t
        previous_agl = self.state.terrain_agl_ft
        self.state.terrain_agl_t = t
        self.state.terrain_agl_ft = own.alt_agl_ft
        if previous_t < -1e8:
            return False
        dt = t - previous_t
        if not 0.3 <= dt <= 5.0 or own.alt_agl_ft > previous_agl:
            self.state.terrain_close_since = -1e9
            return False
        closure_fpm = (previous_agl - own.alt_agl_ft) / dt * 60.0
        descent_fpm = max(0.0, -own.vs_fpm)
        if closure_fpm - descent_fpm > 350.0:
            if self.state.terrain_close_since < -1e8:
                self.state.terrain_close_since = t
            return t - self.state.terrain_close_since >= 2.0
        self.state.terrain_close_since = -1e9
        return False

    async def _go_around(self, ctx: FlightContext, t: float, dt: float) -> None:
        own = ctx.own
        end = self.state.approach_end or self.state.runway_end
        heading = end.heading_true if end is not None else own.hdg_true
        await self.director.autopilot(False)
        self.state.manual_flight = True
        await self.director.throttle(1.0)
        await self.director.flaps(0.35)
        if own.vs_fpm > 200.0:
            await self.director.gear(False)
        if self.state.weather_go_arounds >= 2 and not self.state.weather_divert_sent and own.vs_fpm > 100.0:
            self.state.weather_divert_sent = True
            if callable(ctx.want):
                ctx.want("divert", t)
            self.state.detail = "weather below minima: requesting a diversion"
        a = self._assignments(ctx)
        missed: list = []
        if end is not None:
            key = "|".join(((a.approach or "") if a is not None else "", end.ident, "missed"))
            if key != self.state.procedure_key:
                self.state.procedure_key = key
                self.state.procedure_points = self._select_missed(ctx, end)
                self.state.procedure_index = 0
                self.state.procedure_leg_t = -1e9
                self.state.procedure_leg_start = None
                self.state.reversal_stage = ""
                self.state.reversal_t = 0.0
            missed = self.state.procedure_points
        if not self.state.missed_altitude_ft or t - self.state.phase_t < 1.0:
            runway_elev = end.runway.runway.elev_ft if end is not None else own.alt_msl_ft - own.alt_agl_ft
            published = max((float(getattr(point[3], "alt1_ft", 0.0) or 0.0) for point in missed if len(point) > 3), default=0.0)
            self.state.missed_altitude_ft = max(published, own.alt_indicated_ft + 800.0, runway_elev + 2500.0)
        altitude = float(a.altitude_ft or self.state.missed_altitude_ft) if a is not None else self.state.missed_altitude_ft
        target = None
        before_map = False
        if a is not None and a.heading is not None:
            heading = float(a.heading)  # radar vectors after the miss supersede the published track
        elif end is not None and missed:
            flight = self._flight(ctx)
            geo = self._geometry(ctx, flight.destination if flight is not None else None)
            if geo is not None and not self.state.circle_active:
                along, across = end_along_across(end, geo.xy(own.lat, own.lon))
                # AIM 5-4-21: a missed started before the MAP continues the instrument final to that point while
                # climbing; the charted missed-approach turn is not made early merely because 400 ft has passed.
                before_map = along < -end.runway.half_length + 100.0
                if before_map:
                    heading = (end.heading_true - clamp(across * 0.02, -20.0, 20.0)) % 360.0
                    self.state.detail = "continuing to the missed-approach point"
            if own.alt_agl_ft >= 400.0 and not before_map:
                target = self._procedure_target(ctx, end, missed=True)
                if target is not None:
                    magvar = float(getattr(getattr(geo, "airport", None), "magvar", 0.0) or 0.0) if geo is not None else 0.0
                    heading = self._procedure_heading(ctx, target, magvar)
                    self.state.detail = f"flying the published missed approach to {target[2]}"
            elif missed and not before_map:
                self.state.detail = "climbing runway heading on the published missed approach"
        elif missed:
            self.state.detail = "climbing runway heading on the published missed approach"
        await self._manual_enroute(ctx, t, dt, altitude,
                                   self.perf.goaround_kt or self.perf.climb_kt, heading)
        published_done = bool(missed) and own.alt_agl_ft >= 400.0 and not before_map and target is None
        vectored = a is not None and a.heading is not None
        if own.alt_agl_ft > 1200.0 and t - self.state.phase_t > 20.0 and (not missed or published_done or vectored):
            self.state.configured = ""
            self.state.missed_altitude_ft = 0.0
            self.state.circle_active = False
            self.state.circle_done = False
            self.state.circle_points = []
            self.state.circle_index = 0
            self.state.intercept_altitude_ft = 0.0
            self._transition(AutonomousPhase.DESCENT, t, "going around for another approach")

    async def _landing(self, ctx: FlightContext, t: float, dt: float) -> None:
        own = ctx.own
        end = self.state.approach_end or self.state.runway_end
        if end is None:
            self._transition(AutonomousPhase.ERROR, t, "no landing runway")
            return
        if not own.on_ground:
            if not checklist_ready(self, ctx, "before_landing", t):
                if callable(ctx.want):
                    ctx.want("go_around", t)
                self._transition(AutonomousPhase.GO_AROUND, t, "before-landing checklist incomplete")
                return
            await self.director.autopilot(False)
            self.state.manual_flight = True
            await self.director.throttle(0.0)
            want_sink = -150.0
            pull = self.flare_pid.update(want_sink - own.vs_fpm, dt, measurement=own.vs_fpm)
            await self.director.elevator(clamp(pull, 0.0, 0.45), t)
            hdg_err = signed_diff(end.heading_true, own.hdg_true)
            await self.director.aileron(clamp((clamp(hdg_err, -12.0, 12.0) - own.bank_deg) * 0.03, -0.25, 0.25), t)
            await self.director.rudder(clamp(hdg_err / 60.0, -0.25, 0.25), t)
            return
        await self.director.elevator(0.0, t)
        await self.director.spoilers(True)
        if ctx.systems is not None and ctx.systems.jet and own.ias_kt > 55.0 and not self.state.reversed:
            if ctx.systems.reverser_pct < 10.0:
                await self.director.toggle_reversers()
            self.state.reversed = True
        if self.state.reversed and own.ias_kt < 50.0 and ctx.systems is not None and ctx.systems.reverser_pct > 10.0:
            await self.director.toggle_reversers()
            self.state.reversed = False
        brake = 0.85 if own.gs_kt > 35.0 else 0.35 if own.gs_kt > 12.0 else 0.0
        await self.director.brakes(brake)
        geo = self._geometry(ctx, (self._flight(ctx).destination if self._flight(ctx) is not None else None))
        across = end_along_across(end, geo.xy(own.lat, own.lon))[1] if geo is not None else 0.0
        err = signed_diff(end.heading_true, own.hdg_true) - clamp(across * 0.4, -10.0, 10.0)
        await self.director.rudder(clamp(err / 35.0, -0.6, 0.6), t)
        await self.director.steering(clamp(err / 45.0, -0.5, 0.5), t)
        if own.gs_kt < 18.0:
            self._transition(AutonomousPhase.TAXI_IN, t, "vacating the runway")
            self.state.vacating = True

    def _prepare_taxi_in(self, ctx: FlightContext) -> bool:
        if self.state.taxi_in_points:
            return True
        flight = self._flight(ctx)
        geo = self._geometry(ctx, flight.destination if flight is not None else None)
        if geo is None:
            self.state.detail = "waiting for destination airport data"
            return False
        graph = TaxiGraph(geo)
        a = self._assignments(ctx)
        spot = a.gate_index if a is not None else None
        span = 0.0
        if ctx.engine is not None:
            try:
                span = ctx.engine.wingspan_m()
            except Exception:
                span = 0.0
        route = graph.parking_route(ctx.own.lat, ctx.own.lon, spot=spot, heading=ctx.own.hdg_true, span_m=span)
        if route is None or not (points := self._path_points(graph, route)):
            self.state.detail = "no taxi route to parking"
            return False
        self.state.taxi_in_route = route
        self.state.taxi_in_points = points
        self.state.taxi_in_index = 0
        self.state.detail = f"taxiing to {a.gate or 'parking' if a is not None else 'parking'}"
        return True

    async def _taxi_in(self, ctx: FlightContext, t: float, dt: float) -> None:
        if not self._prepare_taxi_in(ctx):
            await self.director.brakes(0.5)
            return
        # The first points get the aircraft off the runway. Once clear, it waits for the taxi-in clearance like a crew.
        end = self.state.approach_end or self.state.runway_end
        flight = self._flight(ctx)
        geo = self._geometry(ctx, flight.destination if flight is not None else None)
        on_runway = False
        if geo is not None:
            xy = geo.xy(ctx.own.lat, ctx.own.lon)
            on_runway = any(r.contains(xy, 3.0) for r in geo.runways)
        if self.state.vacating and not on_runway:
            self.state.vacating = False
            await self.director.throttle(0.0)
            await self.director.brakes(0.65)
            self.state.detail = "clear of the runway, waiting for taxi clearance"
        if not self.state.vacating and not clearance_ok(ctx.engine, "taxi_in"):
            if on_runway:
                # Never stop on a strip merely because the taxi-in readback is still pending: finish crossing the
                # pavement already occupied, then hold clear of it.
                self.state.detail = "clearing the runway before holding for taxi clearance"
            else:
                await self.director.throttle(0.0)
                await self.director.brakes(0.65)
                self.state.detail = "waiting for the taxi-in clearance"
                return
        await self.director.spoilers(False)
        await self.director.taxi_light(True)
        await self.director.landing_lights(False)
        if crossing := self._uncleared_crossing(ctx, geo):
            await self._hold_short_of_crossing(crossing, t)
            return
        index, done = await self._follow_points(ctx, self.state.taxi_in_points, self.state.taxi_in_index,
                                                self.perf.taxi_kt, dt, final_m=4.0)
        self.state.taxi_in_index = index
        if done:
            await self.director.throttle(0.0)
            await self.director.brakes(0.8)
            await self._ground_brake(ctx, True, t)
            self._transition(AutonomousPhase.PARKED, t, "parked")

    async def _parked(self, ctx: FlightContext, t: float) -> None:
        await self.director.throttle(0.0)
        # On a trapped-pressure aeroplane the toes ARE the holding brake: the "brakes off" would release them.
        if ctx.own is None or not ctx.own.parking_brake_trap:
            await self.director.brakes(0.0)
        if self.state.chocks_off:
            # The chocks taken off for departure go back on at the stand (a never-chocked aeroplane -- and
            # a floatplane, which has no tires to chock -- is left as it was).
            await self.director.send("CHOCKS_ON", force=True)
            self.state.chocks_off = False
        await self._ground_brake(ctx, True, t)
        await self.director.taxi_light(False)
        await self.director.strobe(False)
        await self.director.landing_lights(False)
        if t - self.state.phase_t > 2.0:
            self._transition(AutonomousPhase.SHUTDOWN, t, "shutting down")

    async def _shutdown(self, ctx: FlightContext, t: float) -> None:
        # The shutdown card is authoritative. The controller waits until its cutoff step, then may help that step
        # physically; electrics stay on until the card and anything queued behind it are finished.
        if not shutdown_cutoff_allowed(self, ctx, t):
            self.state.detail = "running the shutdown checklist"
            return
        if not self.state.shutdown_sent:
            await self.director.engine_shutdown()
            self.state.shutdown_sent = True
            self.state.shutdown_cutoff_t = t
        if ctx.own.engine_running:
            kind = int(getattr(ctx.systems, "engine_type", -1) or -1) if ctx.systems is not None else -1
            if t - self.state.shutdown_cutoff_t > 8.0 and kind in (0, 5):
                # Piston mixture and turboprop condition levers are the physical cutoff when a model's auto-shutdown
                # command only moves the cockpit control without starving the engine.
                await self.director.throttle(0.0)
                await self.director.mixture(0.0)
            if t - self.state.shutdown_cutoff_t > 35.0:
                self._transition(AutonomousPhase.ERROR, t, "the engines did not shut down")
                return
            self.state.detail = "engines shutting down"
            return
        if not checklist_ready(self, ctx, "shutdown", t):
            self.state.detail = "finishing the shutdown checklist"
            return
        unfinished = [status for status in (ctx.checklists or {}).values() if status not in ("completed", "skipped")]
        if unfinished:
            self.state.detail = "waiting for the remaining checklist items"
            return
        engines = int(getattr(ctx.systems, "engine_count", 0) or 1) if ctx.systems is not None else 1
        await self.director.anti_ice(False, engines)
        await self.director.pitot_heat(False)
        await self.director.yaw_damper(False)
        await self.director.avionics(False)
        await self.director.beacon(False)
        await self.director.battery(False)
        self._transition(AutonomousPhase.COMPLETE, t, "flight complete")

    def _local_qnh(self, ctx: FlightContext, icao: str | None) -> float:
        """The airport pressure ATC is using, or the ambient sea-level pressure where no report exists yet."""
        if icao and ctx.engine is not None:
            try:
                found = ctx.engine.weather.altimeter_at(icao)
                if found:
                    return float(found)
            except Exception:  # noqa: BLE001 - weather is advisory; pressure control must not fail with it
                pass
        return float(getattr(ctx.own, "altimeter_setting_inhg", 0.0) or 29.92)

    def _piston_carb_heat_wanted(self, ctx: FlightContext) -> bool:
        """The POH induction-ice case: visible moisture in the broad carb-ice temperature window, or low power."""
        own = ctx.own
        temperature = own.temperature_c
        if temperature is None or not own.engine_running:
            return False
        moisture = bool(own.precip or own.in_cloud or (own.visibility_m is not None and own.visibility_m < 1600.0))
        in_window = -4.0 <= temperature <= 30.0 and moisture
        positions = tuple(getattr(ctx.systems, "engine_throttle_pct", ()) or ()) if ctx.systems is not None else ()
        lever = max(positions) / 100.0 if positions else self.director.last_throttle_position
        low_power = lever < 0.35
        return bool(in_window or low_power)

    async def _manage_icing(self, ctx: FlightContext) -> None:
        """Type-appropriate ice protection: pitot/inlet anti-ice in icing, and carb heat on a piston's own envelope."""
        if self.state.phase in (AutonomousPhase.SHUTDOWN, AutonomousPhase.COMPLETE, AutonomousPhase.ERROR):
            return
        own = ctx.own
        temperature = own.temperature_c
        if temperature is None:
            return
        moisture = bool(own.precip or own.in_cloud or (own.visibility_m is not None and own.visibility_m < 1600.0))
        icing = moisture and -30.0 < temperature <= (10.0 if own.on_ground else 6.0)
        clear = not moisture or temperature >= 12.0 or temperature <= -32.0
        if icing != self.state.icing_on and (icing or clear):
            self.state.icing_on = icing
        engines = int(getattr(ctx.systems, "engine_count", 0) or 1) if ctx.systems is not None else 1
        kind = int(getattr(ctx.systems, "engine_type", -1) or -1) if ctx.systems is not None else -1
        kit = ice_kit_for(ctx.identity, kind if kind >= 0 else None)
        carb = kit.carb_heat and self._piston_carb_heat_wanted(ctx)
        if carb != self.state.carb_heat_on:
            self.state.carb_heat_on = carb
        engine_ice = self.state.icing_on and (kit.engine_inlet or kit.inertial_separator)
        target = engine_ice or carb
        if target != self.state.anti_ice_on:
            self.state.anti_ice_on = target
            await self.director.anti_ice(target, engines, structural=kit.airframe_deice, prop=kit.prop_deice)
        ice = float(getattr(ctx.systems, "ice_pct", 0.0) or 0.0) if ctx.systems is not None else 0.0
        warn_at = 40.0 if kit.known_ice else 25.0
        if ice >= warn_at and not self.state.ice_warned:
            self.state.ice_warned = True
            note = "" if kit.known_ice else " on an aircraft not certified for known icing"
            self.state.detail = f"ice accreting{note}: leave this altitude"
            log.warning("Autonomous ice accreting%s (%.0f%%)", note, ice)
        elif ice < 10.0:
            self.state.ice_warned = False
        if self.state.icing_on and not self.state.pitot_ice_on and kit.pitot:
            self.state.pitot_ice_on = True
            await self.director.pitot_heat(True)
        elif clear and self.state.pitot_ice_on:
            self.state.pitot_ice_on = False
            await self.director.pitot_heat(False)

    def _engines_over_limit(self, systems, identity, *, takeoff: bool) -> list[str]:
        """Published gauges past their red lines, using only values the simulator actually reports."""
        limits = limits_for(identity)
        cooling = cooling_for(identity)
        over: list[str] = []
        kind = int(systems.engine_type if systems.engine_type is not None else -1)
        turbine = kind in (1, 3, 5)
        if turbine:
            itt_ceiling = limits.itt_takeoff_c if takeoff and limits.itt_takeoff_c else limits.itt_max_c
            torque_ceiling = limits.tq_takeoff_nm if takeoff and limits.tq_takeoff_nm else limits.tq_max_nm
            for i, value in enumerate(systems.engine_n1_pct[:4]):
                if limits.ng_max_pct and value > limits.ng_max_pct + 0.5:
                    over.append(f"ng#{i + 1}")
            for i, value in enumerate(systems.engine_itt_c[:4]):
                if itt_ceiling and value > itt_ceiling + 8.0:
                    over.append(f"itt#{i + 1}")
            for i, value in enumerate(systems.engine_torque_nm[:4]):
                if torque_ceiling and value > torque_ceiling + 40.0:
                    over.append(f"torque#{i + 1}")
        rpm_ceiling = float(systems.max_rated_rpm or 0.0) or limits.rpm_max
        for i, value in enumerate(systems.engine_rpm[:4]):
            if rpm_ceiling and value > rpm_ceiling + 30.0:
                over.append(f"rpm#{i + 1}")
        if cooling.cht_max_c:
            for i, value in enumerate(systems.engine_cht_c[:4]):
                if value > cooling.cht_max_c + 5.0:
                    over.append(f"cht#{i + 1}")
        return over

    def _takeoff_rating_active(self, t: float) -> bool:
        return self.state.phase in (AutonomousPhase.TAKEOFF, AutonomousPhase.CLIMB) and t - self.state.takeoff_power_t < 300.0

    def _update_engine_limit_cap(self, ctx: FlightContext, t: float) -> None:
        """The hand's red-line reflex: pull back, keep walking down while the gauge stays out, restore only after clean time."""
        systems = ctx.systems
        if systems is None or not ctx.own.engine_running:
            self.director.throttle_limit = 1.0
            self.state.limit_over_since.clear()
            self.state.engine_limit_detail = ""
            return
        takeoff = self._takeoff_rating_active(t)
        instant = self._engines_over_limit(systems, ctx.identity, takeoff=takeoff)
        active = {(name, takeoff) for name in instant}
        for key in tuple(self.state.limit_over_since):
            if key not in active:
                del self.state.limit_over_since[key]
        over = []
        for name in instant:
            key = (name, takeoff)
            start = self.state.limit_over_since.setdefault(key, t)
            if t - start >= 2.0:
                over.append(name)
        if not over:
            if t - self.state.limit_clean_t >= 10.0:
                self.state.limit_cap = 1.0
            self.director.throttle_limit = self.state.limit_cap
            self.state.engine_limit_detail = ""
            return
        self.state.limit_clean_t = t
        floor = 0.30
        if self.state.phase is AutonomousPhase.CLIMB and ctx.own.ias_kt < self.perf.climb_kt:
            floor = 0.70  # limit protection must not starve climb energy while already slow
        cap = self.state.limit_cap
        if cap >= 1.0:
            cap = 0.85
            self.state.limit_step_t = t
        elif t - self.state.limit_step_t >= 2.0:
            self.state.limit_step_t = t
            cap = max(floor, cap - 0.07)
        self.state.limit_cap = cap
        self.director.throttle_limit = cap
        detail = "engine limit reached (" + ", ".join(over) + "): easing the power off"
        if detail != self.state.engine_limit_detail:
            self.state.engine_limit_detail = detail
            log.warning("Autonomous %s", detail)

    async def _manage_piston_engine(self, ctx: FlightContext) -> None:
        """The red knob and cowl flaps of a normally aspirated piston, by phase and altitude."""
        systems = ctx.systems
        if systems is None or int(systems.engine_type if systems.engine_type is not None else -1) != 0:
            return
        if not ctx.own.engine_running:
            return
        title = (getattr(ctx.identity, "title", "") or "").lower()
        model = (getattr(ctx.identity, "atc_model", "") or "").upper()
        fadec = model in {"DA40", "DA42", "DA62"} or any(word in title for word in ("tdi", "austro", "diesel", "fadec"))
        engines = max(1, int(systems.engine_count or 1))
        # Cowl flaps: open on the ground and in high-power/low-speed flight, closed in cruise/descent. Without a CHT
        # feed the schedule stays conservative; it never uses the flaps as a speed brake.
        cooling = cooling_for(ctx.identity)
        open_now = cooling.cowl_flaps and (ctx.own.on_ground or self.state.phase in (
            AutonomousPhase.TAKEOFF, AutonomousPhase.CLIMB, AutonomousPhase.GO_AROUND) or (
            self.director.last_throttle_position >= 0.65 and ctx.own.ias_kt < 120.0))
        if cooling.cowl_flaps and cooling.cht_max_c and systems.engine_cht_c:
            hottest = max(systems.engine_cht_c[:engines])
            if hottest >= cooling.cht_max_c - 15.0:
                open_now = True
            elif open_now and hottest < cooling.cht_max_c - 35.0 and self.state.phase not in (
                    AutonomousPhase.TAKEOFF, AutonomousPhase.CLIMB, AutonomousPhase.GO_AROUND) and not ctx.own.on_ground:
                open_now = False
        cowl = 1.0 if open_now else 0.0
        if cooling.cowl_flaps and abs(cowl - self.state.cowl_open) > 0.05:
            self.state.cowl_open = cowl
            await self.director.cowl_flaps(cowl, engines)
        if fadec:
            return
        if self.state.phase in (AutonomousPhase.CLIMB, AutonomousPhase.CRUISE):
            pressure_alt = float(ctx.own.alt_indicated_ft or ctx.own.alt_msl_ft or 0.0)
            if pressure_alt >= 3000.0:
                setting = max(0.65, 1.0 - min(0.35, (pressure_alt - 3000.0) / 7000.0 * 0.35))
                if abs(setting - self.state.mixture_setting) >= 0.01:
                    self.state.mixture_setting = setting
                    self.state.mixture_leaned = True
                    await self.director.mixture(setting)
                return
        if self.state.mixture_setting != 1.0 or self.state.mixture_leaned:
            self.state.mixture_setting = 1.0
            self.state.mixture_leaned = False
            await self.director.mixture(1.0)


    async def _manage_turboprop_condition(self, ctx: FlightContext) -> None:
        """The third lever a turboprop carries: at least low idle on the ground, high idle for flight.

        Only the floor is enforced. A pilot's higher selection is never pulled back down: high idle may deliberately
        be kept through taxi or ground-fine operation, while a lever left below the phase's detent is a real hazard.
        """
        systems = ctx.systems
        if systems is None or int(systems.engine_type if systems.engine_type is not None else -1) != 5:
            return
        if not ctx.own.engine_running:
            return
        flying = (not ctx.own.on_ground) or self.state.phase in (
            AutonomousPhase.LINE_UP, AutonomousPhase.TAKEOFF, AutonomousPhase.GO_AROUND)
        floor = 0.90 if flying else 0.35
        count = max(1, int(systems.engine_count or 1))
        ratios = tuple(systems.engine_condition_ratio or ())
        if ratios and min((ratios[i] for i in range(min(count, len(ratios)))), default=1.0) >= floor:
            return
        want = 1.0 if flying else 0.5
        for engine in range(1, count + 1):
            current = ratios[engine - 1] if engine - 1 < len(ratios) else 0.0
            if current < floor:
                await self.director.condition_engine(engine, want)


    async def _manage_fuel_transfer(self, ctx: FlightContext, t: float) -> None:
        """X-Plane feeder-tank transfer pumps in automatic while fuel is aboard.

        Aircraft such as the King Air draw from small feed tanks refilled by the mains. X-Plane models that plumbing
        explicitly; with the transfer switches off a start can flame out with nearly full mains. The slashed dataref
        writes are ignored by MSFS and are X-Plane's documented automatic mode (0 off, 1 auto, 2 override).
        """
        if not ctx.own.engine_running or not (ctx.own.fuel_lb or 0.0) or t - self.state.fuel_transfer_t < 20.0:
            return
        self.state.fuel_transfer_t = t
        await self.director.write("sim/cockpit2/fuel/transfer_pump_left", 1.0, force=True)
        await self.director.write("sim/cockpit2/fuel/transfer_pump_right", 1.0, force=True)


    async def _manage_fuel_tanks(self, ctx: FlightContext, t: float) -> None:
        """Move a side selector off a wing tank that has run dry, staying inside that tank family's own grammar.

        Only direct side selections are judged here: ALL/BOTH already feed everything, OFF and crossfeed/isolate are
        deliberate plumbing, and centre/auxiliary-only plumbing cannot honestly be judged from the two side gauges.
        """
        systems = ctx.systems
        if systems is None or not ctx.own.engine_running:
            return
        count = max(1, min(4, int(systems.engine_count or 1)))
        selectors = tuple(systems.fuel_selectors or ())
        left = float(systems.fuel_left_gal or 0.0)
        right = float(systems.fuel_right_gal or 0.0)
        if max(left, right) <= 0.0:
            return  # zero/zero is unavailable telemetry on many models, not two dry wings
        mirrors = {"left": "right", "right": "left", "left_main": "right_main", "right_main": "left_main",
                   "left_aux": "right_aux", "right_aux": "left_aux", "left_tip": "right_tip", "right_tip": "left_tip"}
        for engine in range(1, count + 1):
            if engine - 1 >= len(selectors):
                continue
            selected = selectors[engine - 1]
            if selected not in mirrors or t - self.state.fuel_selector_switch_t.get(engine, -1e9) < 20.0:
                continue
            left_side = selected.startswith("left")
            this, other = (left, right) if left_side else (right, left)
            if other <= 2.0 or not (this < 1.0 or this < other * 0.25):
                continue
            want = mirrors[selected]
            self.state.fuel_selector_switch_t[engine] = t
            await self.director.fuel_selector_position(engine, want)
            side = "left" if left_side else "right"
            self.state.detail = f"{side} tank low: selector {engine} to {want.replace('_', ' ')}"
            log.info("Autonomous fuel selector %s to %s (%.1f gal this side, %.1f other)", engine, want, this, other)

    async def _manage_altimeter(self, ctx: FlightContext, t: float) -> None:
        """Standard above the transition, the airport's QNH below it: the autopilot's feet must be ATC's feet."""
        if t - self.state.altimeter_t < 2.0:
            return
        flight = self._flight(ctx)
        origin = flight.origin if flight is not None else ""
        destination = flight.destination if flight is not None else ""
        phase = self.state.phase
        on_departure_side = phase in (AutonomousPhase.PREFLIGHT, AutonomousPhase.PUSHBACK, AutonomousPhase.TAXI_OUT,
                                      AutonomousPhase.HOLDING_SHORT, AutonomousPhase.LINE_UP, AutonomousPhase.TAKEOFF,
                                      AutonomousPhase.CLIMB)
        airport = origin if on_departure_side else destination
        transition = region_for(airport or destination or origin).transition_ft
        target = self._local_qnh(ctx, airport)
        if not ctx.own.on_ground and phase in (AutonomousPhase.CLIMB, AutonomousPhase.CRUISE) \
                and ctx.own.alt_indicated_ft > transition + 250.0:
            target = 29.92
        elif not ctx.own.on_ground and phase in (AutonomousPhase.DESCENT, AutonomousPhase.APPROACH,
                                                 AutonomousPhase.GO_AROUND, AutonomousPhase.LANDING):
            # Down low the destination's pressure; still high on the descent, standard until the transition is near.
            target = self._local_qnh(ctx, destination) if ctx.own.alt_indicated_ft < transition + 700.0 else 29.92
        if abs(ctx.own.altimeter_inhg - target) >= 0.02:
            self.state.altimeter_t = t
            await self.director.altimeter(target)

    async def _manage_transponder(self, ctx: FlightContext, t: float) -> None:
        """The assigned code and mode C: with no pilot at the transponder, ATC's radar still has to see the flight."""
        state = getattr(ctx.engine, "state", None) if ctx.engine is not None else None
        assignments = getattr(state, "assignments", None)
        emergency = "emergency" in getattr(state, "flags", ()) if state is not None else False
        code = "7700" if emergency else str(getattr(assignments, "squawk", "") or "").strip()
        if len(code) == 4 and code.isdigit() and ctx.own.squawk != code and t - self.state.xpdr_code_t >= 5.0:
            self.state.xpdr_code_t = t
            await self.director.send("XPNDR_SET", int(code, 16), force=True)
        if ctx.own.on_ground:
            self.state.xpdr_alt_t = -1e9
            return
        if ctx.own.xpdr_mode == "alt" or t - self.state.xpdr_alt_t < 5.0:
            return
        self.state.xpdr_alt_t = t
        await self.director.write("TRANSPONDER STATE:1", 4.0, force=True)

    def _sync_destination(self, ctx: FlightContext) -> None:
        """A diversion or amendment is a new lateral/approach problem, not the old runway flown harder."""
        flight = self._flight(ctx)
        destination = (flight.destination or "") if flight is not None else ""
        if not destination or self.state.route_destination == destination:
            return
        self.state.route_amended = bool(self.state.route_destination)
        self.state.route_destination = destination
        self.state.route_index = 0
        self.state.approach_end = None
        self.state.configured = ""
        self.state.missed_altitude_ft = 0.0
        self.state.procedure_key = ""
        self.state.intercept_altitude_ft = 0.0
        self.state.procedure_points = []
        self.state.procedure_index = 0
        self.state.weather_go_arounds = 0
        self.state.weather_divert_sent = False
        self.state.imc_since = 0.0
        self.state.ifr_pickup_sent = False

    def _watch_ifr_pickup(self, ctx: FlightContext, t: float) -> None:
        """A sustained VFR-in-cloud leg picks up IFR: the controller it is with gets the pop-up request."""
        engine = ctx.engine
        if engine is None or not callable(ctx.want) or self.state.ifr_pickup_sent:
            return
        flight = self._flight(ctx)
        rules = (getattr(flight, "rules", "") or "").upper() if flight is not None else ""
        airborne_phase = self.state.phase in (AutonomousPhase.CLIMB, AutonomousPhase.CRUISE, AutonomousPhase.DESCENT)
        if rules != "VFR" or not airborne_phase or ctx.own.on_ground:
            self.state.imc_since = 0.0
            return
        if not ctx.own.in_cloud:
            self.state.imc_since = 0.0
            return
        if not self.state.imc_since:
            self.state.imc_since = t
            return
        if t - self.state.imc_since < 25.0:
            return
        self.state.ifr_pickup_sent = True
        self.state.ifr_pickup_t = t
        ctx.want("ifr", t)
        self.state.detail = "in cloud on a VFR leg: picking up IFR"

    def _field_weather(self, ctx: FlightContext, icao: str):
        """The destination's own surface weather as ATC knows it: the aircraft's sample there, else its METAR."""
        engine = ctx.engine
        if engine is None or not icao:
            return None
        try:
            airports = engine.tracker.context_builder.airports
            return engine.weather.surface(icao, airports)
        except Exception:  # noqa: BLE001 - weather is advisory; it must never break aircraft control
            return None

    def _vapp(self, ctx: FlightContext) -> float:
        """The book approach speed plus half the gust increment, capped at fifteen knots."""
        base = self.perf.touchdown_kt or self.perf.approach_kt
        flight = self._flight(ctx)
        destination = (flight.destination or "") if flight is not None else ""
        weather = self._field_weather(ctx, destination)
        if weather is None:
            return base
        gust = float(getattr(weather, "gust_kt", 0.0) or 0.0)
        wind = getattr(weather, "wind", None)
        steady = float(getattr(wind, "speed_kt", 0.0) or 0.0)
        return base + max(0.0, min((gust - steady) * 0.5, 15.0))

    def _weather_below_minima(self, ctx: FlightContext) -> bool:
        """A current own-field report below the cleared approach's ceiling/visibility minima."""
        flight = self._flight(ctx)
        destination = (flight.destination or "") if flight is not None else ""
        weather = self._field_weather(ctx, destination)
        if weather is None:
            return False
        minima_h, minima_vis = self._approach_minima(ctx)
        sky = getattr(weather, "sky", None)
        if sky:
            ceiling = min((layer.base_ft for layer in sky if layer.cover in ("BKN", "OVC", "VV")), default=None)
            if ceiling is not None and ceiling + 50.0 < minima_h:
                return True
        visibility = getattr(weather, "visibility_sm", None)
        return visibility is not None and float(visibility) < minima_vis

    async def _manage_stall(self, ctx: FlightContext, t: float) -> bool:
        """The envelope's floor: horn/alpha/book-speed detection, then stall, spin or spiral recovery by the book."""
        own, systems = ctx.own, ctx.systems
        if self.state.phase in (AutonomousPhase.PREFLIGHT, AutonomousPhase.PUSHBACK, AutonomousPhase.TAXI_OUT,
                                AutonomousPhase.HOLDING_SHORT, AutonomousPhase.LINE_UP, AutonomousPhase.TAXI_IN,
                                AutonomousPhase.PARKED, AutonomousPhase.SHUTDOWN, AutonomousPhase.COMPLETE,
                                AutonomousPhase.ERROR):
            self.state.stall.reset()
            return False
        stall_kt = float(getattr(systems, "vs1_kt", 0.0) or 0.0) if systems is not None else 0.0
        sample = StallSample(
            now=t, on_ground=own.on_ground, agl_ft=own.alt_agl_ft, ias_kt=own.ias_kt,
            stall_kt=stall_kt or max(45.0, self.perf.approach_kt - 25.0), heading_deg=own.hdg_true,
            pitch_deg=own.pitch_deg, bank_deg=own.bank_deg,
            stall_warning=bool(systems and systems.stall_warning),
            aoa_deg=(systems.aoa_deg if systems is not None else None),
            stall_aoa_deg=(systems.stall_aoa_deg if systems is not None else 0.0),
        )
        was = self.state.stall.recovering
        active = monitor_stall(sample, self.state.stall)
        if not active:
            if was:
                await self.director.center_controls(t)
                self.state.detail = "stall recovered"
            return False
        if not was:
            await self.director.autopilot(False)
        cmd = recovery_command(sample, self.state.stall)
        await self.director.throttle(cmd.throttle)
        await self.director.spoilers(False)
        await self.director.aileron(cmd.aileron, t, immediate=True)
        await self.director.elevator(cmd.elevator, t, immediate=True)
        await self.director.rudder(cmd.rudder, t, immediate=True)
        self.state.detail = ("spin recovery" if cmd.spin else "spiral recovery" if cmd.spiral else "stall recovery")
        return True

    async def _manage_upset(self, ctx: FlightContext, t: float) -> bool:
        """Detect and fly an unusual-attitude/energy recovery; True while it owns the aircraft.

        Normal phase logic resumes only after the detector's stabilization hysteresis clears. The controller writes
        axes directly because a spiral or autopilot dropout is exactly the case where mode logic cannot be trusted.
        """
        own = ctx.own
        systems = ctx.systems
        if own.on_ground or self.state.phase in (AutonomousPhase.PREFLIGHT, AutonomousPhase.PUSHBACK,
                                                 AutonomousPhase.TAXI_OUT, AutonomousPhase.HOLDING_SHORT,
                                                 AutonomousPhase.LINE_UP, AutonomousPhase.TAKEOFF,
                                                 AutonomousPhase.LANDING, AutonomousPhase.TAXI_IN,
                                                 AutonomousPhase.PARKED, AutonomousPhase.SHUTDOWN,
                                                 AutonomousPhase.COMPLETE, AutonomousPhase.ERROR):
            self.state.upset.reset()
            return False
        stall = float(getattr(systems, "vs1_kt", 0.0) or 0.0) if systems is not None else 0.0
        vmo = float(getattr(systems, "vmo_kt", 0.0) or 0.0) if systems is not None else 0.0
        cfg = UpsetConfig(
            is_jet=bool(getattr(systems, "jet", False)) if systems is not None else self.perf.jet,
            stall_kt=stall or max(45.0, self.perf.approach_kt - 25.0),
            stall_aoa_deg=(systems.stall_aoa_deg if systems is not None else 0.0),
            vmo_kt=vmo or self.perf.cruise_kt * 1.2,
            pos_g_limit=self.perf.pos_g or 3.5,
            climb_pitch_deg=10.0,
        )
        sample = UpsetSample(
            now=t, on_ground=own.on_ground, agl_ft=own.alt_agl_ft, ias_kt=own.ias_kt,
            pitch_deg=own.pitch_deg, bank_deg=own.bank_deg, vs_fpm=own.vs_fpm,
            phase=self.state.phase.value, autopilot=bool(systems and systems.ap_master),
            ap_expected=ctx.use_autopilot and not self.state.manual_flight,
            stall_warning=bool(systems and systems.stall_warning),
            aoa_deg=(systems.aoa_deg if systems is not None else None),
            load_factor_g=(float(systems.g_force) if systems is not None else None),
        )
        active = monitor_upset(cfg, sample, self.state.upset)
        if active is UpsetKind.NONE:
            if self.state.upset_spoilers:
                await self.director.spoilers(False)
                self.state.upset_spoilers = False
            return False
        if systems is not None and systems.ap_master:
            await self.director.autopilot(False)
        command = compute_upset_command(cfg, sample, self.state.upset)
        await self.director.aileron(command.aileron, t)
        await self.director.elevator(command.elevator, t)
        await self.director.rudder(command.rudder, t)
        if command.throttle is not None:
            await self.director.throttle(command.throttle)
        if command.spoilers != self.state.upset_spoilers:
            await self.director.spoilers(command.spoilers)
            self.state.upset_spoilers = command.spoilers
        if command.retry_ap:
            await self.director.autopilot(True)
        names = {
            UpsetKind.AP_DROPOUT: "autopilot dropped out; stabilizing",
            UpsetKind.BANK_EXCESS: "recovering from excessive bank",
            UpsetKind.NOSE_LOW_SPIRAL: "recovering from a nose-low spiral",
            UpsetKind.NOSE_HIGH: "recovering from a nose-high upset",
            UpsetKind.EXCESS_SINK: "recovering from excessive sink",
            UpsetKind.OVERSPEED_DIVE: "recovering from an overspeed dive",
        }
        self.state.detail = names.get(active, "upset recovery")
        return True

    async def _weather_shear(self, ctx: FlightContext, t: float) -> bool:
        """Performance/weather windshear detection low on approach or departure; True when it initiated a go-around.

        The evidence is the aircraft-axis wind the sim publishes: fifteen knots of longitudinal shear across a few
        seconds, or a strong vertical gust very low. Meridian treats the first as an approach go-around and the
        departure case as max-power/configuration-held escape guidance; the same pilot logic is kept here.
        """
        own = ctx.own
        approaching = self.state.phase is AutonomousPhase.APPROACH
        departing = self.state.phase in (AutonomousPhase.TAKEOFF, AutonomousPhase.CLIMB)
        if own.on_ground or not (0.0 < own.alt_agl_ft < 1500.0 and (approaching or departing)):
            self.state.wind_z_hist.clear()
            return False
        hist = self.state.wind_z_hist
        if hist and t - hist[-1][0] > 2.5:
            hist.clear()
        hist.append((t, own.wind_z_kt))
        del hist[:-8]
        swing = max(x for _, x in hist) - min(x for _, x in hist) if len(hist) >= 4 else 0.0
        vertical = abs(own.wind_y_kt)
        shear = swing >= 15.0 or (vertical >= 10.0 and own.alt_agl_ft < 500.0)
        if not shear or t - self.state.windshear_since <= 20.0:
            return False
        self.state.windshear_since = t
        hist.clear()
        if approaching:
            self.state.go_arounds += 1
            self.state.weather_go_arounds += 1
            if callable(ctx.want):
                ctx.want("go_around", t)
            self._transition(AutonomousPhase.GO_AROUND, t, "windshear")
            return True
        await self.director.throttle(1.0)
        self.state.detail = "windshear escape: max power, configuration held"
        return False

    async def tick(self, ctx: FlightContext) -> None:
        t = ctx.own.t
        dt = 0.0 if self._last_t is None else max(0.0, min(1.0, t - self._last_t))
        self._last_t = t
        self._sync_destination(ctx)
        self._watch_ifr_pickup(ctx, t)
        if ctx.systems is not None:
            self.state.engines_seen = max(self.state.engines_seen, int(ctx.systems.engines_running or 0))
        await self._manage_icing(ctx)
        self._update_engine_limit_cap(ctx, t)
        await self._manage_piston_engine(ctx)
        await self._manage_turboprop_condition(ctx)
        await self._manage_fuel_transfer(ctx, t)
        await self._manage_fuel_tanks(ctx, t)
        await self._manage_altimeter(ctx, t)
        await self._manage_transponder(ctx, t)
        if self.state.phase is AutonomousPhase.INIT:
            self._transition(AutonomousPhase.PREFLIGHT, t, "preflight")
        if await self._manage_stall(ctx, t):
            return
        if await self._manage_upset(ctx, t):
            return
        if await self._weather_shear(ctx, t):
            return
        try:
            if self.state.phase is AutonomousPhase.PREFLIGHT:
                await self._preflight(ctx, t)
            elif self.state.phase is AutonomousPhase.PUSHBACK:
                await self._pushback(ctx, t)
            elif self.state.phase is AutonomousPhase.TAXI_OUT:
                await self._taxi_out(ctx, t, dt)
            elif self.state.phase is AutonomousPhase.HOLDING_SHORT:
                await self._holding_short(ctx, t)
            elif self.state.phase is AutonomousPhase.LINE_UP:
                await self._line_up(ctx, t, dt)
            elif self.state.phase is AutonomousPhase.TAKEOFF:
                await self._takeoff(ctx, t, dt)
            elif self.state.phase is AutonomousPhase.CLIMB:
                await self._climb(ctx, t, dt)
            elif self.state.phase is AutonomousPhase.CRUISE:
                await self._cruise(ctx, t, dt)
            elif self.state.phase is AutonomousPhase.DESCENT:
                await self._descent(ctx, t, dt)
            elif self.state.phase is AutonomousPhase.APPROACH:
                await self._approach(ctx, t, dt)
            elif self.state.phase is AutonomousPhase.GO_AROUND:
                await self._go_around(ctx, t, dt)
            elif self.state.phase is AutonomousPhase.LANDING:
                await self._landing(ctx, t, dt)
            elif self.state.phase is AutonomousPhase.TAXI_IN:
                await self._taxi_in(ctx, t, dt)
            elif self.state.phase is AutonomousPhase.PARKED:
                await self._parked(ctx, t)
            elif self.state.phase is AutonomousPhase.SHUTDOWN:
                await self._shutdown(ctx, t)
        except Exception:
            log.exception("Autonomous fixed-wing control failed")
            self._transition(AutonomousPhase.ERROR, t, "control error")


def choose_chain_destination(origin: str, lat: float, lon: float, perf: Performance, *, min_nm: int = 30,
                             range_fraction: float = 0.8, exclude: list[str] | None = None,
                             rng: random.Random | None = None, type_code: str = "",
                             fuel_lb: float | None = None, nearby=()) -> ChainPlan | None:
    """Pick a chained destination within range and fuel.

    Airliners use the world's served medium/large airports. Light types also use the sim's nearby-airport list, as
    Meridian's navdb chain does through small GA fields; the nearest-list entries carry no runway data, so they are
    deliberately not offered to aircraft that need airline-scale pavement and services.
    """
    from localtc.airports.world import world

    rng = rng or random.Random()
    exclude_set = {origin.upper(), *(x.upper() for x in (exclude or ())[-6:])}
    range_nm = (perf.range_nm or (450.0 if perf is not None and perf.rotate_kt < 90 else 1800.0)) * range_fraction
    fuel_type = None
    fuel_kg = 0.0
    if type_code and fuel_lb is not None:
        from localtc.efb.perf import LB_PER_KG, aircraft as efb_aircraft

        fuel_type = efb_aircraft(type_code)
        fuel_kg = fuel_lb / LB_PER_KG
    airports = list(world())
    if perf.rotate_kt < 130.0:
        # Light aircraft and turboprops genuinely chain through small fields. The sims publish only the airports
        # around the aircraft, without runway data, so these supplement (never replace) the served-airport world
        # list and stay out of airliner chaining.
        known = {a.icao.upper() for a in airports}
        for entry in nearby or ():
            icao = str(getattr(entry, "icao", "") or "").upper()
            if icao and icao not in known:
                airports.append(SimpleNamespace(icao=icao, lat=float(entry.lat), lon=float(entry.lon), large=False))
                known.add(icao)
    candidates = []
    for airport in airports:
        if airport.icao.upper() in exclude_set:
            continue
        dist = haversine_nm(lat, lon, airport.lat, airport.lon)
        if dist < min_nm or dist > range_nm:
            continue
        if fuel_type is not None:
            from localtc.efb.perf import fuel_plan

            # Chained legs are planned with the same trip, contingency, alternate, final-reserve and taxi fuel as the
            # EFB's estimate. A destination the fuel on board cannot legally reach is not a destination.
            needed = fuel_plan(fuel_type, dist)
            if needed.required_kg > fuel_type.fuel_max_kg + 0.5 or fuel_kg < (needed.required_kg or needed.block_kg):
                continue
        # Prefer legs near half the usable range, as Meridian does, with large airports tie-broken upward.
        score = abs(dist - range_nm * 0.5) - (15.0 if airport.large else 0.0)
        candidates.append((score, dist, airport))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    best = candidates[:20]
    _score, dist, airport = rng.choice(best)
    ceiling = perf.ceiling_ft or 35000.0
    typical = perf.cruise_ft or min(ceiling, 9000.0 if perf.rotate_kt < 90 else 33000.0)
    # Meridian's distance ladder, in the aircraft class's numbers: nobody climbs to a type's ceiling for a short hop,
    # pistons top out far below the airliner ladder, and turboprops below the jets'.
    if dist < 200:
        ladder = 15000
    elif dist < 500:
        ladder = 25000
    elif dist < 1000:
        ladder = 35000
    else:
        ladder = 39000
    if perf.rotate_kt < 90.0:
        ladder = min(ladder, 4000 if dist < 80 else 6000 if dist < 160 else 8000 if dist < 300 else 11000)
    elif perf.rotate_kt < 130.0:
        ladder = min(ladder, 28000)
    frac = 0.45 if dist < 200 else 0.65 if dist < 500 else 0.9 if dist < 1000 else 1.0
    by_type = max(3000.0, round(typical * frac / 1000.0) * 1000.0)
    cruise = int(max(3000.0, min(ladder, ceiling, by_type)))
    # Hemispheric cruising levels (using the true track as the first-order course): odd thousands eastbound,
    # even westbound. If the ceiling leaves no correct level above, use the correct one below.
    track = bearing_deg(lat, lon, airport.lat, airport.lon)
    east = 0.0 <= track < 180.0
    correct_odd = east
    if (cruise // 1000) % 2 != (1 if correct_odd else 0):
        adjusted = cruise + 1000
        cruise = adjusted if adjusted <= ceiling else cruise - 1000
    cruise = max(3000, int(round(cruise / 1000.0)) * 1000)
    return ChainPlan(origin=origin.upper(), destination=airport.icao.upper(), cruise_ft=cruise,
                     distance_nm=round(dist, 1))


__all__ = ["AutonomousPhase", "ChainPlan", "FixedWingFlight", "FlightContext", "choose_chain_destination", "clearance_ok"]

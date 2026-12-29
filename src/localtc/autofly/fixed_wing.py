"""Fixed-wing gate-to-gate autonomous flight, adapted to LocalTC's architecture.

The radio remains LocalTC's copilot/ATC engine: this controller reads the clearances and assignments the engine
has actually given, and flies them. The aircraft-specific work goes through the cross-simulator FlightDirector;
no MeridianATC engine or session object is involved.
"""

from __future__ import annotations

import logging
import math
import random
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
from localtc.autofly.performance import Performance
from localtc.sim_api.geo import angle_diff, bearing_deg, haversine_nm, unit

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
    ap_tried_t: float = 0.0
    manual_flight: bool = False
    rotate_at: float = 0.0
    gear_up: bool = False
    flaps_takeoff: bool = False
    engine_start_sent: bool = False
    engine_start_t: float = 0.0
    engine_start_retries: int = 0
    engines_seen: int = 0
    fuel_checked: bool = False
    fuel_request_t: float = 0.0
    xpdr_alt_t: float = -1e9
    xpdr_code_t: float = -1e9
    altimeter_t: float = -1e9
    icing_on: bool = False
    configured: str = ""
    go_arounds: int = 0
    missed_altitude_ft: float = 0.0
    reversed: bool = False
    stopped_since: float = 0.0
    shutdown_sent: bool = False
    push_started: bool = False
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

    def _geometry(self, ctx: FlightContext, icao: str | None) -> AirportGeometry | None:
        if not icao or ctx.engine is None:
            return None
        return ctx.engine.geometry(icao)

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
        required = self.perf.takeoff_m * 1.15 if self.perf.takeoff_m else 0.0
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
        desired = bearing_deg(own.lat, own.lon, *target)
        err = signed_diff(desired, own.hdg_true)
        # Steering is damped by the turn already in progress; otherwise the telemetry/control lag makes the nose
        # wheel bang from lock to lock around every taxi line (MeridianATC's live steering lesson).
        rate = 0.0
        last = getattr(self, "_follow_hdg", None)
        last_t = getattr(self, "_follow_hdg_t", None)
        if last is not None and last_t is not None and 0.02 < own.t - last_t < 1.0:
            rate = clamp(signed_diff(own.hdg_true, last) / (own.t - last_t), -45.0, 45.0)
        self._follow_hdg, self._follow_hdg_t = own.hdg_true, own.t
        steer_err = err - rate * 0.8
        # Sharp turns are walked around; the straight bits are the aircraft's class taxi speed.
        sharp = min(1.0, abs(err) / 70.0)
        want_kt = 0.0 if at_end or final_dist_m < 18.0 else min(target_kt, 5.0 + (target_kt - 5.0) * (1.0 - sharp))
        if final_dist_m < 90.0:
            want_kt = min(want_kt, max(4.0, final_dist_m / 12.0))
        steering = clamp(steer_err / 35.0, -0.85, 0.85)
        if own.gs_kt > 25.0:
            await self.director.rudder(clamp(steer_err / 45.0, -0.45, 0.45), own.t)
            steering *= 0.35
        else:
            await self.director.rudder(0.0, own.t)
        await self.director.steering(steering, own.t)
        if (blocked := self._ground_traffic_ahead(ctx)) is not None:
            await self.director.throttle(0.0)
            await self.director.brakes(0.7)
            self.taxi_pid.reset(0.08)
            self.state.detail = f"holding for traffic ahead ({getattr(blocked, 'atc_id', '') or 'aircraft'})"
            return index, False
        if want_kt <= 0.1 or own.gs_kt > want_kt + 2.0:
            await self.director.throttle(0.0)
            brake = clamp((own.gs_kt - want_kt) / 10.0, 0.0, 0.75) if own.gs_kt > 1.0 else (0.5 if at_end else 0.0)
            await self.director.brakes(brake)
            self.taxi_pid.reset(0.08)
        else:
            await self.director.brakes(0.0)
            lever = self.taxi_pid.update(want_kt - own.gs_kt, dt, measurement=own.gs_kt)
            await self.director.throttle(lever)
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

    async def _preflight(self, ctx: FlightContext, t: float) -> None:
        own = ctx.own
        if not own.on_ground:
            # Started in the air: take over as an enroute flight, cold-start or not.
            self._transition(AutonomousPhase.CRUISE, t, "joined in flight")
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
        await self.director.parking_brake(True)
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
                self.state.detail = "shutting down for pushback"
                return
            self._transition(AutonomousPhase.PUSHBACK, t, "ready for pushback")
            return
        if not own.engine_running:
            if t - self.state.phase_t > 2.0 and not self.state.engine_start_sent:
                await self.director.engine_start()
                self.state.engine_start_sent = True
                self.state.engine_start_t = t
            elif self.state.engine_start_sent and t - self.state.engine_start_t > 25.0:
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
            await self.director.parking_brake(True)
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
            await self.director.parking_brake(False)
        if use_ground:
            if not self.state.push_gsx_seen and t - self.state.push_started_t >= 45.0:
                self._transition(AutonomousPhase.ERROR, t, "the ground crew could not start the pushback")
                return
            if self.state.push_gsx_seen and service is not None and not service.active:
                if own.gs_kt < 0.5:
                    await self.director.parking_brake(True)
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
            await self.director.parking_brake(True)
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

    async def _taxi_out(self, ctx: FlightContext, t: float, dt: float) -> None:
        if not ctx.own.engine_running:
            # The gate push is made cold; the start comes once the aircraft is stopped and the tug is clear.
            await self.director.throttle(0.0)
            await self.director.parking_brake(True)
            if not self.state.engine_start_sent:
                await self.director.engine_start()
                self.state.engine_start_sent = True
                self.state.engine_start_t = t
            elif t - self.state.engine_start_t > 25.0:
                if self.state.engine_start_retries >= 2:
                    self._transition(AutonomousPhase.ERROR, t, "the engines did not start after pushback")
                    return
                self.state.engine_start_retries += 1
                self.state.engine_start_sent = False
            self.state.detail = "starting the engines after pushback"
            return
        if not clearance_ok(ctx.engine, "taxi"):
            self.state.detail = "waiting for the taxi clearance readback"
            await self.director.throttle(0.0)
            return
        if not self._prepare_taxi_out(ctx, t):
            await self.director.throttle(0.0)
            return
        await self.director.parking_brake(False)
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

    def _route_target(self, ctx: FlightContext) -> tuple[float, float, str, int] | None:
        flight = self._flight(ctx)
        if flight is None or not flight.destination:
            return None
        if self.state.route_destination != flight.destination:
            # A diversion (or any amendment) makes every fix sequence decision for the old destination meaningless.
            self.state.route_amended = bool(self.state.route_destination)
            self.state.route_destination = flight.destination
            self.state.route_index = 0
        fixes = list(getattr(ctx.engine, "route", None).fixes) if ctx.engine is not None and getattr(ctx.engine, "route", None) else []
        meaningful = [] if self.state.route_amended else [
            f for f in fixes if f.ident.upper() not in ("TOC", "TOD")
            and not (len(f.ident) == 4 and f.ident.isalpha())]  # airport endpoints, not enroute fixes
        while self.state.route_index < len(meaningful):
            fix = meaningful[self.state.route_index]
            if haversine_nm(ctx.own.lat, ctx.own.lon, fix.lat, fix.lon) > 2.5:
                return fix.lat, fix.lon, fix.ident, int(getattr(fix, "alt_ft", 0) or 0)
            self.state.route_index += 1
        geo = self._geometry(ctx, flight.destination)
        if geo is not None:
            return geo.airport.lat, geo.airport.lon, flight.destination, 0
        return None

    def _targets(self, ctx: FlightContext, phase: AutonomousPhase) -> tuple[float, float, float, tuple[float, float, str, int] | None]:
        a = self._assignments(ctx)
        cruise = self._cruise(ctx)
        altitude = assigned_altitude(ctx.engine, cruise)
        if phase is AutonomousPhase.DESCENT and not (a is not None and a.altitude_ft):
            # Without a lower clearance yet, still fly the 3-degree profile toward the destination rather than
            # levelling at the cruise altitude until the last minute. ATC's lower assignment wins the moment it exists.
            flight = self._flight(ctx)
            geo = self._geometry(ctx, flight.destination if flight is not None else None)
            field_elev = geo.airport.elev_ft if geo is not None else 0.0
            profile = field_elev + max(3000.0, self._destination_distance(ctx) / TOD_NM_PER_1000FT * 1000.0)
            altitude = min(cruise, profile)
        speed = float(a.speed_kt or 0) if a is not None else 0.0
        if speed <= 0.0:
            speed = {AutonomousPhase.CLIMB: self.perf.climb_kt, AutonomousPhase.CRUISE: self.perf.cruise_kt,
                     AutonomousPhase.DESCENT: min(self.perf.cruise_kt, 240.0),
                     AutonomousPhase.APPROACH: self.perf.approach_kt}.get(phase, self.perf.cruise_kt)
        target = self._route_target(ctx)
        if target is not None and target[3] > 0 and not (a is not None and a.altitude_ft):
            # The filed SID/STAR/profile altitude is the autonomous vertical path unless the controller clears
            # something else. Airport endpoints carry zero and impose nothing.
            altitude = min(cruise, float(target[3])) if phase is not AutonomousPhase.DESCENT else float(target[3])
        heading = float(a.heading) if a is not None and a.heading is not None else -1.0
        if heading < 0.0 and target is not None:
            heading = bearing_deg(ctx.own.lat, ctx.own.lon, target[0], target[1])
        return altitude, speed, heading, target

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
        if systems is not None and dt > 0.0 and abs(elevator_cmd) > 0.06:
            # Trim carries the steady pressure on long manual segments; the elevator stays the fast control.
            trim_now = clamp(systems.elevator_trim_pct / 100.0, -1.0, 1.0)
            await self.director.trim_elevator(clamp(trim_now + elevator_cmd * 0.07 * dt, -0.75, 0.75))
        await self.director.throttle(lever)

    async def _fly_enroute(self, ctx: FlightContext, t: float, dt: float, phase: AutonomousPhase) -> None:
        own = ctx.own
        altitude, speed, heading, _target = self._targets(ctx, phase)
        a = self._assignments(ctx)
        avoid_hdg, avoid_speed, avoid_why = self._traffic_avoidance(ctx)
        if avoid_hdg or avoid_speed:
            heading = (heading + avoid_hdg) % 360.0
            speed = max(self.perf.approach_kt, speed + avoid_speed)
            self.state.detail = avoid_why
        elif (not (a is not None and a.heading is not None)) and own.gs_kt > 40.0 and own.track_true_deg:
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
        required = self.perf.takeoff_m * 0.85 if self.perf.takeoff_m else 0.0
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

    def _final_geometry(self, geo: AirportGeometry, end: RunwayEndGeometry, own) -> tuple[float, float]:
        xy = geo.xy(own.lat, own.lon)
        ux, uy = unit(end.heading_true)
        dx, dy = xy[0] - end.threshold[0], xy[1] - end.threshold[1]
        along = dx * ux + dy * uy  # negative before the threshold, meters
        across = dx * uy - dy * ux  # right of the final, meters
        return along, across

    async def _approach(self, ctx: FlightContext, t: float, dt: float) -> None:
        own = ctx.own
        flight = self._flight(ctx)
        geo = self._geometry(ctx, flight.destination if flight is not None else None)
        end = self._approach_runway(ctx)
        if geo is None or end is None:
            self.state.detail = "waiting for destination runway data"
            return
        along, across = self._final_geometry(geo, end, own)
        dist_m = max(100.0, -along)
        # Join a 7 nm final. Outside it, fly to the intercept; inside it, track the centreline.
        intercept_m = 7.0 * 1852.0
        if along < -intercept_m * 1.15 or abs(across) > 5000.0:
            ux, uy = unit(end.heading_true)
            point = (end.threshold[0] - ux * intercept_m, end.threshold[1] - uy * intercept_m)
            lat, lon = geo.frame.to_latlon(*point)
            heading = bearing_deg(own.lat, own.lon, lat, lon)
        else:
            correction = math.degrees(math.atan2(-across, dist_m))
            heading = (end.heading_true + clamp(correction, -35.0, 35.0)) % 360.0
        if own.gs_kt > 40.0 and own.track_true_deg:
            drift = clamp(signed_diff(heading, own.track_true_deg) * 0.65, -20.0, 20.0)
            heading = (own.hdg_true + drift) % 360.0
        runway_elev = end.runway.runway.elev_ft or geo.airport.elev_ft
        path_alt = runway_elev + dist_m / 1852.0 * 318.0 + 50.0
        a = self._assignments(ctx)
        cleared_alt = float(a.altitude_ft or 0) if a is not None else 0.0
        altitude = max(path_alt, cleared_alt) if cleared_alt and along < -intercept_m else path_alt
        vapp = self.perf.touchdown_kt or self.perf.approach_kt
        speed = vapp + (15.0 if dist_m > 5.0 * 1852.0 else 5.0)
        if dist_m < 10 * 1852.0 and self.perf.flap_max_kt:
            # The aircraft's published flap-extension ceiling is a hard limit, not a target to notice after the fact.
            speed = max(vapp, min(speed, self.perf.flap_max_kt - 5.0))
        if ctx.use_autopilot and not self.state.manual_flight:
            await self.director.heading(heading)
            await self.director.altitude(max(runway_elev + 400.0, altitude))
            await self.director.speed(speed)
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
        # for the schedule: the speed target above comes down first, then the surfaces move.
        flaps_allowed = not self.perf.flap_max_kt or own.ias_kt <= self.perf.flap_max_kt
        if dist_m < 10 * 1852.0 and self.state.configured == "" and flaps_allowed:
            await self.director.flaps(0.35)
            self.state.configured = "initial"
        gear_allowed = not self.perf.gear_max_kt or own.ias_kt <= self.perf.gear_max_kt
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

        unstable = own.alt_agl_ft < 1000.0 and (
            abs(across) > 260.0 or abs(own.alt_indicated_ft - path_alt) > 350.0 or own.ias_kt > vapp + 25.0)
        runway_traffic = self._runway_traffic(ctx, geo, end) if dist_m < 2.5 * 1852.0 and own.alt_agl_ft < 800.0 else None
        no_clearance = dist_m < 3.0 * 1852.0 and not clearance_ok(ctx.engine, "landing")
        if unstable or no_clearance or runway_traffic is not None:
            self.state.go_arounds += 1
            if callable(ctx.want):
                ctx.want("go_around", t)
            self._transition(AutonomousPhase.GO_AROUND, t,
                             "runway occupied" if runway_traffic is not None
                             else "no landing clearance" if no_clearance else "approach not stable")
            return
        if own.alt_agl_ft < 80.0 or (ctx.systems is not None and 0.0 < ctx.systems.radio_height_ft < 70.0):
            self._transition(AutonomousPhase.LANDING, t, "flare")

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
        if not self.state.missed_altitude_ft or t - self.state.phase_t < 1.0:
            runway_elev = end.runway.runway.elev_ft if end is not None else own.alt_msl_ft - own.alt_agl_ft
            self.state.missed_altitude_ft = max(own.alt_indicated_ft + 800.0, runway_elev + 2500.0)
        await self._manual_enroute(ctx, t, dt, self.state.missed_altitude_ft,
                                   self.perf.goaround_kt or self.perf.climb_kt, heading)
        if own.alt_agl_ft > 1200.0 and t - self.state.phase_t > 20.0:
            self.state.configured = ""
            self.state.missed_altitude_ft = 0.0
            self._transition(AutonomousPhase.DESCENT, t, "going around for another approach")

    async def _landing(self, ctx: FlightContext, t: float, dt: float) -> None:
        own = ctx.own
        end = self.state.approach_end or self.state.runway_end
        if end is None:
            self._transition(AutonomousPhase.ERROR, t, "no landing runway")
            return
        if not own.on_ground:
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
            await self.director.parking_brake(True)
            self._transition(AutonomousPhase.PARKED, t, "parked")

    async def _parked(self, ctx: FlightContext, t: float) -> None:
        await self.director.throttle(0.0)
        await self.director.brakes(0.0)
        await self.director.parking_brake(True)
        await self.director.taxi_light(False)
        await self.director.strobe(False)
        await self.director.landing_lights(False)
        if t - self.state.phase_t > 2.0:
            self._transition(AutonomousPhase.SHUTDOWN, t, "shutting down")

    async def _shutdown(self, ctx: FlightContext, t: float) -> None:
        if not self.state.shutdown_sent:
            await self.director.engine_shutdown()
            self.state.shutdown_sent = True
        if ctx.own.engine_running:
            self.state.detail = "engines shutting down"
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

    async def _manage_icing(self, ctx: FlightContext) -> None:
        """Generic anti-ice in visible moisture at icing temperatures; only what autofly switched on is switched off."""
        if self.state.phase in (AutonomousPhase.SHUTDOWN, AutonomousPhase.COMPLETE, AutonomousPhase.ERROR):
            return
        own = ctx.own
        temperature = own.temperature_c
        if temperature is None:
            return
        moisture = bool(own.precip or own.in_cloud or (own.visibility_m is not None and own.visibility_m < 1600.0))
        icing = moisture and -30.0 < temperature <= (10.0 if own.on_ground else 6.0)
        if icing == self.state.icing_on:
            return
        clear = not moisture or temperature >= 12.0 or temperature <= -32.0
        if not icing and not clear:
            return
        self.state.icing_on = icing
        engines = int(getattr(ctx.systems, "engine_count", 0) or 1) if ctx.systems is not None else 1
        await self.director.pitot_heat(icing)
        await self.director.anti_ice(icing, engines)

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

    async def tick(self, ctx: FlightContext) -> None:
        t = ctx.own.t
        dt = 0.0 if self._last_t is None else max(0.0, min(1.0, t - self._last_t))
        self._last_t = t
        self._sync_destination(ctx)
        if ctx.systems is not None:
            self.state.engines_seen = max(self.state.engines_seen, int(ctx.systems.engines_running or 0))
        await self._manage_icing(ctx)
        await self._manage_altimeter(ctx, t)
        await self._manage_transponder(ctx, t)
        if self.state.phase is AutonomousPhase.INIT:
            self._transition(AutonomousPhase.PREFLIGHT, t, "preflight")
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

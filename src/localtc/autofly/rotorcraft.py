"""Rotorcraft autonomous flight, using the same event-bus and simulator-command architecture as fixed-wing.

This is deliberately helicopter-shaped rather than a fixed-wing controller with a collective bolted on: position is
closed in ground speed through cyclic, height through collective, and yaw through pedals. The procedures still follow
ATC: air-taxi to the holding point, wait for the clearance, depart, fly the clearance/route, approach, land and park.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field

from localtc.atc_core.airport.geometry import AirportGeometry, RunwayEndGeometry
from localtc.atc_core.airport.taxi_route import TaxiGraph, TaxiRoute
from localtc.autofly.control import Pid, PidTerms
from localtc.autofly.fixed_wing import (AutonomousPhase, FlightContext, checklist_ready, checklists_ready, clearance_ok,
                                        clamp, shutdown_cutoff_allowed, signed_diff)
from localtc.autofly.fms_sync import route_fixes
from localtc.autofly.performance import Performance
from localtc.sim_api.geo import angle_diff, bearing_deg, haversine_nm

log = logging.getLogger(__name__)

M_PER_KT = 1852.0 / 3600.0


@dataclass
class RotorcraftState:
    phase: AutonomousPhase = AutonomousPhase.INIT
    phase_t: float = 0.0
    detail: str = ""
    taxi_points: list[tuple[float, float]] = field(default_factory=list)
    taxi_index: int = 0
    taxi_in_points: list[tuple[float, float]] = field(default_factory=list)
    taxi_in_index: int = 0
    runway_end: RunwayEndGeometry | None = None
    approach_end: RunwayEndGeometry | None = None
    hover_since: float = 0.0
    landed_since: float = 0.0
    shutdown_sent: bool = False
    shutdown_t: float = -1e9
    engine_stop_t: float = -1e9
    engine_stop_retry_t: float = -1e9
    engine_start_sent: bool = False
    engine_start_t: float = 0.0
    checklist_waits: dict[str, float] = field(default_factory=dict)
    rotor_brake_release_sent: bool = False
    rotor_governor_sent: bool = False
    clutch_sent: bool = False
    clutch_retry_t: float = -1e9
    rotor_brake_apply_sent: bool = False
    route_index: int = 0
    route_destination: str = ""
    route_amended: bool = False
    route_target_ident: str = ""
    sink_target_ft: float = 0.0
    xpdr_alt_t: float = -1e9
    xpdr_code_t: float = -1e9
    altimeter_t: float = -1e9
    icing_on: bool = False
    hold_segment: str = ""
    hold_segment_t: float = 0.0
    hold_entry: str = ""
    chocks_off: bool = False  # the chocks were found on and taken off: at parking they go back on


class RotorcraftFlight:
    """One helicopter leg. The control loop is intentionally small and adaptive: no model-specific trim table."""

    def __init__(self, director, perf: Performance) -> None:
        self.director = director
        self.perf = perf
        self.state = RotorcraftState()
        self.collective_pid = Pid(PidTerms(kp=0.00075, ki=0.00010, kd=0.00018, deadband=12.0,
                                           integral_cap=0.25, low=0.15, high=0.88, slew=0.45))
        self._last_t: float | None = None
        self._prev_latlon: tuple[float, float, float] | None = None
        self._velocity_ms = (0.0, 0.0)  # east, north

    def _transition(self, phase: AutonomousPhase, t: float, detail: str = "") -> None:
        if self.state.phase != phase:
            log.info("Autonomous rotorcraft: %s%s", phase, f" ({detail})" if detail else "")
        self.state.phase = phase
        self.state.phase_t = t
        self.state.detail = detail

    def _geometry(self, ctx: FlightContext, icao: str | None) -> AirportGeometry | None:
        return ctx.engine.geometry(icao) if icao and ctx.engine is not None else None

    def _flight(self, ctx: FlightContext):
        return ctx.engine.state.flight if ctx.engine is not None else None

    def _estimate_velocity(self, own) -> None:
        now = (own.lat, own.lon, own.t)
        before = self._prev_latlon
        self._prev_latlon = now
        if before is None or own.t - before[2] <= 0.0 or own.t - before[2] > 1.5:
            return
        dt = own.t - before[2]
        east = (own.lon - before[1]) * 111320.0 * math.cos(math.radians(own.lat)) / dt
        north = (own.lat - before[0]) * 111320.0 / dt
        # Ownship is already filtered by the sim, but a one-sample GPS jump must not become full cyclic.
        ve, vn = self._velocity_ms
        self._velocity_ms = (clamp(east, -80.0, 80.0) * 0.35 + ve * 0.65,
                             clamp(north, -80.0, 80.0) * 0.35 + vn * 0.65)

    def _path_points(self, graph: TaxiGraph, route: TaxiRoute) -> list[tuple[float, float]]:
        return [graph.geometry.frame.to_latlon(*graph.positions[node]) for node in route.nodes if node in graph.positions]

    def _prepare_route(self, ctx: FlightContext, *, out: bool) -> bool:
        points = self.state.taxi_points if out else self.state.taxi_in_points
        if points:
            return True
        flight = self._flight(ctx)
        icao = flight.origin if out else flight.destination
        geo = self._geometry(ctx, icao)
        if geo is None:
            self.state.detail = "waiting for airport data"
            return False
        graph = TaxiGraph(geo)
        if out:
            a = ctx.engine.state.assignments if ctx.engine is not None else None
            end = geo.end(a.departure_runway) if a is not None and a.departure_runway else None
            if end is None:
                staffed = getattr(ctx.engine, "_staffed", None) if ctx.engine is not None else None
                try:
                    has_control = callable(staffed) and staffed(flight.origin, "ground", "tower")
                except Exception:
                    has_control = True
                if not has_control and geo.ends:
                    end = min(geo.ends, key=lambda e: angle_diff(e.heading_true, ctx.own.wind_dir_true))
            if end is None:
                self.state.detail = "waiting for the departure runway"
                return False
            route = graph.departure_route(ctx.own.lat, ctx.own.lon, end, heading=ctx.own.hdg_true)
            self.state.runway_end = end
        else:
            end = self.state.approach_end or self.state.runway_end
            route = graph.parking_route(ctx.own.lat, ctx.own.lon, heading=ctx.own.hdg_true)
        if route is None or not (found := self._path_points(graph, route)):
            self.state.detail = "no hover-taxi route"
            return False
        if out:
            self.state.taxi_points = found
        else:
            self.state.taxi_in_points = found
        return True

    async def _fly_toward(self, ctx: FlightContext, target: tuple[float, float] | None, altitude_ft: float,
                          speed_kt: float, dt: float, heading: float | None = None) -> float:
        """Fly a low-level position/height target. Returns horizontal distance in meters."""
        own = ctx.own
        self._estimate_velocity(own)
        ve, vn = self._velocity_ms
        lat, lon = target if target is not None else (own.lat, own.lon)
        dist_nm = haversine_nm(own.lat, own.lon, lat, lon)
        dist_m = dist_nm * 1852.0
        if target is None or dist_m < 1.0:
            desired_e = desired_n = 0.0
        else:
            bearing = math.radians(bearing_deg(own.lat, own.lon, lat, lon))
            # Far: the requested air-taxi speed. Close: proportional, so the helicopter arrives rather than orbits.
            speed_ms = min(speed_kt * M_PER_KT, max(1.2, dist_m / 7.0))
            desired_e, desired_n = math.sin(bearing) * speed_ms, math.cos(bearing) * speed_ms
        if heading is None:
            heading = bearing_deg(own.lat, own.lon, lat, lon) if target is not None and dist_m > 30.0 else own.hdg_true
        hdg = math.radians(own.hdg_true)
        # Body axes: forward along the nose, right through the right door.
        forward = ve * math.sin(hdg) + vn * math.cos(hdg)
        right = ve * math.cos(hdg) - vn * math.sin(hdg)
        desired_forward = desired_e * math.sin(hdg) + desired_n * math.cos(hdg)
        desired_right = desired_e * math.cos(hdg) - desired_n * math.sin(hdg)
        # Forward cyclic is a push (negative in the simulators' elevator-like axis); lateral follows the aileron sense.
        longitudinal = clamp(-(desired_forward - forward) * 0.040, -0.42, 0.42)
        lateral = clamp((desired_right - right) * 0.040, -0.42, 0.42)
        if dist_m < 8.0 and speed_kt < 3.0:
            longitudinal *= 0.35
            lateral *= 0.35
        await self.director.cyclic(lateral, longitudinal, own.t)
        yaw = clamp(signed_diff(heading, own.hdg_true) / 35.0, -0.55, 0.55)
        await self.director.pedals(yaw, own.t)
        height_error = altitude_ft - own.alt_msl_ft
        want_vs = clamp(height_error * 2.2, -self.perf.descend_fpm, self.perf.climb_fpm)
        collective = self.collective_pid.update(want_vs - own.vs_fpm, dt, measurement=own.vs_fpm)
        rotor_pct = float(getattr(ctx.systems, "rotor_rpm_pct", 0.0) or 0.0) if ctx.systems is not None else 0.0
        if rotor_pct > 1.0 and rotor_pct < 80.0 and not own.on_ground:
            # Nr is the limit a vertical-speed loop is not allowed to buy with collective: low rotor speed is
            # recovered with pitch first, and exactly zero is treated as absent telemetry rather than a stopped rotor.
            collective = min(collective, 0.45 if rotor_pct >= 70.0 else 0.22)
        await self.director.collective(collective)
        return dist_m

    def _traffic_avoidance(self, ctx: FlightContext) -> tuple[float, float, str]:
        """The helicopter pilot's last-line see-and-avoid deviation, scaled to helicopter speeds and heights."""
        own = ctx.own
        if own.on_ground or own.gs_kt < 30.0 or own.alt_agl_ft < 700.0:
            return 0.0, 0.0, ""
        ovx = math.sin(math.radians(own.hdg_true)) * own.gs_kt
        ovy = math.cos(math.radians(own.hdg_true)) * own.gs_kt
        best = None
        for target in ctx.traffic or ():
            if getattr(target, "on_ground", True) or getattr(target, "gs_kt", 0.0) < 25.0:
                continue
            if abs(float(getattr(target, "alt_ft", 0.0)) - own.alt_indicated_ft) > 600.0:
                continue
            dist = haversine_nm(own.lat, own.lon, target.lat, target.lon)
            if dist > 3.0:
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
            if cpa_s <= 60.0 and cpa_nm < 0.5 and (best is None or cpa_s < best[0]):
                best = (cpa_s, target)
        if best is None:
            return 0.0, 0.0, ""
        _cpa_s, target = best
        same_direction = abs(angle_diff(target.hdg_true, own.hdg_true)) < 35.0
        bearing_to = bearing_deg(own.lat, own.lon, target.lat, target.lon)
        if same_direction and abs(angle_diff(bearing_to, own.hdg_true)) < 30.0:
            return 0.0, -15.0, f"separating from traffic ahead ({target.atc_id or 'traffic'})"
        return 30.0, 0.0, f"deviating right for traffic ({target.atc_id or 'traffic'})"

    async def _preflight(self, ctx: FlightContext, t: float) -> None:
        if not ctx.own.on_ground:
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
        if not ctx.own.engine_running:
            if not checklists_ready(self, ctx, t, "preflight", "before_start"):
                self.state.detail = "running the before-start checklist"
                return
            if not self.state.rotor_brake_release_sent:
                # A rotor brake must be off before any start. The explicit MSFS event goes first; the older stepper
                # fallback is harmless on models without the explicit control and X-Plane maps both to its switch.
                await self.director.send("ROTOR_BRAKE_OFF", 0, force=True)
                await self.director.send("ROTOR_BRAKE", 0, force=True)
                self.state.rotor_brake_release_sent = True
                self.state.rotor_brake_apply_sent = False
            if not self.state.rotor_governor_sent:
                await self.director.send("ROTOR_GOV_SWITCH_SET", 1, force=True)
                self.state.rotor_governor_sent = True
            if t - self.state.phase_t > 2.0 and not self.state.engine_start_sent:
                await self.director.engine_start()
                self.state.engine_start_sent = True
                self.state.engine_start_t = t
            elif self.state.engine_start_sent and t - self.state.engine_start_t > 30.0:
                self._transition(AutonomousPhase.ERROR, t, "the rotor did not start")
                return
            self.state.detail = "starting the rotor"
            return
        rotor_pct = float(getattr(ctx.systems, "rotor_rpm_pct", 0.0) or 0.0) if ctx.systems is not None else 0.0
        if rotor_pct <= 1.0 and t - self.state.clutch_retry_t >= 5.0:
            # A piston helicopter's belts/clutch go tight only once the engine itself is turning; asking before then
            # is swallowed by the interlock. Re-ask at a motor's pace until rotor speed proves the drive is engaged.
            self.state.clutch_retry_t = t
            self.state.clutch_sent = True
            await self.director.send("ROTOR_CLUTCH_SWITCH_SET", 1, force=True)
        spin_s = t - (self.state.engine_start_t or self.state.phase_t)
        if rotor_pct < 80.0 and spin_s < 35.0:
            # Combustion is not rotor speed. Nr is the real gate where the sim publishes it; without that telemetry
            # the conservative constant keeps the machine on the deck instead of lifting on half-turning blades.
            self.state.detail = "rotor spinning up"
            return
        if not checklist_ready(self, ctx, "after_start", t):
            self.state.detail = "running the after-start checklist"
            return
        self._transition(AutonomousPhase.TAXI_OUT, t, "ready to lift")

    async def _hover_taxi(self, ctx: FlightContext, t: float, dt: float, *, out: bool) -> bool:
        points = self.state.taxi_points if out else self.state.taxi_in_points
        index = self.state.taxi_index if out else self.state.taxi_in_index
        if not points:
            return False
        while index < len(points) - 1 and haversine_nm(ctx.own.lat, ctx.own.lon, *points[index]) * 1852.0 < 18.0:
            index += 1
        if out:
            self.state.taxi_index = index
        else:
            self.state.taxi_in_index = index
        target = points[index]
        field_elev = self._field_elevation(ctx, out=out)
        height = field_elev + (24.0 if ctx.own.gs_kt > 2.0 else 18.0)
        final = index == len(points) - 1 and haversine_nm(ctx.own.lat, ctx.own.lon, *points[-1]) * 1852.0 < 10.0
        speed = 0.0 if final else (self.perf.taxi_kt if index < len(points) - 1 else 8.0)
        blocked = None
        for other in ctx.traffic or ():
            if not getattr(other, "on_ground", False):
                continue
            other_m = haversine_nm(ctx.own.lat, ctx.own.lon, other.lat, other.lon) * 1852.0
            if other_m < 70.0 and abs(angle_diff(bearing_deg(ctx.own.lat, ctx.own.lon, other.lat, other.lon),
                                                  ctx.own.hdg_true)) < 30.0:
                blocked = other
                break
        if blocked is not None:
            await self._fly_toward(ctx, None, height, 0.0, dt)
            self.state.detail = f"hovering clear of traffic ahead ({getattr(blocked, 'atc_id', '') or 'aircraft'})"
            return False
        await self._fly_toward(ctx, target, height, speed, dt)
        return final

    def _field_elevation(self, ctx: FlightContext, *, out: bool) -> float:
        flight = self._flight(ctx)
        icao = (flight.origin if out else flight.destination) if flight is not None else None
        geo = self._geometry(ctx, icao)
        return geo.airport.elev_ft if geo is not None else ctx.own.alt_msl_ft - ctx.own.alt_agl_ft

    def _uncleared_crossing(self, ctx: FlightContext, geo: AirportGeometry | None) -> str:
        """A runway on ATC's taxi route close ahead and not yet cleared across ("" none)."""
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
                return ""  # already on it: hovering there is worse than finishing the crossing
            if strip.distance_to(xy) < 70.0:
                return strip.name
        return ""

    async def _taxi_out(self, ctx: FlightContext, t: float, dt: float) -> None:
        # A wheeled helicopter can be chocked too: off before the hover is asked, a no-op otherwise.
        if not getattr(self, "_chocks_sent", False):
            self._chocks_sent = True
            await self.director.send("CHOCKS_OFF", force=True)
        self.state.chocks_off = self.state.chocks_off or bool(getattr(ctx.own, "chocked", False))
        if not clearance_ok(ctx.engine, "taxi"):
            self.state.detail = "waiting for the taxi clearance readback"
            return
        if not self._prepare_route(ctx, out=True):
            return
        flight = self._flight(ctx)
        geo = self._geometry(ctx, flight.origin if flight is not None else None)
        if crossing := self._uncleared_crossing(ctx, geo):
            height = self._field_elevation(ctx, out=True) + 16.0
            await self._fly_toward(ctx, None, height, 0.0, dt)
            self.state.detail = f"holding short of runway {crossing}, waiting to cross"
            return
        done = await self._hover_taxi(ctx, t, dt, out=True)
        if done:
            self._transition(AutonomousPhase.HOLDING_SHORT, t, f"holding short of {self.state.runway_end.ident}")

    async def _holding_short(self, ctx: FlightContext, t: float, dt: float) -> None:
        height = self._field_elevation(ctx, out=True) + 12.0
        await self._fly_toward(ctx, None, height, 0.0, dt)
        if not checklists_ready(self, ctx, t, "taxi", "before_takeoff"):
            self.state.detail = "running the before-takeoff checklist"
            return
        if clearance_ok(ctx.engine, "takeoff"):
            self._transition(AutonomousPhase.TAKEOFF, t, "cleared for takeoff")

    def _route_target(self, ctx: FlightContext) -> tuple[float, float] | None:
        flight = self._flight(ctx)
        if flight is None or not flight.destination:
            return None
        if self.state.route_destination != flight.destination:
            self.state.route_amended = bool(self.state.route_destination)
            self.state.route_destination = flight.destination
            self.state.route_index = 0
        fixes = route_fixes(ctx)
        meaningful = [] if self.state.route_amended else [
            f for f in fixes if f.ident.upper() not in ("TOC", "TOD")
            and not (len(f.ident) == 4 and f.ident.isalpha())]  # airport endpoints, not enroute fixes
        while self.state.route_index < len(meaningful):
            fix = meaningful[self.state.route_index]
            if haversine_nm(ctx.own.lat, ctx.own.lon, fix.lat, fix.lon) > 2.0:
                self.state.route_target_ident = fix.ident
                return fix.lat, fix.lon
            self.state.route_index += 1
        geo = self._geometry(ctx, flight.destination)
        self.state.route_target_ident = flight.destination
        return (geo.airport.lat, geo.airport.lon) if geo is not None else None

    async def _enroute(self, ctx: FlightContext, t: float, dt: float, phase: AutonomousPhase) -> None:
        flight = self._flight(ctx)
        target = self._route_target(ctx)
        a = ctx.engine.state.assignments if ctx.engine is not None else None
        altitude = float(a.altitude_ft or a.cruise_ft or flight.cruise_ft or 0) if a is not None and flight is not None else 0.0
        if altitude <= 0:
            altitude = max(ctx.own.alt_msl_ft + 800.0, self._field_elevation(ctx, out=False) + self.perf.pattern_agl_ft)
        speed = float(a.speed_kt or 0) if a is not None else 0.0
        speed = speed or {AutonomousPhase.TAKEOFF: self.perf.climb_kt, AutonomousPhase.CLIMB: self.perf.climb_kt,
                          AutonomousPhase.DESCENT: min(self.perf.cruise_kt, 80.0)}.get(phase, self.perf.cruise_kt)
        heading = float(a.heading) if a is not None and a.heading is not None else None
        hold = getattr(ctx.engine, "hold", None) if ctx.engine is not None else None
        holding_active = hold is not None and getattr(hold, "state", "") in ("cleared", "entering", "holding")
        if holding_active:
            from localtc.autofly.holds import timed_hold_heading
            heading = timed_hold_heading(self.state, ctx.own, hold, t, wind_correct=False)
            altitude = float(hold.altitude_ft or altitude)
            speed = min(speed, float(getattr(hold, "tas_kt", 0.0) or speed))
            self.state.detail = f"holding at {hold.fix}"
        elif self.state.hold_segment:
            self.state.hold_segment = ""
        avoid_hdg, avoid_speed, avoid_why = self._traffic_avoidance(ctx)
        if avoid_hdg or avoid_speed:
            heading = ((heading if heading is not None else
                        bearing_deg(ctx.own.lat, ctx.own.lon, *target) if target is not None else ctx.own.hdg_true)
                       + avoid_hdg) % 360.0
            speed = max(35.0, speed + avoid_speed)
            self.state.detail = avoid_why
        if holding_active and heading is not None:
            # Helicopter control is position-based; give the pattern heading a distant point so the cyclic does
            # not keep pulling back toward the fix on the outbound and turning legs.
            hdg_rad = math.radians(heading)
            target = (ctx.own.lat + math.cos(hdg_rad) * 5.0 / 60.0,
                      ctx.own.lon + math.sin(hdg_rad) * 5.0 / (60.0 * max(0.2, math.cos(math.radians(ctx.own.lat)))))
        await self._fly_toward(ctx, target, altitude, speed, dt, heading=heading)

    def _destination_distance(self, ctx: FlightContext) -> float:
        flight = self._flight(ctx)
        geo = self._geometry(ctx, flight.destination if flight is not None else None)
        return haversine_nm(ctx.own.lat, ctx.own.lon, geo.airport.lat, geo.airport.lon) if geo is not None else math.inf

    async def _takeoff(self, ctx: FlightContext, t: float, dt: float) -> None:
        end = self.state.runway_end
        target = None
        height = self._field_elevation(ctx, out=True) + 700.0
        if end is not None and (geo := self._geometry(ctx, self._flight(ctx).origin if self._flight(ctx) else None)) is not None:
            # Climb out along the departure runway until well clear, then the route takes over.
            ux, uy = end.threshold[0], end.threshold[1]
            heading_rad = math.radians(end.heading_true)
            point = (ux + math.sin(heading_rad) * 2500.0, uy + math.cos(heading_rad) * 2500.0)
            target = geo.frame.to_latlon(*point)
        await self._fly_toward(ctx, target, height, self.perf.climb_kt, dt,
                               heading=end.heading_true if end is not None else None)
        if ctx.own.alt_agl_ft > 450.0:
            self._transition(AutonomousPhase.CLIMB, t, "climbing away")

    async def _approach(self, ctx: FlightContext, t: float, dt: float) -> None:
        flight = self._flight(ctx)
        geo = self._geometry(ctx, flight.destination if flight is not None else None)
        if geo is None:
            return
        end = self.state.approach_end
        if end is None:
            a = ctx.engine.state.assignments if ctx.engine is not None else None
            end = geo.end(a.arrival_runway) if a is not None and a.arrival_runway else None
            if end is None and geo.ends:
                end = min(geo.ends, key=lambda e: angle_diff(e.heading_true, ctx.own.wind_dir_true))
            self.state.approach_end = end
        if end is None:
            self.state.detail = "no landing runway"
            return
        threshold = geo.frame.to_latlon(*end.threshold)
        dist_m = haversine_nm(ctx.own.lat, ctx.own.lon, *threshold) * 1852.0
        path_alt = (end.runway.runway.elev_ft or geo.airport.elev_ft) + dist_m / 1852.0 * 318.0 + 40.0
        speed = clamp(dist_m / 140.0, 12.0, self.perf.approach_kt)
        no_clearance = dist_m < 3.0 * 1852.0 and not clearance_ok(ctx.engine, "landing")
        if no_clearance and (dist_m < 350.0 or ctx.own.alt_agl_ft < 160.0):
            # A helicopter need not go around at fixed-wing speed: it stops high on final and holds position while
            # the tower answers, rather than drifting onto a runway it is not cleared to use.
            await self._fly_toward(ctx, (ctx.own.lat, ctx.own.lon), max(ctx.own.alt_msl_ft, path_alt), 0.0, dt,
                                   heading=end.heading_true)
            self.state.detail = "holding short of the runway, waiting for landing clearance"
            return
        before_landing_ready = checklist_ready(self, ctx, "before_landing", t)
        checklist_hold = not before_landing_ready and (dist_m < 350.0 or ctx.own.alt_agl_ft < 160.0)
        if checklist_hold:
            # A helicopter holds high on final instead of making a fixed-wing go-around merely because the card is
            # still being worked. When it completes, the same final continues.
            await self._fly_toward(ctx, (ctx.own.lat, ctx.own.lon), max(ctx.own.alt_msl_ft, path_alt), 0.0, dt,
                                   heading=end.heading_true)
            self.state.detail = "holding on final, running the before-landing checklist"
            return
        await self._fly_toward(ctx, threshold, path_alt, speed, dt, heading=end.heading_true)
        if no_clearance:
            self.state.detail = "waiting for landing clearance"
            return
        if before_landing_ready and dist_m < 180.0 and ctx.own.alt_agl_ft < 90.0:
            self._transition(AutonomousPhase.LANDING, t, "landing")

    async def _landing(self, ctx: FlightContext, t: float, dt: float) -> None:
        end = self.state.approach_end or self.state.runway_end
        target = None
        elevation = self._field_elevation(ctx, out=False)
        flight = self._flight(ctx)
        geo = self._geometry(ctx, flight.destination if flight is not None else None)
        if end is not None and geo is not None:
            target = geo.frame.to_latlon(*end.threshold)
            elevation = end.runway.runway.elev_ft or elevation
        if not ctx.own.on_ground:
            if not checklist_ready(self, ctx, "before_landing", t):
                await self._fly_toward(ctx, (ctx.own.lat, ctx.own.lon), max(ctx.own.alt_msl_ft, elevation + 80.0),
                                       0.0, dt, heading=end.heading_true if end is not None else None)
                self.state.detail = "holding on final, running the before-landing checklist"
                return
            # Come to a hover over the threshold, then descend vertically. Collective control is the same loop with a
            # slowly sinking height target, so ground effect is absorbed by its integrator.
            if not self.state.sink_target_ft:
                self.state.sink_target_ft = ctx.own.alt_msl_ft
            self.state.sink_target_ft -= 6.0 * max(0.05, dt)  # about 360 fpm once established over the threshold
            height = max(elevation + 4.0, self.state.sink_target_ft)
            await self._fly_toward(ctx, target, height, 0.0, dt,
                                   heading=end.heading_true if end is not None else None)
            return
        await self.director.collective(0.12)
        await self.director.cyclic(0.0, 0.0, t)
        await self.director.pedals(0.0, t)
        if not self.state.landed_since:
            self.state.landed_since = t
        if t - self.state.landed_since > 3.0:
            self._transition(AutonomousPhase.TAXI_IN, t, "down, air-taxiing to parking")

    async def _taxi_in(self, ctx: FlightContext, t: float, dt: float) -> None:
        if not clearance_ok(ctx.engine, "taxi_in"):
            height = self._field_elevation(ctx, out=False) + 8.0
            await self._fly_toward(ctx, None, height, 0.0, dt)
            self.state.detail = "waiting for the taxi-in clearance"
            return
        if not self._prepare_route(ctx, out=False):
            return
        flight = self._flight(ctx)
        geo = self._geometry(ctx, flight.destination if flight is not None else None)
        if crossing := self._uncleared_crossing(ctx, geo):
            height = self._field_elevation(ctx, out=False) + 16.0
            await self._fly_toward(ctx, None, height, 0.0, dt)
            self.state.detail = f"holding short of runway {crossing}, waiting to cross"
            return
        done = await self._hover_taxi(ctx, t, dt, out=False)
        if done:
            self._transition(AutonomousPhase.PARKED, t, "at parking")

    async def _parked(self, ctx: FlightContext, t: float, dt: float) -> None:
        elevation = self._field_elevation(ctx, out=False) + 3.0
        await self._fly_toward(ctx, None, elevation, 0.0, dt)
        if ctx.own.on_ground or ctx.own.alt_agl_ft < 4.0:
            await self.director.collective(0.1)
            if self.state.chocks_off:
                # The chocks taken off for departure go back on at the stand.
                await self.director.send("CHOCKS_ON", force=True)
                self.state.chocks_off = False
            self._transition(AutonomousPhase.SHUTDOWN, t, "shutting down")

    async def _shutdown(self, ctx: FlightContext, t: float) -> None:
        """Cool at flat pitch before fuel cutoff; retry a stop command the model ignores.

        A helicopter turbine is not chopped the instant the skids touch: the POH-shaped sequence is flat pitch and
        friction/governor discipline, then roughly two minutes at idle before the fuel control is closed. The time is
        deliberately conservative and starts when the controller first unloads the rotor, because X-Plane and MSFS do
        not expose every model's collective-position or idle-ITT evidence.
        """
        if not self.state.shutdown_sent:
            self.state.shutdown_sent = True
            self.state.shutdown_t = t
            await self.director.collective(0.0)
            await self.director.cyclic(0.0, 0.0, t)
            await self.director.pedals(0.0, t)
            # A trapped-pressure brake's handle is a ratchet nothing can release again: on those it's left alone.
            if ctx.own is None or not ctx.own.parking_brake_trap:
                await self.director.parking_brake(True)
            shutdown_cutoff_allowed(self, ctx, t)  # start the no-card fallback clock while the cooldown runs
            self.state.detail = "cooling at flat pitch before shutdown"
            return
        rotor = float(getattr(ctx.systems, "rotor_rpm_pct", 100.0) or 0.0) if ctx.systems is not None else 100.0
        cooled = t - self.state.shutdown_t >= 120.0 or 0.0 < rotor < 30.0
        if ctx.own.engine_running and not cooled:
            self.state.detail = f"cooling at flat pitch, {max(0, int(120.0 - (t - self.state.shutdown_t)))} seconds"
            return
        if ctx.own.engine_running and not shutdown_cutoff_allowed(self, ctx, t):
            self.state.detail = "running the shutdown checklist"
            return
        if ctx.own.engine_running:
            # Stock shutdown events are not universal. The five-second retry is bounded evidence, not a toggle storm:
            # a model that ignores the first command gets another, while one that cuts late is left to spool down.
            if self.state.engine_stop_t < 0:
                self.state.engine_stop_t = t
                self.state.engine_stop_retry_t = t
                await self.director.engine_shutdown()
            elif t - self.state.engine_stop_retry_t >= 5.0:
                self.state.engine_stop_retry_t = t
                await self.director.engine_shutdown()
            self.state.detail = "rotor winding down"
            return
        # Positive stopped evidence is preferred. Where a model publishes no rotor speed at all, forty-five seconds
        # after the stop command is the conservative timeout before securing the electrics.
        if 1.0 < rotor < 40.0 and not self.state.rotor_brake_apply_sent:
            # Rotor brake use is a low-Nr shutdown step where fitted, never a substitute for the cooldown above.
            self.state.rotor_brake_apply_sent = True
            await self.director.send("ROTOR_BRAKE_ON", 0, force=True)
            await self.director.send("ROTOR_BRAKE", 1, force=True)
        rotor_stopped = rotor <= 1.0
        timeout_stopped = self.state.engine_stop_t >= 0 and t - self.state.engine_stop_t >= 45.0
        if not (rotor_stopped or timeout_stopped):
            self.state.detail = "rotor winding down"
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
        await self.director.avionics(False)
        await self.director.beacon(False)
        await self.director.battery(False)
        self._transition(AutonomousPhase.COMPLETE, t, "flight complete")

    async def _manage_icing(self, ctx: FlightContext) -> None:
        if self.state.phase in (AutonomousPhase.SHUTDOWN, AutonomousPhase.COMPLETE, AutonomousPhase.ERROR):
            return
        own = ctx.own
        if own.temperature_c is None:
            return
        moisture = bool(own.precip or own.in_cloud or (own.visibility_m is not None and own.visibility_m < 1600.0))
        icing = moisture and -30.0 < own.temperature_c <= (10.0 if own.on_ground else 6.0)
        if icing == self.state.icing_on:
            return
        if not icing and not (not moisture or own.temperature_c >= 12.0 or own.temperature_c <= -32.0):
            return
        self.state.icing_on = icing
        engines = int(getattr(ctx.systems, "engine_count", 0) or 1) if ctx.systems is not None else 1
        await self.director.pitot_heat(icing)
        await self.director.anti_ice(icing, engines)

    def _local_qnh(self, ctx: FlightContext, icao: str | None) -> float:
        if icao and ctx.engine is not None:
            try:
                found = ctx.engine.weather.altimeter_at(icao)
                if found:
                    return float(found)
            except Exception:
                pass
        return float(getattr(ctx.own, "altimeter_setting_inhg", 0.0) or 29.92)

    async def _manage_altimeter(self, ctx: FlightContext, t: float) -> None:
        """The same regional pressure discipline as fixed-wing, with helicopter cruise counted as below transition."""
        if t - self.state.altimeter_t < 2.0:
            return
        flight = self._flight(ctx)
        origin = flight.origin if flight is not None else ""
        destination = flight.destination if flight is not None else ""
        from localtc.atc_core.region import region_for

        transition = region_for(origin or destination).transition_ft
        airport = origin if self.state.phase in (AutonomousPhase.PREFLIGHT, AutonomousPhase.TAXI_OUT,
                                                 AutonomousPhase.HOLDING_SHORT, AutonomousPhase.TAKEOFF,
                                                 AutonomousPhase.CLIMB) else destination
        target = self._local_qnh(ctx, airport or destination or origin)
        if not ctx.own.on_ground and self.state.phase in (AutonomousPhase.CLIMB, AutonomousPhase.CRUISE) \
                and ctx.own.alt_indicated_ft > transition + 250.0:
            target = 29.92
        elif not ctx.own.on_ground and self.state.phase in (AutonomousPhase.DESCENT, AutonomousPhase.APPROACH,
                                                            AutonomousPhase.LANDING):
            target = self._local_qnh(ctx, destination) if ctx.own.alt_indicated_ft < transition + 700.0 else 29.92
        if abs(ctx.own.altimeter_inhg - target) >= 0.02:
            self.state.altimeter_t = t
            await self.director.altimeter(target)

    async def _manage_transponder(self, ctx: FlightContext, t: float) -> None:
        """The assigned code and mode C, as on fixed-wing: the absence of a pilot cannot make the aircraft invisible."""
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
        flight = self._flight(ctx)
        destination = (flight.destination or "") if flight is not None else ""
        if not destination or self.state.route_destination == destination:
            return
        self.state.route_amended = bool(self.state.route_destination)
        self.state.route_destination = destination
        self.state.route_index = 0
        self.state.approach_end = None
        self.state.sink_target_ft = 0.0

    def _descent_trigger_nm(self, ctx: FlightContext) -> float:
        return 22.0

    async def tick(self, ctx: FlightContext) -> None:
        t = ctx.own.t
        dt = 0.0 if self._last_t is None else max(0.0, min(1.0, t - self._last_t))
        self._last_t = t
        self._sync_destination(ctx)
        await self._manage_icing(ctx)
        await self._manage_altimeter(ctx, t)
        await self._manage_transponder(ctx, t)
        if self.state.phase is AutonomousPhase.INIT:
            self._transition(AutonomousPhase.PREFLIGHT, t, "preflight")
        try:
            if self.state.phase is AutonomousPhase.PREFLIGHT:
                await self._preflight(ctx, t)
            elif self.state.phase is AutonomousPhase.TAXI_OUT:
                await self._taxi_out(ctx, t, dt)
            elif self.state.phase is AutonomousPhase.HOLDING_SHORT:
                await self._holding_short(ctx, t, dt)
            elif self.state.phase is AutonomousPhase.TAKEOFF:
                await self._takeoff(ctx, t, dt)
            elif self.state.phase in (AutonomousPhase.CLIMB, AutonomousPhase.CRUISE):
                await self._enroute(ctx, t, dt, self.state.phase)
                if self._destination_distance(ctx) < self._descent_trigger_nm(ctx):
                    self._transition(AutonomousPhase.DESCENT, t, "descending")
            elif self.state.phase is AutonomousPhase.DESCENT:
                await self._enroute(ctx, t, dt, self.state.phase)
                if self._destination_distance(ctx) < 8.0:
                    self._transition(AutonomousPhase.APPROACH, t, "approaching")
            elif self.state.phase is AutonomousPhase.APPROACH:
                await self._approach(ctx, t, dt)
            elif self.state.phase is AutonomousPhase.LANDING:
                await self._landing(ctx, t, dt)
            elif self.state.phase is AutonomousPhase.TAXI_IN:
                await self._taxi_in(ctx, t, dt)
            elif self.state.phase is AutonomousPhase.PARKED:
                await self._parked(ctx, t, dt)
            elif self.state.phase is AutonomousPhase.SHUTDOWN:
                await self._shutdown(ctx, t)
        except Exception:
            log.exception("Autonomous rotorcraft control failed")
            self._transition(AutonomousPhase.ERROR, t, "control error")


__all__ = ["RotorcraftFlight"]

"""Powered-lift autonomous flight: lift+cruise eVTOL, tiltrotor, gyrodyne and STOVL types.

Adapted from MeridianATC's dedicated powered-lift controller to LocalTC's event-bus architecture. The vertical parts
are position-controlled like the rotorcraft controller; the wingborne parts use the aircraft's autopilot where it has
one. The conversion is corridor-clamped rather than a step: the nacelle/vector ratio is slewed only as fast as the
aircraft's speed and height make that ratio safe.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

from localtc.autofly.fixed_wing import (AutonomousPhase, FlightContext, checklist_ready, clearance_ok, clamp,
                                        shutdown_cutoff_allowed, signed_diff)
from localtc.autofly.fms_sync import sync_direct
from localtc.autofly.performance import Performance
from localtc.autofly.rotorcraft import M_PER_KT, RotorcraftFlight, RotorcraftState
from localtc.sim_api.geo import angle_diff, bearing_deg, haversine_nm

log = logging.getLogger(__name__)


@dataclass
class PoweredLiftState(RotorcraftState):
    vtol_kind: str = "lift_cruise"  # lift_cruise, tiltrotor, gyrodyne, multicopter, stovl
    is_electric: bool = False
    transition_kt: float = 95.0
    vector_ratio: float = 1.0  # 0 forward wingborne, 1 vertical lift
    vector_t: float = 0.0
    conversion: str = ""  # "", "outbound", "inbound"
    conversion_t: float = 0.0
    ap_engaged: bool = False
    ap_tried_t: float = 0.0
    manual_flight: bool = False
    land_hdg: float | None = None
    configured: bool = False
    fms_initial_done: bool = False
    fms_vector_heading: float | None = None
    route_target_ident: str = ""


class PoweredLiftFlight(RotorcraftFlight):
    """One powered-lift leg, with the conversion owned explicitly rather than flown as a fixed-wing compromise."""

    def __init__(self, director, perf: Performance) -> None:
        super().__init__(director, perf)
        self.state = PoweredLiftState()
        self.state.transition_kt = max(95.0, perf.rotate_kt + 20.0)

    def _transition(self, phase: AutonomousPhase, t: float, detail: str = "") -> None:
        if self.state.phase != phase:
            log.info("Autonomous powered lift: %s%s", phase, f" ({detail})" if detail else "")
        self.state.phase = phase
        self.state.phase_t = t
        self.state.detail = detail

    def _configure(self, ctx: FlightContext) -> None:
        if self.state.configured:
            return
        self.state.configured = True
        identity = ctx.identity
        model = (getattr(identity, "atc_model", "") or "").strip().upper()
        title = f"{getattr(identity, 'title', '') or ''} {getattr(identity, 'atc_model', '') or ''}".lower()
        if model in ("HAR", "AV8B") or (model == "F35" and ("f35b" in title.replace(" ", "") or "stovl" in title)) \
                or any(word in title for word in ("harrier", "av8", "av-8", "av8b")):
            self.state.vtol_kind = "stovl"
        elif model in ("V22", "A609", "AW69") or any(word in title for word in ("osprey", "v-22", "v22", "aw609", "aw 609", "tiltrotor")):
            self.state.vtol_kind = "tiltrotor"
        elif model in ("VOLO", "VOL") or any(word in title for word in ("volocity", "volocopter", "multicopter", "hexacopter", "octocopter")):
            self.state.vtol_kind = "multicopter"
        elif model == "ROTO" or any(word in title for word in ("rotodyne", "gyrodyne", "compound helicopter")):
            self.state.vtol_kind = "gyrodyne"
        self.state.is_electric = model in ("ALIA", "A250", "JAS4", "MDNT", "JBY4", "AMID", "ES30", "VOLO") or \
            any(word in title for word in ("evtol", "electric", "joby", "midnight", "alia", "volocity", "volocopter", "jetson", "es-30", "es30"))

    async def _preflight(self, ctx: FlightContext, t: float) -> None:
        """Rotor start with the electric powered-lift evidence Meridian uses, not combustion-only proof."""
        if not ctx.own.on_ground:
            self._transition(AutonomousPhase.CRUISE, t, "joined in flight")
            return
        self._configure(ctx)
        systems = ctx.systems
        if systems is not None and not systems.battery:
            await self.director.battery(True)
        await self.director.parking_brake(True)
        await self.director.avionics(True)
        await self.director.nav_lights(True)
        await self.director.beacon(True)
        await self.director.seatbelt(True)
        await self.director.pitot_heat(True)
        if not ctx.own.engine_running:
            if not checklist_ready(self, ctx, "preflight", t) or not checklist_ready(self, ctx, "before_start", t):
                self.state.detail = "running the before-start checklist"
                return
            if not self.state.rotor_brake_release_sent:
                await self.director.send("ROTOR_BRAKE_OFF", 0, force=True)
                await self.director.send("ROTOR_BRAKE", 0, force=True)
                self.state.rotor_brake_release_sent = True
            if not self.state.rotor_governor_sent:
                await self.director.send("ROTOR_GOV_SWITCH_SET", 1, force=True)
                self.state.rotor_governor_sent = True
            if t - self.state.phase_t > 2.0 and not self.state.engine_start_sent:
                await self.director.engine_start()
                if not self.state.is_electric:
                    engines = int(getattr(ctx.systems, "engine_count", 0) or 1) if ctx.systems is not None else 1
                    for engine in range(1, max(1, min(4, engines)) + 1):
                        await self.director.starter(engine, True)
                self.state.engine_start_sent = True
                self.state.engine_start_t = t
            if self.state.is_electric:
                # A battery-electric machine has no combustion to prove: bus power, the commanded start, and time are
                # the only honest start evidence most simulators publish for one.
                if self.state.engine_start_sent and t - self.state.engine_start_t >= 18.0:
                    if not checklist_ready(self, ctx, "after_start", t):
                        self.state.detail = "running the after-start checklist"
                        return
                    self._transition(AutonomousPhase.TAXI_OUT, t, "electric motors ready")
                    return
            elif self.state.engine_start_sent and t - self.state.engine_start_t > 30.0:
                self._transition(AutonomousPhase.ERROR, t, "the rotor did not start")
                return
            self.state.detail = "starting the motors" if self.state.is_electric else "starting the rotor"
            return
        rotor_pct = float(getattr(ctx.systems, "rotor_rpm_pct", 0.0) or 0.0) if ctx.systems is not None else 0.0
        if ctx.own.engine_running and not self.state.is_electric:
            engines = int(getattr(ctx.systems, "engine_count", 0) or 1) if ctx.systems is not None else 1
            for engine in range(1, max(1, min(4, engines)) + 1):
                await self.director.starter(engine, False)
        spin_s = t - (self.state.engine_start_t or self.state.phase_t)
        if not self.state.is_electric and rotor_pct < 80.0 and spin_s < 35.0:
            self.state.detail = "rotor spinning up"
            return
        if not checklist_ready(self, ctx, "after_start", t):
            self.state.detail = "running the after-start checklist"
            return
        self._transition(AutonomousPhase.TAXI_OUT, t, "ready to lift")

    # --- conversion corridor ------------------------------------------------------------------------------------

    def _corridor_points(self) -> list[tuple[float, float, float]]:
        tr = max(60.0, self.state.transition_kt)
        cr_max = max(self.perf.cruise_kt * 1.3, tr + 50.0)
        return [(1.0, 0.0, tr), (0.0, tr * 0.85, cr_max)]

    def _corridor_max_ratio(self, ias_kt: float, *, outbound: bool) -> float:
        """The continuous conversion-corridor boundary at this indicated speed."""
        pts = self._corridor_points()
        if outbound:
            if ias_kt >= pts[-1][1]:
                return pts[-1][0]
            if ias_kt <= pts[0][1]:
                return pts[0][0]
            for hi, lo in zip(pts, pts[1:], strict=False):
                r_hi, mn_hi = hi[0], hi[1]
                r_lo, mn_lo = lo[0], lo[1]
                if mn_hi <= ias_kt < mn_lo:
                    span = mn_lo - mn_hi
                    frac = (ias_kt - mn_hi) / span if span > 0.0 else 1.0
                    return clamp(r_hi + frac * (r_lo - r_hi), 0.0, 1.0)
            return pts[-1][0]
        if ias_kt <= pts[0][2]:
            return pts[0][0]
        if ias_kt >= pts[-1][2]:
            return pts[-1][0]
        for hi, lo in zip(pts, pts[1:], strict=False):
            r_hi, mx_hi = hi[0], hi[2]
            r_lo, mx_lo = lo[0], lo[2]
            if mx_hi < ias_kt <= mx_lo:
                span = mx_lo - mx_hi
                frac = (mx_lo - ias_kt) / span if span > 0.0 else 0.0
                return clamp(r_lo + frac * (r_hi - r_lo), 0.0, 1.0)
        return pts[-1][0]

    def _corridor_clamp(self, target: float, ias_kt: float, agl_ft: float) -> float:
        if self.state.vtol_kind == "multicopter":
            # No wing ever carries a multicopter: the wingborne corridor constrains nothing. The low-height floor
            # remains: do not commit to forward thrust close enough to the ground for the sink to be unrecoverable.
            return max(target, 0.5) if target < 0.5 and agl_ft < 30.0 else clamp(target, 0.0, 1.0)
        current = clamp(self.state.vector_ratio, 0.0, 1.0)
        if target < 0.5 and self.state.vtol_kind != "stovl" and agl_ft < 30.0:
            target = max(target, 0.5)
        if target < current:
            allowed = self._corridor_max_ratio(ias_kt, outbound=True)
            return max(target, min(current, allowed))
        if target > current:
            allowed = self._corridor_max_ratio(ias_kt, outbound=False)
            return min(target, max(current, allowed))
        return clamp(target, 0.0, 1.0)

    async def _set_vector(self, ctx: FlightContext, target: float, rate_per_s: float = 0.2, *, corridor: bool = False) -> float:
        own = ctx.own
        last = self.state.vector_t
        dt = 0.25 if not last else max(0.0, min(1.0, own.t - last))
        self.state.vector_t = own.t
        if corridor:
            target = self._corridor_clamp(target, own.ias_kt, own.alt_agl_ft)
        current = self.state.vector_ratio
        step = rate_per_s * dt
        ratio = target if abs(target - current) <= step else current + (step if target > current else -step)
        self.state.vector_ratio = clamp(ratio, 0.0, 1.0)
        if self.state.vtol_kind != "gyrodyne":
            await self.director.thrust_vector(self.state.vector_ratio)
        return self.state.vector_ratio

    # --- vertical-mode control ------------------------------------------------------------------------------------

    def _uses_collective(self, ctx: FlightContext) -> bool:
        if self.state.vtol_kind in ("tiltrotor", "gyrodyne"):
            return True  # the architecture says collective even where MSFS does not publish its position back
        systems = ctx.systems
        return systems is not None and getattr(systems, "collective_ratio", None) is not None

    async def _vertical_thrust(self, ctx: FlightContext, demand: float) -> None:
        demand = clamp(demand, 0.0, 1.0)
        if self._uses_collective(ctx):
            if demand <= 0.0 and ctx.own.on_ground:
                await self.director.throttle(0.0)
                await self.director.collective(0.0)
            else:
                await self.director.throttle(1.0)
                await self.director.collective(demand)
        else:
            await self.director.throttle(demand)

    async def _fly_toward(self, ctx: FlightContext, target: tuple[float, float] | None, altitude_ft: float,
                          speed_kt: float, dt: float, heading: float | None = None) -> float:
        # The inherited hover-taxi and rotor pre/post-landing helpers all steer through this method. Powered lift
        # keeps the same position loop but chooses throttle or collective by what the type actually has.
        return await self._fly_vertical(ctx, target, altitude_ft, speed_kt, dt, heading)

    async def _fly_vertical(self, ctx: FlightContext, target: tuple[float, float] | None, altitude_ft: float,
                            speed_kt: float, dt: float, heading: float | None = None) -> float:
        """Rotorcraft-style position control, with powered-lift vertical thrust rather than always collective."""
        own = ctx.own
        self._estimate_velocity(own)
        ve, vn = self._velocity_ms
        lat, lon = target if target is not None else (own.lat, own.lon)
        dist_m = haversine_nm(own.lat, own.lon, lat, lon) * 1852.0
        if target is None or dist_m < 1.0:
            desired_e = desired_n = 0.0
        else:
            bearing = math.radians(bearing_deg(own.lat, own.lon, lat, lon))
            speed_ms = min(speed_kt * M_PER_KT, max(1.2, dist_m / 7.0))
            desired_e, desired_n = math.sin(bearing) * speed_ms, math.cos(bearing) * speed_ms
        if heading is None:
            heading = bearing_deg(own.lat, own.lon, lat, lon) if target is not None and dist_m > 30.0 else own.hdg_true
        hdg = math.radians(own.hdg_true)
        forward = ve * math.sin(hdg) + vn * math.cos(hdg)
        right = ve * math.cos(hdg) - vn * math.sin(hdg)
        desired_forward = desired_e * math.sin(hdg) + desired_n * math.cos(hdg)
        desired_right = desired_e * math.cos(hdg) - desired_n * math.sin(hdg)
        longitudinal = clamp(-(desired_forward - forward) * 0.040, -0.42, 0.42)
        lateral = clamp((desired_right - right) * 0.040, -0.42, 0.42)
        if dist_m < 8.0 and speed_kt < 3.0:
            longitudinal *= 0.35
            lateral *= 0.35
        # Tiltrotor models variously wire vertical-mode attitude to cyclic or to the ordinary fixed-wing axes.
        # Sending both small, consistent demands lets the model use the channel it actually owns.
        await self.director.cyclic(lateral, longitudinal, own.t)
        await self.director.aileron(lateral * 0.55, own.t)
        await self.director.elevator(longitudinal * 0.55, own.t)
        yaw = clamp(signed_diff(heading, own.hdg_true) / 35.0, -0.55, 0.55)
        await self.director.pedals(yaw, own.t)
        await self.director.rudder(yaw * 0.45, own.t)
        height_error = altitude_ft - own.alt_msl_ft
        want_vs = clamp(height_error * 2.2, -self.perf.descend_fpm, self.perf.climb_fpm)
        collective = self.collective_pid.update(want_vs - own.vs_fpm, dt, measurement=own.vs_fpm)
        await self._vertical_thrust(ctx, collective)
        return dist_m

    async def _shutdown(self, ctx: FlightContext, t: float) -> None:
        """Powered-lift shutdown as Meridian owns it: cutoff evidence first, electrics only after the card settles."""
        if not self.state.shutdown_sent:
            self.state.shutdown_sent = True
            self.state.shutdown_t = t
            await self.director.throttle(0.0)
            await self.director.center_controls(t)
            if not ctx.own.parking_brake_trap:
                await self.director.parking_brake(True)
            await self.director.strobe(False)
            await self.director.landing_lights(False)
            self.state.detail = "shutting down"
            return
        if ctx.own.engine_running and not self.state.is_electric:
            if not shutdown_cutoff_allowed(self, ctx, t):
                self.state.detail = "running the shutdown checklist"
                return
            if self.state.engine_stop_t < 0:
                self.state.engine_stop_t = t
                self.state.engine_stop_retry_t = t
                await self.director.engine_shutdown()
            elif t - self.state.engine_stop_retry_t >= 5.0:
                self.state.engine_stop_retry_t = t
                await self.director.engine_shutdown()
            self.state.detail = "engine winding down"
            return
        # An electric type has no combustion flag worth waiting for; a stopped command and the settled shutdown card
        # are the securing evidence. Combustion types reach here only once the sim says the engine is actually out.
        if not checklist_ready(self, ctx, "shutdown", t):
            self.state.detail = "finishing the shutdown checklist"
            return
        unfinished = [status for status in (ctx.checklists or {}).values() if status not in ("completed", "skipped")]
        if unfinished:
            self.state.detail = "waiting for the remaining checklist items"
            return
        await self.director.avionics(False)
        await self.director.battery(False)
        self._transition(AutonomousPhase.COMPLETE, t, "shutdown complete")

    # --- departure and conversion --------------------------------------------------------------------------------

    async def _takeoff(self, ctx: FlightContext, t: float, dt: float) -> None:
        self._configure(ctx)
        own = ctx.own
        end = self.state.runway_end
        field = self._field_elevation(ctx, out=True)
        heading = end.heading_true if end is not None else own.hdg_true
        if self.state.vtol_kind == "stovl" and own.on_ground:
            # A STOVL jet makes a short rolling takeoff with the vector partly aft, not a helicopter departure.
            await self._set_vector(ctx, 0.5, rate_per_s=0.5)
            await self.director.parking_brake(False)
            await self.director.brakes(0.0)
            await self.director.throttle(1.0)
            error = signed_diff(heading, own.hdg_true)
            await self.director.rudder(clamp(error / 35.0, -0.35, 0.35), t)
            if own.ias_kt >= self.perf.rotate_kt:
                await self.director.elevator(0.22, t)
            self.state.detail = "rolling takeoff"
            return
        if self.state.vtol_kind == "stovl" and own.alt_agl_ft < 250.0:
            await self._set_vector(ctx, 0.35, rate_per_s=0.2, corridor=True)
            await self.director.throttle(1.0)
            await self.director.elevator(0.12, t)
            self.state.detail = "accelerating in ground effect"
            return
        if self.state.conversion != "outbound":
            await self._set_vector(ctx, 1.0, rate_per_s=0.4)
            await self.director.parking_brake(False)
            await self._fly_vertical(ctx, None, field + 45.0, 0.0, dt, heading=heading)
            if own.alt_agl_ft >= 30.0 or (not own.on_ground and t - self.state.phase_t > 15.0):
                self.state.conversion = "outbound"
                self.state.conversion_t = t
                self.state.detail = "converting to wingborne flight"
            else:
                self.state.detail = "lifting vertically"
            return

        ratio = await self._set_vector(ctx, 0.0, rate_per_s=0.15, corridor=True)
        await self.director.throttle(0.95 if own.ias_kt < self.state.transition_kt else 0.88)
        err = signed_diff(heading, own.hdg_true)
        await self.director.aileron(clamp((clamp(err * 0.8, -18.0, 18.0) - own.bank_deg) * 0.025, -0.3, 0.3), t)
        await self.director.rudder(clamp(err / 90.0, -0.1, 0.1), t)
        want_vs = 700.0
        elevator = clamp((want_vs - own.vs_fpm) * 0.00012, -0.16, 0.22)
        await self.director.elevator(elevator, t)
        if ctx.systems is not None and getattr(ctx.systems, "flaps_positions", 0) and own.ias_kt > self.perf.rotate_kt + 15.0:
            await self.director.flaps(0.0)
        if ctx.systems is not None and ctx.systems.gear_pct > 0.2 and own.ias_kt > self.state.transition_kt * 0.8:
            await self.director.gear(False)
        if own.ias_kt >= self.state.transition_kt and ratio <= 0.05:
            self.state.conversion = ""
            self._transition(AutonomousPhase.CLIMB, t, "wingborne, climbing")

    def _descent_trigger_nm(self, ctx: FlightContext) -> float:
        flight = self._flight(ctx)
        geo = self._geometry(ctx, flight.destination if flight is not None else None)
        field = getattr(getattr(geo, "airport", None), "elev_ft", 0.0) or 0.0
        return max(6.0, max(0.0, ctx.own.alt_indicated_ft - (field + 500.0)) / 1000.0 * 3.0)

    # --- wingborne flight -----------------------------------------------------------------------------------------

    async def _wingborne(self, ctx: FlightContext, t: float, dt: float, phase: AutonomousPhase, *,
                         altitude_override: float | None = None, speed_override: float | None = None,
                         heading_override: float | None = None) -> None:
        own = ctx.own
        flight = self._flight(ctx)
        target = self._route_target(ctx)
        a = ctx.engine.state.assignments if ctx.engine is not None else None
        altitude = float(a.altitude_ft or a.cruise_ft or getattr(flight, "cruise_ft", 0) or 0) if a is not None else 0.0
        if altitude <= 0.0:
            altitude = max(own.alt_msl_ft + 800.0, self._field_elevation(ctx, out=False) + self.perf.pattern_agl_ft)
        speed = float(a.speed_kt or 0) if a is not None else 0.0
        speed = speed or (self.perf.climb_kt if phase in (AutonomousPhase.CLIMB, AutonomousPhase.TAKEOFF)
                          else min(self.perf.cruise_kt, 240.0) if phase is AutonomousPhase.DESCENT else self.perf.cruise_kt)
        if altitude_override is not None:
            altitude = altitude_override
        if speed_override is not None:
            speed = speed_override
        heading = float(a.heading) if a is not None and a.heading is not None else None
        hold = getattr(ctx.engine, "hold", None) if ctx.engine is not None else None
        holding_active = hold is not None and getattr(hold, "state", "") in ("cleared", "entering", "holding")
        if holding_active:
            from localtc.autofly.holds import timed_hold_heading

            heading = timed_hold_heading(self.state, ctx.own, hold, t)
            altitude = float(hold.altitude_ft or altitude)
            speed = min(speed, float(getattr(hold, "tas_kt", 0.0) or speed))
            self.state.detail = f"holding at {hold.fix}"
        elif self.state.hold_segment:
            self.state.hold_segment = ""
        if heading is None and target is not None:
            heading = bearing_deg(own.lat, own.lon, *target)
        heading = own.hdg_true if heading is None else heading
        if heading_override is not None:
            heading = heading_override
        avoid_hdg, avoid_speed, avoid_why = self._traffic_avoidance(ctx)
        if avoid_hdg or avoid_speed:
            heading = (heading + avoid_hdg) % 360.0
            speed = max(35.0, speed + avoid_speed)
            self.state.detail = avoid_why
        vector = float(a.heading) if a is not None and a.heading is not None else None
        await sync_direct(ctx, self.director, self.state, vector=vector,
                          initial=phase in (AutonomousPhase.CLIMB, AutonomousPhase.CRUISE))
        await self._set_vector(ctx, 0.0, rate_per_s=0.25, corridor=True)
        use_ap = ctx.use_autopilot and not self.state.manual_flight
        if use_ap:
            if not self.state.ap_engaged:
                await self.director.center_controls(t)
                await self.director.autopilot(True)
                self.state.ap_engaged = True
                self.state.ap_tried_t = self.state.ap_tried_t or t
            await self.director.heading(heading)
            await self.director.altitude(altitude)
            await self.director.speed(speed)
            if abs(own.alt_indicated_ft - altitude) > 200.0:
                vs = clamp((altitude - own.alt_indicated_ft) * 3.5, -self.perf.descend_fpm, self.perf.climb_fpm)
                await self.director.vertical_speed(vs)
            else:
                await self.director.altitude_hold()
            if ctx.systems is not None and not ctx.systems.athr_armed:
                lever = clamp(0.55 + (speed - own.ias_kt) * 0.012, 0.15, 0.95)
                await self.director.throttle(lever)
            if self.state.ap_tried_t and t - self.state.ap_tried_t > 5.0 and ctx.systems is not None and not ctx.systems.ap_master:
                self.state.manual_flight = True
                self.state.ap_engaged = False
            return
        if ctx.systems is not None and ctx.systems.ap_master:
            await self.director.autopilot(False)
            self.state.ap_engaged = False
        # Direct-control fallback: the same proportional wingborne loop the stock autopilot is asked to perform.
        err = signed_diff(heading, own.hdg_true)
        bank = clamp(err * 0.8, -22.0, 22.0)
        await self.director.aileron(clamp((bank - own.bank_deg) * 0.03, -0.35, 0.35), t)
        want_vs = clamp((altitude - own.alt_indicated_ft) * 3.0, -self.perf.descend_fpm, self.perf.climb_fpm)
        await self.director.elevator(clamp((want_vs - own.vs_fpm) * 0.00012, -0.2, 0.28), t)
        await self.director.throttle(clamp(0.55 + (speed - own.ias_kt) * 0.012, 0.1, 0.95))

    async def _enroute(self, ctx: FlightContext, t: float, dt: float, phase: AutonomousPhase) -> None:
        if not self.state.ap_engaged and self.state.vector_ratio > 0.05:
            # A descent can begin while the conversion is still finishing; the corridor owns the order, not the phase.
            ratio = await self._set_vector(ctx, 0.0, rate_per_s=0.15, corridor=True)
            if ratio > 0.05:
                await self.director.throttle(0.9)
                return
        await self._wingborne(ctx, t, dt, phase)

    # --- arrival, conversion back, and vertical landing -----------------------------------------------------------

    async def _approach(self, ctx: FlightContext, t: float, dt: float) -> None:
        own = ctx.own
        flight = self._flight(ctx)
        geo = self._geometry(ctx, flight.destination if flight is not None else None)
        if geo is None:
            self.state.detail = "waiting for destination airport data"
            return
        end = self.state.approach_end
        if end is None:
            a = ctx.engine.state.assignments if ctx.engine is not None else None
            end = geo.end(a.arrival_runway) if a is not None and a.arrival_runway else None
            if end is None and geo.ends:
                end = min(geo.ends, key=lambda e: angle_diff(e.heading_true, own.wind_dir_true))
            self.state.approach_end = end
        if end is None:
            self.state.detail = "no landing runway"
            return
        threshold = geo.frame.to_latlon(*end.threshold)
        dist_m = haversine_nm(own.lat, own.lon, *threshold) * 1852.0
        field = end.runway.runway.elev_ft or geo.airport.elev_ft

        if self.state.conversion != "inbound" and self.state.vector_ratio < 0.9:
            # Wingborne descent to conversion altitude/position, then the powered-lift conversion is flown explicitly.
            profile_alt = field + max(500.0, dist_m / 1852.0 * 318.0)
            target_speed = min(max(self.state.transition_kt + 10.0, 100.0), self._corridor_points()[0][2])
            if dist_m > 2.5 * 1852.0 and own.alt_agl_ft > 700.0:
                await self._wingborne(ctx, t, dt, AutonomousPhase.DESCENT, altitude_override=profile_alt,
                                      speed_override=target_speed,
                                      heading_override=bearing_deg(own.lat, own.lon, *threshold))
                self.state.detail = "descending wingborne"
                return
            self.state.conversion = "inbound"
            self.state.conversion_t = t
            if self.state.ap_engaged:
                await self.director.autopilot(False)
                await self.director.center_controls(t)
                self.state.ap_engaged = False
            if getattr(self.perf, "retractable_gear", True) and ctx.systems is not None and ctx.systems.gear_pct < 0.8:
                await self.director.gear(True)

        ratio = await self._set_vector(ctx, 1.0, rate_per_s=0.15, corridor=True)
        await self.director.throttle(0.45 if own.ias_kt > 40.0 else 0.52)
        err = signed_diff(end.heading_true, own.hdg_true)
        await self.director.aileron(clamp((clamp(err * 0.7, -15.0, 15.0) - own.bank_deg) * 0.025, -0.25, 0.25), t)
        await self.director.elevator(clamp((own.ias_kt - 45.0) * 0.005, -0.25, 0.25), t)
        if own.on_ground:
            self._transition(AutonomousPhase.LANDING, t, "down during conversion")
            return
        ready = (own.ias_kt <= 45.0 and ratio >= 0.90) or (own.alt_agl_ft <= 80.0 and ratio >= 0.70) \
            or t - (self.state.conversion_t or t) > 75.0
        if not ready:
            self.state.detail = "converting to vertical lift"
            return
        if not checklist_ready(self, ctx, "before_landing", t):
            if own.alt_agl_ft < 150.0:
                await self._fly_vertical(ctx, (own.lat, own.lon), max(own.alt_msl_ft, field + 120.0), 0.0, dt,
                                         heading=end.heading_true)
            self.state.detail = "holding in the conversion, running the before-landing checklist"
            return
        if dist_m < 3.0 * 1852.0 and not clearance_ok(ctx.engine, "landing"):
            if own.alt_agl_ft < 180.0:
                await self._fly_vertical(ctx, (own.lat, own.lon), max(own.alt_msl_ft, field + 120.0), 0.0, dt,
                                         heading=end.heading_true)
            self.state.detail = "holding in the conversion, waiting for landing clearance"
            return
        self._transition(AutonomousPhase.LANDING, t, "vertical landing")

    async def _landing(self, ctx: FlightContext, t: float, dt: float) -> None:
        own = ctx.own
        end = self.state.approach_end or self.state.runway_end
        flight = self._flight(ctx)
        geo = self._geometry(ctx, flight.destination if flight is not None else None)
        # Meridian treats the vertical landing as a pad-positioning problem at the airport reference, not a fixed-wing
        # rollout at the runway threshold. The runway end still supplies the stabilization heading while inbound.
        target = (geo.airport.lat, geo.airport.lon) if geo is not None else None
        elevation = (geo.airport.elev_ft if geo is not None else 0.0) or self._field_elevation(ctx, out=False)
        if own.on_ground:
            await self._set_vector(ctx, 1.0, rate_per_s=0.5)
            await self._vertical_thrust(ctx, 0.0)
            await self.director.brakes(1.0)
            await self.director.center_controls(t)
            if not self.state.landed_since:
                self.state.landed_since = t
            if t - self.state.landed_since > 3.0:
                self._transition(AutonomousPhase.TAXI_IN, t, "down, air-taxiing to parking")
            return
        await self._set_vector(ctx, 1.0, rate_per_s=0.4)
        dist_m = haversine_nm(own.lat, own.lon, *target) * 1852.0 if target is not None else math.inf
        speed_target = max(0.0, min(30.0, dist_m / 15.0)) if math.isfinite(dist_m) else 0.0
        over_spot = dist_m < 120.0
        slow = own.ias_kt <= max(15.0, speed_target + 5.0)
        if not self.state.sink_target_ft:
            self.state.sink_target_ft = own.alt_msl_ft
        if math.isfinite(dist_m) and not over_spot:
            height = max(own.alt_msl_ft, elevation + (60.0 if own.alt_agl_ft < 60.0 else 100.0))
        elif slow or not math.isfinite(dist_m):
            self.state.sink_target_ft -= (300.0 if own.alt_agl_ft > 25.0 else 100.0) / 60.0 * max(0.05, dt)
            height = max(elevation + 4.0, self.state.sink_target_ft)
        elif own.ias_kt <= 22.0 and over_spot:
            self.state.sink_target_ft -= 150.0 / 60.0 * max(0.05, dt)
            height = max(elevation + 4.0, self.state.sink_target_ft)
        else:
            height = own.alt_msl_ft
        heading = end.heading_true if end is not None else (self.state.land_hdg or own.hdg_true)
        if self.state.land_hdg is None and (not math.isfinite(dist_m) or dist_m < 60.0):
            self.state.land_hdg = heading
        await self._fly_vertical(ctx, target, height, speed_target, dt, heading=heading)
        self.state.detail = "descending vertically to the pad"


__all__ = ["PoweredLiftFlight", "PoweredLiftState"]

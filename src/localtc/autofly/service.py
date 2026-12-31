"""The autonomous first officer as a LocalTC event-bus service."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Callable

from localtc.atc_core.facilities import channel_khz
from localtc.bus import EventBus
from localtc.config import AutoflyConfig
from localtc.crew.profiles import for_aircraft
from localtc.sim_api import AircraftIdentity, AircraftSystems, AircraftVars, BusEvent, ChecklistState, CrewSpeech, FlightPlanData, NavaidData, OwnshipState, RequestFlightPlan, SetComFrequency, SimLifecycle, SimSource, TrafficSnapshot, WatchVars

from .director import FlightDirector
from .fixed_wing import AutonomousPhase, ChainPlan, FixedWingFlight, FlightContext, aircraft_type_code, choose_chain_destination
from .performance import apply_msfs_aircraft_config, classify, is_helicopter, is_powered_lift, performance_for
from .powered_lift import PoweredLiftFlight
from .rotorcraft import RotorcraftFlight

log = logging.getLogger(__name__)

def _fixes_fingerprint(fixes) -> tuple:
    return tuple((fix.ident.upper(), round(fix.lat, 5), round(fix.lon, 5), int(fix.alt_ft or 0)) for fix in fixes)


def _fms_fingerprint(event: FlightPlanData) -> tuple:
    return _fixes_fingerprint(event.fixes)


RADIO_TUNE_GRACE_S = 8.0    # the radio copilot's own tune and check-in go first; the FO is the backstop
RADIO_TUNE_RETRY_S = 4.0    # a write the sim didn't take is written again
RADIO_PILOT_HOLD_S = 90.0   # the captain on the knob wins for a while, not forever: the flight needs the radio


class AutonomousService:
    """Consumes simulator state, flies the aircraft through the simulator command layer, publishes its status.

    ``engine_getter`` returns the live AtcEngine (or None before it exists). ``chain_reset`` prepares a chained
    leg; it is deliberately outside the aircraft controller, because resetting ATC is an application concern.
    """

    def __init__(
        self,
        bus: EventBus,
        source: SimSource,
        cfg: AutoflyConfig,
        engine_getter: Callable[[], object | None],
        chain_reset: Callable[[ChainPlan], bool] | None = None,
        emergency_want: Callable[[str, float], None] | None = None,
        ground_getter: Callable[[], object | None] | None = None,
        aircraft_config_loader: Callable[[str], object] | None = None,
        profiles: tuple = (),
        deck: object | None = None,
        sim_plan_adopter: Callable[[object], None] | None = None,
    ) -> None:
        self.bus = bus
        self.source = source
        self.cfg = cfg
        self.engine_getter = engine_getter
        self.chain_reset = chain_reset
        self.emergency_want = emergency_want
        self.ground_getter = ground_getter
        self.aircraft_config_loader = aircraft_config_loader
        self.profiles = tuple(profiles or ())
        self.deck = deck
        self.sim_plan_adopter = sim_plan_adopter
        self._profile_watch: tuple[str, ...] = ()
        self.director = FlightDirector(source.send)
        self.enabled = cfg.enabled
        # High-rate frames on a bounded drop-oldest queue (fresh beats queued), rare events on an unbounded one:
        # a stalled first minute must not lose the once-per-flight AircraftIdentity to a burst of ownship.
        self._frames = bus.subscribe(OwnshipState, TrafficSnapshot, maxsize=32)
        self._inputs = bus.subscribe(AircraftSystems, AircraftIdentity, AircraftVars, ChecklistState, NavaidData, FlightPlanData)
        self._own: OwnshipState | None = None
        self._systems: AircraftSystems | None = None
        self._identity: AircraftIdentity | None = None
        self._traffic: tuple = ()
        self._navaids: dict[tuple[str, str], NavaidData] = {}
        self._sim_fms: FlightPlanData | None = None
        self._sim_plan_fp: tuple | None = None
        self._fms_route_upload_fp: tuple | None = None
        self._fms_write_protect_until = 0.0
        self._next_fms_request = 0.0
        self._checklists: dict[str, str] = {}  # checklist id -> latest runner status
        self._checklist_phase_cards: dict[str, dict[str, str]] = {}  # phase -> checklist id -> latest status
        self._checklist_cards: dict[str, tuple[str, tuple[dict, ...]]] = {}
        self._controller: FixedWingFlight | RotorcraftFlight | PoweredLiftFlight | None = None
        self._kind = ""
        self._last_status: tuple | None = None
        self._chain_wait_started = 0.0
        self._chain_exclusions: list[str] = []
        self._chain_leg = 1
        self._chain_plan: ChainPlan | None = None
        self._chain_fuel_target_lb = 0.0
        self._chain_ground_requested = False
        self._chain_service_stage = 0
        self._chain_gsx_fuel = False
        self._chain_direct_refuel = False
        self._chain_service_asked_t: dict[str, float] = {}
        self._handoff_ap_was_on = False
        self._emergency_declared = ""
        # The radio the calls go out on, kept on the frequency ATC last sent the flight to.
        self._radio_want: tuple[float, float] | None = None  # (wanted mhz, armed t)
        self._radio_try_t = 0.0
        self._radio_seen_khz: int | None = None
        self._radio_pilot_t = 0.0

    async def set_enabled(self, enabled: bool) -> None:
        was_enabled = self.enabled
        if enabled and not was_enabled:
            self._handoff_ap_was_on = bool(self._systems and self._systems.ap_master)
        self.enabled = enabled
        if not enabled:
            if was_enabled:
                if not self._handoff_ap_was_on:
                    await self.director.autopilot(False)
                await self.director.release_overrides(int(getattr(self._systems, "engine_count", 0) or 0))
            self._controller = None
            self._publish_status(False, "off", "released to the pilot")

    async def close(self) -> None:
        await self.set_enabled(False)

    async def run(self) -> None:
        # Both loops in one group: a failure in either ends the service (and is logged), never flies on half a feed.
        async with asyncio.TaskGroup() as tasks:
            tasks.create_task(self._run_frames())
            tasks.create_task(self._run_events())

    async def _run_events(self) -> None:
        async for event in self._inputs:
            await self._handle(event)

    async def _run_frames(self) -> None:
        async for event in self._frames:
            if isinstance(event, OwnshipState):
                self._own = event
                await self._tick()
            elif isinstance(event, TrafficSnapshot):
                self._traffic = event.targets

    async def _handle(self, event: BusEvent) -> None:
        if isinstance(event, AircraftSystems):
            self._systems = event
        elif isinstance(event, FlightPlanData):
            self._sim_fms = event
            if event.fixes and (event.own or any(fix.ident.upper() == "PPOS" for fix in event.fixes)):
                # The echo of the direct-to upload is evidence that the box took it, not a new pilot-filed plan.
                self._sim_plan_fp = _fms_fingerprint(event)
        elif isinstance(event, AircraftVars):
            self.director.aircraft_vars.update(event.values)
        elif isinstance(event, ChecklistState):
            if event.checklist:
                self._checklists[event.checklist] = event.status
            if event.phase:
                self._checklist_phase_cards.setdefault(event.phase, {})[event.checklist or event.phase] = event.status
            try:
                data = json.loads(event.data) if event.data else {}
                lines = tuple(data.get("lines", ()) or ())
                if lines:
                    self._checklist_cards[event.checklist] = (event.phase, lines)
            except (TypeError, ValueError):
                pass
        elif isinstance(event, NavaidData):
            if event.freq_mhz:
                self._navaids[(event.ident.upper(), event.runway.upper())] = event
                self._navaids[(event.ident.upper(), "")] = event
        elif isinstance(event, AircraftIdentity):
            self._identity = event
            self.director.profile = for_aircraft(list(self.profiles), event.title, event.atc_model)
            if self.director.profile.watch != self._profile_watch:
                self._profile_watch = self.director.profile.watch
                if self._profile_watch:
                    await self.source.send(WatchVars(names=self._profile_watch, owner="autofly"))
            # The aircraft changing means the old control laws, chain and authored checklists are no longer valid.
            self._controller = None
            self._checklists.clear()
            self._checklist_phase_cards.clear()
            self._checklist_cards.clear()
            self._emergency_declared = ""
            self.director.reset()

    def _publish_status(self, active: bool, phase: str, detail: str) -> None:
        key = (active, phase, detail, self._kind, self._chain_leg)
        if key == self._last_status:
            return
        self._last_status = key
        flight = self.engine_getter().state.flight if self.engine_getter() is not None else None
        from localtc.sim_api.events import AutonomousStatus

        self.bus.publish(AutonomousStatus(
            t=self.source.clock.now(),
            active=active, phase=phase, detail=detail, aircraft_kind=self._kind or "fixed_wing",
            origin=(flight.origin or "") if flight is not None else "",
            destination=(flight.destination or "") if flight is not None else "",
            leg=self._chain_leg,
        ))

    def _make_controller(self) -> FixedWingFlight | RotorcraftFlight | PoweredLiftFlight | None:
        if self._identity is None or self._systems is None:
            return None
        type_code = aircraft_type_code(self._identity)
        kind = classify(type_code, f"{self._identity.title} {self._identity.atc_model}")
        self._kind = kind
        light = bool(self._systems.vmo_kt and self._systems.vmo_kt < 210.0)
        perf = performance_for(type_code, f"{self._identity.title} {self._identity.atc_model}",
                               light=light, systems=self._systems)
        if type(self.source).__name__ == "SimConnectSource":
            perf = apply_msfs_aircraft_config(perf, self._identity.title, self.aircraft_config_loader)
        controller = (PoweredLiftFlight(self.director, perf) if kind == "powered_lift"
                      else RotorcraftFlight(self.director, perf) if kind == "rotorcraft"
                      else FixedWingFlight(self.director, perf, control=self.cfg.control))
        controller.state.chain_leg = self._chain_leg
        controller.state.last_destinations = list(self._chain_exclusions)
        return controller

    def _adopt_sim_plan(self) -> None:
        """Take the simulator's own loaded plan as the filed route, on the ground only, as MeridianATC does."""
        event = self._sim_fms
        own = self._own
        if event is None or own is None or not own.on_ground or not event.fixes or event.own \
                or self.sim_plan_adopter is None:
            return
        fingerprint = _fms_fingerprint(event)
        if any(fix.ident.upper() == "PPOS" for fix in event.fixes):
            self._sim_plan_fp = fingerprint
            return
        if time.monotonic() <= self._fms_write_protect_until:
            # A reply already in flight can still describe the plan the upload replaced. Inside the short write
            # window it is echo evidence, never a new pilot plan; after it, a genuinely different plan is adopted.
            self._sim_plan_fp = fingerprint
            return
        if fingerprint in (self._sim_plan_fp, self._fms_route_upload_fp):
            return
        old = self._sim_plan_fp
        if old is not None and fingerprint and len(fingerprint) < len(old) and old[len(old) - len(fingerprint):] == fingerprint:
            # An FMS consumes legs already passed. That shorter suffix is the same plan being flown, not a new one.
            self._sim_plan_fp = fingerprint
            return
        engine = self.engine_getter()
        current = getattr(engine, "route", None) if engine is not None else None
        same_positions = current is not None and \
            [(f.ident, round(f.lat, 5), round(f.lon, 5)) for f in current.fixes] == \
            [(f.ident, round(f.lat, 5), round(f.lon, 5)) for f in event.fixes]
        if same_positions:
            # MSFS 2024's live route carries an exact cruise field the legacy file read often does not: a cruise-only
            # edit still refines the same positional route, as MeridianATC does.
            flight = getattr(getattr(engine, "state", None), "flight", None)
            if not event.cruise_ft or int(getattr(flight, "cruise_ft", 0) or 0) == int(event.cruise_ft):
                self._sim_plan_fp = fingerprint
                return
        try:
            from localtc.flightplan import Fix, FlightPlan

            plan = FlightPlan(
                source="sim", origin=event.origin or event.fixes[0].ident,
                destination=event.destination or event.fixes[-1].ident, cruise_ft=int(event.cruise_ft or 0),
                sid=event.sid, star=event.star, dep_runway=event.sid_runway, arr_runway=event.star_runway,
                route=" ".join(fix.ident for fix in event.fixes[1:-1][:80]),
                rules="IFR" if event.ifr else "VFR",
                fixes=[Fix(ident=fix.ident, lat=fix.lat, lon=fix.lon, alt_ft=int(fix.alt_ft or 0), via=fix.via,
                           stage=fix.stage) for fix in event.fixes[:512]],
            )
            self.sim_plan_adopter(plan)
            self._sim_plan_fp = fingerprint
            self._fms_route_upload_fp = fingerprint  # never write the sim's own read straight back into the box
        except Exception:  # noqa: BLE001 - a malformed box readback must never interrupt the flight
            log.exception("The simulator's flight plan could not be adopted")

    async def _upload_filed_fms_plan(self) -> None:
        """The plan LocalTC is working as filed, loaded into the simulator's own FMS once per route.

        A route read back from the simulator is excluded by the adoption fingerprint above; everything typed in,
        fetched from SimBrief or prepared for a chained leg is what the box should show as well.
        """
        engine = self.engine_getter()
        route = getattr(engine, "route", None) if engine is not None else None
        if route is None or not getattr(route, "fixes", ()):
            return
        fingerprint = _fixes_fingerprint(route.fixes)
        if fingerprint == self._fms_route_upload_fp:
            return
        from localtc.atc_core.fms_plan import payload_route
        from localtc.sim_api import LoadFmsPlan

        flight = getattr(getattr(engine, "state", None), "flight", None)
        cfg = getattr(engine, "cfg", None)
        payload = payload_route(route, cruise_ft=float(getattr(flight, "cruise_ft", 0) or getattr(cfg, "cruise_ft", 0) or 0),
                                ifr=str(getattr(cfg, "rules", "IFR") or "IFR").upper() != "VFR",
                                sid=str(getattr(cfg, "sid", "") or ""),
                                sid_runway=str(getattr(cfg, "dep_runway", "") or ""),
                                star=str(getattr(cfg, "star", "") or ""),
                                star_runway=str(getattr(cfg, "arr_runway", "") or ""))
        if payload is None or len(payload.fixes) < 2:
            return
        self._fms_route_upload_fp = fingerprint
        self._fms_write_protect_until = time.monotonic() + 30.0
        await self.source.send(LoadFmsPlan(fixes=payload.fixes, origin=payload.origin, destination=payload.destination,
                                           cruise_ft=payload.cruise_ft, ifr=payload.ifr, cycle=payload.cycle, sid=payload.sid,
                                                   sid_runway=payload.sid_runway, star=payload.star,
                                                   star_runway=payload.star_runway))

    async def _tick(self) -> None:
        own = self._own
        if own is None:
            return
        if self.cfg.read_sim_plan and own.t >= self._next_fms_request:
            # The simulator's own plan is the pilot's independent word. It is read whether or not the first officer
            # is flying: adoption happens on the ground, while the autonomous upload's echo never becomes a new plan.
            self._next_fms_request = own.t + 10.0
            await self.source.send(RequestFlightPlan())
        if self.cfg.read_sim_plan:
            self._adopt_sim_plan()
        await self._upload_filed_fms_plan()
        if not self.enabled:
            self._publish_status(False, "off", "")
            return
        if self._controller is None:
            self.director.reset()
            self._controller = self._make_controller()
            if self._controller is None:
                missing = "the aircraft's identity" if self._identity is None \
                    else "the aircraft's systems" if self._systems is None else ""
                self._publish_status(True, "init", f"waiting for {missing}" if missing else "reading the aircraft")
                return
        await self._watch_emergency(own)
        await self._watch_radio(own, own.t)
        controller = self._controller
        self.director.observe(own, self._systems)
        ctx = FlightContext(
            own=own, systems=self._systems, identity=self._identity, engine=self.engine_getter(),
            traffic=self._traffic, control=self.cfg.control, use_autopilot=self.cfg.control == "managed",
            ground=self.ground_getter() if self.ground_getter is not None else None,
            want=self.emergency_want,
            navaids=self._navaids, checklists=self._checklists, checklist_cards=self._checklist_cards,
            checklist_phase_cards=self._checklist_phase_cards,
            sim=("msfs" if type(self.source).__name__ == "SimConnectSource"
                 else "xplane" if type(self.source).__name__ == "XPlaneSource" else ""),
            sim_fms=self._sim_fms,
        )
        await controller.tick(ctx)
        self._publish_status(True, controller.state.phase, controller.state.detail)
        if controller.state.phase is AutonomousPhase.COMPLETE:
            await self._after_complete(own)

    async def _watch_radio(self, own: OwnshipState, t: float) -> None:
        """Keep the radio the calls go out on tuned to the facility ATC last sent the flight to.

        The radio copilot gets the first grace period (its tune and check-in are the polite sequence); this is
        the backstop for a write that never reached the sim or no copilot at all. The captain on the knob wins:
        a change that isn't ours holds the retune off for a while, not forever — the flight needs the frequency.
        """
        engine = self.engine_getter() if self.engine_getter is not None else None
        comms = getattr(getattr(engine, "state", None), "comms", None)
        expected = getattr(comms, "expected", None)
        want_mhz = float(getattr(expected, "mhz", 0.0) or 0.0)
        tx_mhz = float(getattr(own, "tx_mhz", 0.0) or 0.0)
        khz_now = round(tx_mhz * 1000)
        if self._radio_seen_khz is not None and khz_now != self._radio_seen_khz:
            if getattr(self, "_radio_change", None) == khz_now:
                self._radio_change_n += 1
            else:
                self._radio_change, self._radio_change_n = khz_now, 1
            if self._radio_change_n >= 2 and not (self._radio_try_t and t - self._radio_try_t < 3.0
                                                and abs(khz_now - channel_khz(want_mhz)) <= 5):
                # A change that holds a frame is the captain tuning; a one-frame flap is the radio's own noise.
                self._radio_pilot_t = t
        else:
            self._radio_change = None
        self._radio_seen_khz = khz_now
        if self._radio_change == khz_now and self._radio_change_n == 1:
            return  # a change one frame old: the next frame says whether it stayed before it's answered
        if want_mhz <= 0.0 or tx_mhz <= 0.0 or channel_khz(tx_mhz) == channel_khz(want_mhz):
            self._radio_want = None
            return
        if self._radio_want is None or self._radio_want[0] != want_mhz:
            self._radio_want = (want_mhz, t)
        if self._radio_pilot_t >= self._radio_want[1] and t - self._radio_pilot_t < RADIO_PILOT_HOLD_S:
            return
        if t - self._radio_want[1] < RADIO_TUNE_GRACE_S or t - self._radio_try_t < RADIO_TUNE_RETRY_S:
            return
        self._radio_try_t = t
        if self.deck is not None:
            self.deck.expect_tune(want_mhz, t)  # ours, not the captain's, when it shows in the sim
        await self.source.send(SetComFrequency(hz=channel_khz(want_mhz) * 1000,
                                               radio=int(getattr(own, "tx_radio", 0) or 1)))
        log.info("Autonomous: tuning COM%s to %.3f (%s)", int(getattr(own, "tx_radio", 0) or 1), want_mhz,
                 getattr(expected, "station", "") or expected)

    async def _watch_emergency(self, own: OwnshipState) -> None:
        """Declare what a crew could no longer keep to itself: total engine failure, or fuel inside final reserve.

        The call still goes through the radio copilot, so ATC sees and answers it exactly as a pilot's own mayday.
        """
        engine = self.engine_getter()
        flags = getattr(getattr(engine, "state", None), "flags", ()) if engine is not None else ()
        if "emergency" in flags:
            self._emergency_declared = "atc"
            return
        word = ""
        if not own.on_ground and not own.engine_running:
            word = "mayday"
        elif not own.on_ground and own.fuel_lb > 0.0:
            reserve_lb = 0.0
            type_code = aircraft_type_code(self._identity)
            if type_code:
                from localtc.efb.perf import LB_PER_KG, aircraft as efb_aircraft, fuel_plan

                kind = efb_aircraft(type_code)
                if kind is not None:
                    reserve_lb = fuel_plan(kind, 0.0).final_reserve_kg * LB_PER_KG
            if not reserve_lb:
                capacity = float(getattr(self._systems, "fuel_capacity_lb", 0.0) or 0.0) if self._systems else 0.0
                reserve_lb = capacity * 0.12
            if reserve_lb and own.fuel_lb <= reserve_lb:
                word = "pan"
        if not word or self._emergency_declared == word:
            return
        self._emergency_declared = word
        if self.emergency_want is not None:
            self.emergency_want(word, own.t)
            # The autonomous aircraft also has to act on the emergency: once the declaration is made, ask ATC for
            # the nearest suitable airport. ATC's diversion flow then changes the destination and vectors the leg.
            self.emergency_want("divert", own.t)
        if word == "mayday":
            await self.director.send("XPNDR_SET", 0x7700, force=True)
        log.warning("Autonomous aircraft declaring %s", word)

    def _fuel_target_lb(self, plan: ChainPlan, type_code: str) -> float:
        """The block fuel the chained leg is signed for, pounds (0 where the type table cannot estimate it)."""
        if not type_code or not plan.distance_nm:
            return 0.0
        from localtc.efb.perf import LB_PER_KG, aircraft as efb_aircraft, fuel_plan

        kind = efb_aircraft(type_code)
        return fuel_plan(kind, plan.distance_nm, rules=plan.rules).block_kg * LB_PER_KG if kind is not None else 0.0

    def _choose_chain(self, own: OwnshipState, controller, fuel_limit_lb: float | None) -> ChainPlan | None:
        engine = self.engine_getter()
        flight = engine.state.flight if engine is not None else None
        origin = (flight.destination or flight.origin or "") if flight is not None else ""
        nearby = list(getattr(getattr(engine, "diversion", None), "nearby", ()) if engine is not None else ())
        indexed = getattr(self.source, "airports_near", None)
        if indexed is not None and controller.perf.range_nm:
            # X-Plane's installed-scenery index is worldwide on disk. MSFS only publishes the nearby list through
            # facilities, so this wider search is used where the bridge can honestly answer it.
            try:
                known = {str(getattr(entry, "icao", "") or "").upper() for entry in nearby}
                for entry in indexed(own.lat, own.lon, controller.perf.range_nm * self.cfg.range_fraction):
                    if str(getattr(entry, "icao", "") or "").upper() not in known:
                        nearby.append(entry)
            except Exception:  # noqa: BLE001 - a scenery-index problem must not end the chain
                log.debug("The installed-airport chain search failed", exc_info=True)
        return choose_chain_destination(
            origin, own.lat, own.lon, controller.perf, min_nm=self.cfg.chain_min_nm,
            range_fraction=self.cfg.range_fraction, exclude=self._chain_exclusions,
            type_code=aircraft_type_code(self._identity), fuel_lb=fuel_limit_lb, nearby=nearby,
        )


    @staticmethod
    def _vmc_at(engine, icao: str) -> bool:
        """The exact field's reported weather against its region's control-zone VMC minima."""
        from localtc.autofly.vmc import vmc_at

        return vmc_at(engine, icao)

    @staticmethod
    def _vfr_level(level: int, controller) -> int:
        """A VFR cruising level: the hemispheric thousand plus five hundred, within the aircraft's ceiling.

        Chain selection first proposes a round IFR thousand. VFR hemispheric levels are the same direction's
        thousand plus 500 (FAA/ICAO practice above 3,000 ft), never an IFR level with a VFR flight plan.
        """
        level = int(level or 3000)
        if level <= 3000 or level >= 18000:
            return level
        ceiling = int(getattr(controller.perf, "ceiling_ft", 0) or 0)
        high = level + 500
        if not ceiling or high <= ceiling:
            return high
        low = level - 500
        return low if low > 3000 else level

    def _chain_rules(self, plan: ChainPlan, controller, own: OwnshipState) -> str:
        """How the chained leg is filed: transports IFR, light aircraft VFR only in releasable VMC/day VFR rules."""
        systems = self._systems
        engine_type = int(getattr(systems, "engine_type", -1) if systems is not None else -1)
        engine_count = int(getattr(systems, "engine_count", 1) if systems is not None else 1)
        jet = bool(getattr(systems, "jet", False)) if systems is not None else bool(getattr(controller.perf, "jet", False))
        title = getattr(self._identity, "title", "") if self._identity is not None else ""
        type_code = aircraft_type_code(self._identity)
        transport = jet or controller.perf.rotate_kt >= 130.0 or (engine_count > 1 and engine_type in (1, 5))             or is_helicopter(type_code, title) or is_powered_lift(type_code, title)
        if transport:
            return "IFR"
        engine = self.engine_getter()
        if not self._vmc_at(engine, plan.origin) or not self._vmc_at(engine, plan.destination):
            return "IFR"
        from localtc.atc_core.region import region_for
        from localtc.crew.cabin import sun_elevation

        # Night VFR outside the FAA system is a qualification question rather than an ordinary filing. End of civil
        # twilight is the SERA night boundary; in FAA airspace night VFR is ordinary and does not force IFR.
        if region_for(plan.origin).icao and sun_elevation(own.zulu_s, own.lat, own.lon) < -6.0:
            return "IFR"
        return "VFR"

    def _ground_adapter(self):
        ground = self.ground_getter() if self.ground_getter is not None else None
        return getattr(ground, "adapter", None) if ground is not None else None

    async def _service_turnaround(self, needs_fuel: bool, t: float = 0.0) -> bool:
        """Advance the ramp's real turnaround where MSFS/GSX offers one; True when a fuel truck accepted the first call.

        The dependencies are the physical ones: passengers off before the cabin is cleaned and catered, the cabin ready
        before the next passengers come back. The direct tank write is the fallback, not the preferred answer.
        """
        adapter = self._ground_adapter()
        state = getattr(adapter, "state", None) if adapter is not None else None
        if adapter is None or state is None or not state.connected or not state.running:
            return False
        services = getattr(state, "services", {})

        def finished(name: str) -> bool:
            service = services.get(name)
            # "available" means the truck is still at the depot, not that the job is done; unavailable/bypassed work is
            # not blocking because it cannot be done here at all.
            return service is None or service.state in ("completed", "unavailable", "bypassed")

        async def ask(name: str, *, retry: bool = False) -> bool:
            if retry and finished(name):
                return False
            if retry and t - self._chain_service_asked_t.get(name, -1e9) < 10.0:
                return False
            self._chain_service_asked_t[name] = t
            try:
                return bool((await adapter.trigger(name)).ok)
            except Exception:  # noqa: BLE001 - a missing ramp service must never stop the chain
                log.debug("Turnaround service %s could not be requested", name, exc_info=True)
                return False

        fuel_ok = False
        if self._chain_service_stage == 0:
            self._chain_service_stage = 1
        if self._chain_service_stage >= 1:
            # Doors/stand equipment is deliberately not toggled blindly: in the sim's fallback those are toggle
            # events, so a second call can reconnect what the arrival crew just removed. Service vehicles with real
            # request semantics are safe to ask for, and safe to retry: a trigger swallowed while GSX's menu is busy
            # must not leave the turnaround waiting forever on a truck nobody called.
            await ask("GPU", retry=True)
            await ask("Deboarding", retry=True)
            if needs_fuel:
                ground = self.ground_getter() if self.ground_getter is not None else None
                crew = getattr(ground, "crew", None)
                capacity = float(getattr(self._systems, "fuel_capacity_lb", 0.0) or 0.0) if self._systems is not None else 0.0
                if crew is not None and capacity > 0.0 and hasattr(crew, "note_fuel_level"):
                    crew.note_fuel_level(self._chain_fuel_target_lb / capacity * 100.0)
                fuel_ok = await ask("Refueling", retry=True) or fuel_ok
                if getattr(adapter, "name", "") == "standalone":
                    # MSFS's stock fuel-truck event roleplays a truck but gives no machine-readable quantity dialogue.
                    # It must not suppress the verified tank-write fallback for five minutes.
                    fuel_ok = False
        if self._chain_service_stage == 1 and finished("Deboarding"):
            self._chain_service_stage = 2
        if self._chain_service_stage == 2:
            await ask("Cleaning", retry=True)
            await ask("Catering", retry=True)
            if finished("Cleaning") and finished("Catering"):
                self._chain_service_stage = 3
        if self._chain_service_stage == 3:
            # Do not ask for GSX's "Departure" service here: in the sim's own fallback vocabulary that event is the
            # pushback toggle, which would send the tug before the new leg's crew is ready. Baggage remains modelled
            # by the turnaround clock rather than physically triggered.
            await ask("Boarding", retry=True)
        return fuel_ok

    def _ground_service_busy(self) -> bool:
        """A requested turnaround service still working (False where no adapter reports one)."""
        adapter = self._ground_adapter()
        state = getattr(adapter, "state", None) if adapter is not None else None
        if state is None or not state.connected or not state.running:
            return False
        return any(service.active for name, service in state.services.items() if name != "GPU")

    async def _after_complete(self, own: OwnshipState) -> None:
        controller = self._controller
        if controller is None:
            return
        if not self.cfg.chained or self.chain_reset is None:
            self._publish_status(False, "complete", controller.state.detail)
            return
        engine = self.engine_getter()
        flags = getattr(getattr(engine, "state", None), "flags", ()) if engine is not None else ()
        if "emergency" in flags:
            # A diversion or emergency landing ends the chain at the stand. The next decision belongs to a crew with
            # a serviceable aircraft, not to a state machine that still has fuel and range.
            self._publish_status(False, "complete", "emergency flight complete")
            return
        if self.cfg.chain_legs and self._chain_leg >= self.cfg.chain_legs:
            self._publish_status(False, "complete", "chained-flight limit reached")
            return
        type_code = aircraft_type_code(self._identity)
        capacity_lb = float(getattr(self._systems, "fuel_capacity_lb", 0.0) or 0.0) if self._systems is not None else 0.0
        if not self._chain_wait_started:
            self._chain_wait_started = own.t
            # Fuel for a signed leg is capacity-limited, not whatever happened to remain in the tanks. Where the
            # capacity is unknown the safe fallback is the fuel already aboard.
            self._chain_plan = self._choose_chain(own, controller, capacity_lb or own.fuel_lb)
            if self._chain_plan is None:
                self._publish_status(False, "complete", "no chained destination within range")
                return
            self._chain_plan.rules = self._chain_rules(self._chain_plan, controller, own)
            if self._chain_plan.rules == "VFR":
                self._chain_plan.cruise_ft = self._vfr_level(self._chain_plan.cruise_ft, controller)
            self._chain_fuel_target_lb = self._fuel_target_lb(self._chain_plan, type_code)
            needs_fuel = bool(self._chain_fuel_target_lb and own.fuel_lb < self._chain_fuel_target_lb - 100.0)
            if not self._chain_ground_requested:
                self._chain_ground_requested = True
                self._chain_gsx_fuel = await self._service_turnaround(needs_fuel, own.t)
            if needs_fuel and not self._chain_gsx_fuel:
                await self.director.refuel(self._chain_fuel_target_lb, self._systems)
                self._chain_direct_refuel = True
            self._publish_status(True, AutonomousPhase.CHAIN_NEXT,
                                 f"fuelling for {self._chain_plan.destination}" if needs_fuel
                                 else "turning around for the next leg")
            return
        fuel_short = bool(self._chain_fuel_target_lb and own.fuel_lb < self._chain_fuel_target_lb - 100.0)
        # GSX's truck has precedence for five minutes; a truck that never arrives gets the direct-write fallback,
        # and a model that refuses even that is replanned below rather than departed short.
        if fuel_short and self._chain_gsx_fuel and not self._chain_direct_refuel \
                and own.t - self._chain_wait_started >= 300.0:
            await self.director.refuel(self._chain_fuel_target_lb, self._systems)
            self._chain_direct_refuel = True
        self._chain_gsx_fuel = (await self._service_turnaround(fuel_short, own.t)) or self._chain_gsx_fuel
        busy = self._ground_service_busy()
        if own.t - self._chain_wait_started < self.cfg.chain_turnaround_s or busy:
            remain = max(0, int(self.cfg.chain_turnaround_s - (own.t - self._chain_wait_started)))
            action = "fuelling" if fuel_short else "servicing" if busy else "next leg"
            suffix = f" in {remain} seconds" if remain else ""
            self._publish_status(True, AutonomousPhase.CHAIN_NEXT, f"{action}{suffix}")
            return
        plan = self._chain_plan
        if plan is None:
            self._publish_status(False, "complete", "no chained destination was prepared")
            return
        if self._chain_fuel_target_lb and own.fuel_lb < self._chain_fuel_target_lb - 150.0:
            # A model can refuse direct fuel writes. Do not depart short: replan to what is actually aboard.
            fallback = self._choose_chain(own, controller, own.fuel_lb)
            if fallback is None:
                self._publish_status(False, "complete", "the aircraft could not be fuelled for another leg")
                return
            fallback.rules = self._chain_rules(fallback, controller, own)
            if fallback.rules == "VFR":
                fallback.cruise_ft = self._vfr_level(fallback.cruise_ft, controller)
            log.info("Chained destination %s needs %.0f lb; the aircraft has %.0f lb, using %s instead",
                     plan.destination, self._chain_fuel_target_lb, own.fuel_lb, fallback.destination)
            plan = fallback
        if not self.chain_reset(plan):
            self._publish_status(False, "complete", "the next flight could not be prepared")
            return
        self._chain_plan = None
        self._chain_fuel_target_lb = 0.0
        self._chain_ground_requested = False
        self._chain_service_stage = 0
        self._chain_gsx_fuel = False
        self._chain_direct_refuel = False
        self._chain_service_asked_t.clear()
        # The radio copilot, the monitoring pilot and every queued flight-deck item treat the chained leg as the new
        # flight it is; the sim itself has not been reloaded, so the event is published here rather than by a bridge.
        self.bus.publish(SimLifecycle(t=own.t, kind="flight_loaded", detail=f"chained leg to {plan.destination}"))
        self._chain_leg += 1
        self._chain_exclusions.append(plan.destination)
        self._chain_wait_started = 0.0
        self._emergency_declared = ""
        self._checklists.clear()
        self._checklist_phase_cards.clear()
        self._checklist_cards.clear()
        self.director.reset()
        self._controller = None  # a fresh leg, fresh trims/integrators and fresh taxi routes
        self.bus.publish(CrewSpeech(
            text=f"Next leg to {plan.destination}.", spoken=f"Next leg to {plan.destination}.", kind="done"))
        log.info("Autonomous chain leg %d: %s -> %s at FL%d", self._chain_leg, plan.origin, plan.destination,
                 plan.cruise_ft // 100)


__all__ = ["AutonomousService"]

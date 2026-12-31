"""The autonomous pilot's hands: one aircraft-independent command layer over both simulators.

The methods intentionally use MSFS key-event names, which is LocalTC's existing cross-simulator command vocabulary.
The MSFS bridge sends them as SimConnect events; the X-Plane bridge translates the same names to datarefs and commands.
Continuous axes are slewed like a hand moving a control, not stepped, following MeridianATC's FlightDirector.
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Awaitable, Callable

from localtc.crew.actions import Cockpit, Plan, plan, _write
from localtc.crew.commands import Command
from localtc.crew.profiles import Profile
from localtc.sim_api import SendSimEvent, SetSimVar, SimCommand

log = logging.getLogger(__name__)

AXIS_MIN, AXIS_MAX = -16383, 16384
AXIS_SLEW_PER_S = 0.8


def axis_value(position: float) -> int:
    """A -1..1 control position in the simulators' axis units."""
    raw = int(round(max(-1.0, min(1.0, position)) * AXIS_MAX))
    return max(AXIS_MIN, min(AXIS_MAX, raw))


Sender = Callable[[SimCommand], Awaitable[None]]


class FlightDirector:
    """Small asynchronous façade over ``SimSource.send``.

    ``reset()`` is called at a leg change or after the pilot takes over: every slew memory and mode cache is dropped,
    and the controls are centered rather than left at the last commanded deflection.
    """

    def __init__(self, sender: Sender) -> None:
        self._send_command = sender
        self._axis_target: dict[str, float] = {}
        self._axis_value: dict[str, float] = {}
        self._axis_t: dict[str, float] = {}
        self._sent: dict[tuple[str, int], int] = {}
        self._var_sent: dict[str, float] = {}
        self._mode_sent_t: dict[str, float] = {}
        self.profile = Profile()
        self.aircraft_vars: dict[str, float] = {}
        self.own = None
        self.systems = None
        self._profile_action_t: dict[tuple[str, str, str], float] = {}
        self._starter_action_t: dict[tuple[int, bool], float] = {}
        self.last_throttle_position = 0.0
        self.throttle_limit = 1.0  # the engine-limit cap the aircraft controller may impose

    async def send_command(self, command: SimCommand) -> None:
        """A bridge command that is not one of the director's standard key events (a profile's clickspots or knobs)."""
        await self._send_command(command)

    def observe(self, own, systems) -> None:
        """The state a profile-aware action is planned against this tick."""
        self.own = own
        self.systems = systems

    async def aircraft_action(self, action: str, value: str = "", target: str = "", t: float = 0.0) -> bool:
        """Do one cockpit action through the aircraft's profile when it names a different control.

        The crew profile layer already knows the study-level aircraft's input events, L:vars, encoders and clickspots;
        the autonomous first officer uses that rather than maintaining a second, diverging table. False means the
        profile has nothing special (or cannot express the action), so the caller sends the ordinary cross-sim event.
        """
        key = (action, target, value)
        if t and t - self._profile_action_t.get(key, -1e9) < 5.0:
            return True
        cockpit = Cockpit(own=self.own, systems=self.systems, profile=self.profile, vars=self.aircraft_vars)
        planned = plan(Command(action, value, target), cockpit)
        if not isinstance(planned, Plan) or not planned.writes:
            return False
        self._profile_action_t[key] = t
        for write in planned.writes:
            await self.send_command(write)
        return True

    async def send(self, name: str, value: int = 0, *, index: int = 0, force: bool = False) -> None:
        key = (name, index)
        value = int(round(value))
        if force or self._sent.get(key) != value:
            self._sent[key] = value
            await self._send_command(SendSimEvent(name=name, value=value, index=index))

    async def write(self, name: str, value: float, *, unit: str = "number", force: bool = False) -> None:
        value = float(value)
        key = f"{name}|{unit}"
        if force or self._var_sent.get(key) != value:
            self._var_sent[key] = value
            await self._send_command(SetSimVar(name=name, unit=unit, value=value))

    def _slewing(self, axis: str, position: float, t: float, immediate: bool = False) -> float:
        position = max(-1.0, min(1.0, position))
        target = self._axis_target.get(axis)
        current = self._axis_value.get(axis, 0.0)
        if target is None or abs(target - position) > 1e-6:
            # The target is registered; the slew clock is not restarted. Resetting it here pinned every
            # axis whose demand moved each tick at the position it was first sent -- the steering and
            # rudder sat at zero while the brakes did the taxiing.
            self._axis_target[axis] = position
        if immediate:
            self._axis_value[axis] = position
            return position
        last = self._axis_t.get(axis, t)
        dt = max(0.0, min(1.0, t - last))
        self._axis_t[axis] = t
        step = AXIS_SLEW_PER_S * dt
        if abs(position - current) <= step:
            current = position
        else:
            current += step if position > current else -step
        self._axis_value[axis] = current
        return current

    # --- continuous axes -------------------------------------------------------------------------------------------

    async def aileron(self, position: float, t: float, *, immediate: bool = False) -> None:
        """-1 full left .. +1 full right."""
        await self.send("AILERON_SET", axis_value(self._slewing("AILERON", position, t, immediate)))

    async def elevator(self, position: float, t: float, *, immediate: bool = False) -> None:
        """-1 full nose-down .. +1 full nose-up."""
        await self.send("ELEVATOR_SET", axis_value(self._slewing("ELEVATOR", position, t, immediate)))

    async def rudder(self, position: float, t: float, *, immediate: bool = False) -> None:
        await self.send("AXIS_RUDDER_SET", axis_value(self._slewing("RUDDER", position, t, immediate)))

    async def steering(self, position: float, t: float) -> None:
        position = self._slewing("STEERING", position, t)
        value = int(round(max(-1.0, min(1.0, position)) * 16383.0))
        await self.send("STEERING_SET", value)

    async def throttle(self, position: float) -> None:
        """All throttles, 0 idle .. 1 full."""
        position = max(0.0, min(1.0, position, self.throttle_limit))
        self.last_throttle_position = position
        value = int(round(position * 16383.0))
        await self.send("THROTTLE_SET", value)

    async def throttle_engine(self, engine: int, position: float) -> None:
        """One engine's throttle, 0 idle .. 1 full, without moving the engine already running beside it."""
        position = max(0.0, min(1.0, position, self.throttle_limit))
        value = int(round(position * 16383.0))
        await self.send(f"THROTTLE{max(1, min(4, int(engine)))}_SET", value)

    async def cowl_flaps(self, position: float, engines: int = 1) -> None:
        """Piston cowl flaps, 0 closed .. 1 open, for every engine the airframe has."""
        value = int(round(max(0.0, min(1.0, position)) * 16383.0))
        for engine in range(1, max(1, min(4, engines)) + 1):
            await self.send(f"COWLFLAP{engine}_SET", value, force=True)

    async def mixture(self, position: float) -> None:
        """All mixture/condition levers, 0 cutoff/lean .. 1 rich."""
        await self.send("MIXTURE_SET", int(round(max(0.0, min(1.0, position)) * 16383.0)))

    async def prop_pitch(self, position: float) -> None:
        """All fixed-wing propeller levers, 0 feather/low .. 1 full fine/high RPM."""
        await self.send("PROP_PITCH_SET", int(round(max(0.0, min(1.0, position)) * 16383.0)))

    async def brakes(self, position: float) -> None:
        """Both wheel brakes, 0 off .. 1 full."""
        await self.brakes_split(position, position)

    async def brakes_split(self, left: float, right: float) -> None:
        """Wheel brakes by side, 0 off .. 1 full: the inside wheel a ground turn is steered with."""
        await self.send("AXIS_LEFT_BRAKE_SET", int(round(max(0.0, min(1.0, left)) * 16383.0)))
        await self.send("AXIS_RIGHT_BRAKE_SET", int(round(max(0.0, min(1.0, right)) * 16383.0)))

    async def collective(self, position: float) -> None:
        """Helicopter collective, 0 low .. 1 high (MSFS's unipolar axis range)."""
        value = int(round(max(0.0, min(1.0, position)) * 16384.0))
        await self.send("HELICOPTER_COLLECTIVE_SET", value)

    async def thrust_vector(self, ratio: float) -> None:
        """Powered-lift vector ratio, 0 forward wingborne .. 1 vertical lift, through every control name models use."""
        ratio = max(0.0, min(1.0, ratio))
        await self.write("THRUST VECTOR RATIO", ratio)
        await self.send("AXIS_THRUST_VECTOR_SET", int(round(ratio * 16383.0)))
        await self.send("THRUST_VECTOR_SET", int(round(ratio * 100.0)))
        await self.send("NACELLE_TILT_SET", int(round(ratio * 100.0)))

    async def cyclic(self, lateral: float, longitudinal: float, t: float) -> None:
        """Helicopter cyclic axes, each -1..1."""
        await self.send("AXIS_CYCLIC_LATERAL_SET", axis_value(self._slewing("CYCLIC_LAT", lateral, t)))
        await self.send("AXIS_CYCLIC_LONGITUDINAL_SET", axis_value(self._slewing("CYCLIC_LONG", longitudinal, t)))

    async def pedals(self, position: float, t: float) -> None:
        await self.send("ROTOR_AXIS_TAIL_ROTOR_SET", axis_value(self._slewing("PEDALS", position, t)))

    async def trim_elevator(self, position: float) -> None:
        """Pitch trim -1 nose-down .. +1 nose-up, on MSFS's bipolar trim-event scale."""
        value = int(round(max(-1.0, min(1.0, position)) * 16383.0))
        await self.send("AXIS_ELEV_TRIM_SET", value)

    async def center_controls(self, t: float) -> None:
        await self.aileron(0.0, t, immediate=True)
        await self.elevator(0.0, t, immediate=True)
        await self.rudder(0.0, t, immediate=True)
        await self.steering(0.0, t)
        await self.pedals(0.0, t)
        await self.cyclic(0.0, 0.0, t)
        await self.send("CENTER_AILER_RUDDER", 0, force=True)

    async def release_overrides(self, engines: int = 0) -> None:
        """Centre the stick channels, then hand every overridden X-Plane channel back to the pilot's hardware.

        The centre writes happen before the flags drop: X-Plane otherwise applies one more frame of the last
        autonomous deflection as ownership changes, and the direct rudder channel would keep it longer still.
        Held starters come first: a crank abandoned mid-start would motor until the connection dropped.
        """
        for engine in range(1, max(0, min(8, engines)) + 1):
            await self.send(f"SET_STARTER{engine}_HELD", 0, force=True)
        for path in (
            "sim/joystick/yoke_pitch_ratio", "sim/joystick/yoke_roll_ratio", "sim/joystick/yoke_heading_ratio",
            "sim/flightmodel2/controls/heading_ratio", "sim/flightmodel2/gear/tire_steer_command_deg",
            "sim/flightmodel/parts/tire_steer_cmd",
        ):
            await self.write(path, 0.0, force=True)
        for name in (
            "override_joystick_pitch", "override_joystick_roll", "override_joystick_heading", "override_wheel_steer",
            "override_toe_brakes", "override_throttles", "override_prop_pitch", "override_mixture", "override_artstab",
        ):
            await self.write(f"sim/operation/override/{name}", 0.0, force=True)

    # --- cockpit and aircraft systems ------------------------------------------------------------------------------

    async def battery(self, on: bool) -> None:
        await self.send("MASTER_BATTERY_SET", 1 if on else 0)

    async def avionics(self, on: bool) -> None:
        await self.send("AVIONICS_MASTER_SET", 1 if on else 0)

    async def beacon(self, on: bool) -> None:
        if not await self.aircraft_action("light", "on" if on else "off", "beacon", time.monotonic()):
            await self.send("BEACON_LIGHTS_SET", 1 if on else 0)

    async def nav_lights(self, on: bool) -> None:
        if not await self.aircraft_action("light", "on" if on else "off", "nav", time.monotonic()):
            await self.send("NAV_LIGHTS_SET", 1 if on else 0)

    async def strobe(self, on: bool) -> None:
        if not await self.aircraft_action("light", "on" if on else "off", "strobe", time.monotonic()):
            await self.send("STROBES_SET", 1 if on else 0)

    async def taxi_light(self, on: bool) -> None:
        if not await self.aircraft_action("light", "on" if on else "off", "taxi", time.monotonic()):
            await self.send("TAXI_LIGHTS_SET", 1 if on else 0)

    async def landing_lights(self, on: bool) -> None:
        if not await self.aircraft_action("light", "on" if on else "off", "landing", time.monotonic()):
            await self.send("LANDING_LIGHTS_SET", 1 if on else 0)

    async def seatbelt(self, on: bool) -> None:
        if not await self.aircraft_action("seatbelt", "on" if on else "off", t=time.monotonic()):
            await self.send("CABIN_SEATBELTS_ALERT_SWITCH", 1 if on else 0)

    async def pitot_heat(self, on: bool) -> None:
        await self.send("PITOT_HEAT_SET", 1 if on else 0)

    async def yaw_damper(self, on: bool) -> None:
        await self.send("YAW_DAMPER_SET", 1 if on else 0)

    async def anti_ice(self, on: bool, engines: int = 1, *, structural: bool = True, prop: bool = True) -> None:
        """The generic icing-kit variables, each only where the type actually carries it."""
        engine_value = 1.0 if on else 0.0
        airframe_value = 1.0 if on and structural else 0.0
        prop_value = 1.0 if on and prop else 0.0
        for index in range(1, max(1, engines) + 1):
            await self.write(f"GENERAL ENG ANTI ICE POSITION:{index}", engine_value)
            await self.write(f"PROP DEICE SWITCH:{index}", prop_value)
        await self.write("STRUCTURAL DEICE SWITCH", airframe_value)
        await self.write("WINDSHIELD DEICE SWITCH:1", airframe_value)

    async def parking_brake(self, on: bool) -> None:
        if not await self.aircraft_action("parking_brake", "on" if on else "off", t=time.monotonic()):
            await self.send("PARKING_BRAKE_SET", 1 if on else 0)

    async def altimeter(self, inhg: float) -> None:
        """Both primary altimeters, through the aircraft's baro controls where its profile names them."""
        inhg = max(26.0, min(32.0, inhg))
        if not await self.aircraft_action("altimeter", f"{inhg:.2f}", t=time.monotonic()):
            value = int(round(inhg * 33.8639 * 16.0))
            await self.send("KOHLSMAN_SET", value, index=1)
            await self.send("KOHLSMAN_SET", value, index=2)

    async def gear(self, down: bool) -> None:
        if not await self.aircraft_action("gear", "down" if down else "up", t=time.monotonic()):
            await self.send("GEAR_DOWN" if down else "GEAR_UP", 0)

    async def flaps(self, position: float) -> None:
        """Flap handle ratio, 0 up .. 1 full, through the aircraft's own detents where its profile names them."""
        position = max(0.0, min(1.0, position))
        positions = int(getattr(self.systems, "flaps_positions", 0) or 0) if self.systems is not None else 0
        if not positions and self.profile.detents:
            positions = len(self.profile.detents) - 1
        if positions:
            index = int(round(position * positions))
            name = self.profile.detent_name(index, positions)
            if await self.aircraft_action("flaps", name, t=time.monotonic()):
                return
        await self.send("FLAPS_SET", int(round(position * 16383.0)))

    async def spoilers_armed(self, armed: bool) -> None:
        await self.send("SPOILERS_ARM_ON" if armed else "SPOILERS_ARM_OFF", 0, force=True)

    async def spoilers(self, deployed: bool) -> None:
        await self.send("SPOILERS_ON" if deployed else "SPOILERS_OFF", 0, force=True)

    async def autobrake(self, level: int) -> None:
        await self.send("SET_AUTOBRAKE_CONTROL", int(level))

    async def toggle_reversers(self) -> None:
        """Reverse thrust is a toggle in both simulators; callers compare the aircraft state before sending it."""
        await self.send("THROTTLE_REVERSE_THRUST_TOGGLE", 0, force=True)

    async def apu_start(self) -> None:
        if not await self.aircraft_action("apu", "start", t=time.monotonic()):
            await self.send("APU_STARTER", 0)

    async def apu_bleed(self, on: bool) -> None:
        if not await self.aircraft_action("apu_bleed", "on" if on else "off", t=time.monotonic()):
            await self.write("APU BLEED AIR VALVE", 1.0 if on else 0.0)

    async def engine_start(self) -> None:
        await self.send("ENGINE_AUTO_START", 0, force=True)

    async def starter(self, engine: int, on: bool) -> None:
        """One engine's starter, held where the sim separates held and instantaneous starter control."""
        engine = max(1, min(4, int(engine)))
        key = f"starter{engine}_{'on' if on else 'off'}"
        if key in self.profile.actions:
            # Held custom starter buttons need overlapping renewal (the MD-82), while latching/toggling switches must
            # not be pulsed again (the 747). Timed X-Plane commands renew at three quarters of their hold; untimed
            # cockpit switches are one action for the start episode.
            custom = self.profile.actions[key]
            hold = 0.0
            if custom.event:
                holds = [float(part.rsplit("@", 1)[1]) for part in custom.event.split(",")
                         if "@" in part and part.rsplit("@", 1)[1].replace(".", "", 1).isdigit()]
                hold = max(holds, default=0.0)
            now = time.monotonic()
            interval = max(0.8, hold * 0.75) if hold else (3600.0 if on else 5.0)
            if now - self._starter_action_t.get((engine, on), -1e9) < interval:
                return
            self._starter_action_t[(engine, on)] = now
            writes = _write(self.profile, key, SendSimEvent(name=f"STARTER{engine}_SET", value=int(on)), on=on)
            for write in (writes if isinstance(writes, tuple) else (writes,)):
                await self.send_command(write)
            if not on and f"starter{engine}_on" not in self.profile.actions:
                # The stock on-path wrote the key and held the sim's starter; the aircraft's own off moved only
                # its switch, so the stock release still has to go out or the starter stays engaged.
                await self.send(f"SET_STARTER{engine}_HELD", 0, force=True)
            return
        await self.send(f"SET_STARTER{engine}_HELD", 1 if on else 0, force=True)
        if not on:
            # MSFS documents the turbine held starter as releasing only above 50%; the immediate event is the cut.
            await self.send(f"STARTER{engine}_SET", 0, force=True)

    async def fuel_valve(self, engine: int, on: bool) -> None:
        engine = max(1, min(4, int(engine)))
        await self.send(f"SET_FUEL_VALVE_ENG{engine}", 1 if on else 0, force=True)

    async def turbine_ignition(self, engine: int, on: bool) -> None:
        """One turbine's ignition switch, where the aircraft exposes the stock control."""
        engine = max(1, min(4, int(engine)))
        await self.send(f"TURBINE_IGNITION_SWITCH_SET{engine}", 1 if on else 0, force=True)

    async def fuel_pump(self, engine: int, on: bool) -> None:
        """Legacy electric pump control for one engine; aircraft without one simply ignore the event."""
        engine = max(1, min(4, int(engine)))
        await self.send(f"ELECT_FUEL_PUMP{engine}_SET", 1 if on else 0, force=True)

    async def fuel_selector_open(self, engine: int) -> None:
        """One light aircraft's tank selector to its normal all/both feed before start."""
        engine = max(1, min(4, int(engine)))
        await self.send(f"FUEL_SELECTOR_{engine}_ALL", 0, force=True)

    async def fuel_selector_position(self, engine: int, position: str) -> None:
        """One engine's fuel selector to a documented side/tank position ("left", "right_main", ...)."""
        engine = max(1, min(4, int(engine)))
        name = re.sub(r"[^A-Z0-9]+", "_", position.strip().upper())
        if re.fullmatch(r"[A-Z0-9_]+", name):
            await self.send(f"FUEL_SELECTOR_{engine}_{name}", 0, force=True)

    async def mixture_engine(self, engine: int, position: float) -> None:
        engine = max(1, min(4, int(engine)))
        await self.send(f"MIXTURE{engine}_SET", int(round(max(0.0, min(1.0, position)) * 16383.0)), force=True)

    async def condition_engine(self, engine: int, position: float) -> None:
        """One turboprop condition lever, 0 cutoff .. 0.5 low idle .. 1 high idle."""
        engine = max(1, min(4, int(engine)))
        await self.send(f"AXIS_CONDITION_LEVER_{engine}_SET",
                        int(round(max(0.0, min(1.0, position)) * 16383.0)), force=True)

    async def magnetos(self, on: bool) -> None:
        await self.send("MAGNETO_BOTH" if on else "MAGNETO_OFF", 0, force=True)

    async def engine_shutdown(self) -> None:
        await self.send("ENGINE_AUTO_SHUTDOWN", 0, force=True)

    async def pushback_start(self, direction: str = "straight") -> None:
        """The stock pushback tug. It is a toggle, so this is sent once by the state machine, never held.

        The value is LocalTC's cross-sim direction encoding: X-Plane has real nose-left/right commands; MSFS treats
        every value as the same stock toggle and is then steered continuously through ``tug_heading``.
        """
        code = {"nose_left": 1, "nose_right": 2}.get(direction, 0)
        await self.send("TOGGLE_PUSHBACK", code, force=True)

    async def tug_heading(self, heading_deg: float) -> None:
        """MSFS's instantaneous tug-heading command, as its 32-bit fraction of a circle (ignored by X-Plane)."""
        value = int(round(((heading_deg % 360.0) / 360.0) * 0xFFFFFFFF)) & 0xFFFFFFFF
        await self.send("KEY_TUG_HEADING", value)

    async def pushback_stop(self) -> None:
        """Let the tug go. The sim bridges make this X-Plane's stop command or MSFS's pushback toggle."""
        await self.send("PUSHBACK_STOP", 0, force=True)

    async def refuel(self, target_lb: float, systems) -> None:
        """Put fuel aboard where the model accepts direct fuel writes (the chained flight's turnaround).

        X-Plane's total is computed, so its tanks are filled to one fraction by their Plane-Maker capacity shares;
        MSFS fills its published legacy tanks the same proportional way, falling back to the total quantity only
        where no tank capacities are published. The caller verifies the gauges afterwards rather than trusting writes.
        """
        target_lb = max(0.0, float(target_lb))
        capacity_lb = float(getattr(systems, "fuel_capacity_lb", 0.0) or 0.0) if systems is not None else 0.0
        ratios = tuple(getattr(systems, "fuel_tank_ratios", ()) or ()) if systems is not None else ()
        if capacity_lb > 0.0:
            target_lb = min(target_lb, capacity_lb)
        if ratios and capacity_lb > 0.0 and any(r > 0.0 for r in ratios):
            fraction = target_lb / capacity_lb
            capacity_kg = capacity_lb / 2.204623
            for index, ratio in enumerate(ratios[:9]):
                await self.write(f"sim/flightmodel/weight/m_fuel[{index}]",
                                 round(capacity_kg * max(0.0, ratio) * fraction, 4))
        else:
            engine_type = int(getattr(systems, "engine_type", -1) or -1) if systems is not None else -1
            lb_per_gal = 6.7 if engine_type in (1, 3, 5) else 6.0
            target_gal = target_lb / lb_per_gal
            capacities = tuple(getattr(systems, "fuel_tank_capacities_gal", ()) or ()) if systems is not None else ()
            fuel_system = tuple(getattr(systems, "fuel_system_capacities_gal", ()) or ()) if systems is not None else ()
            modern_cap = sum(max(0.0, cap) for cap in fuel_system)
            total_cap = sum(max(0.0, cap) for cap in capacities)
            if modern_cap > 0.0:
                fraction = min(1.0, target_gal / modern_cap)
                # MSFS 2024's [FUEL_SYSTEM] tanks use indexed names rather than the legacy positional tank names.
                for index, cap in enumerate(fuel_system[:8], start=1):
                    if cap > 0.0:
                        await self.write(f"FUELSYSTEM TANK QUANTITY:{index}", round(cap * fraction, 3), unit="gallons")
            elif total_cap > 0.0:
                names = (
                    "FUEL TANK CENTER QUANTITY", "FUEL TANK CENTER2 QUANTITY", "FUEL TANK CENTER3 QUANTITY",
                    "FUEL TANK LEFT MAIN QUANTITY", "FUEL TANK RIGHT MAIN QUANTITY",
                    "FUEL TANK LEFT AUX QUANTITY", "FUEL TANK RIGHT AUX QUANTITY",
                    "FUEL TANK LEFT TIP QUANTITY", "FUEL TANK RIGHT TIP QUANTITY",
                    "FUEL TANK EXTERNAL1 QUANTITY", "FUEL TANK EXTERNAL2 QUANTITY",
                )
                fraction = min(1.0, target_gal / total_cap)
                # Proportional tank loading, not one side filled before the other: the total is right and the
                # lateral balance survives it. Every published tank is written, including empty, so old fuel does
                # not remain in a tank past the one the fraction reaches.
                for index, cap in enumerate(capacities[:len(names)]):
                    if cap > 0.0:
                        await self.write(names[index], round(cap * fraction, 3), unit="gallons")
            else:
                await self.write("FUEL TOTAL QUANTITY", target_gal, unit="gallons")

    # --- the aircraft's own autopilot --------------------------------------------------------------------------------

    async def autopilot(self, on: bool) -> None:
        await self.send("AUTOPILOT_ON" if on else "AUTOPILOT_OFF", 0)

    async def _mode(self, name: str) -> None:
        """Re-affirm an autopilot mode about once a second.

        A one-shot mode press can be swallowed while a model initializes; ordinary repeated writes are cached away.
        These events are idempotent in MSFS and status-guarded in X-Plane, so a slow reaffirmation is the safe form.
        """
        now = time.monotonic()
        if now - self._mode_sent_t.get(name, 0.0) >= 1.0:
            self._mode_sent_t[name] = now
            await self.send(name, 0, force=True)

    async def heading(self, degrees: float, *, engage: bool = True) -> None:
        degrees = degrees % 360.0
        if not await self.aircraft_action("heading", str(int(round(degrees))), t=time.monotonic()):
            await self.send("HEADING_BUG_SET", int(round(degrees)))
        if engage:
            await self._mode("AP_HDG_HOLD_ON")

    async def altitude(self, feet: float) -> None:
        feet = int(round(feet))
        if not await self.aircraft_action("altitude", str(feet), t=time.monotonic()):
            await self.send("AP_ALT_VAR_SET_ENGLISH", feet)

    async def vertical_speed(self, fpm: float, *, engage: bool = True) -> None:
        # A real selector moves in hundred-fpm steps. Continuous few-fpm rewrites make X-Plane's stock autopilots
        # chase a moving target (MeridianATC's C172 oscillated and eventually disconnected).
        fpm = int(round(fpm / 100.0) * 100)
        if not await self.aircraft_action("vs", str(fpm), t=time.monotonic()):
            await self.send("AP_VS_VAR_SET_ENGLISH", fpm)
        if engage:
            await self._mode("AP_VS_ON")

    async def speed(self, knots: float, *, arm: bool = True) -> None:
        knots = int(round(knots))
        if not await self.aircraft_action("speed", str(knots), t=time.monotonic()):
            await self.send("AP_SPD_VAR_SET", knots)
        if arm:
            await self._mode("AUTO_THROTTLE_ARM")

    async def altitude_hold(self) -> None:
        await self._mode("AP_ALT_HOLD_ON")

    async def level_change(self) -> None:
        await self._mode("FLIGHT_LEVEL_CHANGE_ON")

    async def nav_mode(self) -> None:
        await self._mode("AP_NAV1_HOLD_ON")

    async def approach_mode(self) -> None:
        await self._mode("AP_APR_HOLD_ON")

    async def nav1(self, mhz: float) -> None:
        """Tune NAV1's active frequency in MHz."""
        await self.send("NAV1_RADIO_SET_HZ", int(round(mhz * 1_000_000.0)))

    def reset(self) -> None:
        self._axis_target.clear()
        self._axis_value.clear()
        self._profile_action_t.clear()
        self._starter_action_t.clear()
        self.throttle_limit = 1.0
        self._axis_t.clear()
        self._sent.clear()
        self._var_sent.clear()
        self._mode_sent_t.clear()


__all__ = ["AXIS_MAX", "AXIS_MIN", "FlightDirector", "axis_value"]

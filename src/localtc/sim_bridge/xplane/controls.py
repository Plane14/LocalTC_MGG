"""The copilot's hands and ATC's radio on X-Plane: each of LocalTC's commands (MSFS's key events by name, the radio,
the transponder) as an X-Plane dataref to write or a command to press.

An aircraft profile can name X-Plane's own as well: an event with a "/" in it is an X-Plane command
("laminar/B738/autopilot/cmd_a_press"), a variable with one a dataref ("laminar/B738/toggle_switch/seatbelt_sign").
"""

import re
from dataclasses import dataclass
from typing import Any

from localtc.sim_api.commands import SelectRadio, SendSimEvent, SetComFrequency, SetSimVar, SimCommand


@dataclass(frozen=True)
class Write:
    dataref: str
    value: Any
    index: int | None = None


@dataclass(frozen=True)
class Press:
    command: str
    duration_s: float = 0.0


@dataclass(frozen=True)
class Hold:
    """A command held down until a Release — a starter cranking, for one: pulsing it engages nothing."""

    command: str


@dataclass(frozen=True)
class Release:
    command: str


Op = Write | Press | Hold | Release

LIGHTS = {"LANDING_LIGHTS_SET": "sim/cockpit2/switches/landing_lights_on", "TAXI_LIGHTS_SET": "sim/cockpit2/switches/taxi_light_on",
          "STROBES_SET": "sim/cockpit2/switches/strobe_lights_on", "BEACON_LIGHTS_SET": "sim/cockpit2/switches/beacon_on",
          "NAV_LIGHTS_SET": "sim/cockpit2/switches/navigation_lights_on"}
PRESSES = {
    "GEAR_DOWN": "sim/flight_controls/landing_gear_down", "GEAR_UP": "sim/flight_controls/landing_gear_up",
    "AUTOPILOT_ON": "sim/autopilot/servos_on", "AUTOPILOT_OFF": "sim/autopilot/servos_fdir_off",
    "AUTO_THROTTLE_ARM": "sim/autopilot/autothrottle_toggle", "AP_HDG_HOLD_ON": "sim/autopilot/heading",
    "AP_NAV1_HOLD_ON": "sim/autopilot/NAV", "AP_APR_HOLD_ON": "sim/autopilot/approach",
    "AP_ALT_HOLD_ON": "sim/autopilot/altitude_hold", "AP_VS_ON": "sim/autopilot/vertical_speed_pre_sel",
    "FLIGHT_LEVEL_CHANGE_ON": "sim/autopilot/level_change", "APU_STARTER": "sim/electrical/APU_start",
    "APU_OFF_SWITCH": "sim/electrical/APU_off", "CABIN_SEATBELTS_ALERT_SWITCH_TOGGLE": "sim/systems/seatbelt_sign_toggle",
    "ENGINE_AUTO_START": "sim/operation/auto_start", "ENGINE_AUTO_SHUTDOWN": "sim/starters/shut_down",
    "COM_STBY_RADIO_SWAP": "sim/radios/com1_standy_flip", "COM2_RADIO_SWAP": "sim/radios/com2_standy_flip",
    "XPNDR_IDENT_ON": "sim/transponder/transponder_ident",
    "THROTTLE_REVERSE_THRUST_TOGGLE": "sim/engines/thrust_reverse_toggle",
    "PUSHBACK_STOP": "sim/ground_ops/pushback_stop",
    # MSFS's CHOCKS_ON/OFF key events, as X-Plane's own chock commands: an airframe that spawns chocked
    # reads power-against-them exactly like a set brake -- full throttle, no roll.
    "CHOCKS_ON": "sim/flight_controls/install_chocks", "CHOCKS_OFF": "sim/flight_controls/remove_chocks",
}
WRITES = {  # event -> dataref, how its value becomes the dataref's
    "HEADING_BUG_SET": ("sim/cockpit2/autopilot/heading_dial_deg_mag_pilot", float),
    "AP_ALT_VAR_SET_ENGLISH": ("sim/cockpit2/autopilot/altitude_dial_ft", float),
    "AP_SPD_VAR_SET": ("sim/cockpit2/autopilot/airspeed_dial_kts_mach", float),
    "AP_VS_VAR_SET_ENGLISH": ("sim/cockpit2/autopilot/vvi_dial_fpm", float),
    "PARKING_BRAKE_SET": ("sim/cockpit2/controls/parking_brake_ratio", lambda v: 1.0 if v else 0.0),
    "XPNDR_SET": ("sim/cockpit2/radios/actuators/transponder_code", lambda v: int(f"{int(v):x}")),  # BCD 0x1200: 1200
    "COM_STBY_RADIO_SET_HZ": ("sim/cockpit2/radios/actuators/com1_standby_frequency_hz_833", lambda v: int(round(v / 1000))),
    "COM2_STBY_RADIO_SET_HZ": ("sim/cockpit2/radios/actuators/com2_standby_frequency_hz_833", lambda v: int(round(v / 1000))),
    "COM_RADIO_SET_HZ": ("sim/cockpit2/radios/actuators/com1_frequency_hz_833", lambda v: int(round(v / 1000))),
    "COM2_RADIO_SET_HZ": ("sim/cockpit2/radios/actuators/com2_frequency_hz_833", lambda v: int(round(v / 1000))),
}
SPOILERS = {"SPOILERS_ARM_ON": -0.5, "SPOILERS_ARM_OFF": 0.0, "SPOILERS_ON": 1.0, "SPOILERS_OFF": 0.0}
FLAP_DETENTS = ("FLAPS_UP", "FLAPS_1", "FLAPS_2", "FLAPS_3", "FLAPS_DOWN")
FLAPS_MAX = 16383  # MSFS's FLAPS_SET full travel
# MSFS's TRANSPONDER STATE (0 off, 1 standby, 2 test, 3 on, 4 alt, 5 ground) as X-Plane's mode
XPDR_STATES = {0: 0, 1: 1, 2: 4, 3: 2, 4: 3, 5: 5}
FLAP_HANDLE = "sim/cockpit2/controls/flap_handle_request_ratio"
# X-Plane's autobrake switch: 0 RTO, 1 off, 2-5 the levels up to max
AUTOBRAKE = "sim/cockpit2/switches/auto_brake_level"
AUTOBRAKE_LEVELS = {"AUTOBRAKE_DISARM": 1, "AUTOBRAKE_LO_SET": 2, "AUTOBRAKE_MED_SET": 3, "AUTOBRAKE_HI_SET": 5}
OVR = "sim/operation/override/"
JSTICK = "sim/joystick/"
AXES = {  # MSFS's signed joystick-axis events onto X-Plane's -1..1 yoke ratios, each behind its override flag
    "AILERON_SET": ("yoke_roll_ratio", "override_joystick_roll"),
    "ELEVATOR_SET": ("yoke_pitch_ratio", "override_joystick_pitch"),
    "AXIS_RUDDER_SET": ("yoke_heading_ratio", "override_joystick_heading"),
    "RUDDER_SET": ("yoke_heading_ratio", "override_joystick_heading"),
    "AXIS_CYCLIC_LATERAL_SET": ("yoke_roll_ratio", "override_joystick_roll"),
    "AXIS_CYCLIC_LONGITUDINAL_SET": ("yoke_pitch_ratio", "override_joystick_pitch"),
    "ROTOR_AXIS_TAIL_ROTOR_SET": ("yoke_heading_ratio", "override_joystick_heading"),
}
BRAKES = {"AXIS_LEFT_BRAKE_SET": "sim/cockpit2/controls/left_brake_ratio",
          "AXIS_RIGHT_BRAKE_SET": "sim/cockpit2/controls/right_brake_ratio"}
TRIMS = {"AXIS_ELEV_TRIM_SET": "sim/cockpit2/controls/elevator_trim", "ELEVATOR_TRIM_SET": "sim/cockpit2/controls/elevator_trim",
         "AILERON_TRIM_SET": "sim/cockpit2/controls/aileron_trim", "RUDDER_TRIM_SET": "sim/cockpit2/controls/rudder_trim"}
ENGINE_USE = "sim/flightmodel/engine/ENGN_thro_use"
ACT = "sim/cockpit2/engine/actuators/"


def steering_limit_deg(raw_limit) -> float:
    """The nosewheel/tiller authority the aircraft declares, with MeridianATC's castoring-wheel fallback."""
    try:
        limit = float(raw_limit or 0.0)
    except (TypeError, ValueError, OverflowError):
        limit = 0.0
    if limit < 0.5:
        limit = 30.0  # free-castering models expose zero; under the override the tiller still needs authority
    return max(0.5, min(75.0, limit))


def translate(command: SimCommand, flap_detents: int = 0, engine_count: int = 0, steer_deg: float = 60.0,
              turbine: bool = False) -> list[Op]:
    """What X-Plane is asked to do for one of LocalTC's commands ([] for one it has nothing for: the AI traffic's,
    MSFS's own input events and clickspots)."""
    if isinstance(command, SetComFrequency):
        khz = int(round(command.hz / 1000))
        return [Write(f"sim/cockpit2/radios/actuators/com{2 if command.radio == 2 else 1}_frequency_hz_833", khz)]
    if isinstance(command, SelectRadio):
        return [Write("sim/cockpit2/radios/actuators/audio_com_selection", 7 if command.radio == 2 else 6)]
    if isinstance(command, SetSimVar):
        if "/" in command.name:
            indexed = re.fullmatch(r"([^\[]+)\[(\d+)\]", command.name)
            if indexed:
                return [Write(indexed.group(1), command.value, int(indexed.group(2)))]
            return [Write(command.name, command.value)]
        if command.name.upper().startswith("TRANSPONDER STATE"):
            return [Write("sim/cockpit2/radios/actuators/transponder_mode", XPDR_STATES.get(int(command.value), 3))]
        upper = command.name.upper()
        if upper == "THRUST VECTOR RATIO":
            return [Write("sim/cockpit2/controls/thrust_vector_ratio", round(max(0.0, min(1.0, command.value)), 3))]
        if upper.startswith("GENERAL ENG ANTI ICE POSITION:"):
            try:
                index = int(upper.rsplit(":", 1)[1]) - 1
            except ValueError:
                return []
            if not 0 <= index < 16:
                return []
            ratio = max(0.0, min(1.0, command.value))
            on = int(bool(ratio))
            return [Write("sim/cockpit2/engine/actuators/carb_heat_ratio", round(ratio, 3), index),
                    Write("sim/cockpit2/ice/ice_inlet_heat_on_per_engine", on, index),
                    Write("sim/cockpit2/ice/cowling_thermal_anti_ice_per_engine", on, index)]
        if upper.startswith("PROP DEICE SWITCH:"):
            try:
                index = int(upper.rsplit(":", 1)[1]) - 1
            except ValueError:
                return []
            if not 0 <= index < 16:
                return []
            on = int(bool(command.value))
            out = [Write("sim/cockpit2/ice/ice_prop_heat_on_per_engine", on, index)]
            if index == 0:
                out.insert(0, Write("sim/cockpit2/ice/ice_prop_heat_on", on))
            return out
        if upper == "STRUCTURAL DEICE SWITCH":
            on = int(bool(command.value))
            return [Write("sim/cockpit2/ice/ice_surface_boot_on", on),
                    Write("sim/cockpit2/ice/ice_surface_hot_bleed_air_on", on),
                    Write("sim/cockpit2/ice/ice_surface_tks_on", on)]
        if upper.startswith("WINDSHIELD DEICE SWITCH"):
            try:
                index = max(0, min(3, int(upper.rsplit(":", 1)[1]) - 1)) if ":" in upper else 0
            except ValueError:
                index = 0
            on = int(bool(command.value))
            out = [Write("sim/cockpit2/ice/ice_window_heat_on_window", on, index)]
            if index == 0:
                out.insert(0, Write("sim/cockpit2/ice/ice_window_heat_on", on))
            return out
        return []
    if not isinstance(command, SendSimEvent):
        return []
    name, value = command.name.strip(), command.value
    if "/" in name:  # a profile's own commands: several in turn ("a, b"), each held a while if it says ("b@3")
        out = []
        for part in (p.strip() for p in name.split(",")):
            command_name, _, hold = part.partition("@")
            out.append(Press(command_name.strip(), float(hold) if hold.strip() else 0.0))
        return out
    if name in ("ROTOR_BRAKE_OFF", "ROTOR_BRAKE_ON", "ROTOR_BRAKE"):
        ratio = 0.0 if name == "ROTOR_BRAKE_OFF" or not value else 1.0
        return [Write("sim/cockpit2/switches/rotor_brake_ratio", ratio),
                Write("sim/cockpit2/switches/rotor_brake", 1 if ratio else 0)]
    if name == "ROTOR_CLUTCH_SWITCH_SET":
        return [Write("sim/cockpit2/switches/clutch_engage", 1 if value else 0)]
    if name == "ROTOR_GOV_SWITCH_SET":
        count = max(1, min(8, int(engine_count or 1)))
        return [Write(ACT + "governor_on", 1 if value else 0, i) for i in range(count)]
    if name in AXES:
        ref, flag = AXES[name]
        ratio = max(-1.0, min(1.0, value / 16384.0))
        out = [Write(OVR + flag, 1), Write(JSTICK + ref, round(ratio, 4))]
        if "RUDDER" in name or "TAIL_ROTOR" in name:
            # X-Plane's joystick path clips/mixes yaw on some airframes; Meridian's control translation writes the
            # flight model's own heading channel beside it.
            out.append(Write("sim/flightmodel2/controls/heading_ratio", round(ratio, 4)))
        if name.startswith("AXIS_CYCLIC"):
            out.insert(0, Write(OVR + "override_artstab", 1))
        return out
    if name in BRAKES:
        ratio = max(0.0, min(1.0, value / 16383.0))
        return [Write(OVR + "override_toe_brakes", 1), Write(BRAKES[name], round(ratio, 4))]
    if name in ("STEERING_SET", "AXIS_STEERING_SET"):
        degrees = max(-1.0, min(1.0, value / 16383.0)) * steering_limit_deg(steer_deg)
        return [Write(OVR + "override_wheel_steer", 1), Write("sim/cockpit2/controls/nosewheel_steer_on", 1),
                Write("sim/flightmodel2/gear/tire_steer_command_deg", round(degrees, 2), 0),
                Write("sim/flightmodel/parts/tire_steer_cmd", round(degrees, 2), 0)]
    if name in TRIMS:
        ratio = max(-1.0, min(1.0, value / 16383.0 if "ELEV" in name else value / 100.0))
        return [Write(TRIMS[name], round(ratio, 4))]
    if name == "THROTTLE_SET":
        ratio = max(0.0, min(1.0, value / 16383.0))
        count = max(1, min(16, engine_count or 1))
        # The cockpit lever and the overridden engine input are separate channels in X-Plane. Writing only the
        # lever leaves the engine on a stale use value; writing only the use value leaves the cockpit disagreeing
        # with the power the aircraft is actually making (MeridianATC's live lever lesson).
        return [Write(OVR + "override_throttles", 1)] + [
            write for i in range(count)
            for write in (Write(ACT + "throttle_ratio", round(ratio, 4), i),
                          Write(ENGINE_USE, round(ratio, 4), i))
        ]
    if name.startswith("THROTTLE") and name.endswith("_SET") and name != "THROTTLE_SET":
        try:
            engine = int(name[len("THROTTLE"):-len("_SET")])
        except ValueError:
            return []
        if not 1 <= engine <= 16:
            return []
        ratio = max(0.0, min(1.0, value / 16383.0))
        return [Write(OVR + "override_throttles", 1),
                Write(ACT + "throttle_ratio", round(ratio, 4), engine - 1),
                Write(ENGINE_USE, round(ratio, 4), engine - 1)]
    if name == "MIXTURE_SET":
        ratio = max(0.0, min(1.0, value / 16383.0))
        count = max(1, min(16, engine_count or 1))
        return [Write(OVR + "override_mixture", 1)] + [
            Write(ACT + "mixture_ratio", round(ratio, 4), i) for i in range(count)
        ]
    if name == "PROP_PITCH_SET":
        ratio = max(0.0, min(1.0, value / 16383.0))
        count = max(1, min(16, engine_count or 1))
        # On a fixed-wing propeller this is the prop lever into X-Plane's governor. Helicopters never receive this
        # event from the fixed-wing engine-start path; their collective uses the separate collective events below.
        return [Write(OVR + "override_prop_pitch", 1)] + [
            Write(ACT + "prop_ratio", round(ratio, 4), i) for i in range(count)
        ]
    if name.startswith("AXIS_CONDITION_LEVER_") and name.endswith("_SET"):
        try:
            engine = int(name[len("AXIS_CONDITION_LEVER_"):-len("_SET")])
        except ValueError:
            return []
        ratio = max(0.0, min(1.0, value / 16383.0))
        return [Write(ACT + "mixture_ratio", round(ratio, 4), engine - 1)]
    if name.startswith("MIXTURE") and name.endswith("_SET") and name != "MIXTURE_SET":
        try:
            engine = int(name[len("MIXTURE"):-len("_SET")])
        except ValueError:
            return []
        if not 1 <= engine <= 16:
            return []
        ratio = max(0.0, min(1.0, value / 16383.0))
        return [Write(OVR + "override_mixture", 1), Write(ACT + "mixture_ratio", round(ratio, 4), engine - 1)]
    if name.startswith("SET_FUEL_VALVE_ENG"):
        try:
            engine = int(name[len("SET_FUEL_VALVE_ENG"):])
        except ValueError:
            return []
        if not 1 <= engine <= 16:
            return []
        # X-Plane's mixture/condition channel is the fuel shutoff as well as the piston mixture.
        return [Write(OVR + "override_mixture", 1), Write(ACT + "mixture_ratio", 1.0 if value else 0.0, engine - 1)]
    if name in ("MAGNETO_BOTH", "MAGNETO_OFF"):
        count = max(1, min(16, engine_count or 1))
        position = 3 if name == "MAGNETO_BOTH" else 0
        return [Write(ACT + "ignition_key", position, i) for i in range(count)]
    if (name.startswith("STARTER") and name.endswith("_SET")) or (name.startswith("SET_STARTER") and name.endswith("_HELD")):
        try:
            engine = int(name[len("STARTER"):-len("_SET")] if name.startswith("STARTER")
                         else name[len("SET_STARTER"):-len("_HELD")])
        except ValueError:
            return []
        if not 1 <= engine <= 16:
            return []
        index = engine - 1
        if value:
            # The ignition key is spring-loaded at 4 (start); the engage command is held until the start is done.
            writes: list[Op] = [Write(ACT + "ignition_key", 4, index)]
            if engine <= 8:
                writes.append(Hold(f"sim/starters/engage_starter_{engine}"))
            return writes
        # 3 is the piston's "both"; a turbine's key resting position is 0 — its igniters are the contin pair.
        out: list[Op] = [Write(ACT + "ignition_key", 0 if turbine else 3, index)]
        if engine <= 8:
            out.append(Release(f"sim/starters/engage_starter_{engine}"))
        return out
    if name in ("STARTER_SET", "TOGGLE_ALL_STARTERS"):
        count = max(1, min(16, engine_count or 1))
        if name == "TOGGLE_ALL_STARTERS" or value:
            return [Write(ACT + "ignition_key", 4, i) for i in range(count)] + [Hold("sim/engines/engage_starters")]
        return [Write(ACT + "ignition_key", 0 if turbine else 3, i) for i in range(count)] \
               + [Release("sim/engines/engage_starters")]
    if name.startswith("TURBINE_IGNITION_SWITCH_SET"):
        try:
            engine = int(name[len("TURBINE_IGNITION_SWITCH_SET"):])
        except ValueError:
            return []
        if not 1 <= engine <= 8:
            return []
        return [Press(f"sim/igniters/igniter_contin_{'on' if value else 'off'}_{engine}")]
    if name.startswith("COWLFLAP") and name.endswith("_SET"):
        try:
            engine = int(name.removeprefix("COWLFLAP").removesuffix("_SET"))
        except ValueError:
            return []
        return [Write(ACT + "cowl_flap_ratio", max(0.0, min(1.0, value / 16383.0)), engine - 1)]
    if name.startswith("ELECT_FUEL_PUMP") and name.endswith("_SET"):
        try:
            engine = int(name.removeprefix("ELECT_FUEL_PUMP").removesuffix("_SET"))
        except ValueError:
            return []
        if 1 <= engine <= 8:
            # The stock per-engine on/off commands, not an indexed dataref write: a panel that re-drives
            # the actuator channel from its own switches reverts a bare write the next frame, and the
            # command is what the clickspots themselves press. on/off set the state outright, so the
            # checklist's resends can never flip the pump back.
            return [Press(f"sim/fuel/fuel_pump_{engine}_{'on' if value else 'off'}")]
        return [Write(ACT + "fuel_pump_on", 1 if value else 0, engine - 1)]
    if name.startswith("GENERATOR") and name.endswith("_SET"):
        tail = name.removeprefix("GENERATOR").removesuffix("_SET")
        if not tail:
            count = max(1, min(8, engine_count or 1))
            return [Write("sim/cockpit2/electrical/generator_on", 1 if value else 0, i) for i in range(count)]
        try:
            engine = int(tail)
        except ValueError:
            return []
        if not 1 <= engine <= 8:
            return []
        return [Write("sim/cockpit2/electrical/generator_on", 1 if value else 0, engine - 1)]
    if name.startswith("MAGNETO") and name.endswith("_SET"):
        try:
            engine = int(name.removeprefix("MAGNETO").removesuffix("_SET"))
        except ValueError:
            return []
        if not 1 <= engine <= 16:
            return []
        return [Write(ACT + "ignition_key", max(0, min(4, int(value))), engine - 1)]
    if name.startswith("PROP_PITCH") and name.endswith("_SET"):
        try:
            engine = int(name.removeprefix("PROP_PITCH").removesuffix("_SET"))
        except ValueError:
            return []
        if not 1 <= engine <= 16:
            return []
        ratio = max(0.0, min(1.0, value / 16383.0))
        return [Write(OVR + "override_prop_pitch", 1), Write(ACT + "prop_ratio", round(ratio, 4), engine - 1)]
    if name.startswith("CARB_HEAT") and name.endswith("_SET"):
        try:
            engine = int(name.removeprefix("CARB_HEAT").removesuffix("_SET"))
        except ValueError:
            return []
        if not 1 <= engine <= 16:
            return []
        return [Write(ACT + "carb_heat_ratio", max(0.0, min(1.0, value / 16383.0)), engine - 1)]
    if name.startswith("ENG_ANTI_ICE") and name.endswith("_SET"):
        try:
            engine = int(name.removeprefix("ENG_ANTI_ICE").removesuffix("_SET"))
        except ValueError:
            return []
        if not 1 <= engine <= 16:
            return []
        on = int(bool(value))
        return [Write("sim/cockpit2/ice/ice_inlet_heat_on_per_engine", on, engine - 1),
                Write("sim/cockpit2/ice/cowling_thermal_anti_ice_per_engine", on, engine - 1)]
    if name.startswith("PROP_DEICE") and name.endswith("_SET"):
        try:
            engine = int(name.removeprefix("PROP_DEICE").removesuffix("_SET"))
        except ValueError:
            return []
        if not 1 <= engine <= 16:
            return []
        on = int(bool(value))
        out = [Write("sim/cockpit2/ice/ice_prop_heat_on_per_engine", on, engine - 1)]
        if engine == 1:
            out.insert(0, Write("sim/cockpit2/ice/ice_prop_heat_on", on))
        return out
    if name.startswith("ENGINE_BLEED") and name.endswith("_SET") and name != "ENGINE_BLEED_AIR_SOURCE_SET":
        try:
            engine = int(name.removeprefix("ENGINE_BLEED").removesuffix("_SET"))
        except ValueError:
            return []
        if not 1 <= engine <= 16:
            return []
        return [Write("sim/cockpit2/bleedair/actuators/engine_bleed_sov", 1 if value else 0, engine - 1)]
    if name == "ENGINE_BLEED_AIR_SOURCE_SET":
        count = max(1, min(16, engine_count or 1))
        return [Write("sim/cockpit2/bleedair/actuators/engine_bleed_sov", 1 if value else 0, i)
                for i in range(count)]
    if name == "APU_BLEED_AIR_SOURCE_SET":
        return [Write("sim/cockpit2/bleedair/actuators/apu_bleed", 1 if value else 0)]
    if name == "THRUST_VECTOR_SET":
        return [Write("sim/cockpit2/controls/thrust_vector_ratio", round(max(0.0, min(1.0, value / 100.0)), 3))]
    if name == "APU_GENERATOR_SET":
        return [Write("sim/cockpit2/electrical/APU_generator_on", 1 if value else 0)]
    if name == "HYDRAULIC_PUMP_SET":
        return [Write("sim/cockpit2/hydraulics/actuators/electric_hydraulic_pump_on", 1 if value else 0)]
    if name == "SMOKING_SIGN_SET":
        return [Write("sim/cockpit/switches/no_smoking", 1 if value else 0)]
    if name == "WINDOW_HEAT_SET":
        on = 1 if value else 0
        return [Write("sim/cockpit2/ice/ice_window_heat_on", on)] + \
            [Write("sim/cockpit2/ice/ice_window_heat_on_window", on, i) for i in range(4)]
    if name in ("WING_DEICE_SET", "STRUCTURAL_DEICE_SET"):
        on = 1 if value else 0
        return [Write("sim/cockpit2/ice/ice_surface_hot_bleed_air_on", on),
                Write("sim/cockpit2/ice/ice_surface_hot_bleed_air_left_on", on),
                Write("sim/cockpit2/ice/ice_surface_hot_bleed_air_right_on", on)]
    if name == "PACK_LEFT_SET":
        return [Write("sim/cockpit2/bleedair/actuators/pack_left", 1 if value else 0)]
    if name == "PACK_RIGHT_SET":
        return [Write("sim/cockpit2/bleedair/actuators/pack_right", 1 if value else 0)]
    if name == "PACK_CENTER_SET":
        return [Write("sim/cockpit2/bleedair/actuators/pack_center", 1 if value else 0)]
    if name.startswith("FUEL_SELECTOR_") and not name.endswith("_SET"):
        tail = name.removeprefix("FUEL_SELECTOR_")
        engine_text, _, position = tail.partition("_")
        try:
            engine = int(engine_text)
        except ValueError:
            return []
        values = {"OFF": 0, "LEFT": 1, "CENTER": 2, "RIGHT": 3, "ALL": 4,
                  "LEFT_MAIN": 1, "RIGHT_MAIN": 3, "LEFT_AUX": 1, "RIGHT_AUX": 3, "LEFT_TIP": 1, "RIGHT_TIP": 3}
        if position not in values:
            return []
        value = values[position]
        if engine == 1:
            return [Write("sim/cockpit2/fuel/fuel_tank_selector_left", value),
                    Write("sim/cockpit2/fuel/fuel_tank_selector", value)]
        if engine == 2:
            return [Write("sim/cockpit2/fuel/fuel_tank_selector_right", value)]
        return []
    if name == "FUEL_SELECTOR_SET" or (name.startswith("FUEL_SELECTOR_") and name.endswith("_SET")):
        # MSFS's selector enum (0 off, 1 all, 2 left, 3 right, ... 19/20 left/right main) onto X-Plane's positions
        # (0 off, 1 left, 2 center, 3 right, 4 all): names without an X-Plane position go untranslated.
        try:
            engine = 1 if name == "FUEL_SELECTOR_SET" else int(name[len("FUEL_SELECTOR_"):-len("_SET")] or 0)
        except ValueError:
            return []
        if not 1 <= engine <= 16:
            return []
        position = {0: 0, 1: 4, 2: 1, 3: 3, 4: 1, 5: 3, 6: 2, 7: 2, 8: 2, 11: 3, 12: 1, 16: 4,
                    19: 1, 20: 3}.get(int(value))
        if position is None:
            return []
        if engine == 1:
            return [Write("sim/cockpit2/fuel/fuel_tank_selector_left", position),
                    Write("sim/cockpit2/fuel/fuel_tank_selector", position)]
        if engine == 2:
            return [Write("sim/cockpit2/fuel/fuel_tank_selector_right", position)]
        return []

    if name == "NAV1_RADIO_SET_HZ":
        # X-Plane's nav actuator is MHz times 100 (11030 is 110.30 MHz).
        return [Write("sim/cockpit2/radios/actuators/nav1_frequency_hz", int(round(value / 10000.0)))]
    if name == "AXIS_COLLECTIVE_SET":
        # The axis form is signed joystick travel; the named forms below are documented unipolar lever travel.
        ratio = max(0.0, min(1.0, (value + 16383.0) / 32766.0))
        return [Write(ACT + "prop_ratio_all", round(ratio, 4))]
    if name in ("HELICOPTER_COLLECTIVE_SET", "COLLECTIVE_SET"):
        ratio = max(0.0, min(1.0, value / 16383.0))
        return [Write(ACT + "prop_ratio_all", round(ratio, 4))]
    if name in ("GEAR_DOWN", "GEAR_UP"):
        # The stock command is what most airframes honour; the writable handle is the cockpit lever itself and saves
        # custom gear models that swallow the command.
        return [Write("sim/cockpit2/controls/gear_handle_down", 1 if name == "GEAR_DOWN" else 0),
                Press(PRESSES[name])]
    if name == "AUTO_THROTTLE_ARM":
        return [Write("sim/cockpit2/autopilot/autothrottle_enabled", 1)]
    if name in ("MASTER_BATTERY_SET", "ELECTRICAL_MASTER_BATTERY_SET", "BATTERY1_SET"):
        count = 1 if name == "BATTERY1_SET" else 8
        return [Write("sim/cockpit2/electrical/battery_on", 1 if value else 0, i) for i in range(count)]
    if name == "AVIONICS_MASTER_SET":
        return [Write("sim/cockpit2/switches/avionics_power_on", 1 if value else 0)]
    if name == "CABIN_SEATBELTS_ALERT_SWITCH":
        return [Write("sim/cockpit2/switches/fasten_seat_belts", 1 if value else 0)]
    if name == "TOGGLE_PUSHBACK":
        # LocalTC's autonomous first officer passes 1 nose-left and 2 nose-right; the ordinary 0 is straight.
        command = {1: "sim/ground_ops/pushback_left", 2: "sim/ground_ops/pushback_right"}.get(
            int(value), "sim/ground_ops/pushback_straight")
        return [Press(command)]
    if name == "PITOT_HEAT_SET":
        return [Press("sim/ice/pitot_heat0_on" if value else "sim/ice/pitot_heat0_off")]
    if name == "YAW_DAMPER_SET":
        return [Press("sim/systems/yaw_damper_on" if value else "sim/systems/yaw_damper_off")]
    if name in PRESSES:
        return [Press(PRESSES[name])]
    if name in LIGHTS:
        return [Write(LIGHTS[name], 1 if value else 0)]
    if name in WRITES:
        dataref, convert = WRITES[name]
        return [Write(dataref, convert(value))]
    if name in SPOILERS:
        return [Write("sim/cockpit2/controls/speedbrake_ratio", SPOILERS[name])]
    if name == "KOHLSMAN_SET":  # MB * 16 -> inHg, the pilot's side (index 1) or the copilot's (2)
        inhg = round(value / 16.0 / 33.8639, 2)
        side = "copilot" if command.index == 2 else "pilot"
        return [Write(f"sim/cockpit2/gauges/actuators/barometer_setting_in_hg_{side}", inhg)]
    if name in FLAP_DETENTS:
        i = FLAP_DETENTS.index(name)
        ratio = 1.0 if name == "FLAPS_DOWN" else 0.0 if i == 0 else min(1.0, i / flap_detents) if flap_detents else i / 4
        return [Write(FLAP_HANDLE, round(ratio, 3))]
    if name == "FLAPS_SET":
        ratio = max(0.0, min(1.0, value / FLAPS_MAX))
        if flap_detents:
            ratio = round(ratio * flap_detents) / flap_detents
        return [Write(FLAP_HANDLE, round(ratio, 3))]
    if name == "APU_BLEED_AIR_SOURCE_SET":
        return [Write("sim/cockpit2/bleedair/actuators/apu_bleed", 1 if value else 0)]
    if name in AUTOBRAKE_LEVELS:
        return [Write(AUTOBRAKE, AUTOBRAKE_LEVELS[name])]
    if name == "SET_AUTOBRAKE_CONTROL":  # "autobrake 3": the third level, past RTO and off (a 737's knob as it reads)
        return [Write(AUTOBRAKE, max(1, min(5, int(value) + 1)))]
    return []

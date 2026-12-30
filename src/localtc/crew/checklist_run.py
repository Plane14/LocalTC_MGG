"""Reading a checklist from ``checklist_db`` against the aircraft: what the copilot sees of each item, whether it's as
the checklist wants it, and what the copilot does about it.

The copilot reads in one of three ways (``[crew] checklist_mode``, the pilot's choice):

- ``challenge`` (challenge and response, the default): it reads each challenge and waits for the captain's answer;
  the items on its own side (the seatbelt sign, the transponder, its altimeter) it answers itself; an item the
  aircraft shows wrong holds the checklist until it's right.
- ``read`` (no challenge and response): it reads each line, challenge and response, checking what it can see, and
  says what's wrong; nothing waits.
- ``auto`` (full automatic): as ``read``, and it sets what it can of its own side (and does the actions the
  aircraft's own checklist gives its copilot); what's the captain's and wrong, it says, and holds there.

An item it can't see is read and left to the captain: never answered for them.
"""

import re
from dataclasses import dataclass, field

from localtc.atc_core.phraseology import speech
from localtc.crew.actions import Cockpit
from localtc.crew.checklist_db import Checklist, Line, fill, sense_key
from localtc.crew.commands import Command

MODES = ("challenge", "read", "auto")
# The items on the copilot's side: answered (and set, when it has the hands) by it, not asked of the captain.
COPILOT_SIDE = {"seatbelt", "altimeter"}
SYSTEM_FIELDS = {"LIGHT BEACON": "light_beacon", "LIGHT STROBE": "light_strobe", "LIGHT LANDING": "light_landing",
                 "LIGHT TAXI": "light_taxi", "LIGHT NAV": "light_nav", "CABIN SEATBELTS ALERT SWITCH": "seatbelt",
                 "SPOILERS ARMED": "spoilers_armed", "AUTOPILOT MASTER": "ap_master"}
OWN_FIELDS = {"BRAKE PARKING POSITION": "parking_brake", "GEAR HANDLE POSITION": "gear_down"}
OPS = {"==": lambda a, b: abs(a - b) < 1e-6, "!=": lambda a, b: abs(a - b) >= 1e-6, "<": lambda a, b: a < b,
       "<=": lambda a, b: a <= b, ">": lambda a, b: a > b, ">=": lambda a, b: a >= b}


@dataclass
class Progress:
    """Where a checklist is: the line next (``index``), when it was asked, what each line came to ("ok", "wrong",
    "read" (not seen: the captain's), "skipped", or "" not yet), and whether it's holding on a line."""

    checklist: Checklist
    index: int = 0
    asked_t: float = 0.0
    repeats: int = 0
    held: bool = False
    paused: bool = False
    results: list[str] = field(default_factory=list)
    skipped: dict[int, str] = field(default_factory=dict)  # line -> why
    opened: dict[int, str] = field(default_factory=dict)  # line -> why it went open ("skipped", "waved", "disagrees")
    actions_sent: set[int] = field(default_factory=set)  # physical copilot actions already commanded on their line
    fix_sent: set[int] = field(default_factory=set)  # lines where a failed check's fix was commanded and held
    fix_spoken: set[int] = field(default_factory=set)  # ...and its "set." line said: resends go silently
    toggle_sent: dict[int, set] = field(default_factory=dict)  # line -> toggle vars already commanded on it
    procedure_hold: bool = False  # held for the procedure's own time/threshold, not for a control verification
    procedure_done: set[int] = field(default_factory=set)  # procedure-time gates already satisfied on their line
    control_sweep_step: int = -1  # the free-and-correct control sweep's step; -1 none/not started
    control_sweep_t: float = 0.0
    control_baseline: dict[str, float] = field(default_factory=dict)  # neutral surface offsets at the sweep's start
    control_failed: str = ""  # the surface movement that failed its independent verification

    def __post_init__(self) -> None:
        if not self.results:
            self.results = [""] * len(self.checklist.lines)

    def to_json(self, values: dict[str, str]) -> dict:
        return {"id": self.checklist.id, "name": self.checklist.name, "phase": self.checklist.phase, "index": self.index,
                "held": self.held, "paused": self.paused,
                "lines": [{"challenge": ln.challenge, "response": fill(ln.response, values), "result": r,
                           "why": self.skipped.get(i, ""), "open": self.opened.get(i, "")}
                          for i, (ln, r) in enumerate(zip(self.checklist.lines, self.results))]}


# --- the converted cards' conditions (Meridian's variable names on LocalTC's readings) --------------------------------

# Bare variable -> the systems field it reads (or (field, scale)); "engN_<var>" reads the same field's engine N.
_SYSTEM_VARS = {
    "battery_master": "battery", "autopilot": "ap_master", "autothrottle": "autothrottle_active",
    "seatbelt_sign": "seatbelt", "beacon_light": "light_beacon", "landing_light": "light_landing",
    "taxi_light": "light_taxi", "nav_light": "light_nav", "strobe_light": "light_strobe",
    "avionics_master": "avionics", "pitot_heat": "pitot_heat", "window_heat_on": "window_heat",
    "wing_deice_on": "wing_heat", "oxygen_on": "oxygen_on", "no_smoking_sign": "no_smoking",
    "yaw_damper_on": "yaw_damper", "hydraulic_pump_on": "hydraulic_pump", "hydraulic_pressure": "hydraulic_pressure",
    "main_bus_volts": "main_bus_volts", "battery_amps": "battery_amps", "suction_inhg": "suction_inhg",
    "wiper_pos": "wiper_pos", "exits_open_pct": "doors_open_pct", "brake_left_pct": "brake_left_pct",
    "minimums_ft": "minimums_ft", "cabin_altitude_ft": "cabin_altitude_ft",
    "cabin_altitude_goal_ft": "cabin_altitude_goal_ft", "apu_on": "apu_on", "apu_bleed_on": "apu_bleed",
    "apu_gen_on": "apu_gen", "pack_left_on": "pack_left", "pack_right_on": "pack_right",
    "bleed_air_on": "bleed_air_on", "spoilers_armed": "spoilers_armed", "speedbrake_pct": "spoilers_pct",
    "autobrake_pos": "autobrake", "ap_altitude_ft": "ap_altitude_sel", "apu_pct": ("apu_pct", 100.0),
    "engines_running": "engines_running", "com1_standby": "com1_standby_mhz",
    "thrust_vector_ratio": "thrust_vector_ratio", "rotor_brake_active": "rotor_brake",
    "rotor_governor_on": "rotor_governor", "rotor_clutch_active": "rotor_clutch_ratio",
    "rotor_rpm_pct": "rotor_rpm_pct", "rotor_collective_ratio": "collective_ratio",
    "collective_position": ("collective_ratio", 100.0), "elevator_trim_pct": "elevator_trim_pct",
}
# Per-engine variables -> (the tuple field, its scale). A bare name is engine one; "engN_<var>" is engine N.
_ENGINE_VARS = {
    "throttle_pct": ("engine_throttle_pct", 1.0), "condition_pct": ("engine_condition_ratio", 100.0),
    "mixture_pct": ("engine_mixture_pct", 1.0), "prop_pct": ("engine_prop_ratio", 100.0),
    "magneto_pos": ("engine_ignition", 1.0), "starter_active": ("engine_starter", 1.0),
    "fuel_pump_on": ("engine_fuel_pump", 1.0), "generator_on": ("engine_generator", 1.0),
    "alternator_on": ("engine_generator", 1.0), "oil_pressure_psi": ("engine_oil_pressure_psi", 1.0),
    "carb_heat_pct": ("engine_carb_heat_pct", 1.0), "eng_cowl_pct": ("engine_cowl_pct", 1.0),
    "engine_anti_ice_on": ("engine_anti_ice_on", 1.0), "prop_deice_on": ("engine_prop_deice_on", 1.0),
    "bleed_air_on": ("engine_bleed_on", 1.0), "fuel_selector": ("fuel_selectors", "enum"),
    "ignition_on": ("engine_ignition", 1.0), "igniter": ("engine_igniters", 1.0),
}
# LocalTC's transponder-mode names as the transponder_state enum the cards check (0 off, 1 standby, 2 test, 3 on,
# 4 alt, 5 ground).
XPDR_INT = {"off": 0, "standby": 1, "test": 2, "on": 3, "alt": 4, "ground": 5}
# The fuel selector's names as SimConnect's enum the cards check.
FUEL_SELECTOR_INT = {"off": 0, "all": 1, "left": 2, "right": 3, "left_aux": 4, "right_aux": 5, "center": 6,
                     "center2": 7, "center3": 8, "external1": 9, "external2": 10, "right_tip": 11, "left_tip": 12,
                     "crossfeed": 13, "crossfeed_left": 14, "crossfeed_right": 15, "both": 16, "external": 17,
                     "isolate": 18, "left_main": 19, "right_main": 20}
# A scalar's "not published" sentinel: an unknown reading never objects (the cards' convention).
_UNPUBLISHED = {"hydraulic_pressure": -1.0, "wiper_pos": -1, "rotor_clutch_ratio": -1.0, "autobrake": -1,
                "main_bus_volts": -1.0}
_HPA_PER_INHG = 33.8639


def _conditions(line: Line) -> list[tuple]:
    """A line's condition as a list of (var, op, value, tolerance): a single check or all of a conjunction."""
    cond = line.condition
    if cond is None:
        return []
    if cond and not isinstance(cond[0], str):  # a tuple of checks: every one must hold
        return [tuple(c) + (0.0,) * (4 - len(c)) for c in cond]
    return [tuple(cond) + (0.0,) * (4 - len(cond))]


def _engine_slot(var: str) -> tuple[str, int]:
    """The variable's base name and its engine index: "eng2_fuel_pump_on" -> ("fuel_pump_on", 1)."""
    m = re.match(r"^eng(\d{1,2})_(.+)$", var)
    return (m.group(2), int(m.group(1)) - 1) if m else (var, 0)


def check_value(var: str, c: Cockpit):
    """What the aircraft shows for a converted card's variable, or None when nothing reports it: an aircraft
    variable watched, else the own-ship or systems reading the name maps to."""
    if var in c.vars:
        return float(c.vars[var])
    base, index = _engine_slot(var)
    s, own = c.systems, c.own
    if var in ("parking_brake", "gear_down", "flaps_index", "transponder_code", "transponder_state",
               "kohlsman_hpa", "indicated_airspeed_kt"):
        if own is None:
            return None
        if var == "parking_brake":
            return float(own.parking_brake)
        if var == "gear_down":
            return float(own.gear_down)
        if var == "flaps_index":
            return float(own.flaps_index)
        if var == "transponder_code":
            try:
                return float(str(own.squawk).strip())
            except (TypeError, ValueError):
                return None
        if var == "transponder_state":
            return XPDR_INT.get(str(own.xpdr_mode), -1)
        if var == "kohlsman_hpa":
            setting = own.altimeter_setting_inhg if getattr(own, "altimeter_setting_inhg", 0) else own.altimeter_inhg
            return setting * _HPA_PER_INHG
        return own.ias_kt
    if var == "magneto1_left":
        return None if s is None or not s.engine_ignition else float(s.engine_ignition[0] in (1, 3))
    if var == "magneto1_right":
        return None if s is None or not s.engine_ignition else float(s.engine_ignition[0] in (2, 3))
    if s is None:
        return _read(var, c)  # the sim's own checklists: an own-only base resolves without systems
    mapped = _SYSTEM_VARS.get(var)  # a bare name is the system's own ("bleed_air_on"), never engine one's
    if mapped is None and base in _ENGINE_VARS:  # "engN_<var>" is engine N's; a bare engine var is engine one's
        field, scale = _ENGINE_VARS[base]
        values = getattr(s, field, ())
        if index >= len(values):
            return None
        value = values[index]
        if scale == "enum":
            return FUEL_SELECTOR_INT.get(value)
        if base == "ignition_on":  # a key position past off, or a turbine's igniter firing
            igniters = getattr(s, "engine_igniters", ())
            return float(bool(value) or (index < len(igniters) and bool(igniters[index])))
        return float(value) * scale
    if mapped is not None:
        field, scale = (mapped if isinstance(mapped, tuple) else (mapped, 1.0))
        if field == "apu_on":
            return float(s.apu_on or s.apu_pct > 0.5)
        value = getattr(s, field, None)
        if value is None or (field in _UNPUBLISHED and value == _UNPUBLISHED[field]):
            return None
        return float(value) * scale
    return _read(var, c)  # the sim's own checklists: a simvar name on its systems/ownship fields


def _hpa(value: float) -> float:
    """An altimeter setting in hectopascals, whichever unit it came in (the cards' convention)."""
    value = float(value)
    if value < 100.0:
        return value * _HPA_PER_INHG
    if 2000.0 < value < 3300.0:
        return value / 100.0 * _HPA_PER_INHG
    return value


def _ref(want, c: Cockpit, values: dict[str, str]):
    """A check's expected value: a number or a list stays; "$qnh"/"$squawk"/"$altitude"/"$heading"/"$frequency"
    resolve against the flight (None when never issued — an unknown agrees, like an unreadable variable)."""
    if not isinstance(want, str):
        return want
    if not want.startswith("$"):
        try:
            return float(want)
        except ValueError:
            return want
    name = want[1:]
    if name == "qnh":
        text = values.get("altimeter") or ""
        if text.strip().upper() in ("STD", "STANDARD"):
            return 29.92 * _HPA_PER_INHG
        try:
            return _hpa(float(text))
        except (TypeError, ValueError):
            return None
    if name == "squawk":
        text = values.get("squawk") or c.assigned_squawk or ""
        try:
            return float(str(text).strip())
        except (TypeError, ValueError):
            return None
    if name == "altitude":
        return float(c.cleared_altitude_ft) if c.cleared_altitude_ft else None
    if name == "heading":
        try:
            return float(values.get("heading") or "")
        except (TypeError, ValueError):
            return None
    if name == "frequency":
        try:
            return float(values.get("frequency") or "")
        except (TypeError, ValueError):
            return None
    return None  # "$runway", "$said": not comparable here


def _same(var: str, actual, expected, tolerance: float) -> bool:
    """The cards' equality: booleans as booleans, a code as a number, else within the check's tolerance of it."""
    if isinstance(expected, (list, tuple, set, frozenset)):
        return any(_same(var, actual, one, tolerance) for one in expected)
    if var == "transponder_code":
        try:
            return int(float(str(actual))) == int(float(str(expected)))
        except (TypeError, ValueError):
            return str(actual).strip() == str(expected).strip()
    if isinstance(expected, bool):
        return bool(actual) == bool(expected)
    if var == "kohlsman_hpa":
        try:
            return abs(_hpa(actual) - _hpa(expected)) <= max(tolerance, 0.5)
        except (TypeError, ValueError):
            return str(actual).strip().lower() == str(expected).strip().lower()
    if var.startswith("com"):
        try:
            return abs(float(actual) - float(expected)) <= max(tolerance, 0.003)
        except (TypeError, ValueError):
            return str(actual).strip().lower() == str(expected).strip().lower()
    try:
        return abs(float(actual) - float(expected)) <= max(tolerance, 0.01)
    except (TypeError, ValueError):
        return str(actual).strip().lower() == str(expected).strip().lower()


def _holds(var: str, op: str, actual, expected, tolerance: float) -> bool:
    """Whether the aircraft agrees with a check. An unresolvable expected value never objects."""
    if expected is None:
        return True
    if op in ("eq", "=="):
        return _same(var, actual, expected, tolerance)
    if op in ("ne", "!="):
        return not _same(var, actual, expected, tolerance)
    if op in ("in", "near"):
        return _same(var, actual, expected, tolerance)
    try:
        a = _hpa(actual) if var == "kohlsman_hpa" else float(actual)
        e = _hpa(expected) if var == "kohlsman_hpa" else float(expected)
    except (TypeError, ValueError):
        return False
    # The converted cards' "min"/"max" carry a tolerance; the sim's own checklists' comparisons are exact.
    if op in ("min", ">="):
        return a >= e - tolerance
    if op in ("max", "<="):
        return a <= e + tolerance
    if op == "<":
        return a < e
    if op == ">":
        return a > e
    return True


def wanted_on(response: str) -> bool | None:
    """What a response asks for of a switch: on (True), off (False), or nothing said (None: "___", "AS RQRD")."""
    r = response.upper()
    if re.search(r"\b(?:OFF|DISARM|RELEASED|UP)\b", r) and not re.search(r"\bON\b", r):
        return False
    if re.search(r"\b(?:ON|SET|ARM(?:ED)?|DOWN|DN|AUTO)\b", r):
        return True
    return None


def seen(line: Line, c: Cockpit, values: dict[str, str]) -> tuple[str, bool | None] | None:
    """What the copilot sees of a line: (in words, whether it's as the checklist wants it, None: nothing wanted to
    compare it with), or None when it can't see it."""
    checks = _conditions(line)
    if checks:
        verdicts = []
        for var, op, want, tol in checks:
            value = check_value(var, c)
            if value is not None:
                verdicts.append(_holds(var, op, value, _ref(want, c, values), tol))
        if verdicts:
            ok = all(verdicts)
            return ("as it should be" if ok else "not as it should be"), ok
    key = sense_key(line.challenge)
    if key is None or c.own is None:
        return None
    response = fill(line.response, values)
    want = wanted_on(response)
    s, own, p = c.systems, c.own, c.profile
    if key == "seatbelt":
        if s is None or "seatbelt" in p.unread:
            return None
        return ("on" if s.seatbelt else "off"), (None if want is None else s.seatbelt == want)
    if key == "beacon":
        return None if s is None else (("on" if s.light_beacon else "off"), None if want is None else s.light_beacon == want)
    if key == "strobe":
        return None if s is None else (("on" if s.light_strobe else "off"), None if want is None else s.light_strobe == want)
    if key == "parking_brake":
        return ("set" if own.parking_brake else "released"), (None if want is None else own.parking_brake == want)
    if key == "gear":
        return ("down" if own.gear_down else "up"), (None if want is None else own.gear_down == want)
    if key == "spoilers":
        if "spoilers_armed" in p.unread:
            return None  # an aircraft that never shows them armed: the captain's word
        return None if s is None else (("armed" if s.spoilers_armed else "not armed"),
                                       None if want is None else s.spoilers_armed == want)
    if key == "transponder":
        mode = {"alt": "TA/RA", "on": "on", "standby": "standby"}.get(own.xpdr_mode, own.xpdr_mode)
        return mode, None  # the captain's, on their word (an airliner's panel doesn't always reach the sim's variable)
    if key == "altimeter":
        setting = own.altimeter_setting_inhg if getattr(own, "altimeter_setting_inhg", 0) else own.altimeter_inhg
        std = abs(setting - 29.92) < 0.005
        wanted = values.get("altimeter", "")
        shown = "standard" if std else speech.altimeter_display(setting)
        if not wanted:
            return shown, None
        if wanted.upper() in ("STD", "STANDARD"):
            return shown, std
        try:
            target = float(wanted) / 33.8639 if float(wanted) > 100 else float(wanted)
        except ValueError:
            return shown, None
        return shown, abs(setting - target) < 0.02
    if key == "flaps":
        if not c.flaps_known or c.flaps_index is None:
            return None
        name = p.detent_name(c.flaps_index, c.flap_positions, on_ground=own.on_ground)
        plan = values.get("flaps", "")
        if plan and "{flaps}" in line.response:
            return name, _norm(name) == _norm(plan) or _norm(name.replace("+F", "")) == _norm(plan)
        return name, (c.flaps_index == 0 if want is False else None)
    if key == "autobrake":
        if s is None or s.autobrake < 0:
            return None
        return (p.autobrake_name(s.autobrake) or str(s.autobrake)), None
    if key == "fuel":
        return (values.get("fuel") or None, True) if values.get("fuel") else None
    return None


ALTIMETER_BY_ITSELF = False  # the copilot sets the altimeter only when asked to


# --- what the copilot can set when a check disagrees -----------------------------------------------------------------

# Switch checks -> the MSFS-style key event that throws them (each sim translates it); value is 1 or 0.
_SWITCH_EVENTS = {
    "battery_master": "MASTER_BATTERY_SET", "avionics_master": "AVIONICS_MASTER_SET",
    "pitot_heat": "PITOT_HEAT_SET", "yaw_damper_on": "YAW_DAMPER_SET",
    "no_smoking_sign": "SMOKING_SIGN_SET", "window_heat_on": "WINDOW_HEAT_SET",
    "wing_deice_on": "WING_DEICE_SET", "hydraulic_pump_on": "HYDRAULIC_PUMP_SET",
    "apu_gen_on": "APU_GENERATOR_SET", "pack_left_on": "PACK_LEFT_SET", "pack_right_on": "PACK_RIGHT_SET",
    "bleed_air_on": "ENGINE_BLEED_AIR_SOURCE_SET", "apu_bleed_on": "APU_BLEED_AIR_SOURCE_SET",
    "rotor_governor_on": "ROTOR_GOV_SWITCH_SET", "rotor_clutch_active": "ROTOR_CLUTCH_SWITCH_SET",
}
# Per-engine switches: "{n}" is the engine's number; a bare name is engine one's, like the checks read it.
_ENGINE_SWITCH_EVENTS = {
    "fuel_pump_on": "ELECT_FUEL_PUMP{n}_SET", "generator_on": "GENERATOR{n}_SET",
    "alternator_on": "GENERATOR{n}_SET", "bleed_air_on": "ENGINE_BLEED{n}_SET",
    "engine_anti_ice_on": "ENG_ANTI_ICE{n}_SET", "prop_deice_on": "PROP_DEICE{n}_SET",
    "magneto_pos": "MAGNETO{n}_SET",
}
# Per-engine levers: the check's percent as the events' 0..16383 axis travel.
_ENGINE_LEVER_EVENTS = {
    "throttle_pct": "THROTTLE{n}_SET", "mixture_pct": "MIXTURE{n}_SET",
    "condition_pct": "AXIS_CONDITION_LEVER_{n}_SET", "prop_pct": "PROP_PITCH{n}_SET",
    "carb_heat_pct": "CARB_HEAT{n}_SET", "eng_cowl_pct": "COWLFLAP{n}_SET",
}
_XPDR_FIX = {0: "standby", 1: "standby", 2: "on", 3: "on", 4: "alt", 5: "alt"}
_RATIO_AXIS = {"rotor_collective_ratio": "HELICOPTER_COLLECTIVE_SET", "collective_position": "HELICOPTER_COLLECTIVE_SET",
               "elevator_trim_pct": "ELEVATOR_TRIM_SET"}

# The checklist variables whose switch is a toggle rather than a set on enough aircraft that asking again risks
# flipping it back: each is commanded once per item.
TOGGLED_ONCE = {"seatbelt_sign", "fuel_pump_on", "generator_on", "alternator_on", "ignition_on", "igniter"}
# Card phases whose items belong on the ground: one still reading because its words were slow moves nothing once
# the aeroplane is airborne (low idle is right at twelve percent on the ramp, not in a go-around).
GROUND_PHASES = {"cockpit_prep", "before_start", "after_start", "taxi", "line_up",
                 "after_landing", "parking", "securing"}
# Checks that may never be asked off except parked: cutting them while moving or airborne kills engines or power.
_PARKED_CUT = {"battery_master", "avionics_master", "generator_on", "alternator_on", "magneto_pos", "ignition_on",
               "igniter", "magneto1_left", "magneto1_right", "fuel_selector", "engines_running",
               "rotor_governor_on", "rotor_clutch_active"}
# ...and the levers whose zero travel is the same cutoff.
_PARKED_CUT_LEVERS = {"mixture_pct", "condition_pct", "prop_pct"}


def _want_on(want) -> bool | None:
    """The state a check wants of a switch, as True/False."""
    try:
        return float(want) != 0.0
    except (TypeError, ValueError):
        return None


_FIX_UNITS = re.compile(r"_(on|pct|pos|active|ratio|state|index|deg|psi|fpm|ft|mhz|hpa|volts|amps|inhg|gal|lb|pph|s)$")


def _fix_command(var: str, op: str, want, c: Cockpit, phase: str = "") -> Command | None:
    """The command that makes a failed check hold, or None when the variable is a gauge, not a control — or the
    moment is wrong for it: a cutoff only parked, a throttle push only off the roll, the gear up only climbing."""
    if want is None or op in ("ne", "!="):
        return None
    if isinstance(want, (list, tuple)):
        if not want:
            return None
        want = want[0]  # "in": the first acceptable position
    base, index = _engine_slot(var)
    want_on = _want_on(want)
    own = c.own
    on_ground = own is None or bool(own.on_ground)
    gs = float(own.gs_kt) if own is not None else 0.0
    parked = on_ground and gs <= 5.0
    if want_on is False and not parked and base in _PARKED_CUT:
        return None  # an off ask while moving or airborne: the electrics and the fuel stay as they are
    if base in _PARKED_CUT_LEVERS and not parked:
        try:
            if float(want) <= 5.0:
                return None  # a lever to cutoff is a parked ask
        except (TypeError, ValueError):
            pass
    if phase in ("cockpit_prep", "before_start") and want_on is False \
            and base in ("mixture_pct", "condition_pct", "magneto_pos", "fuel_selector") \
            and c.systems is not None and c.systems.engines_running > 0:
        return None  # a pre-start card after the engines are running never cuts them
    if base == "throttle_pct" and on_ground and gs > 30.0:
        try:
            blocked = float(want) > 20.0
        except (TypeError, ValueError):
            blocked = True
        if blocked:
            return None  # on the roll the only throttle a card may move is a pull
    if var == "parking_brake" and (not on_ground or gs > 5.0):
        return None  # the brake's moment is the stand, not the roll or the air
    if var == "rotor_brake_active" and want_on is True and c.systems is not None \
            and (c.systems.engines_running > 0 or float(c.systems.rotor_rpm_pct or 0.0) >= 40.0):
        return None  # never the rotor brake against a running engine or a turning rotor
    if var in ("autopilot", "autothrottle") and want_on is True and on_ground:
        return None
    if var == "gear_down" and want_on is False and own is not None \
            and (own.on_ground or (float(own.vs_fpm) < 100.0 and float(own.alt_agl_ft) < 50.0)):
        return None  # never raise the gear without positive climb, whatever the card wants there
    base_stem = _FIX_UNITS.sub("", base)
    eng_stem = f"eng{index + 1}_{base_stem}"
    # This aircraft's own fix first ("fix_eng1_ignition_on" — a switch XLua owns): the explicitly-numbered stem for
    # an engN_ variable, the bare stem for a bare one, then the other; on/off by the direction's action.
    stems = (eng_stem, base_stem) if var.startswith("eng") else (base_stem, eng_stem)
    for key in stems:
        direction = f"_{'on' if want_on else 'off'}" if want_on is not None else ""
        if f"fix_{key}{direction}" in c.profile.actions or f"fix_{key}" in c.profile.actions:
            try:
                value = f"{float(want):g}"
            except (TypeError, ValueError):
                value = str(want)
            return Command("fix", value, key)
    if var in _SWITCH_EVENTS:
        on = _want_on(want)
        return Command("sim_event", "1" if on else "0", _SWITCH_EVENTS[var]) if on is not None else None
    if var not in _SYSTEM_VARS and base in _ENGINE_SWITCH_EVENTS:
        if base == "magneto_pos":  # the key position itself; "start" (4) is fixed to "both" (3): it springs back
            try:
                pos = min(3, max(0, int(float(want))))
            except (TypeError, ValueError):
                return None
            return Command("sim_event", str(pos), f"MAGNETO{index + 1}_SET")
        on = _want_on(want)
        return Command("sim_event", "1" if on else "0", _ENGINE_SWITCH_EVENTS[base].format(n=index + 1)) \
            if on is not None else None
    if var not in _SYSTEM_VARS and base in _ENGINE_LEVER_EVENTS:
        try:
            travel = int(round(float(want) * 163.83))
        except (TypeError, ValueError):
            return None
        return Command("sim_event", str(travel), _ENGINE_LEVER_EVENTS[base].format(n=index + 1))
    if var in _RATIO_AXIS:
        try:
            n = float(want)
        except (TypeError, ValueError):
            return None
        return Command("sim_event", str(int(round(n * (163.83 if n > 1.5 else 16383.0)))), _RATIO_AXIS[var])
    on = _want_on(want) if not isinstance(want, str) else None
    if var in ("beacon_light", "nav_light", "strobe_light", "landing_light", "taxi_light") and on is not None:
        return Command("light", "on" if on else "off", var.removesuffix("_light"))
    if var == "seatbelt_sign" and on is not None:
        return Command("seatbelt", "on" if on else "off")
    if var == "thrust_vector_ratio":
        try:
            return Command("sim_event", str(int(round(float(want) * 100.0))), "THRUST_VECTOR_SET")
        except (TypeError, ValueError):
            return None
    if var in ("apu_on", "apu_pct") and on is not None:
        return Command("apu", "start" if on else "stop")
    if var == "autopilot" and on is not None:
        return Command("autopilot", "on" if on else "off")
    if var == "autothrottle" and on is not None:
        return Command("autothrottle", "on" if on else "off")
    if var == "parking_brake" and on is not None:
        return Command("parking_brake", "on" if on else "off")
    if var == "spoilers_armed" and on is not None:
        return Command("spoilers", "arm" if on else "disarm")
    if var == "speedbrake_pct":
        try:
            return Command("spoilers", "extend" if float(want) > 5.0 else "retract")
        except (TypeError, ValueError):
            return None
    if var == "gear_down" and on is not None:
        return Command("gear", "down" if on else "up")
    if var == "flaps_index":
        try:
            return Command("flaps", str(int(float(want))))
        except (TypeError, ValueError):
            return None
    if var == "autobrake_pos":
        try:
            return Command("autobrake", str(int(float(want))))
        except (TypeError, ValueError):
            return None
    if var == "transponder_state":
        try:
            return Command("transponder", _XPDR_FIX[int(float(want))])
        except (TypeError, ValueError, KeyError):
            return None
    if var == "transponder_code":
        try:
            return Command("squawk", f"{int(float(want)):04d}")
        except (TypeError, ValueError):
            return None
    if var == "kohlsman_hpa":
        try:
            return Command("altimeter", str(int(round(float(want)))), "hpa")
        except (TypeError, ValueError):
            return None
    if var == "ap_altitude_ft":
        try:
            return Command("altitude", str(int(float(want))))
        except (TypeError, ValueError):
            return None
    if var == "com1_standby":
        try:
            return Command("com_standby", f"{float(want):.3f}".rstrip("0").rstrip("."))
        except (TypeError, ValueError):
            return None
    if var == "ignition_on" or var in ("magneto1_left", "magneto1_right") or (
            var not in _SYSTEM_VARS and base in ("ignition_on", "igniter")):
        # A turbine's switch is its continuous igniter; a piston's key position past "off" is "both".
        on = _want_on(want)
        if on is None:
            return None
        kind = int(getattr(c.systems, "engine_type", 0) or 0) if c.systems is not None else 0
        if kind in (1, 3, 5):
            return Command("sim_event", "1" if on else "0", f"TURBINE_IGNITION_SWITCH_SET{index + 1}")
        return Command("sim_event", "3" if on else "0", f"MAGNETO{index + 1}_SET")
    if var not in _SYSTEM_VARS and base == "fuel_selector":
        try:
            # The sims' own SET event takes the selector enum; each bridge puts its position's name on it.
            position = (FUEL_SELECTOR_INT.get(want) if isinstance(want, str)
                        else int(float(want)))
        except (TypeError, ValueError):
            return None
        if position is None:
            return None
        event = "FUEL_SELECTOR_SET" if index == 0 else f"FUEL_SELECTOR_{index + 1}_SET"
        return Command("sim_event", str(position), event)
    if var == "rotor_brake_active" and on is not None:
        return Command("sim_event", "1", "ROTOR_BRAKE_ON" if on else "ROTOR_BRAKE_OFF")
    return None


def fix_pairs(line: Line, c: Cockpit, values: dict[str, str], phase: str = "",
              once: "frozenset | set" = frozenset()) -> list[tuple[str, Command]] | None:
    """(variable, command) for each check the aircraft fails and the copilot can set, minus the toggle vars in
    ``once``; None when a failed check has no command — the item holds for the captain rather than doing half.
    A ground card's items move nothing once the aeroplane is airborne."""
    if phase in GROUND_PHASES and c.own is not None and not c.own.on_ground:
        return []
    checks = _conditions(line)
    raw_blind = line.blind
    if raw_blind and not isinstance(raw_blind[0], str):
        blind = [tuple(one) + (0.0,) * (4 - len(one)) for one in raw_blind]
    else:
        blind = [tuple(raw_blind) + (0.0,) * (4 - len(raw_blind))] if raw_blind else []
    if checks or blind:
        out: list[tuple[str, Command]] = []
        entries = [(one, False) for one in checks] + [(one, True) for one in blind]
        for (var, op, want, tol), is_blind in entries:
            actual = check_value(var, c)
            if actual is None and not is_blind:
                continue  # a published check with no reading is neither evidence nor a reason to move blindly
            if actual is not None and _holds(var, op, actual, _ref(want, c, values), tol):
                continue
            cmd = _fix_command(var, op, _ref(want, c, values), c, phase)
            if cmd is None:
                return None
            key = once_key(var, cmd, c)
            if key is not None and key in once:
                continue  # asked once already; a toggle asked again flips it back
            out.append((var, cmd))
        return out
    key = sense_key(line.challenge)
    response = fill(line.response, values).upper()
    if key == "seatbelt" and "seatbelt_sign" not in once:
        on = wanted_on(response)
        return [("seatbelt_sign", Command("seatbelt", "on" if on else "off"))] if on is not None else []
    if key == "altimeter" and not ALTIMETER_BY_ITSELF:
        return []  # read, never set by the copilot (the knobs differ on every aircraft)
    if key == "altimeter" and "kohlsman_hpa" not in once:
        wanted = values.get("altimeter", "")
        if wanted.upper() in ("STD", "STANDARD"):
            return [("kohlsman_hpa", Command("altimeter", "29.92"))]
        try:
            n = float(wanted)
        except ValueError:
            return []
        return [("kohlsman_hpa", Command("altimeter", str(int(n)), "hpa"))] if n > 100 \
            else [("kohlsman_hpa", Command("altimeter", f"{n:.2f}"))]
    return []


def once_key(var: str, cmd: Command, c: Cockpit) -> str | None:
    """The once-per-item dedupe key for a fix whose transport can toggle — a second send risks flipping it back
    (a profile's own switch command, a blind toggle event, the trapped-pressure brake's pedals). An idempotent
    ``*_SET`` event re-sent changes nothing, so it may be re-asked freely."""
    if cmd.action == "sim_event" and str(cmd.target).endswith("_SET"):
        return None
    base, _index = _engine_slot(var)
    if base in TOGGLED_ONCE:
        return var
    if var == "parking_brake" and c.own is not None and c.own.parking_brake_trap:
        return var
    return None


def side(line: Line) -> str:
    """Whose an item is: "copilot" for its own side, else "captain"."""
    return "copilot" if sense_key(line.challenge) in COPILOT_SIDE else "captain"


def say(line: Line, values: dict[str, str]) -> str:
    """A line as read: "Parking brake... set." (the response's ___ left out: said as it's set)."""
    challenge = _speakable(line.challenge)
    response = _speakable(fill(line.response, values))
    if not response or "___" in response or response.strip(" .") in ("", "_"):
        return f"{challenge}?"
    return f"{challenge}, {response}."


def done(line: Line, values: dict[str, str], word: str) -> str:
    """A line of the copilot's own as it's set: "TCAS, TA or TA/RA, set." """
    words = say(line, values)
    return words.replace("?", f", {word}.") if words.endswith("?") else f"{words.rstrip('.')}, {word}."


def _read(var: str, c: Cockpit) -> float | None:
    if var in c.vars:
        return float(c.vars[var])
    base = var.split(":")[0].strip().upper()
    if base in SYSTEM_FIELDS and c.systems is not None:
        return float(bool(getattr(c.systems, SYSTEM_FIELDS[base])))
    if base in OWN_FIELDS and c.own is not None:
        return float(bool(getattr(c.own, OWN_FIELDS[base])))
    return None


# A checklist's abbreviations as said; the acronyms said as letters stay capitals.
SAID = {"T.O": "takeoff", "RWY": "runway", "W/S": "windshear", "LDG": "landing", "SPLRS": "spoilers", "BRK": "brake",
        "LT": "lights", "ENG": "engine", "SEL": "selector", "PRED": "predictive", "BAT": "batteries", "EXT": "exterior",
        "QTY": "quantity", "DN": "down", "GND": "ground", "PARK": "parking", "APPR": "approach", "CHKD": "checked",
        "RQRD": "required", "AS": "as", "NO": "no", "INOP": "inop", "ALT": "altitude", "HDG": "heading", "SPD": "speed",
        "STBY": "standby", "SYS": "system", "FLT": "flight", "CTL": "control", "CTLS": "controls", "MEMO": "memo"}
ACRONYMS = {"TCAS", "ECAM", "APU", "ADIRS", "IRS", "IRSS", "EFBS", "EFB", "MCP", "CDU", "FMS", "MCDU", "ATC", "VREF",
            "TA", "RA", "TA/RA", "V1", "VR", "V2", "QNH", "STD", "ILS", "RNAV", "VOR", "XPDR", "ND", "PFD", "IFE", "EICAS",
            "PTU", "ECL", "DU", "RTO", "MAX", "CONF"}


def _speakable(text: str) -> str:
    """ "T.O RWY ___ (BOTH)" as said: "Takeoff runway, both" (the words, the acronyms as letters)."""
    t = re.sub(r"\(BOTH\)", " both", text).replace("&", " and ")
    words = []
    for word in t.split():
        up = word.upper().strip(",.")
        if up in SAID:
            words.append(SAID[up])
        elif up in ACRONYMS or re.fullmatch(r"[A-Z]?\d+[A-Z]?", up):
            words.append(word.upper())
        else:
            words.append(word.lower())
    out = " ".join(words).strip()
    return out[:1].upper() + out[1:]


def _norm(text: str) -> str:
    return re.sub(r"[^A-Z0-9+]", "", text.upper()).replace("CONF", "")

"""SimVar data definitions and their decoding into sim_api events.

Each tuple is registered as one SimConnect data definition; the sim returns
the values packed in the same order.
"""

import struct
from dataclasses import dataclass
from typing import Any

import msgspec

from localtc.sim_api import AircraftIdentity, AircraftSystems, OwnshipState, TrafficFlight, TrafficTarget
from localtc.sim_api.units import bco16_to_squawk, round_mhz, xpdr_mode_name
from localtc.sim_bridge.protocol import DataType

F64, I32 = DataType.FLOAT64, DataType.INT32
S8, S32, S64, S128, S256 = DataType.STRING8, DataType.STRING32, DataType.STRING64, DataType.STRING128, DataType.STRING256


@dataclass(frozen=True)
class Datum:
    field: str
    simvar: str
    units: str | None  # None for strings
    datatype: DataType = F64


OWNSHIP: tuple[Datum, ...] = (
    Datum("lat", "PLANE LATITUDE", "degrees"),
    Datum("lon", "PLANE LONGITUDE", "degrees"),
    Datum("alt_msl_ft", "PLANE ALTITUDE", "feet"),
    Datum("alt_indicated_ft", "INDICATED ALTITUDE", "feet"),
    Datum("alt_agl_ft", "PLANE ALT ABOVE GROUND", "feet"),
    Datum("altimeter_inhg", "KOHLSMAN SETTING HG:1", "inHg"),
    Datum("hdg_mag", "PLANE HEADING DEGREES MAGNETIC", "degrees"),
    Datum("hdg_true", "PLANE HEADING DEGREES TRUE", "degrees"),
    Datum("ias_kt", "AIRSPEED INDICATED", "knots"),
    Datum("gs_kt", "GROUND VELOCITY", "knots"),
    Datum("vs_fpm", "VERTICAL SPEED", "feet per minute"),
    Datum("on_ground", "SIM ON GROUND", "Bool", I32),
    Datum("xpdr_code", "TRANSPONDER CODE:1", "Bco16", I32),
    Datum("xpdr_state", "TRANSPONDER STATE:1", "Enum", I32),
    Datum("xpdr_ident", "TRANSPONDER IDENT:1", "Bool", I32),
    # Requested in MHz rather than BCD16 so 8.33 kHz channels survive.
    Datum("com1_mhz", "COM ACTIVE FREQUENCY:1", "MHz"),
    Datum("com2_mhz", "COM ACTIVE FREQUENCY:2", "MHz"),
    Datum("com1_tx", "COM TRANSMIT:1", "Bool", I32),
    Datum("com2_tx", "COM TRANSMIT:2", "Bool", I32),
    Datum("com2_rx", "COM RECEIVE:2", "Bool", I32),
    Datum("com1_type", "COM ACTIVE FREQ TYPE:1", None, S32),
    Datum("com1_ident", "COM ACTIVE FREQ IDENT:1", None, S32),
    Datum("gear_down", "GEAR HANDLE POSITION", "Bool", I32),
    Datum("flaps_index", "FLAPS HANDLE INDEX", "Number", I32),
    Datum("parking_brake", "BRAKE PARKING POSITION", "Bool", I32),
    Datum("engine_running", "GENERAL ENG COMBUSTION:1", "Bool", I32),
    Datum("on_runway", "ON ANY RUNWAY", "Bool", I32),
    # Fuel and weight: what an emergency call and a realistic clearance limit are worked out from.
    Datum("fuel_lb", "FUEL TOTAL QUANTITY WEIGHT", "pounds"),
    Datum("fuel_flow_pph", "ENG FUEL FLOW PPH:1", "pounds per hour"),
    Datum("gross_weight_lb", "TOTAL WEIGHT", "pounds"),
    Datum("wind_dir_true", "AMBIENT WIND DIRECTION", "degrees"),
    Datum("wind_kt", "AMBIENT WIND VELOCITY", "knots"),
    Datum("magvar", "MAGVAR", "degrees"),
    Datum("altimeter_setting_inhg", "SEA LEVEL PRESSURE", "inHg"),
    Datum("temperature_c", "AMBIENT TEMPERATURE", "celsius"),
    Datum("visibility_m", "AMBIENT VISIBILITY", "meters"),
    Datum("precip", "AMBIENT PRECIP STATE", "mask", I32),
    Datum("in_cloud", "AMBIENT IN CLOUD", "Bool", I32),
    Datum("zulu_s", "ZULU TIME", "seconds"),
    # Not every aircraft reports combustion (MSFS 2024's CS300 never does): N1 or RPM says the engine is turning.
    Datum("eng_n1", "TURB ENG N1:1", "percent"),
    Datum("eng_rpm", "GENERAL ENG RPM:1", "rpm"),
    # For the ATIS (added in 0.4, last so an older sim that doesn't know them only loses these): how hard it's
    # raining or snowing, and smoke (wildfire haze).
    Datum("precip_rate_mm", "AMBIENT PRECIP RATE", "millimeters of water"),
    Datum("in_smoke", "AMBIENT IN SMOKE", "Bool", I32),
    # The local time where the aircraft is (0.6, last): the cabin crew's "the local time is".
    Datum("local_s", "LOCAL TIME", "seconds"),
    # Attitude and true airspeed for the autonomous flight controls (last, so an older sim only loses these).
    Datum("pitch_deg", "PLANE PITCH DEGREES", "degrees"),
    Datum("bank_deg", "PLANE BANK DEGREES", "degrees"),
    Datum("tas_kt", "AIRSPEED TRUE", "knots"),
    Datum("track_true_deg", "GPS GROUND TRUE TRACK", "degrees"),
    # The stock pushback tug (last, like the attitude additions): autonomous departure waits for it before taxi.
    Datum("pushback_attached", "PUSHBACK ATTACHED", "Bool", I32),
    Datum("pushback_wait", "PUSHBACK WAIT", "Bool", I32),
)

# Requested with PERIOD_SECOND + FLAG_CHANGED, so it only arrives when something changes.
IDENTITY: tuple[Datum, ...] = (
    Datum("title", "TITLE", None, S256),
    Datum("atc_id", "ATC ID", None, S32),
    Datum("airline", "ATC AIRLINE", None, S64),
    Datum("flight_number", "ATC FLIGHT NUMBER", None, S8),
    Datum("atc_type", "ATC TYPE", None, S32),
    Datum("atc_model", "ATC MODEL", None, S32),
)

# The switches and settings the copilot checks (localtc.crew). Requested with PERIOD_SECOND + FLAG_CHANGED.
AIRCRAFT: tuple[Datum, ...] = (
    Datum("gear_pct", "GEAR TOTAL PCT EXTENDED", "percent"),
    Datum("flaps_pct", "TRAILING EDGE FLAPS LEFT PERCENT", "percent"),
    Datum("flaps_positions", "FLAPS NUM HANDLE POSITIONS", "Number", I32),
    Datum("spoilers_pct", "SPOILERS HANDLE POSITION", "percent"),
    Datum("spoilers_armed", "SPOILERS ARMED", "Bool", I32),
    Datum("light_landing", "LIGHT LANDING", "Bool", I32),
    Datum("light_taxi", "LIGHT TAXI", "Bool", I32),
    Datum("light_strobe", "LIGHT STROBE", "Bool", I32),
    Datum("light_beacon", "LIGHT BEACON", "Bool", I32),
    Datum("light_nav", "LIGHT NAV", "Bool", I32),
    Datum("light_logo", "LIGHT LOGO", "Bool", I32),
    Datum("ap_master", "AUTOPILOT MASTER", "Bool", I32),
    Datum("ap_heading", "AUTOPILOT HEADING LOCK", "Bool", I32),
    Datum("ap_nav", "AUTOPILOT NAV1 LOCK", "Bool", I32),
    Datum("ap_approach", "AUTOPILOT APPROACH HOLD", "Bool", I32),
    Datum("ap_altitude", "AUTOPILOT ALTITUDE LOCK", "Bool", I32),
    Datum("ap_vs", "AUTOPILOT VERTICAL HOLD", "Bool", I32),
    Datum("ap_flc", "AUTOPILOT FLIGHT LEVEL CHANGE", "Bool", I32),
    Datum("athr_armed", "AUTOPILOT THROTTLE ARM", "Bool", I32),
    Datum("ap_heading_sel", "AUTOPILOT HEADING LOCK DIR", "degrees"),
    Datum("ap_altitude_sel", "AUTOPILOT ALTITUDE LOCK VAR", "feet"),
    Datum("ap_speed_sel", "AUTOPILOT AIRSPEED HOLD VAR", "knots"),
    Datum("ap_vs_sel", "AUTOPILOT VERTICAL HOLD VAR", "feet per minute"),
    Datum("com1_standby_mhz", "COM STANDBY FREQUENCY:1", "MHz"),
    Datum("nav1_mhz", "NAV ACTIVE FREQUENCY:1", "MHz"),
    Datum("radio_height_ft", "RADIO HEIGHT", "feet"),
    Datum("battery", "ELECTRICAL MASTER BATTERY", "Bool", I32),
    Datum("eng1", "GENERAL ENG COMBUSTION:1", "Bool", I32),
    Datum("eng2", "GENERAL ENG COMBUSTION:2", "Bool", I32),
    Datum("eng3", "GENERAL ENG COMBUSTION:3", "Bool", I32),
    Datum("eng4", "GENERAL ENG COMBUSTION:4", "Bool", I32),
    Datum("n1_1", "ENG N1 RPM:1", "percent"), Datum("n1_2", "ENG N1 RPM:2", "percent"),
    Datum("n1_3", "ENG N1 RPM:3", "percent"), Datum("n1_4", "ENG N1 RPM:4", "percent"),
    Datum("n2_1", "ENG N2 RPM:1", "percent"), Datum("n2_2", "ENG N2 RPM:2", "percent"),
    Datum("n2_3", "ENG N2 RPM:3", "percent"), Datum("n2_4", "ENG N2 RPM:4", "percent"),
    Datum("mach", "AIRSPEED MACH", "mach"),
    Datum("rpm1", "GENERAL ENG RPM:1", "rpm"), Datum("rpm2", "GENERAL ENG RPM:2", "rpm"),
    Datum("rpm3", "GENERAL ENG RPM:3", "rpm"), Datum("rpm4", "GENERAL ENG RPM:4", "rpm"),
    Datum("itt1", "TURB ENG ITT:1", "rankine"), Datum("itt2", "TURB ENG ITT:2", "rankine"),
    Datum("itt3", "TURB ENG ITT:3", "rankine"), Datum("itt4", "TURB ENG ITT:4", "rankine"),
    Datum("cht1", "ENG CYLINDER HEAD TEMPERATURE:1", "rankine"), Datum("cht2", "ENG CYLINDER HEAD TEMPERATURE:2", "rankine"),
    Datum("cht3", "ENG CYLINDER HEAD TEMPERATURE:3", "rankine"), Datum("cht4", "ENG CYLINDER HEAD TEMPERATURE:4", "rankine"),
    Datum("tq1", "ENG TORQUE:1", "foot pounds"), Datum("tq2", "ENG TORQUE:2", "foot pounds"),
    Datum("tq3", "ENG TORQUE:3", "foot pounds"), Datum("tq4", "ENG TORQUE:4", "foot pounds"),
    Datum("max_rpm", "ENG MAX RPM:1", "rpm"),
    Datum("cond1", "TURB ENG CONDITION LEVER POSITION:1", "Enum", I32),
    Datum("cond2", "TURB ENG CONDITION LEVER POSITION:2", "Enum", I32),
    Datum("cond3", "TURB ENG CONDITION LEVER POSITION:3", "Enum", I32),
    Datum("cond4", "TURB ENG CONDITION LEVER POSITION:4", "Enum", I32),
    Datum("mixpos1", "GENERAL ENG MIXTURE LEVER POSITION:1", "percent"),
    Datum("mixpos2", "GENERAL ENG MIXTURE LEVER POSITION:2", "percent"),
    Datum("mixpos3", "GENERAL ENG MIXTURE LEVER POSITION:3", "percent"),
    Datum("mixpos4", "GENERAL ENG MIXTURE LEVER POSITION:4", "percent"),
    Datum("throt1", "GENERAL ENG THROTTLE LEVER POSITION:1", "percent"),
    Datum("throt2", "GENERAL ENG THROTTLE LEVER POSITION:2", "percent"),
    Datum("throt3", "GENERAL ENG THROTTLE LEVER POSITION:3", "percent"),
    Datum("throt4", "GENERAL ENG THROTTLE LEVER POSITION:4", "percent"),
)

# Asked for separately from AIRCRAFT: an add-on (or a sim version) that doesn't know one of these names fails only
# this request, not the switches the copilot works with.
AIRCRAFT_EXTRA: tuple[Datum, ...] = (
    Datum("vs0_kt", "DESIGN SPEED VS0", "knots"),
    Datum("vs1_kt", "DESIGN SPEED VS1", "knots"),
    Datum("takeoff_kt", "DESIGN TAKEOFF SPEED", "knots"),
    Datum("vmo_kt", "DESIGN SPEED VC", "knots"),
    Datum("stall_warning", "STALL WARNING", "Bool", I32),
    Datum("overspeed_warning", "OVERSPEED WARNING", "Bool", I32),
    Datum("aoa_rad", "INCIDENCE ALPHA", "radians"),
    Datum("stall_aoa_rad", "STALL ALPHA", "radians"),
    Datum("loc_received", "NAV HAS LOCALIZER:1", "Bool", I32),
    Datum("gs_received", "NAV HAS GLIDE SLOPE:1", "Bool", I32),
    Datum("loc_deviation", "NAV CDI:1", "Number"),
    Datum("gs_deviation", "NAV GSI:1", "Number"),
    Datum("left_aileron_surface_rad", "AILERON LEFT DEFLECTION", "radians"),
    Datum("right_aileron_surface_rad", "AILERON RIGHT DEFLECTION", "radians"),
    Datum("elevator_surface_rad", "ELEVATOR DEFLECTION", "radians"),
    Datum("rudder_surface_rad", "RUDDER DEFLECTION", "radians"),
)

# A third request (0.4), for the same reason: the load factor (turbulence), ice, the autobrake and the reversers.
AIRCRAFT_MORE: tuple[Datum, ...] = (
    Datum("g_force", "G FORCE", "GForce"),
    Datum("ice_pct", "STRUCTURAL ICE PCT", "percent over 100"),
    Datum("eng_anti_ice", "ENG ANTI ICE:1", "Bool", I32),
    Datum("wing_deice", "STRUCTURAL DEICE SWITCH", "Bool", I32),
    Datum("autobrake", "AUTO BRAKE SWITCH CB", "Number", I32),
    Datum("autobrake_active", "AUTOBRAKES ACTIVE", "Bool", I32),
    Datum("rev1", "TURB ENG REVERSE NOZZLE PERCENT:1", "percent"),
    Datum("rev2", "TURB ENG REVERSE NOZZLE PERCENT:2", "percent"),
    Datum("engine_type", "ENGINE TYPE", "Enum", I32),
    Datum("engine_count", "NUMBER OF ENGINES", "Number", I32),
    Datum("fuel_capacity_gal", "FUEL TOTAL CAPACITY", "gallons"),
    Datum("fuel_left_gal", "FUEL LEFT QUANTITY", "gallons"),
    Datum("fuel_right_gal", "FUEL RIGHT QUANTITY", "gallons"),
    Datum("fuel_sel1", "FUEL TANK SELECTOR:1", "Enum", I32),
    Datum("fuel_sel2", "FUEL TANK SELECTOR:2", "Enum", I32),
    Datum("fuel_sel3", "FUEL TANK SELECTOR:3", "Enum", I32),
    Datum("fuel_sel4", "FUEL TANK SELECTOR:4", "Enum", I32),
    Datum("elevator_trim_pct", "ELEVATOR TRIM PCT", "percent"),
    Datum("aileron_trim_pct", "AILERON TRIM PCT", "percent"),
    Datum("rudder_trim_pct", "RUDDER TRIM PCT", "percent"),
    Datum("ap_altitude_sel_3", "AUTOPILOT ALTITUDE LOCK VAR:3", "feet"),
    Datum("seatbelt", "CABIN SEATBELTS ALERT SWITCH", "Bool", I32),
    Datum("apu_pct", "APU PCT RPM", "percent over 100"),
    Datum("rotor_rpm_pct", "ROTOR_RPM_PCT", "percent"),
)

# The legacy tank layout, centre tanks first as a fueller services them. Capacities are read so the turnaround can
# write each quantity itself on aircraft whose total-fuel variable is computed or read-only.
MSFS_FUEL_TANKS = (
    ("center", "CENTER"), ("center2", "CENTER2"), ("center3", "CENTER3"),
    ("left_main", "LEFT_MAIN"), ("right_main", "RIGHT_MAIN"),
    ("left_aux", "LEFT_AUX"), ("right_aux", "RIGHT_AUX"),
    ("left_tip", "LEFT_TIP"), ("right_tip", "RIGHT_TIP"),
    ("external1", "EXTERNAL1"), ("external2", "EXTERNAL2"),
)
AIRCRAFT_MORE += tuple(
    Datum(f"fuel_{key}_capacity_gal", f"FUEL TANK {name} CAPACITY", "gallons")
    for key, name in MSFS_FUEL_TANKS
)
AIRCRAFT_MORE += (
    Datum("new_fuel_system", "NEW FUEL SYSTEM", "Bool", I32),
    Datum("fuel_system_count", "FUELSYSTEM TANK COUNT", "Number", I32),
) + tuple(
    Datum(f"fuel_system_{index}_capacity_gal", f"FUELSYSTEM TANK CAPACITY:{index}", "gallons")
    for index in range(1, 9)
)

# A fourth request: the switches, levers and gauges the type checklist cards verify their items against (0 /
# False / -1 where the aircraft doesn't publish them). Apart so a sim refusing one loses only this read.
AIRCRAFT_CHECKS: tuple[Datum, ...] = (
    Datum("avionics", "AVIONICS MASTER SWITCH:1", "Bool", I32),
    Datum("pitot_heat", "PITOT HEAT", "Bool", I32),
    Datum("window_heat", "WINDSHIELD DEICE SWITCH", "Bool", I32),
    Datum("no_smoking", "CABIN NO SMOKING ALERT SWITCH", "Bool", I32),
    Datum("yaw_damper", "AUTOPILOT YAW DAMPER", "Bool", I32),
    Datum("athr_active", "AUTOTHROTTLE ACTIVE", "Bool", I32),
    Datum("hydraulic_pressure", "HYDRAULIC PRESSURE:1", "pounds per square inch"),
    Datum("main_bus_volts", "ELECTRICAL MAIN BUS VOLTAGE", "volts"),
    Datum("battery_amps", "ELECTRICAL BATTERY LOAD", "amperes"),
    Datum("suction_inhg", "SUCTION PRESSURE", "inches of mercury"),
    Datum("exit1", "EXIT OPEN:1", "percent over 100"),
    Datum("exit2", "EXIT OPEN:2", "percent over 100"),
    Datum("exit3", "EXIT OPEN:3", "percent over 100"),
    Datum("exit4", "EXIT OPEN:4", "percent over 100"),
    Datum("brake_left_pct", "BRAKE LEFT POSITION", "percent"),
    Datum("brake_right_pct", "BRAKE RIGHT POSITION", "percent"),
    Datum("minimums_ft", "DECISION HEIGHT", "feet"),
    Datum("cabin_altitude_ft", "PRESSURIZATION CABIN ALTITUDE", "feet"),
    Datum("cabin_altitude_goal_ft", "PRESSURIZATION CABIN ALTITUDE GOAL", "feet"),
    Datum("bleed_source", "BLEED AIR SOURCE CONTROL", "Enum", I32),
    Datum("bleed1", "BLEED AIR ENGINE:1", "Bool", I32), Datum("bleed2", "BLEED AIR ENGINE:2", "Bool", I32),
    Datum("bleed3", "BLEED AIR ENGINE:3", "Bool", I32), Datum("bleed4", "BLEED AIR ENGINE:4", "Bool", I32),
    Datum("apu_on", "APU SWITCH", "Bool", I32),
    Datum("apu_gen", "APU GENERATOR SWITCH:1", "Bool", I32),
    Datum("apu_bleed", "APU BLEED AIR SOURCE", "Bool", I32),
    Datum("prop_deice1", "PROP DEICE SWITCH:1", "Bool", I32), Datum("prop_deice2", "PROP DEICE SWITCH:2", "Bool", I32),
    Datum("prop_deice3", "PROP DEICE SWITCH:3", "Bool", I32), Datum("prop_deice4", "PROP DEICE SWITCH:4", "Bool", I32),
    Datum("cowl1", "RECIP ENG COWL FLAP POSITION:1", "percent"),
    Datum("cowl2", "RECIP ENG COWL FLAP POSITION:2", "percent"),
    Datum("cowl3", "RECIP ENG COWL FLAP POSITION:3", "percent"),
    Datum("cowl4", "RECIP ENG COWL FLAP POSITION:4", "percent"),
    Datum("carb1", "RECIP CARBURETOR HEAT POSITION:1", "percent"),
    Datum("carb2", "RECIP CARBURETOR HEAT POSITION:2", "percent"),
    Datum("carb3", "RECIP CARBURETOR HEAT POSITION:3", "percent"),
    Datum("carb4", "RECIP CARBURETOR HEAT POSITION:4", "percent"),
    Datum("proppos1", "GENERAL ENG PROPELLER LEVER POSITION:1", "percent"),
    Datum("proppos2", "GENERAL ENG PROPELLER LEVER POSITION:2", "percent"),
    Datum("proppos3", "GENERAL ENG PROPELLER LEVER POSITION:3", "percent"),
    Datum("proppos4", "GENERAL ENG PROPELLER LEVER POSITION:4", "percent"),
    Datum("start1", "GENERAL ENG STARTER:1", "Bool", I32), Datum("start2", "GENERAL ENG STARTER:2", "Bool", I32),
    Datum("start3", "GENERAL ENG STARTER:3", "Bool", I32), Datum("start4", "GENERAL ENG STARTER:4", "Bool", I32),
    Datum("pump1", "GENERAL ENG FUEL PUMP ON:1", "Bool", I32),
    Datum("pump2", "GENERAL ENG FUEL PUMP ON:2", "Bool", I32),
    Datum("pump3", "GENERAL ENG FUEL PUMP ON:3", "Bool", I32),
    Datum("pump4", "GENERAL ENG FUEL PUMP ON:4", "Bool", I32),
    Datum("gen1", "GENERAL ENG GENERATOR SWITCH:1", "Bool", I32),
    Datum("gen2", "GENERAL ENG GENERATOR SWITCH:2", "Bool", I32),
    Datum("gen3", "GENERAL ENG GENERATOR SWITCH:3", "Bool", I32),
    Datum("gen4", "GENERAL ENG GENERATOR SWITCH:4", "Bool", I32),
    Datum("magL1", "RECIP ENG LEFT MAGNETO:1", "Bool", I32), Datum("magR1", "RECIP ENG RIGHT MAGNETO:1", "Bool", I32),
    Datum("magL2", "RECIP ENG LEFT MAGNETO:2", "Bool", I32), Datum("magR2", "RECIP ENG RIGHT MAGNETO:2", "Bool", I32),
    Datum("magL3", "RECIP ENG LEFT MAGNETO:3", "Bool", I32), Datum("magR3", "RECIP ENG RIGHT MAGNETO:3", "Bool", I32),
    Datum("magL4", "RECIP ENG LEFT MAGNETO:4", "Bool", I32), Datum("magR4", "RECIP ENG RIGHT MAGNETO:4", "Bool", I32),
    Datum("ign1", "TURB ENG IGNITION SWITCH EX1:1", "Enum", I32),
    Datum("ign2", "TURB ENG IGNITION SWITCH EX1:2", "Enum", I32),
    Datum("ign3", "TURB ENG IGNITION SWITCH EX1:3", "Enum", I32),
    Datum("ign4", "TURB ENG IGNITION SWITCH EX1:4", "Enum", I32),
    Datum("oilp1", "ENG OIL PRESSURE:1", "psi"), Datum("oilp2", "ENG OIL PRESSURE:2", "psi"),
    Datum("oilp3", "ENG OIL PRESSURE:3", "psi"), Datum("oilp4", "ENG OIL PRESSURE:4", "psi"),
    Datum("anti_ice2", "ENG ANTI ICE:2", "Bool", I32), Datum("anti_ice3", "ENG ANTI ICE:3", "Bool", I32),
    Datum("anti_ice4", "ENG ANTI ICE:4", "Bool", I32),
    Datum("rotor_brake", "ROTOR BRAKE ACTIVE", "Bool", I32),
)

TRAFFIC: tuple[Datum, ...] = (
    Datum("atc_id", "ATC ID", None, S32),
    Datum("airline", "ATC AIRLINE", None, S64),
    Datum("flight_number", "ATC FLIGHT NUMBER", None, S8),
    Datum("atc_model", "ATC MODEL", None, S32),
    Datum("lat", "PLANE LATITUDE", "degrees"),
    Datum("lon", "PLANE LONGITUDE", "degrees"),
    Datum("alt_ft", "PLANE ALTITUDE", "feet"),
    Datum("hdg_true", "PLANE HEADING DEGREES TRUE", "degrees"),
    Datum("gs_kt", "GROUND VELOCITY", "knots"),
    Datum("on_ground", "SIM ON GROUND", "Bool", I32),
    Datum("gear", "GEAR CENTER POSITION", "percent over 100"),  # (read live: 1 on the ground, 0 in the cruise, on FSLTL's and the sim's own)
)

# EXPERIMENTAL traffic control only: who each AI aircraft is (its model, to put the same one back) and where its AI
# is taking it. Asked every few seconds, and only with [traffic] control on.
TRAFFIC_IDENTITY: tuple[Datum, ...] = (
    Datum("title", "TITLE", None, S256),
    Datum("origin", "AI TRAFFIC FROMAIRPORT", None, S8),
    Datum("destination", "AI TRAFFIC TOAIRPORT", None, S8),
    Datum("state", "AI TRAFFIC STATE", None, S32),
)
# What the sim's own AI says of each aircraft (``TrafficFlight``), asked every few seconds whatever the settings: its
# flight (from, to), what it's doing, the runway and stand it was given, the frequency its radio is on and its squawk.
# All in MSFS 2020's SDK as in 2024's; read live at KMIA (2026-12-08): the frequency is the controller it's talking to
# (121.8 ground taxiing, 123.9 tower lining up, 135.35 clearance pushing back), the stand "Gate 22E, GATE med, AAL,BAW".
TRAFFIC_FLIGHT: tuple[Datum, ...] = (
    Datum("title", "TITLE", None, S256),
    Datum("origin", "AI TRAFFIC FROMAIRPORT", None, S8),
    Datum("destination", "AI TRAFFIC TOAIRPORT", None, S8),
    Datum("state", "AI TRAFFIC STATE", None, S32),
    Datum("runway", "AI TRAFFIC ASSIGNED RUNWAY", None, S8),
    Datum("parking", "AI TRAFFIC ASSIGNED PARKING", None, S128),
    Datum("heavy", "ATC HEAVY", "Bool"),
    Datum("com_mhz", "COM ACTIVE FREQUENCY:1", "MHz"),
    Datum("squawk", "TRANSPONDER CODE:1", "Bco16", I32),
    Datum("etd_s", "AI TRAFFIC ETD", "seconds"),
)
# Its livery, MSFS 2024 only (a definition of its own: a sim without it loses only this).
TRAFFIC_LIVERY: tuple[Datum, ...] = (Datum("livery", "LIVERY NAME", None, S256),)

_FORMAT_CODES = {
    DataType.INT32: "i",
    DataType.INT64: "q",
    DataType.FLOAT32: "f",
    DataType.FLOAT64: "d",
    DataType.STRING8: "8s",
    DataType.STRING32: "32s",
    DataType.STRING64: "64s",
    DataType.STRING128: "128s",
    DataType.STRING256: "256s",
    DataType.STRING260: "260s",
}


def struct_format(datums: tuple[Datum, ...]) -> str:
    return "<" + "".join(_FORMAT_CODES[d.datatype] for d in datums)


def payload_size(datums: tuple[Datum, ...]) -> int:
    return struct.calcsize(struct_format(datums))


def unpack(datums: tuple[Datum, ...], payload: bytes) -> dict[str, Any]:
    """The values in ``payload``. One shorter than the definition (a sim that refused a variable at the end) reads
    the missing ones as zero."""
    size = payload_size(datums)
    if len(payload) < size:
        payload = payload + bytes(size - len(payload))
    values = struct.unpack_from(struct_format(datums), payload)
    return {
        d.field: (v.split(b"\0", 1)[0].decode("utf-8", errors="replace") if isinstance(v, bytes) else v)
        for d, v in zip(datums, values)
    }


# What a variable the sim refused is taken for, where zero would say something (transponder "off"): on, with altitude.
UNKNOWN = {"xpdr_state": 4}


def sent_by_sim(datums: tuple[Datum, ...], refused: set[str], payload: bytes) -> tuple[Datum, ...]:
    """The variables that are in ``payload``: the sim leaves one it refused out, and what follows it moves up."""
    if not refused or len(payload) >= payload_size(datums):
        return datums
    return tuple(d for d in datums if d.field not in refused)


def unpack_sent(datums: tuple[Datum, ...], refused: set[str], payload: bytes) -> dict[str, Any]:
    """``unpack`` with the variables the sim refused left out of the reading: they're ``UNKNOWN`` (or zero, or empty),
    the others what the sim says."""
    sent = sent_by_sim(datums, refused, payload)
    if sent is datums:
        return unpack(datums, payload)
    return {d.field: UNKNOWN.get(d.field, 0 if d.units is not None else "") for d in datums} | unpack(sent, payload)


def pack(datums: tuple[Datum, ...], values: dict[str, Any]) -> bytes:
    """Inverse of ``unpack``; used by tests and the fake DLL."""
    out = [values[d.field].encode() if isinstance(values[d.field], str) else values[d.field] for d in datums]
    return struct.pack(struct_format(datums), *out)


def ownship_from_raw(raw: dict[str, Any], t: float) -> OwnshipState:
    return OwnshipState(
        t=t,
        lat=round(raw["lat"], 6),
        lon=round(raw["lon"], 6),
        alt_msl_ft=round(raw["alt_msl_ft"], 1),
        alt_indicated_ft=round(raw["alt_indicated_ft"], 1),
        alt_agl_ft=round(raw["alt_agl_ft"], 1),
        altimeter_inhg=round(raw["altimeter_inhg"], 2),
        hdg_mag=round(raw["hdg_mag"], 1),
        hdg_true=round(raw["hdg_true"], 1),
        ias_kt=round(raw["ias_kt"], 1),
        gs_kt=round(raw["gs_kt"], 1),
        vs_fpm=round(raw["vs_fpm"]),
        on_ground=bool(raw["on_ground"]),
        squawk=bco16_to_squawk(raw["xpdr_code"]),
        xpdr_mode=xpdr_mode_name(raw["xpdr_state"]),
        xpdr_ident=bool(raw["xpdr_ident"]),
        com1_mhz=round_mhz(raw["com1_mhz"]),
        com2_mhz=round_mhz(raw["com2_mhz"]),
        com1_tx=bool(raw["com1_tx"]),
        com2_tx=bool(raw["com2_tx"]),
        com2_rx=bool(raw.get("com2_rx", 0)),
        com1_type=raw["com1_type"],
        com1_ident=raw["com1_ident"],
        gear_down=bool(raw["gear_down"]),
        flaps_index=int(raw["flaps_index"]),
        parking_brake=bool(raw["parking_brake"]),
        engine_running=bool(raw["engine_running"]) or raw.get("eng_n1", 0.0) > 15.0 or raw.get("eng_rpm", 0.0) > 300.0,
        on_runway=bool(raw["on_runway"]),
        wind_dir_true=round(raw["wind_dir_true"], 1),
        wind_kt=round(raw["wind_kt"], 1),
        magvar=round(raw["magvar"], 1),
        altimeter_setting_inhg=round(raw["altimeter_setting_inhg"], 2),
        temperature_c=round(raw["temperature_c"], 1),
        visibility_m=round(raw["visibility_m"]),
        precip=int(raw["precip"]),
        in_cloud=bool(raw["in_cloud"]),
        zulu_s=round(raw["zulu_s"], 1),
        fuel_lb=round(raw["fuel_lb"], 1),
        fuel_flow_pph=round(raw["fuel_flow_pph"], 1),
        gross_weight_lb=round(raw["gross_weight_lb"], 1),
        precip_rate_mm=round(raw.get("precip_rate_mm", 0.0), 2),
        in_smoke=bool(raw.get("in_smoke", 0)),
        local_s=round(raw["local_s"], 1) if raw.get("local_s") else None,  # (0: a sim that refused it)
        pitch_deg=round(raw.get("pitch_deg", 0.0), 1),
        bank_deg=round(raw.get("bank_deg", 0.0), 1),
        tas_kt=round(raw.get("tas_kt", 0.0), 1),
        track_true_deg=round(raw.get("track_true_deg", 0.0) or raw.get("hdg_true", 0.0), 1),
        pushback_attached=bool(raw.get("pushback_attached", 0)),
        pushback_wait=bool(raw.get("pushback_wait", 0)),
    )


RADIO_HEIGHT_TOP_FT = 2500.0


def systems_from_raw(raw: dict[str, Any], t: float, extra: dict[str, Any] | None = None,
                     more: dict[str, Any] | None = None, checks: dict[str, Any] | None = None) -> AircraftSystems:
    flags = ("spoilers_armed", "light_landing", "light_taxi", "light_strobe", "light_beacon", "light_nav", "light_logo",
             "ap_master", "ap_heading", "ap_nav", "ap_approach", "ap_altitude", "ap_vs", "ap_flc", "athr_armed", "battery")
    return AircraftSystems(
        t=t, **{f: bool(raw[f]) for f in flags},
        gear_pct=round(raw["gear_pct"], 1), flaps_pct=round(raw["flaps_pct"], 1),
        flaps_positions=int(raw["flaps_positions"]), spoilers_pct=round(raw["spoilers_pct"], 1),
        ap_heading_sel=round(raw["ap_heading_sel"] % 360, 1), ap_altitude_sel=round(raw["ap_altitude_sel"]),
        ap_speed_sel=round(raw["ap_speed_sel"]), ap_vs_sel=round(raw["ap_vs_sel"]),
        com1_standby_mhz=round_mhz(raw["com1_standby_mhz"]), nav1_mhz=round_mhz(raw.get("nav1_mhz", 0.0)),
        # To 10 ft where callouts use it, and no higher than 2,500 ft: above that it changes with every hill and wave.
        radio_height_ft=float(round(min(raw["radio_height_ft"], RADIO_HEIGHT_TOP_FT), -1)),
        engines_running=sum(bool(raw[f"eng{i}"]) for i in range(1, 5)),
        engine_n1_pct=tuple(round(float(raw.get(f"n1_{i}", 0.0)), 1) for i in range(1, 5)),
        engine_n2_pct=tuple(round(float(raw.get(f"n2_{i}", 0.0)), 1) for i in range(1, 5)),
        engine_rpm=tuple(round(float(raw.get(f"rpm{i}", 0.0)), 1) for i in range(1, 5)),
        engine_itt_c=tuple(round((float(raw.get(f"itt{i}", 0.0)) - 491.67) * 5.0 / 9.0, 1) for i in range(1, 5)),
        engine_cht_c=tuple(round((float(raw.get(f"cht{i}", 0.0)) - 491.67) * 5.0 / 9.0, 1) for i in range(1, 5)),
        engine_torque_nm=tuple(round(float(raw.get(f"tq{i}", 0.0)) * 1.3558179483314004, 1) for i in range(1, 5)),
        engine_condition_ratio=tuple(
            round((float(raw.get(f"cond{i}", 0.0)) / 2.0) if raw.get(f"cond{i}", 0.0)
                  else (float(raw.get(f"mixpos{i}", 0.0)) / 100.0), 2)
            for i in range(1, 5)),
        engine_throttle_pct=tuple(round(float(raw.get(f"throt{i}", 0.0)), 1) for i in range(1, 5)),
        max_rated_rpm=float(round(raw.get("max_rpm", 0.0))),
        mach=round(raw["mach"], 2),
        **_extra(extra or {}),
        **_more(more or {}),
        **_checks(checks or {}, more or {}),
    )


def _extra(raw: dict[str, Any]) -> dict[str, Any]:
    if not raw:
        return {}
    return {
        "vs0_kt": float(round(raw["vs0_kt"])), "vs1_kt": float(round(raw["vs1_kt"])),
        "takeoff_kt": float(round(raw["takeoff_kt"])), "vmo_kt": float(round(raw["vmo_kt"])),
        "stall_warning": bool(raw["stall_warning"]), "overspeed_warning": bool(raw["overspeed_warning"]),
        "aoa_deg": round(raw["aoa_rad"] * 57.29577951308232, 1),
        "stall_aoa_deg": round(raw["stall_aoa_rad"] * 57.29577951308232, 1),
        "loc_received": bool(raw["loc_received"]), "gs_received": bool(raw["gs_received"]),
        # To 10 of the 127: enough for "alive", without a new message for every wobble of the needle.
        "loc_deviation": int(round(max(-127.0, min(127.0, raw["loc_deviation"])), -1)),
        "gs_deviation": int(round(max(-127.0, min(127.0, raw["gs_deviation"])), -1)),
        # MSFS/FSX positive surface travel is surface-up for elevator and ailerons. LocalTC uses the check's own
        # convention instead: trailing-edge down positive; rudder positive is already trailing-edge right.
        "surface_left_aileron_deg": round(-raw.get("left_aileron_surface_rad", 0.0) * 57.29577951308232, 1),
        "surface_right_aileron_deg": round(-raw.get("right_aileron_surface_rad", 0.0) * 57.29577951308232, 1),
        "surface_elevator_deg": round(-raw.get("elevator_surface_rad", 0.0) * 57.29577951308232, 1),
        "surface_rudder_deg": round(raw.get("rudder_surface_rad", 0.0) * 57.29577951308232, 1),
    }


def _msfs_fuel_selector(value) -> str:
    names = {0: "off", 1: "all", 2: "left", 3: "right", 4: "left_aux", 5: "right_aux", 6: "center", 7: "center2",
             8: "center3", 9: "external1", 10: "external2", 11: "right_tip", 12: "left_tip", 13: "crossfeed",
             14: "crossfeed_left", 15: "crossfeed_right", 16: "both", 17: "external", 18: "isolate",
             19: "left_main", 20: "right_main"}
    try:
        return names.get(int(value), "unknown")
    except (TypeError, ValueError, OverflowError):
        return "unknown"


def _more(raw: dict[str, Any]) -> dict[str, Any]:
    if not raw:
        return {}
    return {
        "ap_altitude_sel_3": float(round(raw["ap_altitude_sel_3"])),
        # To 0.05 g: turbulence shows in how it varies, and a level cruise doesn't send a new message every second.
        "g_force": round(raw["g_force"] * 20) / 20, "ice_pct": float(round(max(0.0, raw["ice_pct"]))),
        "anti_ice": bool(raw["eng_anti_ice"]) or bool(raw["wing_deice"]),
        "wing_heat": bool(raw["wing_deice"]),
        "autobrake": int(raw["autobrake"]), "autobrake_active": bool(raw["autobrake_active"]),
        "reverser_pct": float(round(max(raw["rev1"], raw["rev2"], 0.0), -1)), "jet": int(raw["engine_type"]) == 1,
        "piston": int(raw["engine_type"]) == 0,
        "seatbelt": bool(raw.get("seatbelt", 0)),
        "apu_pct": round(max(0.0, min(1.0, raw.get("apu_pct", 0.0))), 2),
        "rotor_rpm_pct": float(round(max(0.0, raw.get("rotor_rpm_pct", 0.0)), 1)),
        "elevator_trim_pct": float(round(raw.get("elevator_trim_pct", 0.0), 1)),
        "aileron_trim_pct": float(round(raw.get("aileron_trim_pct", 0.0), 1)),
        "rudder_trim_pct": float(round(raw.get("rudder_trim_pct", 0.0), 1)),
        "engine_count": int(raw.get("engine_count", 0)),
        "engine_type": int(raw.get("engine_type", -1)),
        "fuel_capacity_lb": float(round(raw.get("fuel_capacity_gal", 0.0)
                                        * (6.7 if int(raw.get("engine_type", -1)) in (1, 3, 5) else 6.0), 1)),
        "fuel_left_gal": round(float(raw.get("fuel_left_gal", 0.0)), 1),
        "fuel_right_gal": round(float(raw.get("fuel_right_gal", 0.0)), 1),
        "fuel_selectors": tuple(_msfs_fuel_selector(raw.get(f"fuel_sel{i}")) for i in range(1, 5)),
        "fuel_tank_capacities_gal": tuple(round(float(raw.get(f"fuel_{key}_capacity_gal", 0.0)), 2)
                                          for key, _name in MSFS_FUEL_TANKS),
        "fuel_system_capacities_gal": tuple(round(float(raw.get(f"fuel_system_{index}_capacity_gal", 0.0)), 2)
                                            for index in range(1, max(1, int(raw.get("fuel_system_count", 0) or 0)) + 1))
        if raw.get("new_fuel_system") else (),
    }


def _checks(raw: dict[str, Any], more: dict[str, Any]) -> dict[str, Any]:
    if not raw:
        return {}
    return {
        "avionics": bool(raw["avionics"]), "pitot_heat": bool(raw["pitot_heat"]),
        "window_heat": bool(raw["window_heat"]), "no_smoking": bool(raw["no_smoking"]),
        "yaw_damper": bool(raw["yaw_damper"]), "autothrottle_active": bool(raw["athr_active"]),
        "hydraulic_pressure": float(raw.get("hydraulic_pressure", -1.0)),
        "main_bus_volts": float(raw.get("main_bus_volts", -1.0)),
        "battery_amps": round(float(raw.get("battery_amps", 0.0)), 1),
        "suction_inhg": round(float(raw.get("suction_inhg", 0.0)), 2),
        "doors_open_pct": float(round(max(raw["exit1"], raw["exit2"], raw["exit3"], raw["exit4"], 0.0), -1)),
        "brake_left_pct": round(float(raw["brake_left_pct"]), 1),
        "brake_right_pct": round(float(raw["brake_right_pct"]), 1),
        "minimums_ft": round(float(raw.get("minimums_ft", 0.0)), 1),
        "cabin_altitude_ft": round(float(raw.get("cabin_altitude_ft", 0.0)), 1),
        "cabin_altitude_goal_ft": round(float(raw.get("cabin_altitude_goal_ft", 0.0)), 1),
        # BLEED AIR SOURCE CONTROL: 0 auto, 1 off, 2 apu, 3 engines.
        "bleed_air_on": int(raw.get("bleed_source", 0)) != 1,
        "apu_on": bool(raw["apu_on"]), "apu_gen": bool(raw["apu_gen"]), "apu_bleed": bool(raw["apu_bleed"]),
        "engine_prop_ratio": tuple(round(float(raw.get(f"proppos{i}", 0.0)) / 100.0, 2) for i in range(1, 5)),
        "engine_mixture_pct": tuple(round(float(raw.get(f"mixpos{i}", 0.0)), 1) for i in range(1, 5)),
        # The piston magnetos as the key position (0 off, 1 left, 2 right, 3 both); a turbine's ignition switch.
        "engine_ignition": tuple(
            float(max(raw.get(f"ign{i}", 0) or 0,
                      (1 if raw.get(f"magL{i}") else 0) + (2 if raw.get(f"magR{i}") else 0)))
            for i in range(1, 5)),
        "engine_igniters": tuple(float(raw.get(f"ign{i}", 0) or 0) for i in range(1, 5)),
        "engine_starter": tuple(float(raw.get(f"start{i}", 0)) for i in range(1, 5)),
        "engine_fuel_pump": tuple(float(raw.get(f"pump{i}", 0)) for i in range(1, 5)),
        "engine_generator": tuple(float(raw.get(f"gen{i}", 0)) for i in range(1, 5)),
        "engine_anti_ice_on": (float(more.get("eng_anti_ice", 0)),) + tuple(
            float(raw.get(f"anti_ice{i}", 0)) for i in range(2, 5)),
        "engine_prop_deice_on": tuple(float(raw.get(f"prop_deice{i}", 0)) for i in range(1, 5)),
        "engine_cowl_pct": tuple(round(float(raw.get(f"cowl{i}", 0.0)), 1) for i in range(1, 5)),
        "engine_carb_heat_pct": tuple(round(float(raw.get(f"carb{i}", 0.0)), 1) for i in range(1, 5)),
        "engine_oil_pressure_psi": tuple(round(float(raw.get(f"oilp{i}", 0.0)), 1) for i in range(1, 5)),
        "engine_bleed_on": tuple(float(raw.get(f"bleed{i}", 0)) for i in range(1, 5)),
        "rotor_brake": bool(raw.get("rotor_brake", 0)),
    }


def identity_from_raw(raw: dict[str, Any], t: float) -> AircraftIdentity:
    return AircraftIdentity(t=t, **raw)


def traffic_from_raw(raw: dict[str, Any], object_id: int) -> TrafficTarget:
    return TrafficTarget(
        object_id=object_id,
        atc_id=raw["atc_id"],
        airline=raw["airline"],
        flight_number=raw["flight_number"],
        atc_model=raw["atc_model"],
        lat=round(raw["lat"], 6),
        lon=round(raw["lon"], 6),
        alt_ft=round(raw["alt_ft"], 1),
        hdg_true=round(raw["hdg_true"], 1),
        gs_kt=round(raw["gs_kt"], 1),
        on_ground=bool(raw["on_ground"]),
        gear=float(raw.get("gear", 1.0)),
    )


FLIGHT_DEPARTS_SLACK_S = 120.0  # a stand's departure time read again this close to the last: the same, not a change


def flight_from_raw(raw: dict[str, Any], object_id: int, t: float) -> TrafficFlight:
    """One aircraft's ``TRAFFIC_FLIGHT`` reply. Its time off the stand only while it's asleep there and due later (the
    sim says -2452 s and the like for "none")."""
    etd = float(raw.get("etd_s") or 0.0)
    state = raw["state"].strip()
    asleep = state.upper().endswith("SLEEP")
    squawk = bco16_to_squawk(int(raw.get("squawk") or 0))
    mhz = float(raw.get("com_mhz") or 0.0)
    return TrafficFlight(
        object_id=object_id, title=raw["title"].strip(), origin=raw["origin"].strip().upper(),
        destination=raw["destination"].strip().upper(), state=state, runway=raw["runway"].strip().upper(),
        parking=raw["parking"].strip(), heavy=bool(raw.get("heavy")), com_mhz=round_mhz(mhz) if mhz > 0 else 0.0,
        squawk=int(squawk) if squawk.isdigit() else 0,
        departs_t=round(t + etd) if asleep and 0.0 < etd < 24 * 3600 else None)


def same_flight(a: TrafficFlight, b: TrafficFlight) -> bool:
    """Nothing worth sending again: all but the departure time the same, and that within a couple of minutes (it's
    read off a countdown, a second off every time)."""
    if (a.departs_t is None) != (b.departs_t is None):
        return False
    if a.departs_t is not None and b.departs_t is not None and abs(a.departs_t - b.departs_t) > FLIGHT_DEPARTS_SLACK_S:
        return False
    return msgspec.structs.replace(a, departs_t=None) == msgspec.structs.replace(b, departs_t=None)

"""Aircraft class and performance figures for autonomous flying.

The figures are the small set the control laws need, adapted from MeridianATC's class table: indicative,
rounded numbers, never a substitute for the aircraft's own published speeds where the simulator provides them.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

RATE_ONE = 3.0
RATE_LIGHT = 5.0


@dataclass(frozen=True)
class Performance:
    turn_rate: float = RATE_ONE
    climb_fpm: float = 2200.0
    descend_fpm: float = 2000.0
    accelerate_kt_s: float = 3.0
    decelerate_kt_s: float = 2.0
    takeoff_kt_s: float = 4.2
    taxi_kt: float = 14.0
    rotate_kt: float = 145.0
    climb_kt: float = 220.0
    cruise_kt: float = 280.0
    approach_kt: float = 140.0
    braking_kt_s: float = 4.5
    pattern_agl_ft: float = 1500.0
    range_nm: float = 0.0
    takeoff_m: float = 0.0
    ceiling_ft: float = 0.0
    cruise_ft: float = 0.0
    touchdown_kt: float = 0.0
    goaround_kt: float = 0.0
    max_bank_deg: float = 0.0
    takeoff_flaps: float = -1.0
    landing_flaps: float = 0.0
    pos_g: float = 0.0
    neg_g: float = 0.0
    flap_max_kt: float = 0.0
    gear_max_kt: float = 0.0
    max_mach: float = 0.0
    max_rated_rpm: float = 0.0
    jet: bool = False


AIRLINER = Performance(range_nm=3000.0, takeoff_m=2200.0, ceiling_ft=41000.0, cruise_ft=36000.0, pos_g=2.5, neg_g=-1.0,
                       jet=True)
TURBOPROP = Performance(
    turn_rate=RATE_ONE, climb_fpm=1500.0, descend_fpm=1600.0,
    accelerate_kt_s=2.6, decelerate_kt_s=1.8, takeoff_kt_s=3.4,
    rotate_kt=105.0, climb_kt=170.0, cruise_kt=230.0, approach_kt=115.0,
    braking_kt_s=4.0, pattern_agl_ft=1500.0, range_nm=1100.0, takeoff_m=1100.0, ceiling_ft=28000.0, cruise_ft=24000.0,
    pos_g=2.5, neg_g=-1.0)
LIGHT = Performance(
    turn_rate=RATE_LIGHT, climb_fpm=750.0, descend_fpm=900.0,
    accelerate_kt_s=2.2, decelerate_kt_s=2.2, takeoff_kt_s=2.4,
    taxi_kt=10.0, rotate_kt=60.0, climb_kt=85.0, cruise_kt=110.0,
    approach_kt=70.0, braking_kt_s=3.5, pattern_agl_ft=1000.0,
    range_nm=500.0, takeoff_m=500.0, ceiling_ft=14000.0, cruise_ft=8000.0, pos_g=3.8, neg_g=-1.5)
POWERED_LIFT = Performance(
    turn_rate=RATE_LIGHT, climb_fpm=1200.0, descend_fpm=1100.0,
    accelerate_kt_s=2.8, decelerate_kt_s=2.4, takeoff_kt_s=3.0,
    taxi_kt=10.0, rotate_kt=65.0, climb_kt=110.0, cruise_kt=160.0,
    approach_kt=70.0, braking_kt_s=4.0, pattern_agl_ft=1000.0,
    range_nm=600.0, takeoff_m=550.0, ceiling_ft=25000.0, cruise_ft=10000.0, pos_g=2.5, neg_g=-0.5)
ROTORCRAFT = Performance(
    turn_rate=RATE_LIGHT, climb_fpm=1000.0, descend_fpm=900.0,
    accelerate_kt_s=2.5, decelerate_kt_s=2.5, takeoff_kt_s=2.0,
    taxi_kt=8.0, rotate_kt=0.0, climb_kt=65.0, cruise_kt=105.0,
    approach_kt=55.0, braking_kt_s=2.5, pattern_agl_ft=800.0,
    range_nm=300.0, ceiling_ft=14000.0, cruise_ft=4000.0,
    pos_g=2.5, neg_g=-0.5)

_LIGHT_TYPES = frozenset({
    "C152", "C172", "C182", "PA28", "P28A", "PA34", "DA40", "DA42", "DA62",
    "SR22", "BE36", "TB20", "AT3", "C25A", "BE58", "PA18", "RV10", "L5", "A103", "ASK21",
})
_TURBOPROP_TYPES = frozenset({"AT76", "DH8D", "TBM9", "PC12", "BE9L", "EVOT", "B350", "C208", "DHC2", "DHC6", "DC3"})
POWERED_LIFT_TYPES = frozenset({
    "V22", "A609", "AW69", "HAR", "AV8B", "ALIA", "A250", "JBY4", "AMID", "JAS4", "MDNT",
    "ROTO", "PELI", "VOLO", "D031", "DO31", "ES30",
})
HELICOPTER_TYPES = frozenset({
    "R22", "R44", "R66", "CBRI", "G2CA", "B47J", "B47G", "H125", "AS50", "AS55", "EC30",
    "B06", "B407", "EC35", "EC45", "H145", "H160", "AS32", "EC25", "H225", "S76", "S64", "S61",
    "H47", "CH53", "H53", "H53S", "EH10", "AW10", "S97", "ROTO", "A109", "A139", "B412", "UH1", "SCOU", "WASP",
})
TYPE_ALIASES = {"G2CA": "CBRI", "B58": "BE58", "BE90": "BE9L", "BE55": "BE58", "BE56": "BE58",
                "AT72": "AT76", "AT73": "AT76", "AT75": "AT76", "B737": "B738", "B739": "B738",
                "B772": "B77L", "B773": "B77W", "MD80": "MD82", "MD81": "MD82", "MD83": "MD82",
                "MD87": "MD82", "MD88": "MD82", "C172R": "C172", "C172S": "C172", "SR22T": "SR22",
                "A318": "A319", "AS21": "ASK21", "A250": "ALIA", "LNC4": "EVOT", "RV7": "RV10",
                "RV9": "RV10", "RV14": "RV10"}


def canonical_type(type_code: str) -> str:
    code = (type_code or "").strip().upper()
    return TYPE_ALIASES.get(code, code)


def is_helicopter(type_code: str, title: str = "") -> bool:
    code = canonical_type(type_code)
    words = (title or "").lower()
    return code in HELICOPTER_TYPES or any(word in words for word in (
        "helicopter", "robinson", "cabri", "bell 407", "bell 206", "h125", "ec135", "ec145", "h145"))


def is_powered_lift(type_code: str, title: str = "") -> bool:
    code = canonical_type(type_code)
    words = (title or "").lower().replace("-", " ").replace("_", " ")
    if code in POWERED_LIFT_TYPES:
        return True
    if code == "F35":
        return bool("f35b" in words.replace(" ", "") or "stovl" in words)
    return any(word in words for word in (
        "tiltrotor", "evtol", "osprey", "harrier", "beta alia", "alia 250", "archer midnight",
        "archer aviation midnight", "joby s4", "joby", "volocity", "volocopter", "jetson one", "rotodyne", "pelican"))


def apply_type_performance(base: Performance, code: str) -> Performance:
    """The per-type table over the class fallback, for the own aircraft as well as invented traffic.

    Cruise is an indicated-speed schedule in the controller, not true airspeed: the database's FL150 climb
    figure is the closest usable number high up, while low types with no such figure use their low-level TAS.
    """
    from localtc.autofly.typeperf import TABLE, takeoff_accel_kt_s

    row = TABLE.get(canonical_type(code))
    if row is None:
        return base
    changes = {}
    if row.climb_roc_fpm > 0.0:
        changes["climb_fpm"] = row.climb_roc_fpm
    if row.climb_ias_kt > 0.0:
        changes["climb_kt"] = row.climb_ias_kt
    if row.cruise_ias_kt > 0.0:
        # The flown cruise schedule is indicated; a true-airspeed figure commanded as indicated overspeeds.
        changes["cruise_kt"] = row.cruise_ias_kt
    elif row.climb150_ias_kt > 0.0:
        changes["cruise_kt"] = row.climb150_ias_kt
    elif row.cruise_tas_kt > 0.0 and base in (LIGHT, TURBOPROP, ROTORCRAFT, POWERED_LIFT):
        changes["cruise_kt"] = row.cruise_tas_kt
    if row.descent_rod_fpm > 0.0:
        changes["descend_fpm"] = row.descent_rod_fpm
    if row.v2_kt > 0.0 and not is_helicopter(code):
        # V2 is the safety speed just after liftoff; rotation is a few knots before it.
        changes["rotate_kt"] = max(35.0, row.v2_kt - 5.0)
    final = row.vat_kt or row.approach_ias_kt
    if final > 0.0:
        changes["approach_kt"] = final
        if not is_helicopter(code):
            changes["touchdown_kt"] = row.touchdown_kt or final
            changes["goaround_kt"] = row.goaround_kt or final + 15.0
    if row.max_bank_deg > 0.0:
        changes["max_bank_deg"] = row.max_bank_deg
    if row.pos_g > 0.0:
        changes["pos_g"] = row.pos_g
    if row.neg_g < 0.0:
        changes["neg_g"] = row.neg_g
    accel = takeoff_accel_kt_s(row)
    if 0.5 <= accel <= 8.0:
        changes["takeoff_kt_s"] = accel
    if row.range_nm > 0.0:
        changes["range_nm"] = row.range_nm
    if row.takeoff_m > 0.0:
        changes["takeoff_m"] = row.takeoff_m
    if row.ceiling_ft > 0.0:
        changes["ceiling_ft"] = row.ceiling_ft
    if row.cruise_ft > 0.0:
        changes["cruise_ft"] = row.cruise_ft
    return replace(base, **changes) if changes else base


def performance_for(type_code: str, title: str = "", *, light: bool = False, systems=None) -> Performance:
    """How this aircraft is flown, before the simulator's own speeds refine it."""
    code = canonical_type(type_code)
    if is_powered_lift(code, title):
        base = POWERED_LIFT
    elif is_helicopter(code, title):
        base = ROTORCRAFT
    elif code in _LIGHT_TYPES:
        base = LIGHT
    elif code in _TURBOPROP_TYPES:
        base = TURBOPROP
    elif light:
        base = LIGHT
    else:
        base = AIRLINER
    base = apply_type_performance(base, code)
    if systems is not None:
        # The aircraft's own declared speeds beat the class table. A zero means the sim or the add-on did not say.
        rotate = getattr(systems, "takeoff_kt", 0.0)
        vmo = getattr(systems, "vmo_kt", 0.0)
        vs0 = getattr(systems, "vs0_kt", 0.0)
        vs1 = getattr(systems, "vs1_kt", 0.0)
        changes = {}
        if rotate > 20.0:
            changes["rotate_kt"] = float(rotate)
        elif vs1 > 20.0:
            changes["rotate_kt"] = float(vs1) * 1.15
        if vs0 > 20.0:
            changes["approach_kt"] = max(55.0, float(vs0) * 1.3)
            changes["touchdown_kt"] = max(45.0, float(vs0) * 1.2)
        if vmo > 80.0:
            changes["cruise_kt"] = min(base.cruise_kt or vmo, float(vmo) * 0.82)
            changes["climb_kt"] = min(base.climb_kt, float(vmo) * 0.78)
        # The card's flap settings are detent counts; the sim's own detent count turns them into a handle ratio.
        from localtc.autofly.typeperf import TABLE
        row = TABLE.get(code)
        positions = int(getattr(systems, "flaps_positions", 0) or 0)
        if row is not None and positions:
            if row.takeoff_flap_detent >= 0.0:
                changes["takeoff_flaps"] = min(1.0, row.takeoff_flap_detent / positions)
            if row.landing_flap_detent >= 0.0:
                changes["landing_flaps"] = min(1.0, row.landing_flap_detent / positions)
        if changes:
            return replace(base, **changes)
    return base


def apply_msfs_aircraft_config(perf: Performance, title: str, loader) -> Performance:
    """MSFS's own aircraft.cfg/flight_model.cfg envelope where the installed package declares it.

    ``loader`` is supplied by the application wiring: static package files are a bridge concern, and the autonomous
    layer itself does not import the simulator bridge. Zeros in the package never erase the class table's figures.
    """
    if not (title or "").strip() or loader is None:
        return perf
    try:
        cfg = loader(title)
    except Exception:  # noqa: BLE001 - unreadable add-on packages must never prevent a flight
        return perf
    changes = {}
    if cfg.certified_ceiling_ft > 0.0:
        changes["ceiling_ft"] = cfg.certified_ceiling_ft
    if cfg.cruise_alt_ft > 0.0:
        changes["cruise_ft"] = cfg.cruise_alt_ft
    if cfg.max_indicated_kt > 0.0:
        changes["cruise_kt"] = min(perf.cruise_kt or cfg.max_indicated_kt, cfg.max_indicated_kt * 0.82)
        changes["climb_kt"] = min(perf.climb_kt, cfg.max_indicated_kt * 0.78)
    if cfg.flap_max_kt > 0.0:
        changes["flap_max_kt"] = cfg.flap_max_kt
    if cfg.gear_max_kt > 0.0:
        changes["gear_max_kt"] = cfg.gear_max_kt
    if cfg.max_mach > 0.0:
        changes["max_mach"] = cfg.max_mach
    if cfg.max_rated_rpm > 0.0:
        changes["max_rated_rpm"] = cfg.max_rated_rpm
    return replace(perf, **changes) if changes else perf


def classify(type_code: str, title: str = "") -> str:
    if is_powered_lift(type_code, title):
        return "powered_lift"
    if is_helicopter(type_code, title):
        return "rotorcraft"
    return "fixed_wing"


__all__ = [
    "AIRLINER", "HELICOPTER_TYPES", "LIGHT", "POWERED_LIFT", "POWERED_LIFT_TYPES", "Performance", "ROTORCRAFT",
    "TURBOPROP", "apply_msfs_aircraft_config", "canonical_type", "classify", "is_helicopter", "is_powered_lift", "performance_for",
]

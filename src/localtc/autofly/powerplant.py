"""Published fixed-wing engine and cooling limits used by the autonomous first officer.

Adapted from MeridianATC's powerplant table. Entries without a published figure are zero and never engage a
protection; conservative family figures are used only where Meridian documented them as such.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EngineLimits:
    tq_takeoff_nm: float = 0.0
    tq_max_nm: float = 0.0
    ng_max_pct: float = 0.0
    itt_takeoff_c: float = 0.0
    itt_max_c: float = 0.0
    rpm_max: float = 0.0


@dataclass(frozen=True)
class CoolingKit:
    cowl_flaps: bool = False
    cht_max_c: float = 0.0


_CFM56 = EngineLimits(ng_max_pct=104.0, itt_takeoff_c=950.0, itt_max_c=925.0)
_LEAP = EngineLimits(ng_max_pct=105.0, itt_takeoff_c=1060.0, itt_max_c=1040.0)

FW_LIMITS: dict[str, EngineLimits] = {
    "TBM9": EngineLimits(ng_max_pct=104.1, itt_takeoff_c=850.0, itt_max_c=840.0),
    "TBM8": EngineLimits(ng_max_pct=104.1, itt_takeoff_c=850.0, itt_max_c=840.0),
    "PC12": EngineLimits(ng_max_pct=102.0, itt_takeoff_c=800.0, itt_max_c=800.0),
    "BE9L": EngineLimits(tq_takeoff_nm=1783.0, tq_max_nm=1783.0, ng_max_pct=101.5,
                         itt_takeoff_c=700.0, itt_max_c=695.0),
    "A319": _CFM56, "A320": _CFM56, "A321": _CFM56, "B738": _CFM56,
    "B37M": _LEAP, "B38M": _LEAP, "A20N": _LEAP, "A21N": _LEAP,
    "C152": EngineLimits(rpm_max=2550.0),
    "C172": EngineLimits(rpm_max=2700.0),
    "C182": EngineLimits(rpm_max=2700.0),
    "BE58": EngineLimits(rpm_max=2700.0),
    "BE36": EngineLimits(rpm_max=2700.0),
    "SR22": EngineLimits(rpm_max=2700.0),
    "DA40": EngineLimits(rpm_max=2700.0),
    "DA42": EngineLimits(rpm_max=2300.0),
    "PA28": EngineLimits(rpm_max=2700.0),
    "PA18": EngineLimits(rpm_max=2700.0),
    "RV10": EngineLimits(rpm_max=2700.0),
    "C208": EngineLimits(ng_max_pct=101.6, itt_takeoff_c=805.0, itt_max_c=805.0),
    "AT76": EngineLimits(ng_max_pct=101.5, itt_takeoff_c=800.0, itt_max_c=770.0),
    "DH8D": EngineLimits(ng_max_pct=104.0, itt_takeoff_c=850.0, itt_max_c=810.0),
    "SF50": EngineLimits(ng_max_pct=104.0, itt_takeoff_c=880.0, itt_max_c=850.0),
    "C750": EngineLimits(ng_max_pct=104.0, itt_takeoff_c=900.0, itt_max_c=870.0),
    "MD82": EngineLimits(ng_max_pct=104.0, itt_takeoff_c=930.0, itt_max_c=900.0),
    "E190": EngineLimits(ng_max_pct=104.0, itt_takeoff_c=960.0, itt_max_c=930.0),
    "A333": EngineLimits(ng_max_pct=104.0, itt_takeoff_c=950.0, itt_max_c=920.0),
    "B744": EngineLimits(ng_max_pct=105.0, itt_takeoff_c=960.0, itt_max_c=930.0),
    "B77W": EngineLimits(ng_max_pct=106.0, itt_takeoff_c=1020.0, itt_max_c=980.0),
    "B789": EngineLimits(ng_max_pct=106.0, itt_takeoff_c=1020.0, itt_max_c=980.0),
}

FW_COOLING: dict[str, CoolingKit] = {
    "BE35": CoolingKit(True, 238.0), "BE36": CoolingKit(True, 238.0),
    "BE55": CoolingKit(True, 238.0), "BE58": CoolingKit(True, 238.0),
    "C177": CoolingKit(True, 260.0), "C182": CoolingKit(True, 238.0),
    "C206": CoolingKit(True, 238.0), "C210": CoolingKit(True, 238.0),
    "C310": CoolingKit(True, 238.0), "C340": CoolingKit(True, 238.0),
    "C414": CoolingKit(True, 238.0), "C421": CoolingKit(True, 238.0),
    "PA24": CoolingKit(True, 260.0), "P28R": CoolingKit(True, 260.0),
    "PA34": CoolingKit(True, 260.0), "PA46": CoolingKit(True, 238.0),
    "M20P": CoolingKit(True, 260.0), "M20T": CoolingKit(True, 260.0),
    "SR20": CoolingKit(True, 260.0), "SR22": CoolingKit(True, 238.0),
    "TB20": CoolingKit(True, 260.0), "TB30": CoolingKit(True, 260.0),
}


def type_code(identity) -> str:
    return (getattr(identity, "atc_model", "") or "").strip().upper()


def limits_for(identity) -> EngineLimits:
    return FW_LIMITS.get(type_code(identity), EngineLimits())


def cooling_for(identity) -> CoolingKit:
    """Cooling for a type; unknown pistons conservatively get the CHT warning but no imaginary cowl lever."""
    return FW_COOLING.get(type_code(identity), CoolingKit(False, 238.0))


@dataclass(frozen=True)
class IceKit:
    pitot: bool = True
    engine_inlet: bool = False
    inertial_separator: bool = False
    prop_deice: bool = False
    airframe_deice: bool = False
    windshield: bool = False
    carb_heat: bool = False
    known_ice: bool = False


_JET_KNOWN = IceKit(engine_inlet=True, windshield=True, known_ice=True)
_TURBOPROP = IceKit(engine_inlet=True, inertial_separator=True, prop_deice=True, airframe_deice=True,
                    windshield=True, known_ice=True)
_PISTON_CARB = IceKit(carb_heat=True)

FW_ICE: dict[str, IceKit] = {
    "A319": _JET_KNOWN, "A320": _JET_KNOWN, "A321": _JET_KNOWN, "A20N": _JET_KNOWN, "A21N": _JET_KNOWN,
    "A333": _JET_KNOWN, "B737": _JET_KNOWN, "B738": _JET_KNOWN, "B37M": _JET_KNOWN, "B38M": _JET_KNOWN,
    "B744": _JET_KNOWN, "B77W": _JET_KNOWN, "B789": _JET_KNOWN, "MD82": _JET_KNOWN, "E190": _JET_KNOWN,
    "C750": _JET_KNOWN, "SF50": _JET_KNOWN,
    "TBM9": _TURBOPROP, "TBM8": _TURBOPROP, "PC12": _TURBOPROP, "BE9L": _TURBOPROP, "C208": _TURBOPROP,
    "AT76": _TURBOPROP, "DH8D": _TURBOPROP,
    "C152": _PISTON_CARB, "C172": _PISTON_CARB, "C182": _PISTON_CARB, "PA28": _PISTON_CARB,
    "PA18": _PISTON_CARB, "BE36": _PISTON_CARB, "BE58": _PISTON_CARB, "RV10": _PISTON_CARB,
    "SR20": IceKit(), "SR22": IceKit(), "DA40": IceKit(), "DA42": IceKit(), "DA62": IceKit(),
}


def ice_kit_for(identity, engine_type: int | None = None) -> IceKit:
    """The protection this type actually carries; unknown types get only pitot heat, not imaginary boots."""
    kit = FW_ICE.get(type_code(identity))
    if kit is not None:
        return kit
    if engine_type in (1, 5):  # turboprop / jet in the sim's engine classes
        return _JET_KNOWN if engine_type == 1 else _TURBOPROP
    if engine_type == 0:
        return _PISTON_CARB
    return IceKit()

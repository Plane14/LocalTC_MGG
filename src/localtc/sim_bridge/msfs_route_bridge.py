"""The MSFS 2024 planned-route WASM bridge's wire parser.

The route module publishes the live EFB/world-map route in an 8 KiB SimConnect client-data area as a sequenced text
packet. This parser is deliberately independent of ATC's route model: the bridge turns it into the shared
``FlightPlanData`` event directly.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

from localtc.sim_api.flight_plan import FlightPlanFix

ROUTE_PACKET_SIZE = 8192
ROUTE_WIRE_MAGIC = "MROUTE1"


@dataclass(frozen=True)
class PlannedLeg:
    leg_type: int
    fix_type: str
    region: str
    airport: str
    ident: str
    via: str
    alt_ft: int
    lat: float
    lon: float
    ref_type: str = ""
    ref_region: str = ""
    ref_airport: str = ""
    ref_ident: str = ""
    bearing_deg: float = 0.0
    distance_nm: float = 0.0


@dataclass(frozen=True)
class PlannedRoute:
    status: str = "NONE"
    origin: str = ""
    destination: str = ""
    departure_runway: str = ""
    sid: str = ""
    sid_transition: str = ""
    arrival_runway: str = ""
    star: str = ""
    star_transition: str = ""
    approach: str = ""
    approach_transition: str = ""
    cruise_ft: int = 0
    is_vfr: bool = False
    truncated: bool = False
    legs: tuple[PlannedLeg, ...] = ()

    @property
    def available(self) -> bool:
        return self.status == "OK"


def _int(raw: str, default: int = 0) -> int:
    try:
        return int(float(raw))
    except (TypeError, ValueError):
        return default


def _float(raw: str) -> float:
    try:
        return float(raw)
    except (TypeError, ValueError):
        return 0.0


def split_packet(raw: bytes) -> tuple[int, str]:
    if len(raw) < 5:
        return 0, ""
    seq = struct.unpack_from("<I", raw, 0)[0]
    text = bytes(raw[4:]).split(b"\x00", 1)[0].decode("utf-8", "replace").strip()
    return int(seq), text


def parse_route_text(text: str) -> PlannedRoute | None:
    lines = [line for line in (text or "").splitlines() if line]
    if not lines or not lines[0].startswith(ROUTE_WIRE_MAGIC + "|"):
        return None
    first = lines[0].split("|")
    if len(first) < 5:
        return None
    status = first[1].upper()
    truncated = first[4].strip() in ("1", "true", "TRUE")
    if status != "OK":
        return PlannedRoute(status=status, truncated=truncated)
    header: list[str] = []
    legs: list[PlannedLeg] = []
    for line in lines[1:]:
        parts = line.split("|")
        if parts[0] == "H" and len(parts) >= 16:
            header = parts
        elif parts[0] == "L" and len(parts) >= 17:
            alt_type = _int(parts[7])
            alt_ft = _int(parts[8]) * (100 if alt_type == 2 else 1)
            legs.append(PlannedLeg(leg_type=_int(parts[1]), fix_type=parts[2][:1].upper(), region=parts[3].upper(),
                                   airport=parts[4].upper(), ident=parts[5].strip().upper(), via=parts[6].strip().upper(),
                                   alt_ft=alt_ft, lat=_float(parts[9]), lon=_float(parts[10]),
                                   ref_type=parts[11][:1].upper(), ref_region=parts[12].upper(), ref_airport=parts[13].upper(),
                                   ref_ident=parts[14].upper(), bearing_deg=_float(parts[15]), distance_nm=_float(parts[16])))
    if not header:
        return None
    cruise_type = _int(header[13])
    return PlannedRoute(status=status, origin=header[2].upper(), destination=header[4].upper(),
                        departure_runway=header[5].upper(), sid=header[6].upper(), sid_transition=header[7].upper(),
                        arrival_runway=header[8].upper(), star=header[9].upper(), star_transition=header[10].upper(),
                        approach=header[11].upper(), approach_transition=header[12].upper(),
                        cruise_ft=_int(header[14]) * (100 if cruise_type == 2 else 1),
                        is_vfr=header[15].strip() in ("1", "true", "TRUE"), truncated=truncated, legs=tuple(legs))


def parse_packet(raw: bytes) -> PlannedRoute | None:
    _seq, text = split_packet(raw)
    return parse_route_text(text) if text else None


def _valid(lat: float, lon: float) -> bool:
    return -90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0 and bool(lat or lon)


def route_fixes(plan: PlannedRoute) -> tuple[FlightPlanFix, ...]:
    """The planned route's positionally usable legs; endpoints are completed from LocalTC's world airport table."""
    fixes: list[FlightPlanFix] = []
    for leg in plan.legs[:512]:
        if not _valid(leg.lat, leg.lon):
            continue
        ident = leg.ident
        if not ident and leg.leg_type in (1, 2):
            lat_deg, lon_deg = int(abs(leg.lat)), int(abs(leg.lon))
            lat_min, lon_min = (abs(leg.lat) - lat_deg) * 60.0, (abs(leg.lon) - lon_deg) * 60.0
            ident = (f"{lat_deg:02d}{lat_min:05.2f}{'N' if leg.lat >= 0 else 'S'}"
                     f"{lon_deg:03d}{lon_min:05.2f}{'E' if leg.lon >= 0 else 'W'}")
        if ident:
            fixes.append(FlightPlanFix(ident=ident, lat=leg.lat, lon=leg.lon, alt_ft=float(leg.alt_ft), via=leg.via))
    try:
        from localtc.airports.world import world_airport
    except ImportError:
        world_airport = None
    if world_airport is not None:
        for ident, start in ((plan.origin, True), (plan.destination, False)):
            if not ident or (fixes and (fixes[0] if start else fixes[-1]).ident == ident):
                continue
            airport = world_airport(ident)
            if airport is None:
                continue
            end = FlightPlanFix(ident=ident, lat=airport.lat, lon=airport.lon)
            fixes = [end] + fixes if start else fixes + [end]
    return tuple(fixes)


__all__ = ["PlannedLeg", "PlannedRoute", "ROUTE_PACKET_SIZE", "parse_packet", "parse_route_text", "route_fixes", "split_packet"]

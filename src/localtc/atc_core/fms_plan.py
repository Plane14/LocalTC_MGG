"""Flight-plan text for the simulators' own FMS, adapted from MeridianATC.

The autonomous controllers fly their own closed-loop steering; the FMS copy is the same route the crew would load,
rewritten from present position when ATC vectors or directs the flight past part of the filed plan.
"""

from __future__ import annotations

import datetime
import math
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass

from localtc.atc_core.route import Route, RouteFix
from localtc.sim_api.flight_plan import FlightPlanFix

LOCALTC_PLN_NOTE = "Route loaded by LocalTC"


@dataclass(frozen=True)
class FmsRoute:
    fixes: tuple[FlightPlanFix, ...]
    origin: str = ""
    destination: str = ""
    cruise_ft: float = 0.0
    ifr: bool = True
    cycle: str = ""
    sid: str = ""
    sid_runway: str = ""
    sid_transition: str = ""
    star: str = ""
    star_runway: str = ""
    star_transition: str = ""


def payload_route(route: Route | None, *, origin: str = "", destination: str = "", cruise_ft: float = 0.0,
                  ifr: bool = True, sid: str = "", sid_runway: str = "", star: str = "", star_runway: str = "") -> FmsRoute | None:
    """LocalTC's route model as the small command payload the bridges serialize."""
    if route is None or not route.fixes:
        return None
    fixes = tuple(FlightPlanFix(ident=f.ident, lat=f.lat, lon=f.lon, alt_ft=float(f.alt_ft or 0), via=f.via, stage=f.stage)
                  for f in route.fixes)
    first, last = route.fixes[0], route.fixes[-1]
    return FmsRoute(fixes=fixes, origin=origin or first.ident, destination=destination or last.ident,
                    cruise_ft=float(cruise_ft or 0), ifr=ifr, sid=sid, sid_runway=sid_runway,
                    star=star, star_runway=star_runway)


def direct_from_present(route: FmsRoute, lat: float, lon: float, target_ident: str) -> FmsRoute | None:
    """Origin, present position, then the active fix and everything after it -- the crew's direct-to rewrite."""
    fixes = route.fixes
    if len(fixes) < 2:
        return None
    target = target_ident.upper()
    index = next((i for i, fix in enumerate(fixes) if fix.ident.upper() == target), -1)
    if index < 0:
        # A vector without a usable target still means the same thing as direct destination.
        index = len(fixes) - 1
    index = max(1, index)
    ppos = FlightPlanFix(ident="PPOS", lat=lat, lon=lon)
    return FmsRoute(fixes=(fixes[0], ppos) + fixes[index:], origin=route.origin, destination=route.destination,
                    cruise_ft=route.cruise_ft, ifr=route.ifr, cycle=route.cycle)


def _airac_cycle(today=None) -> str:
    """The four-digit AIRAC cycle a v1100 .fms declares, counted from a known cycle boundary."""
    anchor = datetime.date(2026, 1, 22)  # AIRAC 2601 effective
    cycles = ((today or datetime.date.today()) - anchor).days // 28
    year = (anchor + datetime.timedelta(days=(cycles // 13) * 13 * 28)).year
    return f"{year % 100:02d}{cycles % 13 + 1:02d}"


def to_fms(route: FmsRoute) -> str:
    """The route as X-Plane's v1100 FMS text, the payload of its native ``FPLN`` datagram."""
    if route is None or len(route.fixes) < 2:
        return ""
    declared = route.cycle if re.fullmatch(r"\d{4}", route.cycle or "") else _airac_cycle()
    first, last = route.fixes[0], route.fixes[-1]
    lines = ["I", "1100 Version", f"CYCLE {declared}", f"ADEP {route.origin or first.ident}"]
    if route.sid_runway:
        lines.append(f"DEPRWY RW{route.sid_runway}")
    if route.sid:
        lines.append(f"SID {route.sid}")
    if route.sid_transition:
        lines.append(f"SIDTRANS {route.sid_transition}")
    lines.append(f"ADES {route.destination or last.ident}")
    if route.star_runway:
        lines.append(f"DESRWY RW{route.star_runway}")
    if route.star:
        lines.append(f"STAR {route.star}")
    if route.star_transition:
        lines.append(f"STARTRANS {route.star_transition}")
    rows = [(1, route.origin or first.ident, "ADEP", first.lat, first.lon, first.alt_ft)]
    procedures = {name.upper() for name in (route.sid, route.star) if name}
    for fix in route.fixes[1:-1]:
        if fix.ident.upper() in ("TOC", "TOD") or (fix.via.upper() in procedures if fix.via else False):
            continue  # the procedure name expands these in the box; repeating them draws the procedure twice
        via = fix.via if fix.via and fix.via.upper() not in ("DCT", "DIRECT") else "DRCT"
        rows.append((11, fix.ident, via, fix.lat, fix.lon, fix.alt_ft))
    rows.append((1, route.destination or last.ident, "ADES", last.lat, last.lon, last.alt_ft))
    lines.append(f"NUMENR {len(rows)}")
    lines += [f"{kind} {ident} {via} {alt:.6f} {lat:.6f} {lon:.6f}" for kind, ident, via, lat, lon, alt in rows]
    return "\n".join(lines)


def _lla(lat: float, lon: float, alt_ft: float) -> str:
    """``N41° 14' 51.50",W8° 40' 41.12",+000748.00`` -- a .pln position."""
    def dms(value: float, pos: str, neg: str, digits: int) -> str:
        hemi = pos if value >= 0 else neg
        value = abs(value)
        deg = int(value)
        minutes = (value - deg) * 60.0
        whole = int(minutes)
        seconds = round((minutes - whole) * 60.0, 2)
        if seconds >= 60.0:
            seconds -= 60.0
            whole += 1
        if whole >= 60:
            whole -= 60
            deg += 1
        return f"{hemi}{deg:0{digits}d}\u00b0 {whole:02d}' {seconds:05.2f}\""
    return f"{dms(lat, 'N', 'S', 2)},{dms(lon, 'E', 'W', 3)},{alt_ft:+010.2f}"


def _xml(text: str) -> str:
    """Escape the little text a flight plan carries (idents are alphanumeric in practice, but never trust input)."""
    return (text or "").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


_PLN_DESIGNATOR = {"L": "LEFT", "R": "RIGHT", "C": "CENTER", "W": "WATER", "": "NONE"}


def _pln_runway(name: str) -> str:
    match = re.match(r"^0?(\d{1,2})([LRCW]?)$", (name or "").upper())
    if not match:
        return ""
    designator = _PLN_DESIGNATOR.get(match.group(2), "NONE")
    return (f"<RunwayNumberFP>{int(match.group(1))}</RunwayNumberFP>"
            f"<RunwayDesignatorFP>{designator}</RunwayDesignatorFP>")


def to_pln(route: FmsRoute) -> str:
    """The route as an MSFS ``.pln`` for ``SimConnect_FlightPlanLoad``."""
    if route is None or len(route.fixes) < 2:
        return ""
    first, last = route.fixes[0], route.fixes[-1]
    origin, destination = route.origin or first.ident, route.destination or last.ident
    waypoints = []
    dep_runway = _pln_runway(route.sid_runway)
    arr_runway = _pln_runway(route.star_runway)
    for index, fix in enumerate(route.fixes):
        if fix.ident.upper() in ("TOC", "TOD"):
            continue
        kind = "Airport" if len(fix.ident) == 4 and fix.ident.isalpha() else "Intersection"
        extra = ""
        if index == 0 and route.sid:
            extra = (f"<DepartureFP>{_xml(route.sid)}</DepartureFP>" + dep_runway +
                     (f"<TransitionFP>{_xml(route.sid_transition)}</TransitionFP>" if route.sid_transition else ""))
        elif index == len(route.fixes) - 1 and route.star:
            extra = f"<ArrivalFP>{_xml(route.star)}</ArrivalFP>" + arr_runway
        waypoints.append(
            f'    <ATCWaypoint id="{_xml(fix.ident)}">\n'
            f'      <ATCWaypointType>{kind}</ATCWaypointType>\n'
            f'      <WorldPosition>{_lla(fix.lat, fix.lon, fix.alt_ft)}</WorldPosition>\n'
            + (f'      {extra}\n' if extra else '')
            + f'      <ICAO><ICAOIdent>{_xml(fix.ident)}</ICAOIdent></ICAO>\n'
            f'    </ATCWaypoint>')
    details = ""
    if route.sid or dep_runway:
        details += ("    <DepartureDetails>\n"
                    + (f"      <DepartureFP>{_xml(route.sid)}</DepartureFP>\n" if route.sid else "")
                    + (f"      {dep_runway}\n" if dep_runway else "")
                    + (f"      <TransitionFP>{_xml(route.sid_transition)}</TransitionFP>\n" if route.sid_transition else "")
                    + "    </DepartureDetails>\n")
    if route.star or arr_runway:
        details += ("    <ArrivalDetails>\n"
                    + (f"      <ArrivalFP>{_xml(route.star)}</ArrivalFP>\n" if route.star else "")
                    + (f"      {arr_runway}\n" if arr_runway else "")
                    + (f"      <TransitionFP>{_xml(route.star_transition)}</TransitionFP>\n" if route.star_transition else "")
                    + "    </ArrivalDetails>\n")
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<SimBase.Document Type="FlightPlan" version="1,5">\n'
        '  <Descr>AceXML Document</Descr>\n'
        '  <FlightPlan.FlightPlan>\n'
        f'    <Title>{_xml(origin)} to {_xml(destination)}</Title>\n'
        f'    <FPType>{"IFR" if route.ifr else "VFR"}</FPType>\n'
        '    <RouteType>Direct</RouteType>\n'
        f'    <CruisingAlt>{int(route.cruise_ft or 0)}</CruisingAlt>\n'
        f'    <DepartureID>{_xml(origin)}</DepartureID>\n'
        f'    <DepartureLLA>{_lla(first.lat, first.lon, first.alt_ft)}</DepartureLLA>\n'
        f'    <DestinationID>{_xml(destination)}</DestinationID>\n'
        f'    <DestinationLLA>{_lla(last.lat, last.lon, last.alt_ft)}</DestinationLLA>\n'
        f'    <Descr>{LOCALTC_PLN_NOTE}</Descr>\n'
        + details + "\n".join(waypoints) + "\n"
        '  </FlightPlan.FlightPlan>\n'
        '</SimBase.Document>\n')


def _degrees(part: str) -> float:
    """One .pln DMS coordinate as decimal degrees."""
    match = re.match(r"\s*([NSEW])(\d+)\D+(\d+)\D+([0-9.]+)", part or "", re.I)
    if not match:
        raise ValueError(f"not a .pln coordinate: {part!r}")
    value = int(match.group(2)) + int(match.group(3)) / 60.0 + float(match.group(4)) / 3600.0
    return -value if match.group(1).upper() in ("S", "W") else value


def parse_pln(text: str) -> FmsRoute | None:
    """The active MSFS ``.pln`` as fixes, enough for readback and adoption decisions."""
    if not text or "<FlightPlan.FlightPlan" not in text or len(text) > 262144:
        return None
    if "<!DOCTYPE" in text or "<!ENTITY" in text:
        return None  # a flight plan has no business declaring entities ElementTree would expand
    try:
        root = ET.fromstring(text)
    except ET.ParseError:
        return None
    plan = next((node for node in root.iter() if node.tag == "FlightPlan.FlightPlan"), None)
    if plan is None:
        return None

    def field(name: str, parent=plan) -> str:
        node = parent.find(name)
        return (node.text or "").strip() if node is not None else ""

    fixes: list[FlightPlanFix] = []
    waypoint_nodes = []
    for wp in plan.findall("ATCWaypoint"):
        waypoint_nodes.append(wp)
        ident = field("ICAO/ICAOIdent", wp) or wp.attrib.get("id", "")
        pos = field("WorldPosition", wp)
        try:
            lat_s, lon_s, alt_s = [part.strip() for part in pos.split(",", 2)]
            lat, lon, alt = _degrees(lat_s), _degrees(lon_s), float(alt_s)
        except (ValueError, TypeError, IndexError):
            continue
        if ident:
            fixes.append(FlightPlanFix(ident=ident, lat=lat, lon=lon, alt_ft=alt))
    if not fixes:
        return None
    try:
        cruise = float(field("CruisingAlt") or 0)
    except ValueError:
        cruise = 0.0
    def detail(section: str, name: str) -> str:
        node = plan.find(section)
        child = node.find(name) if node is not None else None
        return (child.text or "").strip() if child is not None else ""

    def runway(section: str, fallback=None) -> str:
        node = plan.find(section) or fallback
        if node is None:
            return ""
        number = (node.findtext("RunwayNumberFP") or "").strip()
        designator = (node.findtext("RunwayDesignatorFP") or "").strip().upper()
        letter = {"LEFT": "L", "RIGHT": "R", "CENTER": "C", "WATER": "W"}.get(designator, "")
        return number + letter if number else ""

    dep_wp = waypoint_nodes[0] if waypoint_nodes else None
    arr_wp = waypoint_nodes[-1] if waypoint_nodes else None
    sid = detail("DepartureDetails", "DepartureFP") or ((dep_wp.findtext("DepartureFP") or "").strip() if dep_wp is not None else "")
    star = detail("ArrivalDetails", "ArrivalFP") or ((arr_wp.findtext("ArrivalFP") or "").strip() if arr_wp is not None else "")
    return FmsRoute(fixes=tuple(fixes), origin=field("DepartureID") or fixes[0].ident,
                    destination=field("DestinationID") or fixes[-1].ident, cruise_ft=cruise,
                    ifr=field("FPType").upper() != "VFR", sid=sid,
                    sid_runway=runway("DepartureDetails", dep_wp), sid_transition=detail("DepartureDetails", "TransitionFP"),
                    star=star, star_runway=runway("ArrivalDetails", arr_wp),
                    star_transition=detail("ArrivalDetails", "TransitionFP"))


def xplane_fpln_packet(text: str) -> bytes:
    """X-Plane 12.06+'s native UDP FMS-load datagram."""
    payload = text.encode("utf-8", "replace")
    return b"FPLN\0" + payload.ljust(max(1400, len(payload)), b"\x00")


__all__ = ["FmsRoute", "LOCALTC_PLN_NOTE", "direct_from_present", "parse_pln", "payload_route", "to_fms", "to_pln",
           "xplane_fpln_packet"]

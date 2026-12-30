"""X-Plane's procedures and fixes, from its own navdata: the SIDs, STARs and approaches LocalTC gets from MSFS's
facilities, X-Plane keeps one airport a file in ``CIFP/<ICAO>.dat`` (ARINC 424 as X-Plane writes it), the fixes and
navaids in ``earth_fix.dat`` and ``earth_nav.dat``. ``Custom Data`` (a Navigraph or other update) comes first where it
has them, as in the sim.
"""

import logging
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path

from localtc.sim_api.airport import ApproachProcedure
from localtc.sim_api.events import (
    ApproachFix,
    ApproachRoute,
    ArrivalLeg,
    ArrivalProcedure,
    DepartureProcedure,
)

log = logging.getLogger(__name__)

DEFAULT_DATA = Path("Resources") / "default data"
CUSTOM_DATA = Path("Custom Data")
# The approach's letter in its CIFP name ("I05", "R06LZ", "H23-Y") as LocalTC names the kind
APPROACH_KINDS = {"I": "ils", "L": "localizer", "B": "backcourse", "R": "rnav", "H": "rnav", "P": "gps", "V": "vor",
                  "S": "vor", "D": "vordme", "N": "ndb", "Q": "ndbdme", "X": "lda", "U": "sdf", "J": "gps", "G": "ils"}
ALTITUDES = {"+": "above", "-": "below", "B": "between", "@": "at", " ": "at", "": "at", "J": "above", "H": "above",
             "V": "above", "X": "at", "G": "at", "I": "at", "C": "above"}
# ARINC path/termination letters as the enum SimConnect's facilities expose. The numbers are LocalTC's shared
# encoding, not X-Plane's; keeping them identical lets autofly consume either sim's procedures uniformly.
LEG_TYPES = {"AF": 1, "CA": 2, "CD": 3, "CF": 4, "CI": 5, "CR": 6, "DF": 7, "FA": 8, "FC": 9, "FD": 10,
             "FM": 11, "HA": 12, "HF": 13, "HM": 14, "IF": 15, "PI": 16, "RF": 17, "TF": 18, "VA": 19,
             "VD": 20, "VI": 21, "VM": 22, "VR": 23}
SID_RUNWAY_TYPES, SID_ENROUTE_TYPES = {"1", "4", "F", "T"}, {"3", "6", "S", "V"}
STAR_ENROUTE_TYPES, STAR_RUNWAY_TYPES = {"1", "4", "7", "F"}, {"3", "6", "9", "S"}


def _data_file(root: Path, name: str) -> Path | None:
    for base in (root / CUSTOM_DATA, root / DEFAULT_DATA):
        if (base / name).exists():
            return base / name
    return None


class NavData:
    """Fixes and navaids by ident (and region, or the airport a terminal one belongs to), read once when first asked."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self._lock = threading.Lock()
        self._fixes: dict[tuple[str, str], tuple[float, float]] | None = None
        self.localizers: dict[tuple[str, str], str] = {}  # (airport, runway) -> its ILS/LOC ident
        self.navaids: dict[str, tuple[float, float, float, str, float]] = {}  # first ident -> lat, lon, MHz, kind, course
        self._navaid_rows: dict[str, list[tuple[float, float, float, str, float, str, str]]] = {}
        self._vors: dict[tuple[int, int], list[tuple[float, float, float]]] = {}  # by degree: lat, lon, variation

    def _load(self) -> dict[tuple[str, str], tuple[float, float]]:
        with self._lock:
            if self._fixes is not None:
                return self._fixes
            fixes: dict[tuple[str, str], tuple[float, float]] = {}
            path = _data_file(self.root, "earth_fix.dat")
            for line in _rows(path):
                p = line.split()
                if len(p) >= 5:
                    try:
                        latlon = (float(p[0]), float(p[1]))
                    except ValueError:
                        continue
                    fixes.setdefault((p[2], p[4]), latlon)  # by region
                    if p[3] != "ENRT":
                        fixes.setdefault((p[2], p[3]), latlon)  # and by the airport it's a terminal fix of
            path = _data_file(self.root, "earth_nav.dat")
            for line in _rows(path):
                p = line.split()
                if len(p) < 10 or not p[0].isdigit():
                    continue
                kind = int(p[0])
                try:
                    latlon = (float(p[1]), float(p[2]))
                except ValueError:
                    continue
                if kind in (2, 3, 12, 13):  # NDB, VOR, DME
                    fixes.setdefault((p[7], p[9]), latlon)
                    if kind == 3:  # a VOR's variation (east positive): the airports' round it
                        try:
                            self._vors.setdefault((int(latlon[0] // 1), int(latlon[1] // 1)), []).append(
                                (latlon[0], latlon[1], float(p[6])))
                        except ValueError:
                            pass
                elif kind in (4, 5) and len(p) >= 10:  # an ILS's localizer, or a localizer alone
                    airport, region = p[8].upper(), p[9].upper()
                    runway = p[10].upper() if len(p) > 10 else ""
                    self.localizers.setdefault((airport, runway), p[7])
                    try:
                        # XP-NAV1150 packs the localizer's magnetic front course times 360 plus its true course in
                        # one bearing column. The true course is the modulo; there is no second bearing column.
                        freq = float(p[4]) / 100.0
                        ident = p[7].upper()
                        course = float(p[6]) % 360.0
                        row = (latlon[0], latlon[1], freq, "ils" if kind == 4 else "loc", course,
                               airport, region, runway)
                        self._navaid_rows.setdefault(ident, []).append(row)
                        self.navaids.setdefault(ident, row[:5])
                    except (ValueError, IndexError):
                        pass
            self._fixes = fixes
            log.info("X-Plane: %d fixes and navaids", len(fixes))
            return fixes

    def navaid(self, ident: str, runway: str = "", region: str = "", airport: str = "") -> tuple[float, float, float, str, float] | None:
        """A VHF localizer/ILS by ident and preferably airport/runway: lat, lon, MHz, kind and true course."""
        self._load()
        rows = list(self._navaid_rows.get((ident or "").upper(), ()))
        runway = (runway or "").upper()
        region = (region or "").upper()
        airport = (airport or "").upper()
        if airport:
            exact_airport = [row for row in rows if len(row) > 5 and row[5] == airport]
            if exact_airport:
                rows = exact_airport
        if region:
            exact_region = [row for row in rows if len(row) > 6 and row[6] == region]
            if exact_region:
                rows = exact_region
        if runway:
            exact = [row for row in rows if len(row) > 7 and row[7] == runway]
            if exact:
                return exact[0][:5]
        return rows[0][:5] if rows else None

    def variation(self, lat: float, lon: float) -> float | None:
        """The magnetic variation round (lat, lon), east positive: the nearest VOR's within a few degrees."""
        self._load()
        near = [v for dy in (-2, -1, 0, 1, 2) for dx in (-2, -1, 0, 1, 2)
                for v in self._vors.get((int(lat // 1) + dy, int(lon // 1) + dx), ())]
        if not near:
            return None
        return min(near, key=lambda v: (v[0] - lat) ** 2 + ((v[1] - lon) * 0.7) ** 2)[2]

    def position(self, ident: str, region: str, airport: str = "") -> tuple[float, float] | None:
        fixes = self._load()
        return fixes.get((ident, airport)) or fixes.get((ident, region))


def _rows(path: Path | None):
    if path is None:
        return
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            yield line


@dataclass
class Procedures:
    departures: list[DepartureProcedure] = field(default_factory=list)
    arrivals: list[ArrivalProcedure] = field(default_factory=list)
    approaches: list[ApproachRoute] = field(default_factory=list)
    published: list[ApproachProcedure] = field(default_factory=list)  # the airport's approaches as ``Airport`` has them
    localizers: dict[str, str] = field(default_factory=dict)  # runway -> ILS ident (the RWY records)


def _runway_of(name: str) -> str:
    """ "RW05" -> "05", "RW24L" -> "24L", "RW06B" (both 06L and 06R) -> "06"; "H1" stays the helipad "H1"."""
    text = name.strip()
    if re.fullmatch(r"H\d+[LRC]?", text):
        return text
    m = re.fullmatch(r"RW(\d{2})([LRC]?)B?", text)
    return f"{m.group(1)}{m.group(2)}" if m else ""


def _approach_name(proc: str) -> tuple[str, str, str]:
    """(kind, runway, suffix) from a CIFP approach id: "I05" (ILS 05), "R06LZ" (RNAV Z 06L), "R23-Y", "VDM-A"."""
    kind = APPROACH_KINDS.get(proc[:1], "other")
    m = re.fullmatch(r"[A-Z](\d{2})([LRC]?)-?([A-Z]?)", proc)
    if m:
        return kind, m.group(1) + m.group(2), m.group(3)
    m = re.fullmatch(r"[A-Z][A-Z]*-?([A-Z])", proc)
    return kind, "", (m.group(1) if m else "")


def procedures(root: Path, icao: str, nav: NavData | None = None) -> Procedures:
    """An airport's SIDs, STARs and approaches (empty where X-Plane has no CIFP file for it)."""
    path = _data_file(root, f"CIFP/{icao.upper()}.dat")
    out = Procedures()
    if path is None:
        return out
    sids: dict[str, dict] = {}
    stars: dict[str, list[ArrivalLeg]] = {}
    apps: dict[str, dict] = {}
    for line in _rows(path):
        kind, _, rest = line.strip().partition(":")
        f = [x.strip() for x in rest.rstrip(";").split(",")]
        if kind == "RWY" and f:
            runway = _runway_of(f[0])
            if runway and len(f) > 5 and f[5]:
                out.localizers[runway] = f[5]
            continue
        if kind not in ("SID", "STAR", "APPCH", "HSID", "HSTAR", "HAPPCH") or len(f) < 28:
            continue
        route, proc, transition, fix, region = f[1], f[2], f[3], f[4], f[5]
        if kind in ("SID", "HSID"):
            s = sids.setdefault(proc, {"runways": [], "enroute": [], "fixes": []})
            rw = _runway_of(transition)
            if rw and route in SID_RUNWAY_TYPES | {"2", "5", "M"}:
                if rw not in s["runways"]:
                    s["runways"].append(rw)
            elif route in SID_ENROUTE_TYPES and transition and transition not in s["enroute"]:
                s["enroute"].append(transition)
            if fix and fix not in s["fixes"]:
                s["fixes"].append(fix)
        elif kind in ("STAR", "HSTAR"):
            if not fix:
                continue
            pos = nav.position(fix, region, icao) if nav is not None else None
            alt_kind = ALTITUDES.get(f[22], "at") if f[23] or f[24] else ""
            a1, a2 = _alt(f[23]), _alt(f[24])
            if alt_kind == "between":
                a1, a2 = max(a1, a2), min(a1, a2)
            speed = int(f[27]) if f[27].isdigit() else 0
            trans = "" if route in ("2", "5", "8", "M") else transition
            stars.setdefault(proc, []).append(ArrivalLeg(
                fix=fix, lat=pos[0] if pos else None, lon=pos[1] if pos else None, altitude=alt_kind,
                alt1_ft=a1, alt2_ft=a2 if alt_kind == "between" else 0, speed_kt=speed, transition=trans))
        else:
            a = apps.setdefault(proc, {"transitions": {}, "final": [], "missed": [], "faf": "", "faf_alt": 0.0})
            path_type = LEG_TYPES.get(f[11], 0)
            if not fix and path_type not in (5, 6, 21, 23):
                continue
            if not fix:
                fix = f"SEQ{f[0]}"  # CI/CR/VI/VR terminate on an intercept/radial, not a database waypoint
            pos = nav.position(fix, region, icao) if nav is not None and not fix.startswith("SEQ") else None
            alt_kind = ALTITUDES.get(f[22], "at") if f[23] or f[24] else ""
            a1, a2 = _alt(f[23]), _alt(f[24])
            if alt_kind == "between":
                a1, a2 = max(a1, a2), min(a1, a2)
            speed = int(f[27]) if len(f) > 27 and f[27].isdigit() else 0
            center_pos = None
            leg_type = path_type
            rec_navaid, rec_region = f[13].upper(), f[14].upper()
            if leg_type == 17 and len(f) > 31 and f[30] and nav is not None:
                # X-Plane reorganises the ARINC record: column 30 is the RF arc-center fix identifier and 31 its region.
                center_pos = nav.position(f[30], f[31], icao)
            elif leg_type in (1, 4, 6, 9, 10, 23) and rec_navaid and nav is not None:
                # AF uses the recommended navaid as the DME arc centre; CF/FC/FD expose the same reference for
                # radial/distance validation even though their path is a course or track rather than an arc.
                center_pos = nav.position(rec_navaid, rec_region, icao)
            course_deg, course_true = _course(f[20])
            route_distance_m, route_minutes = _route_distance(f[21])
            point = ApproachFix(ident=fix, lat=pos[0] if pos else None, lon=pos[1] if pos else None,
                                leg_type=leg_type, course_deg=course_deg,
                                route_distance_m=route_distance_m, route_minutes=route_minutes, course_true=course_true,
                                altitude={"above": "at_or_above", "below": "at_or_below"}.get(alt_kind, alt_kind),
                                alt1_ft=a1, alt2_ft=a2 if alt_kind == "between" else 0, speed_kt=speed,
                                vertical_angle_deg=_vertical_angle(f[28]) if len(f) > 28 else 0.0,
                                fly_over=len(f) > 8 and f[8][1:2].upper() == "Y",
                                turn_direction={"L": 1, "R": 2}.get(f[9].upper()[:1], 0),
                                arc_center_lat=center_pos[0] if center_pos else None,
                                arc_center_lon=center_pos[1] if center_pos else None,
                                arc_radius_nm=_scaled(f[17], 1000.0), rec_navaid=rec_navaid,
                                rec_navaid_region=rec_region, theta_deg=_scaled(f[18], 10.0),
                                rho_nm=_scaled(f[19], 10.0))
            if route == "A":
                a["transitions"].setdefault(transition, []).append(point)
            elif a["final"] and a["final"][-1].ident.startswith("RW"):
                if not a["missed"] or a["missed"][-1].ident != fix:
                    a["missed"].append(point)
            else:
                if not a["final"] or a["final"][-1].ident != fix:
                    a["final"].append(point)
                if len(f[8]) >= 4 and f[8][3] == "F" and not a["faf"]:
                    a["faf"], a["faf_alt"] = fix, float(_alt(f[23]))
    for name, s in sids.items():
        out.departures.append(DepartureProcedure(name=name, runways=tuple(s["runways"]), enroute=tuple(s["enroute"]),
                                                 fixes=tuple(s["fixes"])))
    for name, legs in stars.items():
        out.arrivals.append(ArrivalProcedure(name=name, legs=tuple(legs)))
    for name, a in apps.items():
        kind, runway, suffix = _approach_name(name)
        if kind == "other":
            continue
        final = tuple(a["final"])
        missed = tuple(a["missed"])
        transitions = tuple(tuple(t) for t in a["transitions"].values() if t)  # (as MSFS's: the final apart)
        out.approaches.append(ApproachRoute(kind=kind, runway=runway, suffix=suffix, transitions=transitions,
                                            final=final, missed=missed))
        out.published.append(ApproachProcedure(kind=kind, runway=runway, suffix=suffix, rnp_ar=name.startswith("H"),
                                               faf=a["faf"], faf_alt_ft=a["faf_alt"]))
    return out


def _scaled(value: str, scale: float) -> float:
    """An integer ARINC decimal-suppressed field in its real units, zero when absent or non-numeric."""
    try:
        return float(value) / scale if value else 0.0
    except (TypeError, ValueError):
        return 0.0


def _course(value: str) -> tuple[float, bool]:
    """ARINC's 0.1-degree course field; a trailing T marks a true course."""
    value = value.strip().upper()
    if not value:
        return 0.0, False
    true = value.endswith("T")
    if true:
        value = value[:-1].strip()
    if not value or not value.replace(".", "", 1).isdigit():
        return 0.0, true
    try:
        return (float(value) / 10.0 if len(value) == 4 and "." not in value else float(value)) % 360.0, true
    except ValueError:
        return 0.0, true


def _route_distance(value: str) -> tuple[float, bool]:
    """ARINC route/holding distance in metres, or minutes when its leading T marks a time leg."""
    value = value.strip().upper()
    if value.startswith("T"):
        try:
            return float(value[1:]) / 10.0, True
        except ValueError:
            return 0.0, True
    if len(value) != 4 or not value.isdigit():
        return 0.0, False
    return int(value) * 0.1 * 1852.0, False


def _vertical_angle(value: str) -> float:
    """ARINC vertical angle in hundredths of a degree, signed."""
    value = value.strip()
    if not value or not value.lstrip("+-").isdigit():
        return 0.0
    return float(value) / 100.0


def _alt(value: str) -> int:
    value = value.strip()
    if value.startswith("FL") and value[2:].isdigit():
        return int(value[2:]) * 100
    return int(value) if value.isdigit() else 0

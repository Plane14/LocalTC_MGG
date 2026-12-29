"""Static MSFS aircraft configuration SimConnect does not expose.

The files belong to the simulator and its aircraft authors. They are read, never written: MSFS package folders come
from ``UserCfg.opt``; the loaded aircraft's ``aircraft.cfg``/``flight_model.cfg``/``engines.cfg`` then supply the
certified ceiling, flap and gear speed ceilings and propeller directions that telemetry cannot publish.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

_USERCFG = (
    ("APPDATA", "Microsoft Flight Simulator 2024/UserCfg.opt"),
    ("LOCALAPPDATA", "Packages/Microsoft.Limitless_8wekyb3d8bbwe/LocalCache/UserCfg.opt"),
    ("APPDATA", "Microsoft Flight Simulator/UserCfg.opt"),
    ("LOCALAPPDATA", "Packages/Microsoft.FlightSimulator_8wekyb3d8bbwe/LocalCache/UserCfg.opt"),
)
_PACKAGES = re.compile(r'^\s*InstalledPackagesPath\s+"([^"]+)"', re.M)
_TITLE = re.compile(r'^\s*title\s*=\s*"?([^"\r\n;]+)"?\s*(?:;.*)?$', re.I | re.M)
_SECTION = re.compile(r"^\s*\[([^\]]+)\]", re.I | re.M)
_ROTATION = re.compile(r"^\s*rotation\s*=\s*([^;\r\n]+)", re.I | re.M)


def decode_cfg(data: bytes) -> str:
    """An MSFS CFG/OPT file as text (current files are UTF-8; older ones are commonly UTF-16)."""
    for encoding in ("utf-8-sig", "utf-16"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def packages_folders(environ=None) -> list[Path]:
    """Every package folder an MSFS installation on this machine says it uses."""
    environ = os.environ if environ is None else environ
    found: list[Path] = []
    for variable, relative in _USERCFG:
        base = environ.get(variable)
        if not base:
            continue
        try:
            text = decode_cfg((Path(base) / relative).read_bytes())
        except OSError:
            continue
        for match in _PACKAGES.finditer(text):
            folder = Path(match.group(1))
            if folder not in found:
                found.append(folder)
    return found


def _normal_title(title: str) -> str:
    return " ".join((title or "").split()).casefold()


def _aircraft_cfgs(root: Path) -> list[Path]:
    found: list[Path] = []
    containers = (
        root / "Community", root / "Community2024", root / "Official", root / "Official" / "OneStore",
        root / "Official2024", root / "Official2024" / "OneStore", root / "Official2020",
        root / "Official2020" / "OneStore", root / "StreamedPackages",
    )
    patterns = (
        "SimObjects/Airplanes/*/aircraft.cfg", "SimObjects/aircraft/*/aircraft.cfg",
        "SimObjects/Rotorcraft/*/aircraft.cfg", "SimObjects/rotorcraft/*/aircraft.cfg",
        "SimObjects/Airplanes/*/Presets/*/config/aircraft.cfg",
        "SimObjects/Airplanes/*/presets/*/config/aircraft.cfg",
        "SimObjects/Rotorcraft/*/Presets/*/config/aircraft.cfg",
        "SimObjects/Rotorcraft/*/presets/*/config/aircraft.cfg",
    )
    for container in containers:
        if not container.is_dir():
            continue
        try:
            packages = list(container.iterdir())
        except OSError:
            continue
        for package in packages:
            if not package.is_dir() or package.name == "OneStore":
                continue
            for pattern in patterns:
                try:
                    found.extend(package.glob(pattern))
                except OSError:
                    continue
    return sorted(set(found))


def _titles(path: Path) -> set[str]:
    try:
        text = decode_cfg(path.read_bytes())
    except OSError:
        return set()
    return {_normal_title(match.group(1)) for match in _TITLE.finditer(text)}


@lru_cache(maxsize=8)
def _title_index(folder_keys: tuple[str, ...]) -> dict[str, Path]:
    found: dict[str, Path] = {}
    for key in folder_keys:
        for cfg in _aircraft_cfgs(Path(key)):
            for title in _titles(cfg):
                found.setdefault(title, cfg)
    return found


def _section(text: str, name: str) -> str:
    starts = list(_SECTION.finditer(text))
    for index, match in enumerate(starts):
        if match.group(1).strip().casefold() == name.casefold():
            end = starts[index + 1].start() if index + 1 < len(starts) else len(text)
            return text[match.end():end]
    return ""


def _parameter(section: str, name: str) -> str:
    match = re.search(r"^\s*" + re.escape(name) + r"\s*=\s*([^;\r\n]+)", section, re.I | re.M)
    return match.group(1).strip().strip('"') if match else ""


def _number(section: str, name: str) -> float:
    try:
        return float(_parameter(section, name).split()[0].strip('"'))
    except (ValueError, IndexError):
        return 0.0


def _boolean(section: str, name: str, default: bool) -> bool:
    value = _parameter(section, name)
    if not value:
        return default
    if value.casefold() in ("true", "yes", "on"):
        return True
    if value.casefold() in ("false", "no", "off"):
        return False
    try:
        return float(value.split()[0]) != 0.0
    except (ValueError, IndexError):
        return default


def _propeller_section(text: str) -> str:
    return _section(text, "PROPELLER")


def _modern_propellers(section: str) -> bool:
    try:
        version = int(float(_parameter(section, "prop_mod_version").split()[0]))
    except (ValueError, IndexError):
        version = None
    use_modern = _boolean(section, "prop_mod_use_modern", False)
    return (version is not None and version > 0) or use_modern


def _engine_laterals(text: str) -> dict[int, float]:
    section = _section(text, "GENERALENGINEDATA")
    found: dict[int, float] = {}
    for match in re.finditer(r"^\s*engine\.(\d+)\s*=\s*([^;\r\n]+)", section, re.I | re.M):
        parts = [part.strip() for part in match.group(2).split(",")]
        if len(parts) >= 2:
            try:
                found[int(match.group(1))] = float(parts[1])
            except ValueError:
                pass
    return found


def _modern_rotation(engines_cfg: str, count: int) -> tuple[float, ...]:
    section = _propeller_section(engines_cfg)
    reverse = {"left": _boolean(section, "prop_mod_reverse_left", True),
               "right": _boolean(section, "prop_mod_reverse_right", False),
               "centre": _boolean(section, "prop_mod_reverse_centre", False)}
    laterals = _engine_laterals(engines_cfg)
    signs = []
    for index in range(max(1, count)):
        lateral = laterals.get(index)
        if lateral is None:
            lateral = 0.0 if count <= 1 or count % 2 and index == count // 2 else (-1.0 if index < count / 2.0 else 1.0)
        side = "centre" if abs(lateral) < 0.05 else "left" if lateral < 0.0 else "right"
        signs.append(-1.0 if reverse[side] else 1.0)
    return tuple(signs[:max(1, count)])


def parse_rotation(engines_cfg: str, count: int) -> tuple[float, ...]:
    """Physical propeller directions, +1 clockwise and -1 anticlockwise, or empty where unknown."""
    propeller = _propeller_section(engines_cfg)
    if _modern_propellers(propeller):
        return _modern_rotation(engines_cfg, count)
    match = _ROTATION.search(propeller)
    if match is None:
        return ()
    signs = []
    for part in match.group(1).split(","):
        try:
            value = float(part.strip().strip('"'))
        except ValueError:
            continue
        if value:
            signs.append(1.0 if value > 0.0 else -1.0)
    if not signs:
        return ()
    while len(signs) < count:
        signs.append(1.0)
    return tuple(signs[:max(1, count)])


@dataclass(frozen=True)
class AircraftConfig:
    """The loaded MSFS aircraft's declared envelope; zeros mean the package did not declare it."""

    certified_ceiling_ft: float = 0.0
    cruise_alt_ft: float = 0.0
    max_indicated_kt: float = 0.0
    flap_max_kt: float = 0.0
    gear_max_kt: float = 0.0
    max_mach: float = 0.0
    max_rated_rpm: float = 0.0


def _cfg_candidates(cfg: Path, filename: str) -> list[Path]:
    candidates = [cfg.parent / filename]
    for ancestor in cfg.parents:
        if ancestor.name.casefold() == "presets":
            candidates.append(ancestor.parent / "Common" / "config" / filename)
            break
    return candidates


def _read_candidates(cfg: Path, filename: str) -> list[str]:
    texts = []
    for path in _cfg_candidates(cfg, filename):
        try:
            texts.append(decode_cfg(path.read_bytes()))
        except OSError:
            continue
    return texts


def _title_section(text: str, title_key: str) -> str:
    starts = list(_SECTION.finditer(text))
    for index, match in enumerate(starts):
        if not match.group(1).strip().casefold().startswith("fltsim."):
            continue
        end = starts[index + 1].start() if index + 1 < len(starts) else len(text)
        section = text[match.end():end]
        if title_key in {_normal_title(m.group(1)) for m in _TITLE.finditer(section)}:
            return section
    return text


def _find_cfg(title: str, folders) -> Path | None:
    title_key = _normal_title(title)
    if not title_key:
        return None
    if folders is None:
        folders = packages_folders()
    return _title_index(tuple(str(folder) for folder in folders)).get(title_key)


def aircraft_config(title: str, folders: list[Path] | tuple[Path, ...] | None = None) -> AircraftConfig:
    """The loaded aircraft's declared envelope, or zeros where unknown."""
    cfg = _find_cfg(title, folders)
    if cfg is None:
        return AircraftConfig()
    ceiling = cruise = max_indicated = flap_max = gear_max = mach = rpm = 0.0
    try:
        aircraft_text = decode_cfg(cfg.read_bytes())
    except OSError:
        aircraft_text = ""
    if aircraft_text:
        ceiling = _number(_title_section(aircraft_text, _normal_title(title)), "ui_certified_ceiling")
    for text in _read_candidates(cfg, "flight_model.cfg"):
        reference = _section(text, "REFERENCE SPEEDS")
        cruise = cruise or _number(reference, "cruise_alt")
        max_indicated = max_indicated or _number(reference, "max_indicated_speed")
        flap_max = flap_max or _number(reference, "max_flaps_extended")
        gear_max = gear_max or _number(reference, "max_gear_extended")
        mach = mach or _number(reference, "max_mach")
    for text in _read_candidates(cfg, "engines.cfg"):
        rpm = rpm or _number(_section(text, "PISTON_ENGINE"), "max_rated_rpm")
    return AircraftConfig(certified_ceiling_ft=ceiling, cruise_alt_ft=cruise, max_indicated_kt=max_indicated,
                          flap_max_kt=flap_max, gear_max_kt=gear_max, max_mach=mach, max_rated_rpm=rpm)


def propeller_rotation(title: str, count: int, folders: list[Path] | tuple[Path, ...] | None = None) -> tuple[float, ...]:
    """The loaded aircraft's propeller directions, or empty if unknown."""
    cfg = _find_cfg(title, folders)
    if cfg is None or count <= 0:
        return ()
    for text in _read_candidates(cfg, "engines.cfg"):
        found = parse_rotation(text, count)
        if found:
            return found
    return ()


__all__ = ["AircraftConfig", "aircraft_config", "decode_cfg", "packages_folders", "parse_rotation", "propeller_rotation"]

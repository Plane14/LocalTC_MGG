"""Control-zone VMC evidence for autonomous filing decisions.

Only the exact field's own METAR/sim sample counts here. Nearby regional weather is useful for an ATIS, but filing a
light aircraft VFR into a non-reporting field on borrowed weather would be paperwork written in evidence nobody saw.
"""

from __future__ import annotations


def exact_surface(engine, icao: str, now: float | None = None):
    """The exact airport's surface weather, or None when there is no exact current observation."""
    if engine is None or not icao:
        return None
    tracker = getattr(engine, "weather", None)
    if tracker is None or (icao not in getattr(tracker, "reports", {}) and icao not in getattr(tracker, "samples", {})):
        return None
    try:
        airports = engine.tracker.context_builder.airports
        weather = tracker.surface(icao, airports, report_first=True)
        if now is not None and weather is not None and weather.t and now - weather.t > 3600.0:
            return None  # a METAR is stale after an hour; it is no longer the weather being filed or launched into
        return weather
    except Exception:  # noqa: BLE001 - filing evidence is advisory; aircraft control must not fail with it
        return None


def vmc_at(engine, icao: str, now: float | None = None) -> bool:
    """The exact field against its region's control-zone VMC floor; unknown weather is not evidence against VFR."""
    weather = exact_surface(engine, icao, now)
    if weather is None:
        return True
    from localtc.atc_core.region import region_for

    if region_for(icao).icao:
        ceiling_floor_ft, visibility_floor_sm = 1500.0, 5000.0 / 1609.344
    else:
        ceiling_floor_ft, visibility_floor_sm = 1000.0, 3.0
    ceiling = weather.ceiling_ft
    visibility = weather.visibility_sm
    if ceiling is not None and ceiling < ceiling_floor_ft:
        return False
    return visibility is None or visibility >= visibility_floor_sm


def convective_at(engine, icao: str, now: float | None = None) -> bool:
    """Thunderstorm or hail evidence in the exact field's own report; unknown weather is not convective evidence."""
    weather = exact_surface(engine, icao, now)
    if weather is None:
        return False
    for phenomenon in weather.phenomena:
        if phenomenon.descriptor == "TS" or phenomenon.kind in ("GR", "GS", "TS"):
            return True
    return False

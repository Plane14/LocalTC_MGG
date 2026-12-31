"""Flight-plan payloads shared by simulator commands and events."""

import msgspec


class FlightPlanFix(msgspec.Struct, frozen=True, kw_only=True):
    ident: str
    lat: float
    lon: float
    alt_ft: float = 0.0
    via: str = ""
    stage: str = ""


__all__ = ["FlightPlanFix"]

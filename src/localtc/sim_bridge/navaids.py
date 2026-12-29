"""A VHF navaid/localizer facility request: position, frequency and beam geometry from MSFS's navdata."""

import struct
from dataclasses import dataclass

from localtc.sim_api import NavaidData
from localtc.sim_bridge.protocol import FacilityData

VOR = struct.Struct("<ddIiff")  # VOR_LATITUDE, VOR_LONGITUDE, FREQUENCY, TYPE, LOCALIZER, GLIDE_SLOPE
NDB = struct.Struct("<ddIi")  # LATITUDE, LONGITUDE, FREQUENCY, TYPE


def definition_lines(kind: str = "vor") -> list[str]:
    if kind.lower() == "ndb":
        return ["OPEN NDB", "LATITUDE", "LONGITUDE", "FREQUENCY", "TYPE", "CLOSE NDB"]
    return ["OPEN VOR", "VOR_LATITUDE", "VOR_LONGITUDE", "FREQUENCY", "TYPE", "LOCALIZER", "GLIDE_SLOPE", "CLOSE VOR"]


@dataclass
class NavaidAssembler:
    ident: str
    region: str
    kind: str
    runway: str = ""
    started_t: float = 0.0
    payload: bytes = b""
    payload_bool8: bytes = b""

    def add(self, msg: FacilityData) -> None:
        if not self.payload:
            self.payload = msg.payload
            self.payload_bool8 = msg.payload_bool8

    def _decode(self, payload: bytes, t: float) -> NavaidData | None:
        kind = self.kind.lower()
        if kind == "ndb" and len(payload) >= NDB.size:
            lat, lon, hz, _type = NDB.unpack(payload[:NDB.size])
            if abs(lat) <= 90.0 and abs(lon) <= 180.0 and 0.1 <= hz / 1e6 <= 1.8:
                return NavaidData(t=t, ident=self.ident, region=self.region, kind="ndb", runway=self.runway,
                                  lat=lat, lon=lon, freq_mhz=round(hz / 1e6, 6))
        if len(payload) >= VOR.size:
            lat, lon, hz, navtype, localizer, glide = VOR.unpack(payload[:VOR.size])
            if abs(lat) <= 90.0 and abs(lon) <= 180.0 and 108.0 <= hz / 1e6 <= 118.0:
                kind = "ils" if navtype == 6 else self.kind
                return NavaidData(t=t, ident=self.ident, region=self.region, kind=kind, runway=self.runway,
                                  lat=lat, lon=lon, freq_mhz=round(hz / 1e6, 6),
                                  localizer_true=round(localizer, 1), glide_slope_deg=round(glide, 1))
        return None

    def build(self, t: float) -> NavaidData:
        # SimConnect's facility header has an undocumented bool width; the bridge exposes the payload read both ways.
        # The wrong one is shifted three bytes and cannot decode as a plausible lat/lon/frequency triple.
        for payload in (self.payload, self.payload_bool8):
            decoded = self._decode(payload, t)
            if decoded is not None:
                return decoded
        return NavaidData(t=t, ident=self.ident, region=self.region, kind=self.kind, runway=self.runway)

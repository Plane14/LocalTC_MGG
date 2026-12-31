"""The live bridge, driven by a fake DLL that emits real SimConnect message layouts."""

import asyncio
import sys

import msgspec
import pytest
from helpers.contract import check_source_contract
from helpers.sim_fakes import USER_OBJECT_ID, FakeSimConnect, data_message, open_message

from localtc.config import LiveConfig
from localtc.sim_api import (
    AircraftIdentity,
    ConnectionStatus,
    OwnshipState,
    SimLifecycle,
    SourceUnavailable,
    TrafficSnapshot,
)
from localtc.sim_bridge import definitions as defs
from localtc.sim_bridge.dll import find_dll
from localtc.sim_bridge.protocol import (
    SIMOBJECT_DATA_OFFSET,
    EventInfo,
    ExceptionInfo,
    ObjectData,
    OpenInfo,
    ProtocolError,
    RecvId,
    parse_message,
)
from localtc.sim_bridge.simconnect_source import SimConnectSource, _TrafficRound

FAST = LiveConfig(ownship_hz=50, traffic_interval_s=0.05, retry_max_s=0.05)


# --- protocol & definitions ----------------------------------------------------


def test_simobject_data_offset_matches_simconnect_h():
    assert SIMOBJECT_DATA_OFFSET == 40


def test_parse_open():
    msg = parse_message(open_message(12))
    assert isinstance(msg, OpenInfo)
    assert msg.app_name == "KittyHawk" and msg.app_version == (12, 1, 0, 0)


def test_parse_data_and_short_buffer():
    payload = defs.pack(defs.TRAFFIC, {**_traffic(), "atc_id": "N1"})
    msg = parse_message(data_message(RecvId.SIMOBJECT_DATA_BYTYPE, 3, 77, 2, 5, payload))
    assert isinstance(msg, ObjectData)
    assert (msg.request_id, msg.object_id, msg.entry, msg.out_of) == (3, 77, 2, 5)
    assert defs.unpack(defs.TRAFFIC, msg.payload)["atc_id"] == "N1"
    with pytest.raises(ProtocolError):
        parse_message(b"\x00" * 8)


def test_definitions_round_trip_and_decode():
    from helpers.sim_fakes import OWNSHIP_VALUES

    raw = defs.unpack(defs.OWNSHIP, defs.pack(defs.OWNSHIP, OWNSHIP_VALUES))
    own = defs.ownship_from_raw(raw, t=1.0)
    assert own.squawk == "1200" and own.xpdr_mode == "alt"
    assert own.com1_mhz == 118.3 and own.com1_type == "TWR"
    assert own.lat == 47.900512 and own.on_ground is True and own.parking_brake is True


def _traffic():
    from helpers.sim_fakes import traffic_values

    return traffic_values("X")


def test_traffic_round_counts_replies_not_entry_numbers():
    rnd = _TrafficRound()
    assert rnd.begin() is None
    assert rnd.add("a", out_of=2) is None
    assert rnd.add("b", out_of=2) == ("a", "b")
    assert rnd.add("late", out_of=2) is None
    rnd.begin()
    assert rnd.begin() == ()  # a round with no replies means nothing in range


# --- the source, end to end ------------------------------------------------------


async def _collect_until(source, predicate, timeout=3.0):
    seen = []

    async def run():
        async for ev in source.events():
            seen.append(ev)
            if predicate(seen):
                return

    await asyncio.wait_for(run(), timeout)
    return seen


def test_live_source_emits_decoded_events():
    fake = FakeSimConnect()

    async def main():
        source = SimConnectSource(FAST, dll_factory=lambda: fake)
        info = await asyncio.wait_for(source.start(), 3)
        fake.push_event("Pause_EX1", data=1)
        fake.push_event("FlightLoaded", filename="flights\\test.flt")
        fake.push_exception()  # logged, not fatal
        types_needed = {ConnectionStatus, OwnshipState, AircraftIdentity, TrafficSnapshot, SimLifecycle}
        seen = await _collect_until(
            source, lambda s: types_needed <= {type(e) for e in s} and sum(isinstance(e, SimLifecycle) for e in s) >= 2
        )
        await source.stop()
        return info, seen

    info, seen = asyncio.run(main())
    assert (info.source_kind, info.sim_product, info.sim_version) == ("live", "MSFS 2024", "12.1.0.0")
    assert "PLANE LATITUDE" in fake.definitions[1] and "Pause_EX1" in fake.system_events

    own = next(e for e in seen if isinstance(e, OwnshipState))
    assert own.squawk == "1200" and own.com1_mhz == 118.3
    assert next(e for e in seen if isinstance(e, AircraftIdentity)).atc_id == "N172LT"
    snapshot = next(e for e in seen if isinstance(e, TrafficSnapshot) and e.targets)
    assert [t.atc_id for t in snapshot.targets] == ["N12345"]  # own aircraft filtered out
    assert all(t.object_id != USER_OBJECT_ID for t in snapshot.targets)
    lifecycle = [(e.kind, e.detail) for e in seen if isinstance(e, SimLifecycle)]
    assert ("paused", "full") in lifecycle and ("flight_loaded", "flights\\test.flt") in lifecycle
    ts = [e.t for e in seen]
    assert ts == sorted(ts)


@pytest.mark.parametrize("refused, changed", [
    ({"SIM ON GROUND"}, {"on_ground": False}),
    ({"TRANSPONDER CODE:1"}, {"squawk": "0000"}),
    ({"TRANSPONDER STATE:1"}, {}),  # not known: on, with altitude, never "transponder off"
    ({"TRANSPONDER IDENT:1"}, {}),
    ({"TRANSPONDER STATE:1", "COM ACTIVE FREQ TYPE:1", "LOCAL TIME"}, {"com1_type": "", "local_s": None}),
])
def test_a_variable_the_sim_refuses_is_left_out_and_the_rest_read_right(refused, changed, caplog):
    def ownship(refuses):
        fake = FakeSimConnect()
        fake.refuses = refuses

        async def main():
            source = SimConnectSource(FAST, dll_factory=lambda: fake)
            await asyncio.wait_for(source.start(), 3)
            seen = await _collect_until(source, lambda s: any(isinstance(e, OwnshipState) for e in s))
            await source.stop()
            return next(e for e in seen if isinstance(e, OwnshipState))

        return asyncio.run(main())

    want = msgspec.structs.replace(ownship(set()), t=0.0, **changed)
    with caplog.at_level("WARNING"):
        got = msgspec.structs.replace(ownship(refused), t=0.0)
    assert got == want and got.com1_mhz == 118.3
    assert all(f"the sim refused {name}" in caplog.text for name in refused)


def test_live_source_waits_for_sim_then_reconnects_after_quit():
    fake = FakeSimConnect(failed_opens=2)

    async def main():
        source = SimConnectSource(FAST, dll_factory=lambda: fake)
        await asyncio.wait_for(source.start(), 3)
        fake.push_quit()
        seen = await _collect_until(
            source, lambda s: sum(isinstance(e, ConnectionStatus) and e.connected for e in s) >= 2
        )
        await source.stop()
        return seen

    seen = asyncio.run(main())
    statuses = [(e.connected, e.detail) for e in seen if isinstance(e, ConnectionStatus)]
    assert statuses[0][0] is False and "waiting for simulator" in statuses[0][1]  # reported once, not per retry
    assert [c for c, _ in statuses] == [False, True, False, True]
    assert fake.opens == 4 and fake.closes == 2  # the quit session, then stop()


def test_live_source_passes_contract():
    source = SimConnectSource(FAST, dll_factory=FakeSimConnect)
    asyncio.run(check_source_contract(source, min_events=20, max_events=20))


def test_msfs_2020_connects_as_itself(caplog):
    caplog.set_level("INFO")
    async def main():
        source = SimConnectSource(FAST, dll_factory=lambda: FakeSimConnect(sim_major=11))
        info = await asyncio.wait_for(source.start(), 3)
        await source.stop()
        return info

    assert asyncio.run(main()).sim_product == "MSFS 2020"
    assert "Connected to MSFS 2020" in caplog.text and "targets" not in caplog.text


def test_start_raises_when_dll_cannot_load():
    def broken():
        raise SourceUnavailable("no dll")

    async def main():
        await SimConnectSource(FAST, dll_factory=broken).start()

    with pytest.raises(SourceUnavailable, match="no dll"):
        asyncio.run(main())


def test_connect_timeout():
    async def main():
        await SimConnectSource(
            LiveConfig(connect_timeout_s=0.2, retry_max_s=0.05), dll_factory=lambda: FakeSimConnect(failed_opens=10**6)
        ).start()

    with pytest.raises(TimeoutError):
        asyncio.run(main())


@pytest.mark.skipif(sys.platform == "win32", reason="checks the non-Windows message")
def test_find_dll_explains_windows_only():
    with pytest.raises(SourceUnavailable, match="only runs on Windows"):
        find_dll()


def test_unhandled_message_types_are_ignored():
    from localtc.sim_bridge.protocol import RecvEvent, build_message

    from localtc.sim_bridge.protocol import FrameInfo, RecvEventFrame

    assert parse_message(build_message(RecvEvent(), RecvId.EVENT_FRAME)) is None  # too short to hold a frame rate
    assert parse_message(build_message(RecvEventFrame(fFrameRate=30.0), RecvId.EVENT_FRAME)) == FrameInfo(fps=30.0)
    assert isinstance(parse_message(build_message(RecvEvent(uEventID=3, dwData=0), RecvId.EVENT)), EventInfo)
    from localtc.sim_bridge.protocol import RecvException

    exc = parse_message(build_message(RecvException(dwException=7), RecvId.EXCEPTION))
    assert isinstance(exc, ExceptionInfo) and exc.name == "NAME_UNRECOGNIZED"


def test_fms_text_serializers_and_msfs_pln_readback_round_trip():
    from localtc.atc_core.fms_plan import FmsRoute, parse_pln, to_fms, to_pln, xplane_fpln_packet
    from localtc.sim_api.flight_plan import FlightPlanFix

    route = FmsRoute(fixes=(
        FlightPlanFix(ident="KSEA", lat=47.449, lon=-122.309),
        FlightPlanFix(ident="PPOS", lat=47.6, lon=-122.1),
        FlightPlanFix(ident="MID", lat=47.8, lon=-122.0),
        FlightPlanFix(ident="KPDX", lat=45.588, lon=-122.597),
    ), origin="KSEA", destination="KPDX", cruise_ft=7000, sid="MONTN2", sid_runway="16L",
        star="HAWKZ5", star_runway="34R")
    fms = to_fms(route)
    assert fms.startswith("I\n1100 Version\nCYCLE ") and "ADEP KSEA" in fms and "ADES KPDX" in fms
    assert "11 MID DRCT" in fms and "SID MONTN2" in fms and "STAR HAWKZ5" in fms
    packet = xplane_fpln_packet(fms)
    assert packet.startswith(b"FPLN\x00") and len(packet) >= 1400

    parsed = parse_pln(to_pln(route))
    assert parsed is not None
    assert parsed.origin == "KSEA" and parsed.destination == "KPDX" and parsed.cruise_ft == 7000
    assert [f.ident for f in parsed.fixes] == ["KSEA", "PPOS", "MID", "KPDX"]
    assert parsed.sid == "MONTN2" and parsed.sid_runway == "16L"
    assert parsed.star == "HAWKZ5" and parsed.star_runway == "34R"
    assert abs(parsed.fixes[1].lat - 47.6) < 0.001


def test_parse_simconnect_system_state():
    import ctypes
    from localtc.sim_bridge.protocol import RecvSystemState, SystemStateInfo, build_message

    state = RecvSystemState(dwRequestID=0x464C4E, szString=b"C:\\sim\\plan.pln")
    msg = parse_message(build_message(state, RecvId.SYSTEM_STATE))
    assert isinstance(msg, SystemStateInfo)
    assert msg.request_id == 0x464C4E and msg.text == "C:\\sim\\plan.pln"


def test_msfs_flight_plan_reply_reads_the_pln_file(tmp_path):
    from localtc.atc_core.fms_plan import FmsRoute, to_pln
    from localtc.sim_api import FlightPlanData
    from localtc.sim_api.flight_plan import FlightPlanFix
    from localtc.sim_bridge.protocol import SystemStateInfo

    path = tmp_path / "active.pln"
    route = FmsRoute(fixes=(FlightPlanFix(ident="KSEA", lat=47.449, lon=-122.309),
                            FlightPlanFix(ident="KPDX", lat=45.588, lon=-122.597)),
                     origin="KSEA", destination="KPDX", cruise_ft=7000)
    path.write_text(to_pln(route), encoding="utf-8")
    source = object.__new__(SimConnectSource)
    source._pln_uploaded = str(path)
    events = []
    source._emit = events.append
    source._on_flight_plan_reply(SystemStateInfo(request_id=0x464C4E, integer=0, float_value=0.0, text=str(path)), 3.0)
    assert len(events) == 1 and isinstance(events[0], FlightPlanData)
    assert events[0].own is True and events[0].origin == "KSEA" and events[0].destination == "KPDX"


def test_xplane_optional_fmc_readback_collates_datarefs():
    from localtc.sim_bridge.xplane.source import XPlaneSource

    source = object.__new__(XPlaneSource)
    source._fms_requested_at = 1.0
    source._fms_values = {
        "fmc2dref/entries": 2,
        "fmc2dref/waypoint0": [47.449, -122.309], "fmc2dref/waypoint0name": "KSEA",
        "fmc2dref/waypoint1": [45.588, -122.597], "fmc2dref/waypoint1name": "KPDX",
    }
    events = []
    source._emit = events.append
    source._emit_fms_plan_if_ready(4.0)
    assert len(events) == 1
    assert events[0].origin == "KSEA" and events[0].destination == "KPDX"
    assert [f.ident for f in events[0].fixes] == ["KSEA", "KPDX"]



def test_msfs_live_route_module_answer_becomes_flight_plan_data():
    import struct

    from helpers.sim_fakes import FakeSimConnect, data_message
    from localtc.sim_api import FlightPlanData, RequestFlightPlan
    from localtc.sim_bridge.protocol import RecvId
    from localtc.sim_bridge.simconnect_source import REQ_ROUTE

    class RouteFake(FakeSimConnect):
        def __init__(self):
            super().__init__()
            self.client_data = []

        def map_client_data_name(self, handle, name, area_id):
            pass

        def add_to_client_data_definition(self, handle, define_id, size):
            pass

        def request_client_data(self, handle, area_id, request_id, define_id, period, flags=0):
            pass

        def set_client_data(self, handle, area_id, define_id, data):
            self.client_data.append(data)
            text = (
                "MROUTE1|OK|2|2|0\n"
                "H|A|KSEA|A|KPDX|16L|MONTN2||34R|HAWKZ5||||1|9000|0\n"
                "L|0|A|K6|KSEA|KSEA||0|0|47.44890000|-122.30930000| | || |0.000|0.000\n"
                "L|0|A|K7|KPDX|KPDX||0|0|45.58870000|-122.59750000| | || |0.000|0.000\n"
            )
            packet = struct.pack("<I", 1) + text.encode().ljust(8188, b"\0")
            self.push(data_message(RecvId.CLIENT_DATA, REQ_ROUTE, 0, 0, 1, packet))

    fake = RouteFake()

    async def main():
        source = SimConnectSource(FAST, dll_factory=lambda: fake)
        await asyncio.wait_for(source.start(), 3)
        await source.send(RequestFlightPlan())
        seen = await _collect_until(source, lambda rows: any(isinstance(e, FlightPlanData) and e.origin == "KSEA" for e in rows))
        await source.stop()
        return seen

    seen = asyncio.run(main())
    plan = next(e for e in seen if isinstance(e, FlightPlanData) and e.origin == "KSEA")
    assert plan.source == "msfs-efb" and plan.destination == "KPDX" and plan.sid == "MONTN2"
    assert [fix.ident for fix in plan.fixes] == ["KSEA", "KPDX"] and plan.cruise_ft == 9000
    assert fake.client_data and fake.client_data[0][4:9] == b"ROUTE"

def test_msfs_live_route_bridge_packet_parse():
    import struct

    from localtc.sim_bridge.msfs_route_bridge import parse_packet, route_fixes

    text = (
        "MROUTE1|OK|3|3|0\n"
        "H|A|KSEA|A|KPDX|16L|MONTN2||34R|HAWKZ5||ILS 34R||2|210|0\n"
        "L|0|A|K6|KSEA|KSEA||0|0|47.44890000|-122.30930000| | || |0.000|0.000\n"
        "L|0|W|K6||MID|BVT|2|210|46.00000000|-122.00000000| | || |0.000|0.000\n"
        "L|0|A|K7|KPDX|KPDX||0|0|45.58870000|-122.59750000| | || |0.000|0.000\n"
    )
    packet = struct.pack("<I", 7) + text.encode() + b"\0" * 100
    plan = parse_packet(packet)
    assert plan is not None and plan.origin == "KSEA" and plan.destination == "KPDX"
    assert plan.cruise_ft == 21000 and plan.sid == "MONTN2" and plan.star == "HAWKZ5"
    assert [(f.ident, f.via) for f in route_fixes(plan)] == [("KSEA", ""), ("MID", "BVT"), ("KPDX", "")]

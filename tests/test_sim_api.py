import msgspec
import pytest

from localtc.sim_api import (
    BUS_EVENT_TYPES,
    AtcTransmission,
    OwnshipState,
    PttReleased,
    SessionClock,
    StreamClock,
    TrafficSnapshot,
    TrafficTarget,
    decode_event,
    encode_event,
    event_type,
)
from localtc.sim_api.units import (
    bcd16_to_mhz,
    bco16_to_squawk,
    round_mhz,
    squawk_to_bco16,
    xpdr_mode_name,
)


@pytest.mark.parametrize(
    ("raw", "squawk"),
    [(0x1200, "1200"), (0x7000, "7000"), (0x7700, "7700"), (0x0000, "0000"), (0x4567, "4567")],
)
def test_bco16_decode(raw, squawk):
    assert bco16_to_squawk(raw) == squawk
    assert squawk_to_bco16(squawk) == raw


def test_bco16_falls_back_to_decimal_digits():
    assert bco16_to_squawk(1200) == "1200"
    assert bco16_to_squawk(7000) == "7000"


def test_squawk_validation():
    with pytest.raises(ValueError):
        squawk_to_bco16("1280")


def test_bcd16_and_rounding():
    assert bcd16_to_mhz(0x2345) == pytest.approx(123.45)
    assert round_mhz(118.30000305) == 118.3
    assert round_mhz(124.67500001) == 124.675
    assert round_mhz(1.9035983736248543e+185) == round_mhz(5e-324) == round_mhz(float("nan")) == 0.0  # misread: no frequency


def test_xpdr_mode_names():
    assert [xpdr_mode_name(i) for i in range(6)] == ["off", "standby", "test", "on", "alt", "ground"]
    assert xpdr_mode_name(99) == "off"


# Tags are the recording format: changing one breaks existing recordings.
def test_event_tags_are_stable():
    assert sorted(t.__struct_config__.tag for t in BUS_EVENT_TYPES) == [
        "ai_ground", "ai_object_assigned", "ai_parked_by_sim", "aircraft_identity", "aircraft_input_events", "aircraft_systems", "aircraft_vars", "airport_data", "approaches_data", "arrival_data", "atc_alert", "atc_decision", "atc_operations", "atc_thinking",
        "atc_transmission", "atis_broadcast", "atis_report", "autonomous_status", "cabin_incident", "cabin_sound", "cabin_speech", "checklist_state", "connection_status", "copilot_event", "crew_action", "crew_speech", "departures_data", "flight_arrived", "flight_plan_data", "ground_status",
        "intercom_heard", "intercom_pressed", "intercom_released", "llm_exchange", "local_traffic_flights", "model_list", "navaid_data", "nearby_airports", "notices_report",
        "online_atc", "ops_snapshot",
        "ownship_state", "phase_changed", "pilot_reports", "ptt_pressed", "ptt_released", "radio_chatter", "radio_tuned", "ramp_speech", "readback_evaluated",
        "sim_frame_rate", "sim_lifecycle", "terrain_grid", "traffic_control_status", "traffic_details", "traffic_identity", "traffic_snapshot", "transcript", "turnaround_state", "weather_report",
    ]


def _ownship(**overrides):
    fields = dict(
        t=1.25, lat=47.9, lon=-122.28, alt_msl_ft=606.0, alt_indicated_ft=626.0, alt_agl_ft=0.0,
        altimeter_inhg=30.12, hdg_mag=324.0, hdg_true=340.0, ias_kt=0.0, gs_kt=0.0, vs_fpm=0.0,
        on_ground=True, squawk="1200", xpdr_mode="alt", com1_mhz=118.3, com2_mhz=121.5,
    )
    return OwnshipState(**(fields | overrides))


def test_round_trip_all_kinds():
    events = [
        _ownship(),
        TrafficSnapshot(t=2.0, targets=(TrafficTarget(object_id=5, lat=1.0, lon=2.0, alt_ft=3.0,
                                                      hdg_true=4.0, gs_kt=5.0, on_ground=False),)),
        PttReleased(t=3.0, audio_ref="audio/0001.wav"),
        AtcTransmission(t=4.0, station="Paine Tower", frequency_mhz=120.2, text="cleared for takeoff"),
    ]
    for ev in events:
        data = encode_event(ev)
        assert msgspec.json.decode(data)["type"] == event_type(ev)
        assert decode_event(data) == ev


def test_decode_rejects_unknown_type():
    with pytest.raises(msgspec.ValidationError):
        decode_event(b'{"type":"from_the_future","t":1.0}')


def test_clocks():
    now = [100.0]
    clock = SessionClock(lambda: now[0])
    now[0] = 102.5
    assert clock.now() == 2.5
    clock.reset()
    assert clock.now() == 0.0

    stream = StreamClock()
    stream.advance(5.0)
    stream.advance(3.0)
    assert stream.now() == 5.0


def test_msfs_navaid_facility_payload_decode():
    import struct

    from localtc.sim_bridge.navaids import NavaidAssembler
    from localtc.sim_bridge.protocol import FacilityData

    payload = struct.pack("<ddIiff", 47.1, -122.2, 110300000, 6, 269.5, 3.0)
    assembler = NavaidAssembler("ITST", "K1", "vor", "06L")
    assembler.add(FacilityData(request_id=1, unique_id=0, parent_id=0, type=0, item_index=0, list_size=1, payload=payload, payload_bool8=payload, item_index_bool8=0, list_size_bool8=1))
    nav = assembler.build(5.0)
    assert nav.kind == "ils"
    assert nav.freq_mhz == 110.3
    assert nav.localizer_true == 269.5
    assert nav.glide_slope_deg == 3.0
    assert nav.runway == "06L"


def test_msfs_approach_leg_constraint_payload_decode():
    import struct

    from localtc.sim_bridge.approaches import ApproachAssembler, LEG
    from localtc.sim_bridge.protocol import FacilityData

    payload = struct.pack(
        LEG.format, 18, b"FAF\0\0\0\0\0", 47.02, -122.10, 0, 0, 1, 0, 269.5, 0.0, 2, 2000.0, 0.0, 170.0, 3.0,
        b"CTR\0\0\0\0\0", b"K1\0\0\0\0\0\0", 87, 47.01, -122.11, 0.0, 0, 0, 1, 0)
    assembler = ApproachAssembler("KTEST")
    msg = FacilityData(request_id=1, unique_id=10, parent_id=2, type=8, item_index=0, list_size=1,
                       payload=payload, payload_bool8=payload, item_index_bool8=0, list_size_bool8=1)
    assembler.nodes[2] = type("Node", (), {"kind": "approach", "parent": 1, "approach": ("ils", "06L", "Z"), "order": 0})()
    assembler.add(msg)
    missed_msg = FacilityData(request_id=1, unique_id=11, parent_id=2, type=9, item_index=0, list_size=1,
                              payload=payload, payload_bool8=payload, item_index_bool8=0, list_size_bool8=1)
    assembler.add(missed_msg)
    data = assembler.build(1.0)
    fix = data.approaches[0].final[0]
    assert data.approaches[0].missed and data.approaches[0].missed[0].ident == "FAF"
    assert fix.ident == "FAF"
    assert fix.leg_type == 18
    assert fix.altitude == "at_or_above"
    assert fix.alt1_ft == 6562
    assert fix.speed_kt == 170
    assert fix.vertical_angle_deg == 3.0
    assert fix.arc_center_lat == 47.01 and fix.arc_center_lon == -122.11


def test_msfs_control_surface_signs_are_the_checklist_convention():
    from localtc.sim_bridge.definitions import _extra

    decoded = _extra({"vs0_kt": 0, "vs1_kt": 0, "takeoff_kt": 0, "vmo_kt": 0, "stall_warning": 0,
                      "overspeed_warning": 0, "aoa_rad": 0, "stall_aoa_rad": 0, "loc_received": 0,
                      "gs_received": 0, "loc_deviation": 0, "gs_deviation": 0,
                      "left_aileron_surface_rad": -0.1, "right_aileron_surface_rad": 0.1,
                      "elevator_surface_rad": 0.2, "rudder_surface_rad": -0.3})
    assert decoded["surface_left_aileron_deg"] == 5.7
    assert decoded["surface_right_aileron_deg"] == -5.7
    assert decoded["surface_elevator_deg"] == -11.5
    assert decoded["surface_rudder_deg"] == -17.2


def test_msfs_fuel_selector_codes_are_normalized():
    from localtc.sim_bridge.definitions import _msfs_fuel_selector

    assert _msfs_fuel_selector(2) == "left"
    assert _msfs_fuel_selector(20) == "right_main"
    assert _msfs_fuel_selector(99) == "unknown"

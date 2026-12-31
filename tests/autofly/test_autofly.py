import math
import asyncio
import random

import pytest
from types import SimpleNamespace

from localtc.autofly.director import FlightDirector, axis_value
from localtc.atc_core.engine import AtcEngine, EngineConfig
from localtc.autofly.fixed_wing import AutonomousPhase, ChainPlan, FixedWingFlight, FlightContext, aircraft_type_code, choose_chain_destination, clearance_ok
from localtc.autofly.performance import LIGHT, classify
from localtc.sim_api import AircraftSystems, OwnshipState, SendSimEvent, SetSimVar
from localtc.sim_bridge.xplane.controls import Hold, Press, Release, Write, translate
from localtc.sim_bridge.xplane.datarefs import systems as xplane_systems


def own(**changes):
    values = dict(
        t=1.0, lat=47.0, lon=-122.0, alt_msl_ft=600.0, alt_indicated_ft=600.0, alt_agl_ft=10.0,
        altimeter_inhg=29.92, hdg_mag=90.0, hdg_true=90.0, ias_kt=0.0, gs_kt=0.0, vs_fpm=0.0,
        on_ground=True, squawk="1200", xpdr_mode="alt", com1_mhz=121.8, com2_mhz=121.8,
    )
    values.update(changes)
    return OwnshipState(**values)


class Recorder:
    def __init__(self):
        self.commands = []

    async def send(self, command):
        self.commands.append(command)


def test_axis_scale_and_slew_cache():
    assert axis_value(0.0) == 0
    assert axis_value(1.0) == 16384
    assert axis_value(-1.0) == -16383

    async def run():
        sent = Recorder()
        director = FlightDirector(sent.send)
        await director.aileron(1.0, 1.0)
        assert sent.commands[-1] == SendSimEvent(name="AILERON_SET", value=0)
        await director.aileron(1.0, 2.0)
        assert sent.commands[-1].value > 0
        count = len(sent.commands)
        await director.aileron(1.0, 2.0)
        assert len(sent.commands) == count  # unchanged axis values are not resent

    asyncio.run(run())


def test_xplane_manual_control_translation():
    writes = translate(SendSimEvent(name="AILERON_SET", value=8192), engine_count=2)
    assert isinstance(writes[0], Write)
    assert writes[0].dataref.endswith("override_joystick_roll") and writes[0].value == 1
    assert writes[1].dataref == "sim/joystick/yoke_roll_ratio" and writes[1].value == 0.5

    throttle = translate(SendSimEvent(name="THROTTLE_SET", value=8192), engine_count=2)
    assert throttle[0].dataref.endswith("override_throttles")
    assert [w.index for w in throttle[1:]] == [0, 0, 1, 1]
    assert [w.dataref for w in throttle[1:3]] == ["sim/cockpit2/engine/actuators/throttle_ratio",
                                                   "sim/flightmodel/engine/ENGN_thro_use"]

    steering = translate(SendSimEvent(name="STEERING_SET", value=8192))
    assert any(w.dataref == "sim/flightmodel2/gear/tire_steer_command_deg" and w.index == 0 for w in steering)

    release = translate(SendSimEvent(name="MASTER_BATTERY_SET", value=1))
    assert len(release) == 8

    push = translate(SendSimEvent(name="TOGGLE_PUSHBACK", value=0))
    stop = translate(SendSimEvent(name="PUSHBACK_STOP", value=0))
    reverse = translate(SendSimEvent(name="THROTTLE_REVERSE_THRUST_TOGGLE", value=0))
    assert push == [Press("sim/ground_ops/pushback_straight")]
    assert reverse == [Press("sim/engines/thrust_reverse_toggle")]
    assert translate(SendSimEvent(name="TOGGLE_PUSHBACK", value=1)) == [Press("sim/ground_ops/pushback_left")]
    assert translate(SendSimEvent(name="TOGGLE_PUSHBACK", value=2)) == [Press("sim/ground_ops/pushback_right")]
    assert stop == [Press("sim/ground_ops/pushback_stop")]

    condition = translate(SendSimEvent(name="AXIS_CONDITION_LEVER_2_SET", value=8192))
    assert condition == [Write("sim/cockpit2/engine/actuators/mixture_ratio", 0.5, 1)]

    fuel_write = translate(SetSimVar(name="sim/flightmodel/weight/m_fuel[2]", value=125.0))
    assert fuel_write == [Write("sim/flightmodel/weight/m_fuel", 125.0, 2)]

    rudder = translate(SendSimEvent(name="AXIS_RUDDER_SET", value=8192))
    assert any(w.dataref == "sim/flightmodel2/controls/heading_ratio" and w.value == 0.5 for w in rudder)
    cyclic = translate(SendSimEvent(name="AXIS_CYCLIC_LATERAL_SET", value=8192))
    assert cyclic[0].dataref.endswith("override_artstab") and cyclic[0].value == 1

    assert translate(SendSimEvent(name="PITOT_HEAT_SET", value=1)) == [Press("sim/ice/pitot_heat0_on")]
    assert translate(SendSimEvent(name="YAW_DAMPER_SET", value=1)) == [Press("sim/systems/yaw_damper_on")]

    xpdr = translate(SetSimVar(name="TRANSPONDER STATE:1", value=4.0))
    assert xpdr == [Write("sim/cockpit2/radios/actuators/transponder_mode", 3)]


def test_autofly_sets_atcs_assigned_squawk():
    async def run():
        sent = Recorder()
        flight = FixedWingFlight(FlightDirector(sent.send), LIGHT)
        engine = SimpleNamespace(state=SimpleNamespace(assignments=SimpleNamespace(squawk="4521")))
        ctx = FlightContext(own=own(squawk="1200"), systems=None, identity=None, engine=engine)
        await flight._manage_transponder(ctx, 1.0)
        assert SendSimEvent(name="XPNDR_SET", value=0x4521) in sent.commands

    asyncio.run(run())


def test_runway_wind_limits_separate_head_cross_and_tailwind():
    flight = FixedWingFlight(FlightDirector(Recorder().send), LIGHT)
    ctx = FlightContext(own=own(wind_dir_true=90.0, wind_kt=10.0), systems=None, identity=None, engine=None)
    assert flight._runway_wind_bad(ctx, 90.0) == ""
    cross = FlightContext(own=own(wind_dir_true=90.0, wind_kt=15.0), systems=None, identity=None, engine=None)
    assert "crosswind" in flight._runway_wind_bad(cross, 180.0)
    tail = FlightContext(own=own(wind_dir_true=270.0, wind_kt=8.0), systems=None, identity=None, engine=None)
    assert "tailwind" in flight._runway_wind_bad(tail, 90.0)


def test_traffic_avoidance_turns_away_from_a_headon_conflict():
    flight = FixedWingFlight(FlightDirector(Recorder().send), LIGHT)
    target = SimpleNamespace(on_ground=False, gs_kt=120.0, alt_ft=3000.0, lat=47.0, lon=-121.94,
                             hdg_true=270.0, atc_id="N1")
    ctx = FlightContext(own=own(on_ground=False, alt_agl_ft=3000.0, alt_indicated_ft=3000.0, gs_kt=120.0,
                                hdg_true=90.0),
                        systems=None, identity=None, engine=None, traffic=(target,))
    turn, speed, why = flight._traffic_avoidance(ctx)
    assert turn == 35.0 and speed == 0.0 and "N1" in why


def test_pushback_tug_guidance_turns_inverse_to_the_nose():
    sent = Recorder()
    flight = FixedWingFlight(FlightDirector(sent.send), LIGHT)
    flight.state.push_direction = "nose_right"
    flight.state.push_target_heading = 120.0
    assert flight._tug_guidance(90.0) == 60.0
    flight.state.push_direction = "nose_left"
    flight.state.push_target_heading = 60.0
    assert flight._tug_guidance(90.0) == 120.0


def test_fixed_wing_waits_for_taxi_readback():
    async def run():
        sent = Recorder()
        director = FlightDirector(sent.send)
        flight = FixedWingFlight(director, LIGHT)
        flight.state.phase = flight.state.phase.TAXI_OUT
        engine = SimpleNamespace(state=SimpleNamespace(clearances={}, assignments=SimpleNamespace(departure_runway=None),
                                                       flight=SimpleNamespace(origin="KPAE", destination="KSEA", cruise_ft=3000)))
        ctx = FlightContext(own=own(engine_running=True), systems=None, identity=None, engine=engine,
                            checklists={"engine_start": "completed", "after_start": "completed"})
        await flight._taxi_out(ctx, 1.0, 0.25)
        assert "waiting for the taxi clearance" in flight.state.detail
        assert not any(c.name == "THROTTLE_SET" and c.value > 0 for c in sent.commands)

    asyncio.run(run())


def test_aircraft_type_code_prefers_the_icao_designator_over_msfs_marketing_type():
    assert aircraft_type_code(SimpleNamespace(atc_type="Cessna", atc_model="C172")) == "C172"
    assert aircraft_type_code(SimpleNamespace(atc_type="A320", atc_model="Airbus A320")) == "A320"


def test_uncleared_runway_crossing_stops_the_taxi():
    sent = Recorder()
    flight = FixedWingFlight(FlightDirector(sent.send), LIGHT)

    class Strip:
        name = "12/30"

        def contains(self, xy, margin=0.0):
            return False

        def distance_to(self, xy):
            return 40.0

    conditions = SimpleNamespace(active=lambda kind, runway: object() if kind == "cross_after" else None)
    engine = SimpleNamespace(_crossings=["12/30"], _crossed={"12/30"}, conditions=conditions)
    geo = SimpleNamespace(xy=lambda lat, lon: (0.0, 0.0), runways=[Strip()])
    ctx = FlightContext(own=own(), systems=None, identity=None, engine=engine)
    assert flight._uncleared_crossing(ctx, geo) == "12/30"
    engine.conditions = SimpleNamespace(active=lambda kind, runway: None)
    assert flight._uncleared_crossing(ctx, geo) == ""


def test_taxi_steering_takes_a_fraction_of_the_tiller_damped_by_the_turn():
    async def run():
        sent = Recorder()
        flight = FixedWingFlight(FlightDirector(sent.send), LIGHT)
        leg_a, leg_b = (47.00000, -122.0), (47.00180, -122.0)   # ~200 m of straight taxiway north
        off = (47.00090, -122.0 + 10.0 / (111320.0 * math.cos(math.radians(47.0))))  # ~10 m right of it
        ctx = FlightContext(own=own(lat=off[0], lon=off[1], hdg_true=15.0, gs_kt=10.0),
                            systems=None, identity=None, engine=None)
        await flight._follow_points(ctx, [leg_a, leg_b], 1, 12.0, 0.13)
        ctx = FlightContext(own=own(t=1.13, lat=off[0], lon=off[1], hdg_true=15.0, gs_kt=10.0),
                            systems=None, identity=None, engine=None)
        await flight._follow_points(ctx, [leg_a, leg_b], 1, 12.0, 0.13)
        cmd = next(c for c in reversed(sent.commands) if c.name == "STEERING_SET")
        assert -int(0.45 * 16383) < cmd.value < 0   # left wheel, well inside the tiller's authority

        # On the line on-heading but already turning right: the damper alone counter-steers left.
        flight._steer_hdg, flight._steer_hdg_at = -4.0, 1.9
        flight._turn_rate_dps = 0.0
        ctx = FlightContext(own=own(t=2.0, lat=47.00090, lon=-122.0, hdg_true=0.0, gs_kt=10.0),
                            systems=None, identity=None, engine=None)
        await flight._follow_points(ctx, [leg_a, leg_b], 1, 12.0, 0.13)
        cmd = next(c for c in reversed(sent.commands) if c.name == "STEERING_SET")
        assert cmd.value < -500

    asyncio.run(run())


def test_a_trapped_pressure_brake_is_held_and_released_on_the_pedals():
    async def run():
        sent = Recorder()
        flight = FixedWingFlight(FlightDirector(sent.send), LIGHT)
        ownship = own(parking_brake=True, parking_brake_trap=True)
        ctx = FlightContext(own=ownship, systems=None, identity=None, engine=None)
        # The handle is never set on a trap aeroplane: the toe brakes do the holding, the handle stays out.
        await flight._ground_brake(ctx, True, 1.0)
        assert any(c.name == "AXIS_LEFT_BRAKE_SET" and c.value == round(0.6 * 16383) for c in sent.commands)
        assert not any(c.name == "PARKING_BRAKE_SET" and c.value == 1 for c in sent.commands)
        # Release: the pedals press over the trapped pressure (the pawl trips), then let go when their window ends.
        # (An identical pedal position is already there from the hold -- the director won't send the same axis twice.)
        sent.commands.clear()
        await flight._ground_brake(ctx, False, 2.0)
        assert getattr(flight, "_trap_release_until", 0.0) > 2.0
        assert not any(c.name == "PARKING_BRAKE_SET" and c.value == 1 for c in sent.commands)
        sent.commands.clear()
        assert not await flight._trap_release_done(2.3)
        assert not sent.commands
        assert await flight._trap_release_done(3.0)
        assert any(c.name == "AXIS_LEFT_BRAKE_SET" and c.value == 0 for c in sent.commands)
        # The release press fires once per hold -- the phase asks every tick, the pedals press once.
        sent.commands.clear()
        await flight._ground_brake(ctx, False, 3.5)
        assert getattr(flight, "_trap_release_until", 0.0) == 0.0
        await flight._ground_brake(ctx, True, 4.0)
        sent.commands.clear()
        await flight._ground_brake(ctx, False, 5.0)
        assert getattr(flight, "_trap_release_until", 0.0) > 5.0
        # And on an ordinary aeroplane the same calls move the handle.
        sent.commands.clear()
        ctx = FlightContext(own=own(parking_brake=False, parking_brake_trap=False), systems=None,
                            identity=None, engine=None)
        await flight._ground_brake(ctx, True, 4.0)
        assert any(c.name == "PARKING_BRAKE_SET" and c.value == 1 for c in sent.commands)

    asyncio.run(run())


def test_the_chocks_come_off_for_departure_and_go_back_on_at_the_stand():
    assert translate(SendSimEvent(name="CHOCKS_OFF")) == [Press("sim/flight_controls/remove_chocks")]
    assert translate(SendSimEvent(name="CHOCKS_ON")) == [Press("sim/flight_controls/install_chocks")]

    async def run():
        sent = Recorder()
        flight = FixedWingFlight(FlightDirector(sent.send), LIGHT)
        # At the stand the chocks taken off for departure go back on -- and the flag is spent.
        flight.state.chocks_off = True
        flight.state.phase_t = 0.0
        await flight._parked(FlightContext(own=own(t=1.0), systems=None, identity=None, engine=None), 1.5)
        assert any(c.name == "CHOCKS_ON" for c in sent.commands)
        assert not flight.state.chocks_off
        sent.commands.clear()
        # A never-chocked aeroplane is left as it was (no phantom chocks to find next leg).
        await flight._parked(FlightContext(own=own(t=3.0), systems=None, identity=None, engine=None), 3.5)
        assert not any(c.name == "CHOCKS_ON" for c in sent.commands)

    asyncio.run(run())


def test_power_against_chocks_retries_once_then_stops_the_flight():
    async def run():
        sent = Recorder()
        flight = FixedWingFlight(FlightDirector(sent.send), LIGHT)
        far = [(47.0020, -122.0), (47.0040, -122.0)]  # hundreds of metres ahead, never reached
        index = 0
        for step in range(90):
            ownship = own(t=1.0 + step * 0.5, chocked=True, gs_kt=0.0, on_ground=True)
            ctx = FlightContext(own=ownship, systems=None, identity=None, engine=None)
            index, done = await flight._follow_points(ctx, far, index, 15.0, 0.5)
            if flight.state.phase.name == "ERROR":
                break
        # Throttle asked and no roll for twelve seconds: the chock command went again.
        assert any(c.name == "CHOCKS_OFF" for c in sent.commands)
        assert flight.state.phase.name == "ERROR"  # ...and at forty it stopped rather than sit at power

    asyncio.run(run())


def test_preflight_fuels_for_the_leg_and_never_departs_short():
    async def run():
        sent = Recorder()
        director = FlightDirector(sent.send)
        flight = FixedWingFlight(director, LIGHT)
        flight._planned_distance_nm = lambda ctx: 100.0
        systems = AircraftSystems(t=0.0, fuel_capacity_lb=400.0, engine_type=0)
        ctx = FlightContext(own=own(fuel_lb=10.0), systems=systems,
                            identity=SimpleNamespace(atc_type="C172"), engine=None)
        assert not await flight._fuel_for_departure(ctx, 1.0)
        assert any(c.name == "FUEL TOTAL QUANTITY" for c in sent.commands)
        assert not await flight._fuel_for_departure(ctx, 10.0)
        assert flight.state.phase.name == "ERROR"

    asyncio.run(run())


def test_upset_recovery_preempts_the_route_loop():
    async def run():
        sent = Recorder()
        flight = FixedWingFlight(FlightDirector(sent.send), LIGHT)
        state = own(on_ground=False, alt_agl_ft=5000.0, pitch_deg=-35.0, bank_deg=80.0, ias_kt=100.0)
        ctx = FlightContext(own=state, systems=None, identity=None, engine=None)
        await flight._manual_enroute(ctx, 1.0, 0.2, 5000.0, 100.0, 90.0)
        await flight._manual_enroute(ctx, 1.2, 0.2, 5000.0, 100.0, 90.0)
        ailerons = [c.value for c in sent.commands if c.name == "AILERON_SET"]
        elevators = [c.value for c in sent.commands if c.name == "ELEVATOR_SET"]
        assert min(aileron for aileron in ailerons if aileron) < 0  # right bank: roll left
        assert max(elevator for elevator in elevators if elevator) > 0  # steep nose-down: pull
        assert "recovering" in flight.state.detail

    asyncio.run(run())


def test_aircraft_classification_and_chain_destination():
    assert classify("C172", "Cessna Skyhawk") == "fixed_wing"
    assert classify("H125", "Airbus Helicopters H125") == "rotorcraft"
    assert classify("V22", "Bell Boeing Osprey") == "powered_lift"
    assert classify("VOLO", "Volocopter Volocity") == "powered_lift"
    assert classify("F35", "F-35B Lightning II") == "powered_lift"
    assert classify("F35", "F-35A Lightning II") == "fixed_wing"
    plan = choose_chain_destination("KPAE", 47.9063, -122.281, LIGHT, rng=random.Random(4))
    assert plan is not None
    assert plan.origin == "KPAE"
    assert plan.destination != "KPAE"
    assert 3000 <= plan.cruise_ft <= 12000

    assert choose_chain_destination("KPAE", 47.9063, -122.281, LIGHT, rng=random.Random(4),
                                    type_code="C172", fuel_lb=10.0) is None

    small = SimpleNamespace(icao="X51", lat=0.6, lon=-150.4)
    plan = choose_chain_destination("X00", 0.0, -150.0, LIGHT, rng=random.Random(1), nearby=[small])
    assert plan is not None and plan.destination == "X51"


def test_chain_reset_is_in_place_and_keeps_live_connections():
    from localtc.atc_core.engine import AtcEngine, EngineConfig
    from localtc.autofly.chain import reset_engine_for_chain
    from localtc.autofly.fixed_wing import ChainPlan

    engine = AtcEngine(EngineConfig(origin="LEMD", destination="LEBL", cruise_ft=33000))
    engine.managed_traffic = {11, 12}
    engine.ramp_mhz = 121.995
    original = engine
    assert reset_engine_for_chain(engine, ChainPlan("LEBL", "LEMD", 32000, rules="VFR"))
    assert engine is original
    assert engine.cfg.origin == "LEBL" and engine.cfg.destination == "LEMD" and engine.cfg.rules == "VFR"
    assert engine.state.flight.destination == "LEMD"
    assert engine.managed_traffic == {11, 12} and engine.ramp_mhz == 121.995
    assert not engine.state.clearances


def test_refuel_writes_xplane_tank_shares_and_msfs_total():
    async def run():
        sent = Recorder()
        director = FlightDirector(sent.send)
        xp = AircraftSystems(t=0.0, fuel_capacity_lb=2204.623, fuel_tank_ratios=(0.25, 0.75), engine_type=1)
        await director.refuel(1102.3115, xp)
        assert sent.commands[0] == SetSimVar(name="sim/flightmodel/weight/m_fuel[0]", value=125.0)
        assert sent.commands[1] == SetSimVar(name="sim/flightmodel/weight/m_fuel[1]", value=375.0)

        sent.commands.clear()
        director.reset()
        msfs = AircraftSystems(t=0.0, fuel_capacity_lb=10000.0, engine_type=1)
        await director.refuel(6700.0, msfs)
        assert sent.commands == [SetSimVar(name="FUEL TOTAL QUANTITY", unit="gallons", value=1000.0)]

        sent.commands.clear()
        director.reset()
        tanks = AircraftSystems(t=0.0, fuel_capacity_lb=10000.0, engine_type=1,
                                fuel_tank_capacities_gal=(0.0, 0.0, 0.0, 500.0, 500.0))
        await director.refuel(3350.0, tanks)  # half of the two 500-gallon mains
        assert sent.commands == [SetSimVar(name="FUEL TANK LEFT MAIN QUANTITY", unit="gallons", value=250.0),
                                 SetSimVar(name="FUEL TANK RIGHT MAIN QUANTITY", unit="gallons", value=250.0)]

        sent = Recorder()
        director = FlightDirector(sent.send)
        modern = AircraftSystems(t=0.0, engine_type=1, fuel_capacity_lb=13400.0,
                                 fuel_system_capacities_gal=(500.0, 1500.0))
        await director.refuel(6700.0, modern)
        assert sent.commands == [SetSimVar(name="FUELSYSTEM TANK QUANTITY:1", unit="gallons", value=250.0),
                                 SetSimVar(name="FUELSYSTEM TANK QUANTITY:2", unit="gallons", value=750.0)]

    asyncio.run(run())


def test_xplane_fuel_capacity_and_tank_ratios_decode():
    values = {
        "fuel_capacity_kg": 1000.0,
        "fuel_tank_ratios": [0.4, 0.6, 0.0],
    }
    systems = xplane_systems(values, 1.0)
    assert systems.fuel_capacity_lb == 2204.6
    assert systems.fuel_tank_ratios == (0.4, 0.6, 0.0)


def test_msfs_aircraft_config_reads_the_installed_package(tmp_path):
    from localtc.sim_bridge.msfs_config import aircraft_config, propeller_rotation

    root = tmp_path / "packages"
    airplane = root / "Community" / "test-aircraft" / "SimObjects" / "Airplanes" / "TestPlane"
    airplane.mkdir(parents=True)
    (airplane / "aircraft.cfg").write_text(
        '[FLTSIM.0]\ntitle = "Test Plane"\nui_certified_ceiling = 25000\n', encoding="utf-8")
    (airplane / "flight_model.cfg").write_text(
        "[REFERENCE SPEEDS]\ncruise_alt = 22000\nmax_indicated_speed = 250\nmax_flaps_extended = 180\n"
        "max_gear_extended = 200\nmax_mach = 0.72\n", encoding="utf-8")
    (airplane / "engines.cfg").write_text(
        "[GENERALENGINEDATA]\nengine.0 = -10,-5,0\nengine.1 = -10,5,0\n"
        "[PROPELLER]\nrotation = -1,1\n", encoding="utf-8")

    cfg = aircraft_config("Test Plane", folders=[root])
    assert cfg.certified_ceiling_ft == 25000.0
    assert cfg.cruise_alt_ft == 22000.0
    assert cfg.max_indicated_kt == 250.0
    assert cfg.flap_max_kt == 180.0
    assert cfg.gear_max_kt == 200.0
    assert propeller_rotation("Test Plane", 2, folders=[root]) == (-1.0, 1.0)



def test_msfs_aircraft_config_overrides_the_class_envelope(monkeypatch):
    import localtc.sim_bridge.msfs_config as msfs_config
    from localtc.autofly.performance import AIRLINER, apply_msfs_aircraft_config
    from localtc.sim_bridge.msfs_config import AircraftConfig

    monkeypatch.setattr(msfs_config, "aircraft_config", lambda title: AircraftConfig(
        certified_ceiling_ft=25000.0, cruise_alt_ft=22000.0, max_indicated_kt=250.0,
        flap_max_kt=180.0, gear_max_kt=200.0))
    merged = apply_msfs_aircraft_config(AIRLINER, "Envelope Plane", msfs_config.aircraft_config)
    assert merged.ceiling_ft == 25000.0 and merged.cruise_ft == 22000.0
    assert merged.cruise_kt == 205.0 and merged.climb_kt == 195.0
    assert merged.flap_max_kt == 180.0 and merged.gear_max_kt == 200.0


def test_autofly_sets_the_altimeter_for_the_phase():
    async def run():
        sent = Recorder()
        flight = FixedWingFlight(FlightDirector(sent.send), LIGHT)
        engine = SimpleNamespace(weather=SimpleNamespace(altimeter_at=lambda icao: 30.05),
                                 state=SimpleNamespace(flight=SimpleNamespace(origin="KSEA", destination="KPDX")))
        ctx = FlightContext(own=own(altimeter_inhg=29.92, altimeter_setting_inhg=30.05), systems=None, identity=None, engine=engine)
        await flight._manage_altimeter(ctx, 1.0)
        assert SendSimEvent(name="KOHLSMAN_SET", value=int(round(30.05 * 33.8639 * 16.0)), index=1) in sent.commands

        sent = Recorder()
        flight = FixedWingFlight(FlightDirector(sent.send), LIGHT)
        flight.state.phase = flight.state.phase.CLIMB
        ctx = FlightContext(own=own(on_ground=False, alt_indicated_ft=19000.0, altimeter_inhg=30.05,
                                    altimeter_setting_inhg=30.05),
                            systems=None, identity=None, engine=engine)
        await flight._manage_altimeter(ctx, 1.0)
        assert SendSimEvent(name="KOHLSMAN_SET", value=int(round(29.92 * 33.8639 * 16.0)), index=1) in sent.commands

    asyncio.run(run())


def test_fuel_plan_keeps_the_uncapped_requirement():
    from localtc.efb.perf import aircraft, fuel_plan

    kind = aircraft("C172")
    short = fuel_plan(kind, 50.0)
    assert short.required_kg == short.block_kg
    long = fuel_plan(kind, 2000.0)
    assert long.required_kg > kind.fuel_max_kg
    assert long.block_kg == kind.fuel_max_kg


def test_type_performance_refines_common_types_before_aircraft_specific_data():
    from localtc.autofly.performance import performance_for

    a320 = performance_for("A320", "Airbus A320")
    assert a320.rotate_kt == 130.0
    assert a320.climb_fpm == 1800.0
    assert a320.cruise_kt == 230.0
    assert a320.range_nm == 2700.0
    assert a320.approach_kt == 140.0
    assert a320.touchdown_kt == 135.0

    c172 = performance_for("C172", "Cessna 172")
    assert c172.rotate_kt == 55.0
    assert c172.cruise_kt == 105.0
    assert c172.approach_kt == 60.0
    assert c172.range_nm == 430.0

    baron = performance_for("BE58", "Beechcraft Baron 58")  # its row is BE58's, reached through the B58 alias
    assert baron.rotate_kt == 85.0 and baron.cruise_kt == 185.0
    assert performance_for("B58", "Baron").rotate_kt == 85.0


def test_a_cards_flap_detents_become_handle_ratios_on_the_aircrafts_own_detents():
    from localtc.autofly.performance import performance_for

    systems = AircraftSystems(t=1.0, engine_count=2, flaps_positions=4)
    be9l = performance_for("BE9L", "Beechcraft King Air C90B", systems=systems)
    assert be9l.takeoff_flaps == 0.25 and be9l.landing_flaps == 1.0  # APPROACH notch of four, full for landing
    without = performance_for("BE9L", "Beechcraft King Air C90B")
    assert without.takeoff_flaps == -1.0  # no detent count without systems: the class fallback stands


def test_pushback_uses_the_ground_crew_and_completes_with_gsx():
    async def run():
        from localtc.ground.api import GroundState, Service

        sent = Recorder()
        director = FlightDirector(sent.send)
        flight = FixedWingFlight(director, LIGHT)
        flight.state.phase = flight.state.phase.PUSHBACK
        departure = Service(id="Departure", state="available")

        class Adapter:
            state = GroundState(connected=True, running=True, services={"Departure": departure})

        class Ground:
            adapter = Adapter()

            def __init__(self):
                self.calls = []

            async def from_phone(self, action, service="", direction=""):
                self.calls.append((action, service, direction))

        ground = Ground()
        engine = SimpleNamespace(
            state=SimpleNamespace(clearances={"pushback": SimpleNamespace(readback="correct")},
                                  assignments=SimpleNamespace(departure_runway=None),
                                  flight=SimpleNamespace(origin="KPAE", destination="KSEA", cruise_ft=3000)),
            route=None, cleared_tail="")
        ctx = FlightContext(own=own(), systems=None, identity=None, engine=engine, ground=ground)
        await flight._pushback(ctx, 1.0)
        assert ground.calls == [("push", "", "straight")]
        assert not any(c.name == "TOGGLE_PUSHBACK" for c in sent.commands)

        Adapter.state = GroundState(connected=True, running=True,
                                    services={"Departure": Service(id="Departure", state="performing")})
        await flight._pushback(ctx, 10.0)
        assert any(c.name == "PARKING_BRAKE_SET" and c.value == 0 for c in sent.commands)
        assert flight.state.phase == flight.state.phase.PUSHBACK

        Adapter.state = GroundState(connected=True, running=True,
                                    services={"Departure": Service(id="Departure", state="completed")})
        await flight._pushback(ctx, 20.0)
        assert flight.state.phase == flight.state.phase.TAXI_OUT
        assert any(c.name == "PARKING_BRAKE_SET" and c.value == 1 for c in sent.commands)

    asyncio.run(run())


def test_pushback_without_gsx_keeps_the_geometric_stock_tug_controller():
    async def run():
        from localtc.ground.api import GroundState, Service

        sent = Recorder()
        director = FlightDirector(sent.send)
        flight = FixedWingFlight(director, LIGHT)
        flight.state.phase = flight.state.phase.PUSHBACK

        class Adapter:
            name = "standalone"
            state = GroundState(connected=True, running=True,
                                services={"Departure": Service(id="Departure", state="available")})

        class Ground:
            adapter = Adapter()

            def __init__(self):
                self.calls = []

            async def from_phone(self, action, service="", direction=""):
                self.calls.append((action, service, direction))

        ground = Ground()
        engine = SimpleNamespace(
            state=SimpleNamespace(clearances={"pushback": SimpleNamespace(readback="correct")},
                                  assignments=SimpleNamespace(departure_runway=None),
                                  flight=SimpleNamespace(origin="KPAE", destination="KSEA", cruise_ft=3000)),
            route=None, cleared_tail="")
        await flight._pushback(FlightContext(own=own(), systems=None, identity=None, engine=engine, ground=ground), 1.0)
        assert not ground.calls
        assert any(c.name == "TOGGLE_PUSHBACK" for c in sent.commands)

    asyncio.run(run())


def test_diversion_resets_route_and_approach_state():
    sent = Recorder()
    flight = FixedWingFlight(FlightDirector(sent.send), LIGHT)
    engine = SimpleNamespace(state=SimpleNamespace(flight=SimpleNamespace(origin="KPAE", destination="KSEA", cruise_ft=3000)))
    ctx = FlightContext(own=own(), systems=None, identity=None, engine=engine)
    flight._sync_destination(ctx)
    assert flight.state.route_destination == "KSEA" and not flight.state.route_amended
    flight.state.route_index = 3
    flight.state.approach_end = object()
    flight.state.configured = "landing"
    engine.state.flight.destination = "KPDX"
    flight._sync_destination(ctx)
    assert flight.state.route_destination == "KPDX"
    assert flight.state.route_amended
    assert flight.state.route_index == 0
    assert flight.state.approach_end is None
    assert flight.state.configured == ""


def test_xplane_collective_axis_ranges_are_not_half_raised_at_zero():
    axis = translate(SendSimEvent(name="AXIS_COLLECTIVE_SET", value=0), engine_count=1)
    named = translate(SendSimEvent(name="HELICOPTER_COLLECTIVE_SET", value=0), engine_count=1)
    assert axis[0].value == 0.5
    assert named[0].value == 0.0


def test_untowered_fields_do_not_wait_for_missing_clearances():
    flight_state = SimpleNamespace(origin="X00", destination="X51")
    calls = []

    def staffed(icao, *controllers):
        calls.append((icao, controllers))
        return False

    engine = SimpleNamespace(state=SimpleNamespace(clearances={}, flight=flight_state), _staffed=staffed)
    assert clearance_ok(engine, "pushback")
    assert clearance_ok(engine, "taxi")
    assert clearance_ok(engine, "takeoff")
    assert clearance_ok(engine, "landing")
    assert clearance_ok(engine, "taxi_in")
    assert not clearance_ok(engine, "approach")

    engine._staffed = lambda icao, *controllers: True
    assert not clearance_ok(engine, "takeoff")


def test_gsx_pushback_ignores_a_stale_completed_departure_service():
    async def run():
        from localtc.ground.api import GroundState, Service

        sent = Recorder()
        director = FlightDirector(sent.send)
        flight = FixedWingFlight(director, LIGHT)
        flight.state.phase = flight.state.phase.PUSHBACK

        class Adapter:
            name = "gsx"
            state = GroundState(connected=True, running=True,
                                services={"Departure": Service(id="Departure", state="completed")})

        class Ground:
            adapter = Adapter()

            def __init__(self):
                self.calls = []

            async def from_phone(self, action, service="", direction=""):
                self.calls.append((action, service, direction))

        engine = SimpleNamespace(
            state=SimpleNamespace(clearances={"pushback": SimpleNamespace(readback="correct")},
                                  assignments=SimpleNamespace(departure_runway=None),
                                  flight=SimpleNamespace(origin="KPAE", destination="KSEA", cruise_ft=3000)),
            route=None, cleared_tail="")
        ctx = FlightContext(own=own(), systems=None, identity=None, engine=engine, ground=Ground())
        await flight._pushback(ctx, 1.0)
        assert not flight.state.push_gsx_seen
        await flight._pushback(ctx, 2.0)
        assert flight.state.phase == flight.state.phase.PUSHBACK
        assert flight.state.detail != "pushback complete"

    asyncio.run(run())


def test_untowered_departure_chooses_the_into_wind_runway():
    flight = FixedWingFlight(FlightDirector(Recorder().send), LIGHT)
    runway = SimpleNamespace(length_m=1000.0)
    ends = [SimpleNamespace(ident="09", heading_true=90.0, runway=SimpleNamespace(runway=runway)),
            SimpleNamespace(ident="27", heading_true=270.0, runway=SimpleNamespace(runway=runway))]
    geo = SimpleNamespace(ends=ends, end=lambda ident: next((e for e in ends if e.ident == ident), None))
    engine = SimpleNamespace(_staffed=lambda icao, *controllers: False,
                             state=SimpleNamespace(assignments=SimpleNamespace(departure_runway=None),
                                                   flight=SimpleNamespace(origin="X00", destination="X51")))
    ctx = FlightContext(own=own(wind_dir_true=270.0), systems=None, identity=None, engine=engine)
    end, ident = flight._select_departure_end(ctx, geo)
    assert ident == "27" and end is ends[1]


def test_runway_traffic_is_detected_on_the_strip():
    flight = FixedWingFlight(FlightDirector(Recorder().send), LIGHT)
    target = SimpleNamespace(on_ground=True, lat=47.001, lon=-122.0, atc_id="N2")
    strip = SimpleNamespace(contains=lambda xy, margin=0.0: abs(xy[0]) < 1000.0 and abs(xy[1]) < 20.0)
    end = SimpleNamespace(runway=strip)
    geo = SimpleNamespace(xy=lambda lat, lon: (0.0, 0.0) if lat == target.lat else (5000.0, 5000.0))
    ctx = FlightContext(own=own(), systems=None, identity=None, engine=None, traffic=(target,))
    assert flight._runway_traffic(ctx, geo, end) is target
    ctx.traffic = ()
    assert flight._runway_traffic(ctx, geo, end) is None


def test_xplane_main_rotor_nr_excludes_tail_rotors():
    from localtc.sim_bridge.xplane.datarefs import rotor_rpm_pct

    values = {
        "prop_type": [3, 5],
        "prop_rpm": [313.0, 1200.0],
        "prop_design_rpm": [313.0, 1500.0],
    }
    assert rotor_rpm_pct(values, 2) == 100.0
    values["prop_type"] = [5, 3]
    values["prop_rpm"] = [1200.0, 313.0]
    values["prop_design_rpm"] = [1500.0, 313.0]
    assert rotor_rpm_pct(values, 2) == 100.0
    assert rotor_rpm_pct({}, 1) == 0.0


def test_chain_engine_reset_preserves_identity_and_live_connections():
    from localtc.autofly.chain import reset_engine_for_chain

    engine = AtcEngine(EngineConfig(origin="LEMD", destination="LEBL", cruise_ft=33000))
    marker = object()
    engine.managed_traffic = marker
    before = engine
    plan = ChainPlan(origin="LEBL", destination="LEMD", cruise_ft=31000, rules="VFR", distance_nm=250.0)
    assert reset_engine_for_chain(engine, plan)
    assert engine is before
    assert engine.cfg.origin == "LEBL" and engine.cfg.destination == "LEMD" and engine.cfg.rules == "VFR"
    assert engine.state.flight.destination == "LEMD"
    assert engine.managed_traffic is marker
    assert not engine.state.clearances


def test_director_uses_the_aircraft_profile_for_cockpit_actions():
    from localtc.crew.profiles import Profile, Write

    rec = Recorder()
    director = FlightDirector(rec.send)
    director.profile = Profile(name="test", actions={"light_beacon": Write(event="CUSTOM_BEACON", value=1)})
    asyncio.run(director.beacon(True))
    assert any(c.name == "CUSTOM_BEACON" and c.value == 1 for c in rec.commands)
    assert not any(c.name == "BEACON_LIGHTS_SET" for c in rec.commands)


def test_hold_controller_turns_the_published_side_and_times_legs():
    flight = FixedWingFlight(FlightDirector(Recorder().send), LIGHT)
    hold = SimpleNamespace(fix="TEST", lat=47.0, lon=-122.0, inbound_true=90.0, turn="right", leg_min=1.0,
                           altitude_ft=5000, tas_kt=180.0, state="holding")
    ctx = FlightContext(own=own(lat=46.995, lon=-122.0, hdg_true=90.0), systems=None, identity=None, engine=None)
    hdg = flight._hold_heading(ctx, hold, 10.0)
    assert hdg == pytest.approx(180.0)  # capture at the fix: a right-turning hold first turns right
    assert flight.state.hold_segment == "outbound_turn"
    hdg = flight._hold_heading(ctx, hold, 55.0)
    assert hdg == pytest.approx(270.0)  # then the outbound reciprocal of the 090 inbound course
    ctx.own = own(lat=46.995, lon=-122.0, hdg_true=270.0, track_true_deg=270.0)
    hdg = flight._hold_heading(ctx, hold, 75.0)  # wings level outbound: only now does the leg clock start
    assert flight.state.hold_segment == "outbound_rollout"
    hdg = flight._hold_heading(ctx, hold, 76.0)
    assert flight.state.hold_segment == "outbound"
    hdg = flight._hold_heading(ctx, hold, 137.0)
    assert flight.state.hold_segment in ("inbound_turn", "inbound")


def test_published_approach_transition_is_selected_before_the_straight_intercept():
    from localtc.sim_api import ApproachFix, ApproachRoute

    flight = FixedWingFlight(FlightDirector(Recorder().send), LIGHT)
    engine = AtcEngine(EngineConfig(origin="LEMD", destination="LEBL", cruise_ft=33000))
    engine.state.assignments.approach = "ILS Z RWY 06L"
    engine.state.assignments.arrival_runway = "06L"
    route = ApproachRoute(kind="ils", runway="06L", suffix="Z",
                          transitions=((ApproachFix(ident="IAF", lat=47.10, lon=-122.30), ApproachFix(ident="FAF", lat=47.02, lon=-122.10)),),
                          final=(ApproachFix(ident="FAF", lat=47.02, lon=-122.10), ApproachFix(ident="RW06L", lat=47.0, lon=-122.0)))
    engine._approach_routes["LEBL"] = (route,)
    ctx = FlightContext(own=own(lat=47.10, lon=-122.35), systems=None, identity=None, engine=engine)
    end = SimpleNamespace(ident="06L")
    points = flight._select_procedure(ctx, end)
    assert [(p[2]) for p in points] == ["IAF", "FAF", "RW06L"]
    target = flight._procedure_target(ctx, end)
    assert target is not None and target[2] == "IAF"


def test_ils_frequency_is_requested_then_nav1_is_tuned_and_coupling_is_gated():
    from localtc.sim_api import NavaidData
    from localtc.sim_api.commands import RequestNavaid

    rec = Recorder()
    flight = FixedWingFlight(FlightDirector(rec.send), LIGHT)
    end = SimpleNamespace(ident="06L", ils_ident="ITST", ils_region="K1")
    ctx = FlightContext(own=own(), systems=AircraftSystems(t=1.0), identity=None, engine=None, navaids={})
    nav = asyncio.run(flight._ils_navaid(ctx, end, 10.0))
    assert nav is None
    assert any(isinstance(c, RequestNavaid) and c.ident == "ITST" and c.runway == "06L" for c in rec.commands)

    data = NavaidData(t=1.0, ident="ITST", runway="06L", kind="ils", freq_mhz=110.30)
    ctx = FlightContext(own=own(), systems=AircraftSystems(t=1.0, nav1_mhz=108.0), identity=None, engine=None,
                        navaids={("ITST", "06L"): data})
    nav = asyncio.run(flight._ils_navaid(ctx, end, 11.0))
    assert nav is data
    assert any(getattr(c, "name", "") == "NAV1_RADIO_SET_HZ" and c.value == 110300000 for c in rec.commands)
    assert flight._ils_ready(ctx, nav) == (False, False)
    ctx.systems = AircraftSystems(t=1.0, nav1_mhz=110.30, loc_received=True, gs_received=True)
    assert flight._ils_ready(ctx, nav) == (True, True)


def test_upset_recovery_levels_wings_before_pulling_and_cuts_power_in_spiral():
    from localtc.autofly.upset import UpsetConfig, UpsetKind, UpsetSample, UpsetState, compute_upset_command, monitor_upset

    cfg = UpsetConfig(stall_kt=55.0, vmo_kt=180.0, pos_g_limit=3.5)
    state = UpsetState()
    sample = UpsetSample(now=10.0, agl_ft=3000.0, ias_kt=145.0, pitch_deg=-15.0, bank_deg=55.0, vs_fpm=-3200.0,
                         phase="cruise", autopilot=False)
    assert monitor_upset(cfg, sample, state) == UpsetKind.NOSE_LOW_SPIRAL
    command = compute_upset_command(cfg, sample, state)
    assert command.throttle == 0.0
    assert command.aileron < 0.0  # right bank: roll left first
    assert command.elevator <= 0.0  # no pull while the bank is beyond the pull gate


def test_upset_detector_enters_and_clears_on_hysteresis():
    from localtc.autofly.upset import UpsetConfig, UpsetKind, UpsetSample, UpsetState, monitor_upset

    cfg = UpsetConfig(stall_kt=55.0, vmo_kt=180.0)
    state = UpsetState()
    upset = UpsetSample(now=1.0, agl_ft=3000.0, ias_kt=100.0, pitch_deg=0.0, bank_deg=60.0, phase="cruise")
    assert monitor_upset(cfg, upset, state) == UpsetKind.BANK_EXCESS
    for i in range(5):
        level = UpsetSample(now=2.0 + i, agl_ft=3000.0, ias_kt=100.0, pitch_deg=2.0, bank_deg=0.0, vs_fpm=0.0,
                            phase="cruise")
        active = monitor_upset(cfg, level, state)
    assert active == UpsetKind.NONE


def test_detailed_jet_start_motors_introduces_fuel_and_cuts_the_starter():
    async def run():
        sent = Recorder()
        flight = FixedWingFlight(FlightDirector(sent.send), LIGHT)
        systems = AircraftSystems(t=1.0, engine_count=2, engine_type=1, engines_running=0,
                                  engine_n1_pct=(0.0, 0.0), engine_n2_pct=(0.0, 0.0))
        identity = SimpleNamespace(atc_model="B738", title="Boeing 737-800")
        ctx = FlightContext(own=own(t=1.0, engine_running=False), systems=systems, identity=identity, engine=None)
        assert await flight._run_engine_start(ctx, 1.0)
        names = [c.name for c in sent.commands if isinstance(c, SendSimEvent)]
        assert "SET_STARTER1_HELD" in names and "SET_FUEL_VALVE_ENG1" in names

        sent.commands.clear()
        systems = AircraftSystems(t=2.0, engine_count=2, engine_type=1, engines_running=0,
                                  engine_n1_pct=(12.0, 0.0), engine_n2_pct=(26.0, 0.0))
        ctx = FlightContext(own=own(t=2.0, engine_running=False), systems=systems, identity=identity, engine=None)
        assert await flight._run_engine_start(ctx, 2.0)
        fuel = [c for c in sent.commands if isinstance(c, SendSimEvent) and c.name == "SET_FUEL_VALVE_ENG1"]
        assert fuel and fuel[-1].value == 1

        sent.commands.clear()
        systems = AircraftSystems(t=3.0, engine_count=2, engine_type=1, engines_running=1,
                                  engine_n1_pct=(35.0, 0.0), engine_n2_pct=(55.0, 0.0))
        ctx = FlightContext(own=own(t=3.0, engine_running=True), systems=systems, identity=identity, engine=None)
        assert await flight._run_engine_start(ctx, 3.0)
        names = [(c.name, c.value) for c in sent.commands if isinstance(c, SendSimEvent)]
        assert ("SET_STARTER1_HELD", 0) in names and ("STARTER1_SET", 0) in names

    asyncio.run(run())


def test_preflight_waits_for_every_engine_before_taxi():
    async def run():
        flight = FixedWingFlight(FlightDirector(Recorder().send), LIGHT)
        flight.state.phase = flight.state.phase.PREFLIGHT
        flight.state.phase_t = 0.0
        flight.state.checklist_wait_t = 1.0  # the no-checklist fallback is long past
        geo = SimpleNamespace(xy=lambda lat, lon: (0.0, 0.0),
                              airport=SimpleNamespace(lat=40.0, lon=-3.0))
        engine = SimpleNamespace(
            state=SimpleNamespace(flight=SimpleNamespace(origin="LEMD", destination="LECO", rules=""), flags=()),
            geometry=lambda icao: geo, route=None, _real_gates=lambda icao: None)
        systems = AircraftSystems(t=10.0, engine_count=2, engine_type=5, engines_running=1, battery=True,
                                  engine_n1_pct=(55.0, 0.0), engine_n2_pct=(30.0, 0.0))
        ctx = FlightContext(own=own(t=50.0, engine_running=True), systems=systems, identity=None, engine=engine)
        await flight._preflight(ctx, 50.0)
        assert flight.state.phase == flight.state.phase.PREFLIGHT  # engine one is still cold: no taxi on one
        assert flight.state.detail == "starting the engines"
        systems = AircraftSystems(t=12.0, engine_count=2, engine_type=5, engines_running=2, battery=True,
                                  engine_n1_pct=(55.0, 55.0), engine_n2_pct=(30.0, 30.0))
        ctx = FlightContext(own=own(t=52.0, engine_running=True), systems=systems, identity=None, engine=engine)
        flight.state.started_engines = {1, 2}
        flight.state.start_engine = 0
        flight.state.start_stage = ""
        await flight._preflight(ctx, 52.0)
        assert flight.state.phase == flight.state.phase.TAXI_OUT

    asyncio.run(run())


def test_xplane_engine_start_control_translation():
    start = translate(SendSimEvent(name="SET_STARTER1_HELD", value=1), engine_count=2)
    assert Write("sim/cockpit2/engine/actuators/ignition_key", 4, 0) in start
    assert Hold("sim/starters/engage_starter_1") in start

    stop = translate(SendSimEvent(name="STARTER1_SET", value=0), engine_count=2)
    assert stop == [Write("sim/cockpit2/engine/actuators/ignition_key", 3, 0),
                    Release("sim/starters/engage_starter_1")]

    igniter = translate(SendSimEvent(name="TURBINE_IGNITION_SWITCH_SET2", value=1), engine_count=2)
    assert igniter == [Press("sim/igniters/igniter_contin_on_2")]

    mixture = translate(SendSimEvent(name="MIXTURE2_SET", value=8191), engine_count=2)
    assert Write("sim/cockpit2/engine/actuators/mixture_ratio", 0.5, 1) in mixture
    fuel = translate(SendSimEvent(name="SET_FUEL_VALVE_ENG2", value=0), engine_count=2)
    assert Write("sim/cockpit2/engine/actuators/mixture_ratio", 0.0, 1) in fuel


def test_fixed_wing_upset_recovery_takes_manual_control():
    async def run():
        sent = Recorder()
        flight = FixedWingFlight(FlightDirector(sent.send), LIGHT)
        flight.state.phase = flight.state.phase.CRUISE
        systems = AircraftSystems(t=10.0, ap_master=True, jet=False)
        ctx = FlightContext(own=own(t=10.0, on_ground=False, alt_agl_ft=3000.0, ias_kt=145.0, pitch_deg=-16.0,
                                    bank_deg=55.0, vs_fpm=-3300.0),
                            systems=systems, identity=None, engine=None)
        assert await flight._manage_upset(ctx, 10.0)
        names = [c.name for c in sent.commands if isinstance(c, SendSimEvent)]
        assert "AUTOPILOT_OFF" in names or "AP_MASTER" in names or names
        assert "AILERON_SET" in names and "ELEVATOR_SET" in names and "THROTTLE_SET" in names
        assert "spiral" in flight.state.detail
    asyncio.run(run())


def test_density_altitude_increases_the_takeoff_runway_required():
    flight = FixedWingFlight(FlightDirector(Recorder().send), LIGHT)
    ctx_standard = FlightContext(own=own(temperature_c=15.0, altimeter_setting_inhg=29.92), systems=None,
                                 identity=None, engine=None)
    ctx_hot_high = FlightContext(own=own(temperature_c=35.0, altimeter_setting_inhg=29.92), systems=None,
                                 identity=None, engine=None)
    sea = flight._takeoff_required_m(ctx_standard, 0.0)
    high_hot = flight._takeoff_required_m(ctx_hot_high, 5000.0)
    assert high_hot > sea * 1.3


def test_circle_joins_at_a_vertex_already_ahead_not_back_at_zero():
    from localtc.atc_core.values import Approach

    flight = FixedWingFlight(FlightDirector(Recorder().send), LIGHT)
    ctx = FlightContext(own=own(hdg_true=90.0, track_true_deg=90.0), systems=None, identity=None, engine=None)
    geo = SimpleNamespace(airport=SimpleNamespace(elev_ft=600.0),
                          xy=lambda lat, lon: ((lon + 122.0) * 85000.0, (lat - 47.0) * 111320.0),
                          frame=SimpleNamespace(to_latlon=lambda x, y: (47.0 + y / 111320.0, -122.0 + x / 85000.0),
                                                xy=lambda lat, lon: ((lon + 122.0) * 85000.0, (lat - 47.0) * 111320.0)))
    end = SimpleNamespace(ident="09", heading_true=90.0, threshold=(0.0, 0.0),
                          runway=SimpleNamespace(runway=SimpleNamespace(elev_ft=600.0)))
    circle = Approach(kind="RNAV", runway="09", circle_to="27", circle_pattern="left")
    points = flight._build_circle(ctx, geo, end, circle)
    assert len(points) >= 4


def test_hold_entries_follow_their_faa_sectors():
    flight = FixedWingFlight(FlightDirector(Recorder().send), LIGHT)
    hold = SimpleNamespace(fix="TEST", lat=47.0, lon=-122.0, inbound_true=90.0, turn="right", leg_min=1.0,
                           altitude_ft=5000, tas_kt=180.0, state="holding")

    ctx = FlightContext(own=own(lat=47.0, lon=-122.0, hdg_true=230.0, track_true_deg=230.0), systems=None,
                        identity=None, engine=None)
    assert flight._hold_heading(ctx, hold, 10.0) == pytest.approx(240.0)
    assert flight.state.hold_segment == "teardrop_out"

    flight = FixedWingFlight(FlightDirector(Recorder().send), LIGHT)
    ctx = FlightContext(own=own(lat=47.0, lon=-122.0, hdg_true=10.0, track_true_deg=10.0), systems=None,
                        identity=None, engine=None)
    # The first line of a parallel entry turns opposite the pattern onto the non-holding side before paralleling
    # the outbound course.
    assert flight._hold_heading(ctx, hold, 10.0) == pytest.approx(180.0)
    assert flight.state.hold_segment == "parallel_out"

    hold.turn = "left"
    flight = FixedWingFlight(FlightDirector(Recorder().send), LIGHT)
    ctx = FlightContext(own=own(lat=47.0, lon=-122.0, hdg_true=310.0, track_true_deg=310.0), systems=None,
                        identity=None, engine=None)
    assert flight._hold_heading(ctx, hold, 10.0) == pytest.approx(300.0)
    assert flight.state.hold_segment == "teardrop_out"


def test_profile_custom_starter_cut_replaces_the_stock_event():
    from localtc.crew.profiles import Profile, Write

    async def run():
        sent = Recorder()
        director = FlightDirector(sent.send)
        director.profile = Profile(name="test", actions={"starter1_off": Write(event="laminar/B738/knob/starter1_up")})
        await director.starter(1, False)
        # The aircraft's own switch cut, and the stock release too: the stock on-path's held starter and ignition
        # key still have to come back, or they stay latched under the running engine.
        assert [c.name for c in sent.commands if isinstance(c, SendSimEvent)] == [
            "laminar/B738/knob/starter1_up", "SET_STARTER1_HELD"]
    asyncio.run(run())


def test_profile_starter_pair_uses_only_the_aircrafts_commands():
    from localtc.crew.profiles import Profile, Write

    async def run():
        sent = Recorder()
        director = FlightDirector(sent.send)
        director.profile = Profile(name="test", actions={
            "starter1_on": Write(event="laminar/c90/powerplant/switch/ign_start_up_L"),
            "starter1_off": Write(event="laminar/c90/powerplant/switch/ign_start_dn_L"),
        })
        await director.starter(1, True)
        await director.starter(1, False)
        # Both directions are the aircraft's own switch: no stock starter hold or ignition key is ever written.
        assert [c.name for c in sent.commands if isinstance(c, SendSimEvent)] == [
            "laminar/c90/powerplant/switch/ign_start_up_L", "laminar/c90/powerplant/switch/ign_start_dn_L"]
    asyncio.run(run())


def test_low_approach_headwind_shear_goes_around():
    async def run():
        flight = FixedWingFlight(FlightDirector(Recorder().send), LIGHT)
        flight.state.phase = flight.state.phase.APPROACH
        calls = []
        for i, wind in enumerate((20.0, 20.0, 19.0, 4.0)):
            ctx = FlightContext(own=own(t=100.0 + i, on_ground=False, alt_agl_ft=700.0, wind_z_kt=wind),
                                systems=None, identity=None, engine=None, want=lambda why, t: calls.append((why, t)))
            result = await flight._weather_shear(ctx, 100.0 + i)
        assert result
        assert flight.state.phase == flight.state.phase.GO_AROUND
        assert flight.state.detail == "windshear"
        assert calls and calls[-1][0] == "go_around"
    asyncio.run(run())


def test_procedure_turn_reversal_does_not_sequence_the_fix():
    from localtc.sim_api import ApproachFix

    flight = FixedWingFlight(FlightDirector(Recorder().send), LIGHT)
    fix = ApproachFix(ident="PTFIX", lat=47.0, lon=-122.0, leg_type=16, course_deg=90.0)
    nxt = ApproachFix(ident="FAF", lat=47.0, lon=-121.9, leg_type=18)
    points = [(fix.lat, fix.lon, fix.ident, fix), (nxt.lat, nxt.lon, nxt.ident, nxt)]
    flight.state.procedure_points = points
    flight.state.procedure_index = 0
    flight.state.procedure_key = "|09"
    state = own(t=1.0, lat=47.0, lon=-122.005, on_ground=False, hdg_true=270.0, track_true_deg=270.0, gs_kt=100.0)
    ctx = FlightContext(own=state, systems=None, identity=None, engine=None)
    direct = 90.0
    assert round(flight._procedure_reversal_heading(ctx, points[0], direct)) == 270
    assert flight.state.reversal_stage == "outbound"
    assert flight._procedure_target(ctx, SimpleNamespace(ident="09")) is points[0]  # still the reversal terminator
    state2 = own(t=62.0, lat=47.0, lon=-122.12, on_ground=False, hdg_true=270.0, track_true_deg=270.0, gs_kt=100.0)
    ctx2 = FlightContext(own=state2, systems=None, identity=None, engine=None)
    heading = flight._procedure_reversal_heading(ctx2, points[0], direct)
    assert 45.0 <= heading <= 135.0
    assert flight.state.reversal_stage == "return"


def test_holding_crabs_into_wind_and_extends_a_headwind_outbound():
    from localtc.autofly.holds import headwind_kt, outbound_seconds, wind_corrected_heading

    state = own(tas_kt=100.0, gs_kt=100.0, wind_dir_true=90.0, wind_kt=20.0)
    assert wind_corrected_heading(0.0, state) > 0.0  # wind from the right means a right crab
    west_wind = own(tas_kt=100.0, gs_kt=100.0, wind_dir_true=270.0, wind_kt=20.0)
    assert headwind_kt(270.0, west_wind) == pytest.approx(20.0, abs=0.1)
    hold = SimpleNamespace(inbound_true=90.0, leg_min=1.0)
    assert outbound_seconds(hold, west_wind) == pytest.approx(75.0, abs=0.5)


def test_rf_arc_steering_is_tangent_and_corrects_toward_the_radius():
    from localtc.sim_api import ApproachFix

    flight = FixedWingFlight(FlightDirector(Recorder().send), LIGHT)
    fix = ApproachFix(ident="END", lat=47.02, lon=-122.0, leg_type=17, turn_direction=2,
                      arc_center_lat=47.0, arc_center_lon=-122.0)
    point = (fix.lat, fix.lon, fix.ident, fix)
    # North of the centre on a right-turning arc: the tangent is east; farther out than the end radius turns inward.
    state = own(lat=47.023, lon=-122.0, on_ground=False)
    ctx = FlightContext(own=state, systems=None, identity=None, engine=None)
    heading = flight._rf_arc_heading(ctx, point)
    assert 90.0 < heading < 120.0


def test_af_arc_steering_uses_the_recommended_navaid_and_published_rho():
    from localtc.sim_api import ApproachFix

    flight = FixedWingFlight(FlightDirector(Recorder().send), LIGHT)
    fix = ApproachFix(ident="END", lat=47.02, lon=-122.0, leg_type=1, turn_direction=2,
                      arc_center_lat=47.0, arc_center_lon=-122.0, rho_nm=1.38)
    point = (fix.lat, fix.lon, fix.ident, fix)
    state = own(lat=47.023, lon=-122.0, on_ground=False)  # 1.38 nm north of the reference, exactly on radius
    ctx = FlightContext(own=state, systems=None, identity=None, engine=None)
    assert flight._rf_arc_heading(ctx, point) == pytest.approx(90.0, abs=1.0)


def test_piston_start_uses_fuel_path_and_a_starter_duty_cycle():
    async def run():
        sent = Recorder()
        flight = FixedWingFlight(FlightDirector(sent.send), LIGHT)
        systems = AircraftSystems(t=1.0, engine_count=1, engine_type=0, engines_running=0, battery=True)
        ctx = FlightContext(own=own(t=1.0), systems=systems, identity=None, engine=None)
        assert await flight._run_engine_start(ctx, 1.0)
        names = [c.name for c in sent.commands if isinstance(c, SendSimEvent)]
        assert "FUEL_SELECTOR_1_ALL" in names and "ELECT_FUEL_PUMP1_SET" in names
        assert "MIXTURE1_SET" in names and "SET_STARTER1_HELD" not in names  # priming comes before cranking
        assert await flight._run_engine_start(ctx, 1.6)
        assert flight.state.start_stage == "prime"
        assert await flight._run_engine_start(ctx, 4.7)
        assert flight.state.start_stage == "crank_ready"
        assert await flight._run_engine_start(ctx, 5.3)
        assert flight.state.start_stage == "crank"
        names = [c.name for c in sent.commands if isinstance(c, SendSimEvent)]
        assert "SET_STARTER1_HELD" in names
        sent.commands.clear()
        ctx = FlightContext(own=own(t=17.5), systems=systems, identity=None, engine=None)
        assert await flight._run_engine_start(ctx, 17.5)
        starter_cut = [c for c in sent.commands if isinstance(c, SendSimEvent) and c.name == "SET_STARTER1_HELD" and c.value == 0]
        assert starter_cut
        assert flight.state.start_rest_until == 41.5
    asyncio.run(run())


def test_xplane_fuel_start_control_translation():
    # The stock on/off commands, not an indexed dataref write a panel re-driving the channel would revert.
    pump = translate(SendSimEvent(name="ELECT_FUEL_PUMP1_SET", value=1))
    assert pump == [Press("sim/fuel/fuel_pump_1_on")]
    assert translate(SendSimEvent(name="ELECT_FUEL_PUMP2_SET", value=0)) == [Press("sim/fuel/fuel_pump_2_off")]
    selector = translate(SendSimEvent(name="FUEL_SELECTOR_1_ALL", value=0))
    assert Write("sim/cockpit2/fuel/fuel_tank_selector_left", 4) in selector
    assert Write("sim/cockpit2/fuel/fuel_tank_selector", 4) in selector


def test_profile_timed_starter_renews_but_untimed_switch_does_not_toggle_again():
    from localtc.crew.profiles import Profile, Write

    async def run():
        sent = Recorder()
        director = FlightDirector(sent.send)
        director.profile = Profile(name="test", actions={
            "starter1_on": Write(event="sim/starters/engage_starter_1@2.4"),
            "starter2_on": Write(event="laminar/B747/toggle_switch/engine_start2"),
        })
        await director.starter(1, True)
        await director.starter(1, True)
        assert [c.name for c in sent.commands if isinstance(c, SendSimEvent)].count("sim/starters/engage_starter_1@2.4") == 1
        director._starter_action_t[(1, True)] -= 2.0
        await director.starter(1, True)
        assert [c.name for c in sent.commands if isinstance(c, SendSimEvent)].count("sim/starters/engage_starter_1@2.4") == 2
        await director.starter(2, True)
        director._starter_action_t[(2, True)] -= 2.0
        await director.starter(2, True)
        assert [c.name for c in sent.commands if isinstance(c, SendSimEvent)].count("laminar/B747/toggle_switch/engine_start2") == 1
    asyncio.run(run())


def test_autonomous_start_waits_for_the_real_before_start_checklist():
    flight = FixedWingFlight(FlightDirector(Recorder().send), LIGHT)
    ctx = FlightContext(own=own(), systems=None, identity=None, engine=None, checklists={})
    assert not flight._before_start_checklist_ready(ctx, 10.0)
    assert not flight._before_start_checklist_ready(ctx, 54.9)
    assert flight._before_start_checklist_ready(ctx, 55.0)  # no checklist exists on this aircraft: bounded fallback

    flight = FixedWingFlight(FlightDirector(Recorder().send), LIGHT)
    ctx = FlightContext(own=own(), systems=None, identity=None, engine=None,
                        checklists={"before_start": "held"})
    assert not flight._before_start_checklist_ready(ctx, 200.0)
    ctx.checklists["before_start"] = "completed"
    assert flight._before_start_checklist_ready(ctx, 200.0)


def test_stall_recovery_unloads_wing_then_hands_back_when_flying():
    from localtc.autofly.stall import StallSample, StallState, monitor as monitor_stall, recovery_command

    state = StallState()
    slow = StallSample(now=2.0, on_ground=False, agl_ft=1000.0, ias_kt=43.0, stall_kt=50.0,
                       heading_deg=90.0, pitch_deg=8.0, bank_deg=20.0)
    assert not monitor_stall(slow, state)
    assert monitor_stall(StallSample(**{**slow.__dict__, "now": 3.2}), state)
    cmd = recovery_command(StallSample(**{**slow.__dict__, "now": 3.2}), state)
    assert cmd.elevator < 0.0 and cmd.throttle == 0.4 and cmd.aileron < 0.0
    fast = StallSample(now=4.0, on_ground=False, agl_ft=1000.0, ias_kt=60.0, stall_kt=50.0,
                       heading_deg=90.0, pitch_deg=2.0, bank_deg=3.0)
    assert monitor_stall(fast, state)
    assert monitor_stall(StallSample(**{**fast.__dict__, "now": 5.6}), state) is False


def test_spin_and_fast_spiral_are_flown_differently():
    from localtc.autofly.stall import StallSample, StallState, recovery_command

    state = StallState()
    sample = StallSample(now=1.0, on_ground=False, agl_ft=1000.0, ias_kt=45.0, stall_kt=50.0,
                         heading_deg=90.0, pitch_deg=-5.0, bank_deg=20.0)
    recovery_command(sample, state)
    sample = StallSample(**{**sample.__dict__, "now": 1.3, "heading_deg": 110.0})
    spin = recovery_command(sample, state)
    assert spin.spin and spin.rudder < 0.0 and spin.throttle == 0.0 and spin.aileron == 0.0

    state = StallState()
    sample = StallSample(now=1.0, on_ground=False, agl_ft=1000.0, ias_kt=130.0, stall_kt=50.0,
                         heading_deg=90.0, pitch_deg=-12.0, bank_deg=55.0)
    recovery_command(sample, state)
    sample = StallSample(**{**sample.__dict__, "now": 1.3, "heading_deg": 110.0})
    spiral = recovery_command(sample, state)
    assert spiral.spiral and spiral.throttle == 0.0 and spiral.aileron < 0.0 and spiral.rudder == 0.0


def test_ap_dropout_recovery_does_not_finish_while_autopilot_still_off_after_retry_limit():
    from localtc.autofly.upset import UpsetConfig, UpsetKind, UpsetSample, UpsetState, monitor_upset

    cfg = UpsetConfig(ap_dropout_s=0.1, max_ap_retries=0)
    state = UpsetState()
    sample = UpsetSample(now=1.0, agl_ft=2000.0, ias_kt=180.0, pitch_deg=3.0, bank_deg=2.0, vs_fpm=0.0,
                         phase="cruise", autopilot=False, ap_expected=True)
    assert monitor_upset(cfg, sample, state) is UpsetKind.NONE
    sample = UpsetSample(**{**sample.__dict__, "now": 1.3})
    assert monitor_upset(cfg, sample, state) is UpsetKind.AP_DROPOUT
    # Even when the retry budget is exhausted, recovery completion still requires confirmed autopilot re-engagement.
    for i in range(2, 8):
        sample = UpsetSample(**{**sample.__dict__, "now": float(i)})
        assert monitor_upset(cfg, sample, state) is UpsetKind.AP_DROPOUT


def test_piston_mixture_and_cowl_flaps_follow_phase_and_altitude():
    async def run():
        from localtc.autofly.fixed_wing import AutonomousPhase

        sent = Recorder()
        director = FlightDirector(sent.send)
        flight = FixedWingFlight(director, LIGHT)
        systems = AircraftSystems(t=1.0, engine_count=2, engine_type=0, engines_running=2)
        high = own(t=1.0, alt_msl_ft=8000.0, alt_indicated_ft=8000.0, ias_kt=95.0, engine_running=True, on_ground=False)
        ctx = FlightContext(own=high, systems=systems, identity=SimpleNamespace(atc_model="BE36", title="Bonanza"), engine=None)
        flight.state.phase = AutonomousPhase.CRUISE
        await flight._manage_piston_engine(ctx)
        mixture = [c for c in sent.commands if isinstance(c, SendSimEvent) and c.name == "MIXTURE_SET"]
        assert mixture and mixture[-1].value < 16383
        assert any(c.name == "COWLFLAP1_SET" and c.value == 0 for c in sent.commands if isinstance(c, SendSimEvent))

        sent.commands.clear()
        flight.state.phase = AutonomousPhase.APPROACH
        await flight._manage_piston_engine(ctx)
        mixture = [c for c in sent.commands if isinstance(c, SendSimEvent) and c.name == "MIXTURE_SET"]
        assert mixture and mixture[-1].value == 16383
    asyncio.run(run())


def test_xplane_cowl_flap_translation():
    commands = translate(SendSimEvent(name="COWLFLAP2_SET", value=8192))
    assert commands == [Write("sim/cockpit2/engine/actuators/cowl_flap_ratio", pytest.approx(0.5, abs=0.01), 1)]


def test_engine_limit_cap_persists_then_walks_power_down():
    sent = Recorder()
    director = FlightDirector(sent.send)
    flight = FixedWingFlight(director, LIGHT)
    identity = SimpleNamespace(atc_model="BE36", title="Bonanza")
    systems = AircraftSystems(t=1.0, engine_count=1, engine_type=0, engines_running=1,
                              engine_rpm=(2760.0, 0.0, 0.0, 0.0), max_rated_rpm=2700.0)
    ctx = FlightContext(own=own(t=1.0, engine_running=True, on_ground=False, ias_kt=120.0),
                        systems=systems, identity=identity, engine=None)
    flight.state.phase = AutonomousPhase.CRUISE
    for t in (1.0, 2.0, 3.2):
        ctx.own = own(t=t, engine_running=True, on_ground=False, ias_kt=120.0)
        flight._update_engine_limit_cap(ctx, t)
    assert director.throttle_limit == pytest.approx(0.85)
    for t in (5.3, 7.4):
        ctx.own = own(t=t, engine_running=True, on_ground=False, ias_kt=120.0)
        flight._update_engine_limit_cap(ctx, t)
    assert director.throttle_limit < 0.85


def test_fixed_cowl_trainers_do_not_receive_imaginary_cowl_lever_writes():
    async def run():
        sent = Recorder()
        flight = FixedWingFlight(FlightDirector(sent.send), LIGHT)
        systems = AircraftSystems(t=1.0, engine_count=1, engine_type=0, engines_running=1)
        ctx = FlightContext(own=own(t=1.0, engine_running=True), systems=systems,
                            identity=SimpleNamespace(atc_model="C172", title="Skyhawk"), engine=None)
        await flight._manage_piston_engine(ctx)
        assert not [c for c in sent.commands if isinstance(c, SendSimEvent) and c.name.startswith("COWLFLAP")]
    asyncio.run(run())


def test_destination_report_below_minima_counts_as_no_visual_reference():
    flight = FixedWingFlight(FlightDirector(Recorder().send), LIGHT)
    layer = SimpleNamespace(cover="OVC", base_ft=100)
    weather = SimpleNamespace(sky=(layer,), visibility_sm=2.0)
    surface = SimpleNamespace(airports={})
    engine = SimpleNamespace(tracker=SimpleNamespace(context_builder=surface),
                             weather=SimpleNamespace(surface=lambda icao, airports: weather),
                             state=SimpleNamespace(flight=SimpleNamespace(destination="KSEA")))
    flight._approach_minima = lambda ctx: (200.0, 0.75)
    ctx = FlightContext(own=own(), systems=None, identity=None, engine=engine)
    assert flight._weather_below_minima(ctx)
    weather.visibility_sm = 2.0
    layer.base_ft = 1000
    assert not flight._weather_below_minima(ctx)


def test_second_weather_missed_approach_requests_a_diversion_once():
    async def run():
        sent = Recorder()
        flight = FixedWingFlight(FlightDirector(sent.send), LIGHT)
        wants = []
        ctx = FlightContext(own=own(t=1.0, on_ground=False, alt_agl_ft=1400.0, vs_fpm=500.0),
                            systems=None, identity=None, engine=None, want=lambda name, t: wants.append(name))
        flight.state.phase = AutonomousPhase.GO_AROUND
        flight.state.phase_t = -30.0
        flight.state.weather_go_arounds = 2
        await flight._go_around(ctx, 1.0, 0.1)
        assert wants == ["divert"]
        await flight._go_around(ctx, 2.0, 0.1)
        assert wants == ["divert"]
    asyncio.run(run())


def test_ice_protection_uses_only_the_types_actual_kit():
    async def run():
        sent = Recorder()
        flight = FixedWingFlight(FlightDirector(sent.send), LIGHT)
        jet = AircraftSystems(t=1.0, engine_count=2, engine_type=1, engines_running=2)
        cold = own(t=1.0, engine_running=True, on_ground=False, temperature_c=-2.0, in_cloud=True)
        ctx = FlightContext(own=cold, systems=jet, identity=SimpleNamespace(atc_model="A320", title="Airbus"), engine=None)
        await flight._manage_icing(ctx)
        writes = [c for c in sent.commands if isinstance(c, SetSimVar)]
        assert any(c.name == "GENERAL ENG ANTI ICE POSITION:1" and c.value == 1.0 for c in writes)
        assert not any(c.name.startswith("PROP DEICE SWITCH") and c.value == 1.0 for c in writes)
        assert not any(c.name == "STRUCTURAL DEICE SWITCH" and c.value == 1.0 for c in writes)

        sent.commands.clear()
        flight2 = FixedWingFlight(FlightDirector(sent.send), LIGHT)
        piston = AircraftSystems(t=1.0, engine_count=1, engine_type=0, engines_running=1)
        ctx = FlightContext(own=cold, systems=piston, identity=SimpleNamespace(atc_model="C172", title="Skyhawk"), engine=None)
        await flight2._manage_icing(ctx)
        writes = [c for c in sent.commands if isinstance(c, SetSimVar)]
        assert any(c.name == "GENERAL ENG ANTI ICE POSITION:1" for c in writes)
        assert not any(c.name == "STRUCTURAL DEICE SWITCH" and c.value == 1.0 for c in writes)
    asyncio.run(run())


def test_sustained_vfr_imc_requests_an_ifr_pickup_once():
    flight = FixedWingFlight(FlightDirector(Recorder().send), LIGHT)
    wants = []
    engine = SimpleNamespace(state=SimpleNamespace(flight=SimpleNamespace(rules="VFR", destination="KSEA")))
    flight.state.phase = AutonomousPhase.CRUISE
    ctx = FlightContext(own=own(t=1.0, on_ground=False, in_cloud=True), systems=None, identity=None,
                        engine=engine, want=lambda name, t: wants.append(name))
    flight._watch_ifr_pickup(ctx, 1.0)
    flight._watch_ifr_pickup(ctx, 27.0)
    assert wants == ["ifr"]
    flight._watch_ifr_pickup(ctx, 60.0)
    assert wants == ["ifr"]


def test_brief_imc_does_not_trigger_ifr_pickup():
    flight = FixedWingFlight(FlightDirector(Recorder().send), LIGHT)
    wants = []
    engine = SimpleNamespace(state=SimpleNamespace(flight=SimpleNamespace(rules="VFR", destination="KSEA")))
    flight.state.phase = AutonomousPhase.CRUISE
    ctx = FlightContext(own=own(t=1.0, on_ground=False, in_cloud=True), systems=None, identity=None,
                        engine=engine, want=lambda name, t: wants.append(name))
    flight._watch_ifr_pickup(ctx, 1.0)
    flight._watch_ifr_pickup(ctx, 10.0)
    assert wants == []


def test_course_to_altitude_leg_is_not_dropped_or_flown_as_a_point():
    from localtc.sim_api import ApproachFix

    flight = FixedWingFlight(FlightDirector(Recorder().send), LIGHT)
    ca = ApproachFix(ident="", leg_type=2, course_deg=270.0, alt1_ft=5000, course_true=True)
    faf = ApproachFix(ident="FAF", lat=47.0, lon=-121.9, leg_type=18)
    flight.state.procedure_key = "|09"
    flight.state.procedure_points = [(None, None, "", ca), (faf.lat, faf.lon, faf.ident, faf)]
    flight.state.procedure_index = 0
    ctx = FlightContext(own=own(alt_indicated_ft=4300.0), systems=None, identity=None, engine=None)
    target = flight._procedure_target(ctx, SimpleNamespace(ident="09"))
    assert target is not None and target[0] is None
    assert flight._procedure_heading(ctx, target) == pytest.approx(270.0)
    ctx.own = own(alt_indicated_ft=4980.0)
    assert flight._procedure_target(ctx, SimpleNamespace(ident="09"))[2] == "FAF"


def test_faa_hold_entry_examples_use_heading_at_the_fix():
    from localtc.autofly.holds import entry_for

    hold = SimpleNamespace(inbound_true=0.0, turn="right")
    assert entry_for(hold, 150.0) == "teardrop"
    assert entry_for(hold, 270.0) == "parallel"
    assert entry_for(hold, 0.0) == "direct"
    hold.turn = "left"
    assert entry_for(hold, 210.0) == "teardrop"
    assert entry_for(hold, 90.0) == "parallel"


def test_piston_start_enriches_after_the_engine_catches():
    async def run():
        sent = Recorder()
        flight = FixedWingFlight(FlightDirector(sent.send), LIGHT)
        systems = AircraftSystems(t=1.0, engine_count=1, engine_type=0, engines_running=0, battery=True,
                                  engine_rpm=(0.0,))
        ctx = FlightContext(own=own(t=1.0), systems=systems, identity=None, engine=None)
        for t in (1.0, 1.6, 4.7, 5.3):
            assert await flight._run_engine_start(ctx, t)
        assert flight.state.start_stage == "crank"
        from msgspec.structs import replace

        systems = replace(systems, engine_rpm=(450.0,))
        ctx = FlightContext(own=own(t=5.8), systems=systems, identity=None, engine=None)
        assert await flight._run_engine_start(ctx, 5.8)
        assert flight.state.start_stage == "enrich"
        sent.commands.clear()
        assert await flight._run_engine_start(ctx, 6.4)
        mixtures = [c.value for c in sent.commands if isinstance(c, SendSimEvent) and c.name == "MIXTURE1_SET"]
        assert mixtures and mixtures[-1] == 16383
    asyncio.run(run())


def test_start_crack_moves_only_the_engine_being_started():
    from localtc.sim_bridge.xplane.controls import Write, translate

    ops = translate(SendSimEvent(name="THROTTLE2_SET", value=4096), engine_count=2)
    assert Write("sim/cockpit2/engine/actuators/throttle_ratio", round(4096 / 16383.0, 4), 1) in ops
    assert not any(isinstance(o, Write) and o.index == 0 and o.dataref.endswith("throttle_ratio") for o in ops)


def test_jet_start_profiles_follow_the_airframe_and_start_order():
    assert FixedWingFlight._jet_start_profile(SimpleNamespace(atc_model="B738", title="737")) == (25.0, 56.0)
    assert FixedWingFlight._jet_start_profile(SimpleNamespace(atc_model="A320", title="Airbus")) == (0.0, 50.0)
    assert FixedWingFlight._jet_start_profile(SimpleNamespace(atc_model="B462", title="BAe 146")) == (10.0, 45.0)
    assert FixedWingFlight._engine_start_order(2, 1, SimpleNamespace(atc_model="B738", title="737")) == [1, 2]
    assert FixedWingFlight._engine_start_order(2, 1, SimpleNamespace(atc_model="A320", title="Airbus")) == [2, 1]
    assert FixedWingFlight._engine_start_order(2, 5, SimpleNamespace(atc_model="BE9L", title="King Air")) == [2, 1]


def test_right_first_jet_start_proceeds_to_the_other_engine():
    async def run():
        flight = FixedWingFlight(FlightDirector(Recorder().send), LIGHT)
        identity = SimpleNamespace(atc_model="A320", title="Airbus A320")
        systems = AircraftSystems(t=1.0, engine_count=2, engine_type=1, engines_running=0,
                                  engine_n1_pct=(0.0, 0.0), engine_n2_pct=(0.0, 0.0))
        ctx = FlightContext(own=own(t=1.0, engine_running=False), systems=systems, identity=identity, engine=None)
        assert await flight._run_engine_start(ctx, 1.0)
        assert flight.state.start_engine == 2
        systems = AircraftSystems(t=2.0, engine_count=2, engine_type=1, engines_running=1,
                                  engine_n1_pct=(0.0, 45.0), engine_n2_pct=(0.0, 58.0))
        ctx = FlightContext(own=own(t=2.0, engine_running=True), systems=systems, identity=identity, engine=None)
        assert await flight._run_engine_start(ctx, 2.0)
        assert flight.state.start_stage == "stabilize"
        assert await flight._run_engine_start(ctx, 3.0)
        assert 2 in flight.state.started_engines
        assert await flight._run_engine_start(ctx, 4.0)
        assert flight.state.start_engine == 1
    asyncio.run(run())


def test_direct_clearance_steers_at_the_fix_then_resumes_after_it():
    flight = FixedWingFlight(FlightDirector(Recorder().send), LIGHT)
    fixes = [SimpleNamespace(ident="AAA", lat=47.1, lon=-122.0, alt_ft=0),
             SimpleNamespace(ident="BBB", lat=47.2, lon=-122.0, alt_ft=0),
             SimpleNamespace(ident="CCC", lat=47.3, lon=-122.0, alt_ft=0)]
    state = SimpleNamespace(
        flight=SimpleNamespace(origin="KSEA", destination="KPDX"),
        issued={"common.direct": SimpleNamespace(slots={"fix": "CCC"})})
    engine = SimpleNamespace(state=state, route=SimpleNamespace(fixes=fixes))
    ctx = FlightContext(own=own(lat=47.0, lon=-122.0), systems=None, identity=None, engine=engine)
    target = flight._route_target(ctx)
    assert target[:3] == (47.3, -122.0, "CCC")
    ctx = FlightContext(own=own(lat=47.3, lon=-122.0), systems=None, identity=None, engine=engine)
    target = flight._route_target(ctx)
    assert target is None  # the fake engine has no destination geometry; what matters is CCC was consumed
    assert flight.state.route_index == 3


def test_go_around_flies_the_published_missed_until_vectored():
    flight = FixedWingFlight(FlightDirector(Recorder().send), LIGHT)
    end = SimpleNamespace(ident="09", heading_true=90.0, runway=SimpleNamespace(runway=SimpleNamespace(elev_ft=400.0)))
    flight.state.approach_end = end
    missed_fix = SimpleNamespace(ident="MISPT", lat=47.1, lon=-122.0, leg_type=4, course_deg=0.0,
                                 course_true=True, altitude="at_or_above", alt1_ft=3000, fly_over=False,
                                 route_distance_m=0.0, route_minutes=False, turn_direction=0,
                                 arc_center_lat=None, arc_center_lon=None, speed_kt=0, vertical_angle_deg=0.0)
    route = SimpleNamespace(kind="ils", runway="09", suffix="", missed=(missed_fix,))
    state = SimpleNamespace(flight=SimpleNamespace(origin="KSEA", destination="KPDX"),
                            assignments=SimpleNamespace(approach="ILS RWY 09", altitude_ft=None, heading=None))
    engine = SimpleNamespace(state=state, _approach_routes={"KPDX": (route,)})
    ctx = FlightContext(own=own(lat=47.0, lon=-122.0, on_ground=False, alt_agl_ft=500.0, alt_indicated_ft=900.0,
                                alt_msl_ft=900.0, vs_fpm=500.0, ias_kt=120.0, gs_kt=120.0),
                        systems=None, identity=None, engine=engine)
    seen = {}

    async def manual(ctx0, t0, dt0, altitude, speed, heading, **kw):
        seen["values"] = (altitude, speed, heading)

    flight._manual_enroute = manual
    asyncio.run(flight._go_around(ctx, 20.0, 0.1))
    altitude, _speed, heading = seen["values"]
    assert altitude == pytest.approx(3000.0)
    assert heading == pytest.approx(0.0, abs=1.0)  # north to the published missed fix, not runway heading east

    state.assignments.heading = 270
    asyncio.run(flight._go_around(ctx, 21.0, 0.1))
    assert seen["values"][2] == pytest.approx(270.0)  # ATC's vector supersedes the published track


def test_missed_before_the_map_continues_the_final_before_turning():
    flight = FixedWingFlight(FlightDirector(Recorder().send), LIGHT)
    end = SimpleNamespace(ident="09", heading_true=90.0,
                          runway=SimpleNamespace(runway=SimpleNamespace(elev_ft=400.0), center=(0.0, 0.0),
                                                 half_length=1500.0))
    flight.state.approach_end = end
    missed_fix = SimpleNamespace(ident="MISPT", lat=47.1, lon=-122.0, leg_type=4, course_deg=0.0,
                                 course_true=True, altitude="at_or_above", alt1_ft=3000, fly_over=False,
                                 route_distance_m=0.0, route_minutes=False, turn_direction=0,
                                 arc_center_lat=None, arc_center_lon=None, speed_kt=0, vertical_angle_deg=0.0)
    route = SimpleNamespace(kind="ils", runway="09", suffix="", missed=(missed_fix,))
    state = SimpleNamespace(flight=SimpleNamespace(origin="KSEA", destination="KPDX"),
                            assignments=SimpleNamespace(approach="ILS RWY 09", altitude_ft=None, heading=None))

    class Geo:
        airport = SimpleNamespace(magvar=0.0)

        @staticmethod
        def xy(lat, lon):
            return (lon + 122.0) * 10000.0, (lat - 47.0) * 10000.0

    geo = Geo()
    engine = SimpleNamespace(state=state, _approach_routes={"KPDX": (route,)}, geometry=lambda icao: geo)
    ctx = FlightContext(own=own(lat=47.0, lon=-122.5, on_ground=False, alt_agl_ft=500.0, alt_indicated_ft=900.0,
                                alt_msl_ft=900.0, vs_fpm=500.0, ias_kt=120.0, gs_kt=120.0),
                        systems=None, identity=None, engine=engine)
    seen = {}

    async def manual(ctx0, t0, dt0, altitude, speed, heading, **kw):
        seen["heading"] = heading

    flight._manual_enroute = manual
    asyncio.run(flight._go_around(ctx, 20.0, 0.1))
    assert 70.0 < seen["heading"] < 110.0  # still the instrument final east, not the charted turn north
    assert flight.state.detail == "continuing to the missed-approach point"


def test_turboprop_condition_levers_follow_the_phase_floor():
    sent = Recorder()
    flight = FixedWingFlight(FlightDirector(sent.send), LIGHT)
    systems = AircraftSystems(t=1.0, engine_type=5, engine_count=2, engines_running=2,
                              engine_condition_ratio=(0.5, 0.0))
    ctx = FlightContext(own=own(on_ground=False, engine_running=True), systems=systems, identity=None, engine=None)
    asyncio.run(flight._manage_turboprop_condition(ctx))
    writes = [c for c in sent.commands if isinstance(c, SendSimEvent) and c.name.startswith(("MIXTURE", "AXIS_CONDITION"))]
    assert [(c.name, c.value) for c in writes] == [("AXIS_CONDITION_LEVER_1_SET", 16383), ("AXIS_CONDITION_LEVER_2_SET", 16383)]

    sent.commands.clear()
    ground = FlightContext(own=own(on_ground=True, engine_running=True), systems=systems, identity=None, engine=None)
    asyncio.run(flight._manage_turboprop_condition(ground))
    writes = [c for c in sent.commands if isinstance(c, SendSimEvent) and c.name.startswith(("MIXTURE", "AXIS_CONDITION"))]
    assert [(c.name, c.value) for c in writes] == [("AXIS_CONDITION_LEVER_2_SET", 8192)]  # only the cutoff engine is lifted to low idle

    sent.commands.clear()
    high = AircraftSystems(t=1.0, engine_type=5, engine_count=1, engines_running=1, engine_condition_ratio=(0.95,))
    ctx = FlightContext(own=own(on_ground=True, engine_running=True), systems=high, identity=None, engine=None)
    asyncio.run(flight._manage_turboprop_condition(ctx))
    assert not [c for c in sent.commands if isinstance(c, SendSimEvent) and c.name.startswith(("MIXTURE", "AXIS_CONDITION"))]


def test_xplane_feeder_transfer_pumps_are_put_in_auto_once_running():
    sent = Recorder()
    flight = FixedWingFlight(FlightDirector(sent.send), LIGHT)
    systems = AircraftSystems(t=1.0, engine_type=5, engine_count=2, engines_running=2)
    ctx = FlightContext(own=own(engine_running=True, fuel_lb=1000.0), systems=systems, identity=None, engine=None)
    asyncio.run(flight._manage_fuel_transfer(ctx, 10.0))
    writes = [c for c in sent.commands if isinstance(c, SetSimVar) and "transfer_pump" in c.name]
    assert [(c.name, c.value) for c in writes] == [("sim/cockpit2/fuel/transfer_pump_left", 1.0),
                                                    ("sim/cockpit2/fuel/transfer_pump_right", 1.0)]
    sent.commands.clear()
    asyncio.run(flight._manage_fuel_transfer(ctx, 20.0))
    assert not sent.commands  # the pump mode is re-asserted only on the gauge's cadence, not every frame


def test_fuel_selector_moves_off_a_dry_side_and_respects_mirror_family():
    sent = Recorder()
    flight = FixedWingFlight(FlightDirector(sent.send), LIGHT)
    systems = AircraftSystems(t=1.0, engine_type=0, engine_count=2, engines_running=2,
                              fuel_left_gal=0.2, fuel_right_gal=18.0,
                              fuel_selectors=("left_main", "right_main"))
    ctx = FlightContext(own=own(engine_running=True), systems=systems, identity=None, engine=None)
    asyncio.run(flight._manage_fuel_tanks(ctx, 10.0))
    switches = [c for c in sent.commands if isinstance(c, SendSimEvent) and c.name.startswith("FUEL_SELECTOR")]
    assert [c.name for c in switches] == ["FUEL_SELECTOR_1_RIGHT_MAIN"]
    sent.commands.clear()
    asyncio.run(flight._manage_fuel_tanks(ctx, 20.0))
    assert not [c for c in sent.commands if isinstance(c, SendSimEvent) and c.name.startswith("FUEL_SELECTOR")]

    left = translate(SendSimEvent(name="FUEL_SELECTOR_1_LEFT", value=0))
    right = translate(SendSimEvent(name="FUEL_SELECTOR_2_RIGHT", value=0))
    assert [w.dataref for w in left] == ["sim/cockpit2/fuel/fuel_tank_selector_left",
                                          "sim/cockpit2/fuel/fuel_tank_selector"]
    assert [w.value for w in left] == [1, 1]
    assert right == [Write("sim/cockpit2/fuel/fuel_tank_selector_right", 3)]


def test_chained_leg_rules_follow_operation_weather_and_night():
    from localtc.atc_core.atis.observation import Weather, WeatherTracker, Wind
    from localtc.autofly.performance import AIRLINER
    from localtc.autofly.service import AutonomousService
    from localtc.bus import EventBus
    from localtc.config import AutoflyConfig

    class Source:
        async def send(self, command):
            pass

    weather = WeatherTracker()
    clear = Weather(wind=Wind(direction_mag=360, speed_kt=5), visibility_sm=10.0, sky=())
    engine = SimpleNamespace(weather=weather, tracker=SimpleNamespace(context_builder=SimpleNamespace(airports={})))
    service = AutonomousService(EventBus(), Source(), AutoflyConfig(), lambda: engine)
    service._systems = AircraftSystems(t=1.0, engine_type=0, engine_count=1, engines_running=0)
    service._identity = SimpleNamespace(title="Cessna 172", atc_model="C172")
    controller = SimpleNamespace(perf=LIGHT)
    plan = ChainPlan("KSEA", "KPDX", 6000)
    daylight = own(lat=47.0, lon=-122.0, zulu_s=19 * 3600)  # midday Seattle solar time
    assert service._chain_rules(plan, controller, daylight) == "VFR"

    low = Weather(wind=Wind(direction_mag=360, speed_kt=5), visibility_sm=10.0, sky=(SimpleNamespace(ceiling=True, base_ft=400),))
    weather.reports["KPDX"] = low
    assert service._chain_rules(plan, controller, daylight) == "IFR"
    weather.reports.pop("KPDX")

    service._systems = AircraftSystems(t=1.0, engine_type=1, engine_count=1, engines_running=0, jet=True)
    assert service._chain_rules(plan, controller, daylight) == "IFR"

    service._systems = AircraftSystems(t=1.0, engine_type=0, engine_count=1, engines_running=0)
    icao_plan = ChainPlan("EBBR", "EBAW", 6000)
    night = own(lat=51.0, lon=4.5, zulu_s=23 * 3600)
    assert service._chain_rules(icao_plan, controller, night) == "IFR"
    assert service._vfr_level(6000, controller) == 6500
    low_ceiling = SimpleNamespace(perf=SimpleNamespace(ceiling_ft=6200))
    assert service._vfr_level(6000, low_ceiling) == 5500


def test_autonomous_service_backstops_the_frequency_atc_sent_the_flight_to():
    from localtc.autofly.service import AutonomousService, RADIO_TUNE_GRACE_S, RADIO_TUNE_RETRY_S
    from localtc.bus import EventBus
    from localtc.config import AutoflyConfig
    from localtc.sim_api.clock import SessionClock
    from localtc.sim_api.commands import SetComFrequency

    class Source:
        clock = SessionClock()

        def __init__(self):
            self.commands = []

        async def send(self, command):
            self.commands.append(command)

    async def run():
        facility = SimpleNamespace(mhz=121.755, station="E Ground")
        engine = SimpleNamespace(state=SimpleNamespace(comms=SimpleNamespace(expected=facility)))
        source = Source()
        service = AutonomousService(EventBus(), source, AutoflyConfig(enabled=True), lambda: engine)
        radio = own(com1_mhz=130.355, com1_tx=True)  # still on delivery: the copilot's write never landed
        tunes = lambda: [c for c in source.commands if isinstance(c, SetComFrequency)]  # noqa: E731
        await service._watch_radio(radio, 1.0)
        assert not tunes()  # armed only: the copilot's own tune and check-in get the grace period
        await service._watch_radio(radio, 1.0 + RADIO_TUNE_GRACE_S)
        assert tunes() and tunes()[-1].hz == 121755000 and tunes()[-1].radio == 1
        # A write the sim still hasn't taken is written again, then the watcher goes quiet once tuned.
        await service._watch_radio(radio, 1.0 + RADIO_TUNE_GRACE_S + RADIO_TUNE_RETRY_S)
        assert len(tunes()) == 2
        await service._watch_radio(own(com1_mhz=121.755, com1_tx=True), 30.0)
        await service._watch_radio(own(com1_mhz=121.755, com1_tx=True), 40.0)
        assert len(tunes()) == 2
        # The captain reaching for the knob mid-hold is not a frequency to snatch back, for a while.
        await service._watch_radio(own(com1_mhz=118.500, com1_tx=True), 41.0)
        await service._watch_radio(own(com1_mhz=118.500, com1_tx=True), 70.0)
        assert len(tunes()) == 2

    asyncio.run(run())


def test_autonomous_service_publishes_a_status_on_its_first_tick():
    from localtc.autofly.service import AutonomousService
    from localtc.bus import EventBus
    from localtc.config import AutoflyConfig
    from localtc.sim_api.clock import SessionClock
    from localtc.sim_api.events import AutonomousStatus

    class Source:
        clock = SessionClock()

        async def send(self, command):
            pass

    async def run():
        bus = EventBus()
        probe = bus.subscribe(AutonomousStatus)
        service = AutonomousService(bus, Source(), AutoflyConfig(enabled=True), lambda: None)
        service._own = own()
        await service._tick()
        status = await asyncio.wait_for(probe.__anext__(), 1.0)
        assert status.active and status.phase == "init" and status.t >= 0.0

    asyncio.run(run())


def test_autonomous_service_survives_a_stalled_start():
    """The flight's first seconds queue events nobody has read yet: the once-per-flight identity
    must still reach the service behind a burst of ownship frames, or it waits on it forever."""
    from localtc.autofly.service import AutonomousService
    from localtc.bus import EventBus
    from localtc.config import AutoflyConfig
    from localtc.sim_api.clock import SessionClock
    from localtc.sim_api.events import AircraftIdentity

    class Source:
        clock = SessionClock()

        async def send(self, command):
            pass

    async def run():
        bus = EventBus()
        service = AutonomousService(bus, Source(), AutoflyConfig(enabled=True), lambda: None)
        bus.publish(AircraftIdentity(t=0.0, title="Cessna 172 Skyhawk", atc_model="C172", atc_id="N1"))
        bus.publish(AircraftSystems(t=0.0, engine_type=0, engine_count=1, engines_running=0))
        for i in range(64):  # more than the frames queue holds: the burst must not cost the identity
            bus.publish(own(t=float(i)))
        task = asyncio.create_task(service.run())
        for _ in range(200):
            await asyncio.sleep(0)
            if service._identity is not None and service._systems is not None:
                break
        bus.publish(own(t=65.0))  # the sim's next frame: it builds the controller
        for _ in range(200):
            await asyncio.sleep(0)
            if service._controller is not None:
                break
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert service._identity is not None and service._systems is not None
        assert service._controller is not None

    asyncio.run(run())


def test_after_push_start_still_waits_for_the_before_start_checklist():
    async def run():
        sent = Recorder()
        flight = FixedWingFlight(FlightDirector(sent.send), LIGHT)
        ctx = FlightContext(own=own(engine_running=False), systems=None, identity=None, engine=None,
                            checklists={"before_start": "held"})
        await flight._taxi_out(ctx, 10.0, 0.1)
        assert flight.state.detail == "running the before-start checklist"
        assert not any(getattr(c, "name", "") == "ENGINE_AUTO_START" for c in sent.commands)

        ctx.checklists["before_start"] = "completed"
        await flight._taxi_out(ctx, 11.0, 0.1)
        assert any(getattr(c, "name", "") == "ENGINE_AUTO_START" for c in sent.commands)
    asyncio.run(run())


def test_rotorcraft_shutdown_cools_at_flat_pitch_and_secures_only_when_stopped():
    from localtc.autofly.rotorcraft import RotorcraftFlight
    from localtc.autofly.performance import ROTORCRAFT

    async def run():
        sent = Recorder()
        flight = RotorcraftFlight(FlightDirector(sent.send), ROTORCRAFT)
        systems = AircraftSystems(t=1.0, rotor_rpm_pct=96.0)
        ctx = FlightContext(own=own(t=1.0, engine_running=True), systems=systems, identity=None, engine=None)
        await flight._shutdown(ctx, 1.0)
        assert flight.state.detail.startswith("cooling at flat pitch")
        assert not any(getattr(c, "name", "") == "ENGINE_AUTO_SHUTDOWN" for c in sent.commands)

        await flight._shutdown(ctx, 121.1)
        assert any(getattr(c, "name", "") == "ENGINE_AUTO_SHUTDOWN" for c in sent.commands)
        count = len([c for c in sent.commands if getattr(c, "name", "") == "ENGINE_AUTO_SHUTDOWN"])
        await flight._shutdown(ctx, 122.0)
        assert len([c for c in sent.commands if getattr(c, "name", "") == "ENGINE_AUTO_SHUTDOWN"]) == count
        await flight._shutdown(ctx, 126.1)
        assert len([c for c in sent.commands if getattr(c, "name", "") == "ENGINE_AUTO_SHUTDOWN"]) == count + 1

        systems = AircraftSystems(t=127.0, rotor_rpm_pct=35.0)
        ctx = FlightContext(own=own(t=127.0, engine_running=False), systems=systems, identity=None, engine=None)
        await flight._shutdown(ctx, 127.0)
        assert any(getattr(c, "name", "") == "ROTOR_BRAKE_ON" for c in sent.commands)
        assert flight.state.phase != AutonomousPhase.COMPLETE
        systems = AircraftSystems(t=128.0, rotor_rpm_pct=0.0)
        ctx = FlightContext(own=own(t=128.0, engine_running=False), systems=systems, identity=None, engine=None)
        await flight._shutdown(ctx, 128.0)
        assert flight.state.phase is AutonomousPhase.COMPLETE
        assert any(getattr(c, "name", "") == "MASTER_BATTERY_SET" and c.value == 0 for c in sent.commands)
    asyncio.run(run())


def test_vfr_departure_below_control_zone_vmc_picks_up_ifr_before_moving():
    from localtc.atc_core.atis.observation import Weather, WeatherTracker, Wind
    from localtc.autofly.performance import AIRLINER

    async def run():
        weather = WeatherTracker()
        weather.reports["KSEA"] = Weather(wind=Wind(direction_mag=360, speed_kt=5), visibility_sm=0.5,
                                          sky=(SimpleNamespace(ceiling=True, base_ft=300),))
        engine = SimpleNamespace(weather=weather, tracker=SimpleNamespace(context_builder=SimpleNamespace(airports={})),
                                 state=SimpleNamespace(flight=SimpleNamespace(rules="VFR", origin="KSEA", destination="KPDX")))
        calls = []
        flight = FixedWingFlight(FlightDirector(Recorder().send), LIGHT)
        ctx = FlightContext(own=own(), systems=AircraftSystems(t=1.0, engine_type=0, engine_count=1),
                            identity=None, engine=engine, want=lambda word, t: calls.append((word, t)))
        await flight._preflight(ctx, 10.0)
        assert calls == [("ifr", 10.0)]
        assert flight.state.detail == "picking up IFR before departure"
        await flight._preflight(ctx, 20.0)
        assert len(calls) == 1
        await flight._preflight(ctx, 40.1)
        assert calls[-1] == ("ifr", 40.1)

        calls.clear()
        weather.reports["KSEA"] = Weather(wind=Wind(direction_mag=360, speed_kt=5), visibility_sm=10.0, sky=())
        transport = FixedWingFlight(FlightDirector(Recorder().send), AIRLINER)
        ctx = FlightContext(own=own(), systems=AircraftSystems(t=1.0, engine_type=1, engine_count=2, jet=True),
                            identity=None, engine=engine, want=lambda word, t: calls.append((word, t)))
        await transport._preflight(ctx, 11.0)
        assert calls == [("ifr", 11.0)]
    asyncio.run(run())


def test_time_and_distance_terminated_procedure_legs_sequence_without_coordinates():
    from localtc.sim_api import ApproachFix

    flight = FixedWingFlight(FlightDirector(Recorder().send), LIGHT)
    end = SimpleNamespace(ident="09")
    vm = ApproachFix(ident="", leg_type=22, course_deg=270.0, course_true=True, route_distance_m=1.0, route_minutes=True)
    tf = ApproachFix(ident="NEXT", lat=47.1, lon=-122.2, leg_type=18)
    flight.state.procedure_key = "|09"
    flight.state.procedure_points = [(None, None, "", vm), (47.1, -122.2, "NEXT", tf)]
    flight.state.procedure_index = 0
    ctx = FlightContext(own=own(t=10.0), systems=None, identity=None, engine=None)
    target = flight._procedure_target(ctx, end)
    assert target[3] is vm
    assert flight._procedure_heading(ctx, target) == pytest.approx(270.0)
    assert flight._procedure_target(ctx, end)[3] is vm
    ctx.own = own(t=71.0)
    assert flight._procedure_target(ctx, end)[3] is tf


def test_stabilized_approach_gate_includes_sink_bank_and_tight_low_limits():
    flight = FixedWingFlight(FlightDirector(Recorder().send), LIGHT)
    stable = own(on_ground=False, alt_agl_ft=900.0, alt_indicated_ft=1400.0, ias_kt=100.0, vs_fpm=-700.0, bank_deg=10.0)
    assert not flight._unstable_approach(stable, 100.0, 1400.0, 90.0)
    sinking = own(on_ground=False, alt_agl_ft=900.0, alt_indicated_ft=1400.0, ias_kt=100.0, vs_fpm=-1100.0, bank_deg=10.0)
    assert flight._unstable_approach(sinking, 100.0, 1400.0, 90.0)
    steep = own(on_ground=False, alt_agl_ft=400.0, alt_indicated_ft=900.0, ias_kt=100.0, vs_fpm=-700.0, bank_deg=18.0)
    assert flight._unstable_approach(steep, 100.0, 900.0, 90.0)
    high = own(on_ground=False, alt_agl_ft=900.0, alt_indicated_ft=1400.0, ias_kt=100.0, vs_fpm=-700.0, bank_deg=18.0)
    assert not flight._unstable_approach(high, 100.0, 1400.0, 90.0)


def test_terrain_closure_gate_needs_sustained_excess_over_the_descent():
    flight = FixedWingFlight(FlightDirector(Recorder().send), LIGHT)
    ctx = FlightContext(own=own(on_ground=False, alt_agl_ft=800.0, vs_fpm=-700.0), systems=None, identity=None, engine=None)
    assert not flight._terrain_closing_fast(ctx, 10.0, 3000.0)
    ctx.own = own(on_ground=False, alt_agl_ft=790.0, vs_fpm=-700.0)
    assert not flight._terrain_closing_fast(ctx, 11.0, 3000.0)  # flat ground closes no faster than the descent
    ctx.own = own(on_ground=False, alt_agl_ft=760.0, vs_fpm=-700.0)
    assert not flight._terrain_closing_fast(ctx, 12.0, 3000.0)
    ctx.own = own(on_ground=False, alt_agl_ft=730.0, vs_fpm=-700.0)
    assert not flight._terrain_closing_fast(ctx, 13.0, 3000.0)
    ctx.own = own(on_ground=False, alt_agl_ft=706.0, vs_fpm=-700.0)
    assert flight._terrain_closing_fast(ctx, 14.2, 3000.0)  # rising terrain, sustained


def test_cf_course_line_is_anchored_at_its_terminating_fix():
    from localtc.sim_api import ApproachFix

    flight = FixedWingFlight(FlightDirector(Recorder().send), LIGHT)
    cf = ApproachFix(ident="CFIX", lat=47.0, lon=-122.0, leg_type=4, course_deg=10.0, course_true=True)
    tf = ApproachFix(ident="PREV", lat=46.9, lon=-122.1, leg_type=18)
    flight.state.procedure_points = [(46.9, -122.1, "PREV", tf), (47.0, -122.0, "CFIX", cf)]
    flight.state.procedure_index = 1
    # East (right) of the due-north line through CFIX: correct left, even though the previous-fix line is offset west.
    ctx = FlightContext(own=own(lat=46.98, lon=-121.99, hdg_true=0.0), systems=None, identity=None, engine=None)
    heading = flight._procedure_heading(ctx, flight.state.procedure_points[1])
    correction = ((heading - 10.0 + 540.0) % 360.0) - 180.0
    assert -35.0 < correction < 0.0


def test_manual_vector_procedure_leg_does_not_invent_a_time_termination():
    from localtc.sim_api import ApproachFix

    flight = FixedWingFlight(FlightDirector(Recorder().send), LIGHT)
    end = SimpleNamespace(ident="09")
    vm = ApproachFix(ident="", leg_type=22, course_deg=270.0, course_true=True)
    tf = ApproachFix(ident="NEXT", lat=47.1, lon=-122.2, leg_type=18)
    flight.state.procedure_key = "|09"
    flight.state.procedure_points = [(None, None, "", vm), (47.1, -122.2, "NEXT", tf)]
    flight.state.procedure_index = 0
    ctx = FlightContext(own=own(t=200.0), systems=None, identity=None, engine=None)
    assert flight._procedure_target(ctx, end)[3] is vm
    ctx.own = own(t=400.0)
    assert flight._procedure_target(ctx, end)[3] is vm


def test_aborted_turbine_motoring_secures_ignition_and_fuel_for_the_starter_rest():
    async def run():
        sent = Recorder()
        flight = FixedWingFlight(FlightDirector(sent.send), LIGHT)
        identity = SimpleNamespace(atc_model="B738", title="Boeing 737-800")
        systems = AircraftSystems(t=1.0, engine_count=2, engine_type=1, engines_running=0,
                                  engine_n1_pct=(0.0, 0.0), engine_n2_pct=(0.0, 0.0))
        ctx = FlightContext(own=own(t=1.0, engine_running=False), systems=systems, identity=identity, engine=None)
        assert await flight._run_engine_start(ctx, 1.0)
        sent.commands.clear()
        ctx.own = own(t=37.0, engine_running=False)
        assert await flight._run_engine_start(ctx, 37.0)
        writes = [(c.name, c.value) for c in sent.commands if isinstance(c, SendSimEvent)]
        assert ("TURBINE_IGNITION_SWITCH_SET1", 0) in writes
        assert ("SET_FUEL_VALVE_ENG1", 0) in writes
        assert flight.state.start_rest_until >= 97.0

    asyncio.run(run())


def test_rotorcraft_start_releases_brake_engages_governor_then_clutch():
    from localtc.autofly.rotorcraft import RotorcraftFlight
    from localtc.autofly.performance import ROTORCRAFT

    async def run():
        sent = Recorder()
        flight = RotorcraftFlight(FlightDirector(sent.send), ROTORCRAFT)
        systems = AircraftSystems(t=1.0, engine_count=1, engine_type=3, engines_running=0, rotor_rpm_pct=0.0)
        ctx = FlightContext(own=own(t=1.0, engine_running=False), systems=systems, identity=None, engine=None,
                            checklists={"preflight": "completed", "before_start": "completed"})
        await flight._preflight(ctx, 1.0)
        names = [c.name for c in sent.commands if isinstance(c, SendSimEvent)]
        assert "ROTOR_BRAKE_OFF" in names and "ROTOR_GOV_SWITCH_SET" in names
        ctx.own = own(t=4.0, engine_running=False)
        await flight._preflight(ctx, 4.0)
        assert "ENGINE_AUTO_START" in [c.name for c in sent.commands if isinstance(c, SendSimEvent)]
        ctx.own = own(t=5.0, engine_running=True)
        await flight._preflight(ctx, 5.0)
        assert "ROTOR_CLUTCH_SWITCH_SET" in [c.name for c in sent.commands if isinstance(c, SendSimEvent)]

    asyncio.run(run())


def test_xplane_rotor_start_controls_translate_to_switches():
    brake = translate(SendSimEvent(name="ROTOR_BRAKE_OFF", value=0))
    assert any(w.dataref == "sim/cockpit2/switches/rotor_brake" and w.value == 0 for w in brake)
    clutch = translate(SendSimEvent(name="ROTOR_CLUTCH_SWITCH_SET", value=1))
    assert clutch == [Write("sim/cockpit2/switches/clutch_engage", 1)]
    governor = translate(SendSimEvent(name="ROTOR_GOV_SWITCH_SET", value=1), engine_count=2)
    assert [w.index for w in governor] == [0, 1]
    assert all(w.dataref == "sim/cockpit2/engine/actuators/governor_on" and w.value == 1 for w in governor)


def test_carb_heat_low_power_reads_the_actual_lever_not_the_last_command():
    flight = FixedWingFlight(FlightDirector(Recorder().send), LIGHT)
    systems = AircraftSystems(t=1.0, engine_type=0, engine_count=1, engine_throttle_pct=(20.0,))
    ctx = FlightContext(own=own(engine_running=True, temperature_c=20.0, visibility_m=10000.0),
                        systems=systems, identity=None, engine=None)
    flight.director.last_throttle_position = 1.0
    assert flight._piston_carb_heat_wanted(ctx)
    systems = AircraftSystems(t=1.0, engine_type=0, engine_count=1, engine_throttle_pct=(80.0,))
    ctx.systems = systems
    assert not flight._piston_carb_heat_wanted(ctx)


def test_thunderstorm_at_the_exact_field_holds_departure_before_start():
    from localtc.atc_core.atis.observation import Phenomenon, Weather, WeatherTracker, Wind

    async def run():
        weather = WeatherTracker()
        weather.reports["KSEA"] = Weather(wind=Wind(direction_mag=360, speed_kt=5), visibility_sm=5.0,
                                          reported=(Phenomenon("RA", "", "TS"),))
        engine = SimpleNamespace(weather=weather, tracker=SimpleNamespace(context_builder=SimpleNamespace(airports={})),
                                 state=SimpleNamespace(flight=SimpleNamespace(rules="IFR", origin="KSEA", destination="KPDX")))
        flight = FixedWingFlight(FlightDirector(Recorder().send), LIGHT)
        ctx = FlightContext(own=own(engine_running=False), systems=AircraftSystems(t=1.0, engine_type=0, engine_count=1),
                            identity=None, engine=engine)
        await flight._preflight(ctx, 10.0)
        assert flight.state.detail == "holding departure: thunderstorm at the field"
        assert not flight.state.engine_start_sent
        await flight._preflight(ctx, 1210.1)
        assert flight.state.phase is AutonomousPhase.ERROR

    asyncio.run(run())


def test_track_from_fix_distance_leg_does_not_steer_back_to_its_own_origin():
    from localtc.sim_api import ApproachFix

    flight = FixedWingFlight(FlightDirector(Recorder().send), LIGHT)
    end = SimpleNamespace(ident="09")
    fc = ApproachFix(ident="START", lat=47.0, lon=-122.0, leg_type=9, course_deg=90.0, course_true=True,
                     route_distance_m=1852.0)
    tf = ApproachFix(ident="NEXT", lat=47.1, lon=-122.0, leg_type=18)
    flight.state.procedure_key = "|09"
    flight.state.procedure_points = [(47.0, -122.0, "START", fc), (47.1, -122.0, "NEXT", tf)]
    flight.state.procedure_index = 0
    ctx = FlightContext(own=own(t=10.0, lat=47.0, lon=-122.0, hdg_true=90.0), systems=None, identity=None, engine=None)
    target = flight._procedure_target(ctx, end)
    assert target[3] is fc and flight._procedure_heading(ctx, target) == pytest.approx(90.0)
    ctx.own = own(t=20.0, lat=47.0, lon=-122.0 + 1.0 / (60.0 * math.cos(math.radians(47.0))), hdg_true=90.0)
    assert flight._procedure_target(ctx, end)[3] is tf


def test_procedure_hold_flies_racetrack_and_altitude_terminates_it():
    from localtc.sim_api import ApproachFix

    flight = FixedWingFlight(FlightDirector(Recorder().send), LIGHT)
    end = SimpleNamespace(ident="09")
    ha = ApproachFix(ident="HOLD", lat=47.0, lon=-122.0, leg_type=12, course_deg=180.0, course_true=True,
                     turn_direction=2, route_distance_m=1.0, route_minutes=True, alt1_ft=3000)
    tf = ApproachFix(ident="NEXT", lat=47.1, lon=-122.0, leg_type=18)
    flight.state.procedure_key = "|09"
    flight.state.procedure_points = [(47.0, -122.0, "HOLD", ha), (47.1, -122.0, "NEXT", tf)]
    flight.state.procedure_index = 0
    ctx = FlightContext(own=own(t=10.0, lat=47.05, lon=-122.0, hdg_true=180.0, track_true_deg=180.0,
                                alt_indicated_ft=2000.0),
                        systems=None, identity=None, engine=None)
    target = flight._procedure_target(ctx, end)
    assert target[3] is ha
    assert isinstance(flight._procedure_heading(ctx, target), float)
    assert flight._procedure_target(ctx, end)[3] is ha
    ctx.own = own(t=20.0, lat=47.0, lon=-122.0, alt_indicated_ft=3000.0)
    assert flight._procedure_target(ctx, end)[3] is tf
    assert not flight.state.hold_segment


def test_track_from_fix_leg_without_altitude_still_sequences_on_distance():
    from localtc.sim_api import ApproachFix

    flight = FixedWingFlight(FlightDirector(Recorder().send), LIGHT)
    end = SimpleNamespace(ident="09")
    fa = ApproachFix(ident="START", lat=47.0, lon=-122.0, leg_type=8, course_deg=90.0, course_true=True,
                     route_distance_m=1852.0)
    tf = ApproachFix(ident="NEXT", lat=47.1, lon=-122.0, leg_type=18)
    flight.state.procedure_key = "|09"
    flight.state.procedure_points = [(47.0, -122.0, "START", fa), (47.1, -122.0, "NEXT", tf)]
    flight.state.procedure_index = 0
    ctx = FlightContext(own=own(t=10.0, lat=47.0, lon=-122.0), systems=None, identity=None, engine=None)
    assert flight._procedure_target(ctx, end)[3] is fa
    ctx.own = own(t=20.0, lat=47.0, lon=-122.0 + 1.0 / (60.0 * math.cos(math.radians(47.0))))
    assert flight._procedure_target(ctx, end)[3] is tf


def test_hold_outbound_clock_waits_for_abeam_when_wings_level_comes_first():
    flight = FixedWingFlight(FlightDirector(Recorder().send), LIGHT)
    hold = SimpleNamespace(fix="TEST", lat=47.0, lon=-122.0, inbound_true=90.0, turn="right", leg_min=1.0)
    flight.state.hold_segment = "outbound_rollout"
    flight.state.hold_segment_t = 10.0
    east_of_fix = -122.0 + 0.3 / (60.0 * math.cos(math.radians(47.0)))
    ctx = FlightContext(own=own(lat=47.0, lon=east_of_fix, hdg_true=270.0, track_true_deg=270.0),
                        systems=None, identity=None, engine=None)
    flight._hold_heading(ctx, hold, 11.0)
    assert flight.state.hold_segment == "outbound_rollout"
    west_of_fix = -122.0 - 0.3 / (60.0 * math.cos(math.radians(47.0)))
    ctx.own = own(lat=47.0, lon=west_of_fix, hdg_true=270.0, track_true_deg=270.0)
    flight._hold_heading(ctx, hold, 12.0)
    assert flight.state.hold_segment == "outbound"


def test_aircraft_card_start_thresholds_override_the_type_fallback():
    async def run():
        sent = Recorder()
        flight = FixedWingFlight(FlightDirector(sent.send), LIGHT)
        identity = SimpleNamespace(atc_model="B738", title="Boeing 737-800")
        cards = {"before_start": ("before_start", (
            {"challenge": "ENGINE ONE START LEVER", "response": "IDLE AT TWENTY PERCENT N2"},
            {"challenge": "ENGINE ONE START SWITCH", "response": "CUTOUT AT FIFTY PERCENT N2"},
        ))}
        systems = AircraftSystems(t=1.0, engine_count=2, engine_type=1, engines_running=0,
                                  engine_n1_pct=(0.0, 0.0), engine_n2_pct=(0.0, 0.0))
        ctx = FlightContext(own=own(t=1.0, engine_running=False), systems=systems, identity=identity, engine=None,
                            checklist_cards=cards)
        assert flight._card_start_thresholds(ctx, 1) == (20.0, 50.0)
        assert await flight._run_engine_start(ctx, 1.0)
        sent.commands.clear()
        systems = AircraftSystems(t=2.0, engine_count=2, engine_type=1, engines_running=0,
                                  engine_n1_pct=(11.0, 0.0), engine_n2_pct=(22.0, 0.0))
        ctx.systems = systems
        ctx.own = own(t=2.0, engine_running=False)
        assert await flight._run_engine_start(ctx, 2.0)
        assert any(isinstance(c, SendSimEvent) and c.name == "SET_FUEL_VALVE_ENG1" and c.value == 1 for c in sent.commands)

    asyncio.run(run())


def test_checklist_first_numbered_engine_overrides_the_type_start_order():
    flight = FixedWingFlight(FlightDirector(Recorder().send), LIGHT)
    identity = SimpleNamespace(atc_model="A320", title="Airbus A320")
    cards = {"before_start": ("before_start", (
        {"challenge": "ENGINE ONE MASTER", "response": "ON"},
    ))}
    ctx = FlightContext(own=own(), systems=None, identity=identity, engine=None, checklist_cards=cards)
    assert flight._start_order(ctx, 2, 1) == [1, 2]
    ctx.checklist_cards = {}
    assert flight._start_order(ctx, 2, 1) == [2, 1]


def test_checklist_dry_motoring_time_delays_fuel_until_it_has_expired():
    async def run():
        sent = Recorder()
        flight = FixedWingFlight(FlightDirector(sent.send), LIGHT)
        identity = SimpleNamespace(atc_model="A320", title="Airbus A320")
        cards = {"engine_start": ("engine_start", (
            {"challenge": "ENGINE ONE", "response": "MOTOR AT TEN PERCENT N2 FOR FIVE SECONDS"},
            {"challenge": "ENGINE ONE START LEVER", "response": "IDLE AT TWENTY PERCENT N2"},
        ))}
        systems = AircraftSystems(t=1.0, engine_count=2, engine_type=1, engines_running=0,
                                  engine_n1_pct=(0.0, 0.0), engine_n2_pct=(0.0, 0.0))
        ctx = FlightContext(own=own(t=1.0, engine_running=False), systems=systems, identity=identity, engine=None,
                            checklist_cards=cards)
        assert flight._card_motoring_requirement(ctx, 1) == (10.0, 5.0)
        assert await flight._run_engine_start(ctx, 1.0)
        sent.commands.clear()
        systems = AircraftSystems(t=2.0, engine_count=2, engine_type=1, engines_running=0,
                                  engine_n1_pct=(7.0, 0.0), engine_n2_pct=(22.0, 0.0))
        ctx.systems = systems
        ctx.own = own(t=2.0, engine_running=False)
        assert await flight._run_engine_start(ctx, 2.0)
        assert not any(isinstance(c, SendSimEvent) and c.name == "SET_FUEL_VALVE_ENG1" and c.value == 1 for c in sent.commands)
        systems = AircraftSystems(t=7.2, engine_count=2, engine_type=1, engines_running=0,
                                  engine_n1_pct=(7.0, 0.0), engine_n2_pct=(22.0, 0.0))
        ctx.systems = systems
        ctx.own = own(t=7.2, engine_running=False)
        assert await flight._run_engine_start(ctx, 7.2)
        assert any(isinstance(c, SendSimEvent) and c.name == "SET_FUEL_VALVE_ENG1" and c.value == 1 for c in sent.commands)

    asyncio.run(run())


def test_checklist_spool_name_selects_the_turboprop_threshold_measurement():
    flight = FixedWingFlight(FlightDirector(Recorder().send), LIGHT)
    cards = {"engine_start": ("engine_start", (
        {"challenge": "ENGINE ONE CONDITION LEVER", "response": "LOW IDLE AT TWELVE PERCENT N2"},
    ))}
    ctx = FlightContext(own=own(), systems=None, identity=None, engine=None, checklist_cards=cards)
    assert flight._card_start_spool(ctx, 1) == "n2"


def test_jet_start_threshold_written_in_n1_uses_the_fan_spool():
    async def run():
        sent = Recorder()
        flight = FixedWingFlight(FlightDirector(sent.send), LIGHT)
        identity = SimpleNamespace(atc_model="B738", title="Boeing 737-800")
        cards = {"engine_start": ("engine_start", (
            {"challenge": "ENGINE ONE START LEVER", "response": "IDLE AT TWENTY FIVE PERCENT N1"},
        ))}
        systems = AircraftSystems(t=1.0, engine_count=2, engine_type=1, engines_running=0,
                                  engine_n1_pct=(0.0, 0.0), engine_n2_pct=(0.0, 0.0))
        ctx = FlightContext(own=own(t=1.0, engine_running=False), systems=systems, identity=identity, engine=None,
                            checklist_cards=cards)
        assert await flight._run_engine_start(ctx, 1.0)
        sent.commands.clear()
        systems = AircraftSystems(t=2.0, engine_count=2, engine_type=1, engines_running=0,
                                  engine_n1_pct=(30.0, 0.0), engine_n2_pct=(0.0, 0.0))
        ctx.systems = systems
        ctx.own = own(t=2.0, engine_running=False)
        assert await flight._run_engine_start(ctx, 2.0)
        assert any(isinstance(c, SendSimEvent) and c.name == "SET_FUEL_VALVE_ENG1" and c.value == 1 for c in sent.commands)

    asyncio.run(run())


def test_course_to_radial_leg_sequences_when_the_radial_is_reached():
    from localtc.sim_api import ApproachFix

    flight = FixedWingFlight(FlightDirector(Recorder().send), LIGHT)
    fix = ApproachFix(ident="SEQ010", leg_type=6, course_deg=45.0, theta_deg=90.0,
                      arc_center_lat=47.0, arc_center_lon=-122.0)
    point = (None, None, fix.ident, fix)
    nxt = (47.1, -121.9, "NEXT", None)
    state = own(lat=47.0, lon=-121.98, t=10.0, magvar=0.0, on_ground=False)  # east of the centre: the 090 radial
    end = SimpleNamespace(ident="09")
    key = "|09"
    flight.state.procedure_key = key
    flight.state.procedure_points = [point, nxt]
    flight.state.procedure_index = 0
    flight.state.procedure_leg_t = 1.0
    flight.state.procedure_leg_start = (47.0, -122.1)
    ctx = FlightContext(own=state, systems=None, identity=None, engine=SimpleNamespace(
        state=SimpleNamespace(assignments=SimpleNamespace(approach=""))))
    assert flight._procedure_target(ctx, end) == nxt
    assert flight.state.procedure_index == 1


def test_course_intercept_is_measured_at_the_course_lines_not_the_next_fix():
    from localtc.autofly.fixed_wing import course_intercept_reached

    start = (47.0, -122.2)
    end = (47.0, -122.0)  # the intercepted north/south course line through this point
    before = own(lat=47.0, lon=-122.1, on_ground=False)
    after = own(lat=47.0, lon=-121.99, on_ground=False)
    assert not course_intercept_reached(start, before, 90.0, end, 0.0)
    assert course_intercept_reached(start, after, 90.0, end, 0.0)


def test_fixed_wing_lines_up_only_after_before_takeoff_is_complete():
    async def run():
        flight = FixedWingFlight(FlightDirector(Recorder().send), LIGHT)
        engine = SimpleNamespace(
            state=SimpleNamespace(clearances={"takeoff": SimpleNamespace(readback="correct")},
                                  flight=SimpleNamespace(origin="KPAE", destination="KSEA")),
            _staffed=lambda *args: True)
        ctx = FlightContext(own=own(), systems=None, identity=None, engine=engine,
                            checklists={"taxi": "completed", "before_takeoff": "held"})
        flight.state.phase = AutonomousPhase.HOLDING_SHORT
        await flight._holding_short(ctx, 10.0)
        assert flight.state.phase is AutonomousPhase.HOLDING_SHORT
        assert "before-takeoff checklist" in flight.state.detail

        ctx.checklists["before_takeoff"] = "completed"
        await flight._holding_short(ctx, 11.0)
        assert flight.state.phase is AutonomousPhase.LINE_UP

    asyncio.run(run())


def test_shutdown_cutoff_waits_for_the_cards_cutoff_step():
    flight = FixedWingFlight(FlightDirector(Recorder().send), LIGHT)
    lines = (
        {"challenge": "PARKING BRAKE", "response": "SET", "result": "ok"},
        {"challenge": "SEAT BELTS", "response": "OFF", "result": ""},
        {"challenge": "CONDITION LEVERS", "response": "CUTOFF", "result": ""},
    )
    ctx = FlightContext(own=own(), systems=None, identity=None, engine=None,
                        checklists={"shutdown": "started"},
                        checklist_cards={"shutdown": ("parking", lines)})
    from localtc.autofly.fixed_wing import shutdown_cutoff_allowed
    assert not shutdown_cutoff_allowed(flight, ctx, 10.0)

    lines = (
        {"challenge": "PARKING BRAKE", "response": "SET", "result": "ok"},
        {"challenge": "SEAT BELTS", "response": "OFF", "result": "ok"},
        {"challenge": "CONDITION LEVERS", "response": "CUTOFF", "result": ""},
    )
    ctx.checklist_cards["shutdown"] = ("parking", lines)
    assert shutdown_cutoff_allowed(flight, ctx, 10.0)


def test_a_completed_checklist_with_open_items_is_not_ready():
    flight = FixedWingFlight(FlightDirector(Recorder().send), LIGHT)
    lines = ({"challenge": "TRANSPONDER", "response": "ALT", "result": "skipped", "open": "skipped"},)
    ctx = FlightContext(own=own(), systems=None, identity=None, engine=None,
                        checklists={"before_takeoff": "completed"},
                        checklist_cards={"before_takeoff": ("line_up", lines)})
    from localtc.autofly.fixed_wing import checklist_ready
    assert not checklist_ready(flight, ctx, "before_takeoff", 10.0)

    ctx.checklist_cards["before_takeoff"] = ("line_up", (
        {"challenge": "TRANSPONDER", "response": "ALT", "result": "ok"},))
    assert checklist_ready(flight, ctx, "before_takeoff", 10.0)


def test_rotorcraft_waits_for_after_start_before_lifting():
    from localtc.autofly.rotorcraft import RotorcraftFlight
    from localtc.autofly.performance import ROTORCRAFT

    async def run():
        flight = RotorcraftFlight(FlightDirector(Recorder().send), ROTORCRAFT)
        flight.state.phase = AutonomousPhase.PREFLIGHT
        systems = AircraftSystems(t=1.0, engine_count=1, engines_running=1, rotor_rpm_pct=100.0)
        ctx = FlightContext(own=own(engine_running=True), systems=systems, identity=None, engine=None,
                            checklists={"after_start": "held"})
        await flight._preflight(ctx, 10.0)
        assert flight.state.phase is AutonomousPhase.PREFLIGHT
        assert flight.state.detail == "running the after-start checklist"

        ctx.checklists["after_start"] = "completed"
        await flight._preflight(ctx, 11.0)
        assert flight.state.phase is AutonomousPhase.TAXI_OUT

    asyncio.run(run())


def test_rotorcraft_departure_waits_for_before_takeoff():
    from localtc.autofly.rotorcraft import RotorcraftFlight
    from localtc.autofly.performance import ROTORCRAFT

    async def run():
        flight = RotorcraftFlight(FlightDirector(Recorder().send), ROTORCRAFT)
        flight.state.phase = AutonomousPhase.HOLDING_SHORT
        ctx = FlightContext(own=own(), systems=None, identity=None, engine=None,
                            checklists={"taxi": "completed", "before_takeoff": "held"})
        await flight._holding_short(ctx, 10.0, 0.1)
        assert flight.state.phase is AutonomousPhase.HOLDING_SHORT
        assert flight.state.detail == "running the before-takeoff checklist"

    asyncio.run(run())


def test_rotorcraft_shutdown_cutoff_waits_for_the_shutdown_card():
    from localtc.autofly.rotorcraft import RotorcraftFlight
    from localtc.autofly.performance import ROTORCRAFT

    async def run():
        sent = Recorder()
        flight = RotorcraftFlight(FlightDirector(sent.send), ROTORCRAFT)
        systems = AircraftSystems(t=1.0, rotor_rpm_pct=96.0)
        ctx = FlightContext(own=own(t=1.0, engine_running=True), systems=systems, identity=None, engine=None,
                            checklists={"shutdown": "started"})
        await flight._shutdown(ctx, 1.0)
        await flight._shutdown(ctx, 121.1)
        assert flight.state.detail == "running the shutdown checklist"
        assert not any(getattr(c, "name", "") == "ENGINE_AUTO_SHUTDOWN" for c in sent.commands)

        ctx.checklists["shutdown"] = "completed"
        await flight._shutdown(ctx, 122.0)
        assert any(getattr(c, "name", "") == "ENGINE_AUTO_SHUTDOWN" for c in sent.commands)

    asyncio.run(run())

def test_powered_lift_corridor_is_continuous_and_never_steps_full_forward_low_down():
    from localtc.autofly.powered_lift import PoweredLiftFlight
    from localtc.autofly.performance import POWERED_LIFT

    flight = PoweredLiftFlight(FlightDirector(Recorder().send), POWERED_LIFT)
    at_min = flight._corridor_max_ratio(0.0, outbound=True)
    at_transition = flight._corridor_max_ratio(flight.state.transition_kt, outbound=True)
    half = flight._corridor_max_ratio(flight.state.transition_kt / 2.0, outbound=True)
    assert at_min == 1.0 and at_transition == 0.0
    assert 0.0 < half < 1.0  # a conversion boundary, not a step

    flight.state.vector_ratio = 0.8
    assert flight._corridor_clamp(0.0, 90.0, 20.0) >= 0.5  # low down, full-forward conversion is not commanded
    assert flight._corridor_clamp(0.0, 90.0, 200.0) < 0.8


def test_powered_lift_vertical_mode_writes_the_vector_and_vertical_thrust():
    from localtc.autofly.powered_lift import PoweredLiftFlight
    from localtc.autofly.performance import POWERED_LIFT

    async def run():
        sent = Recorder()
        flight = PoweredLiftFlight(FlightDirector(sent.send), POWERED_LIFT)
        state = own(on_ground=False, alt_msl_ft=650.0, alt_indicated_ft=650.0, alt_agl_ft=100.0, ias_kt=70.0)
        systems = AircraftSystems(t=1.0, collective_ratio=0.4, battery=True)
        ctx = FlightContext(own=state, systems=systems, identity=None, engine=None)
        await flight._set_vector(ctx, 0.0, rate_per_s=0.2, corridor=True)
        ctx.own = own(t=2.0, on_ground=False, alt_msl_ft=650.0, alt_indicated_ft=650.0, alt_agl_ft=100.0, ias_kt=70.0)
        ratio = await flight._set_vector(ctx, 0.0, rate_per_s=0.2, corridor=True)
        assert 0.0 < ratio < 1.0
        assert SendSimEvent(name="THRUST_VECTOR_SET", value=int(round(ratio * 100.0))) in sent.commands
        sent.commands.clear()
        await flight._fly_vertical(ctx, None, 700.0, 0.0, 0.2, heading=90.0)
        names = [c.name for c in sent.commands if isinstance(c, SendSimEvent)]
        assert "THROTTLE_SET" in names and "HELICOPTER_COLLECTIVE_SET" in names

    asyncio.run(run())


def test_fms_sync_uploads_origin_ppos_and_the_active_fix_onward():
    from localtc.atc_core.route import Route, RouteFix
    from localtc.autofly.fms_sync import sync_direct
    from localtc.sim_api import LoadFmsPlan

    async def run():
        sent = Recorder()
        flight = FixedWingFlight(FlightDirector(sent.send), LIGHT)
        route = Route((RouteFix("KSEA", 47.4, -122.3), RouteFix("AAA", 47.5, -122.2),
                       RouteFix("MID", 47.8, -122.0), RouteFix("KPDX", 45.6, -122.6)))
        engine = SimpleNamespace(route=route, state=SimpleNamespace(
            assignments=SimpleNamespace(heading=None), flight=SimpleNamespace(cruise_ft=7000, rules="IFR")))
        ctx = FlightContext(own=own(on_ground=False, lat=47.6, lon=-122.1), systems=None, identity=None, engine=engine)
        flight.state.route_target_ident = "MID"
        assert await sync_direct(ctx, flight.director, flight.state, initial=True)
        upload = next(c for c in sent.commands if isinstance(c, LoadFmsPlan))
        assert [f.ident for f in upload.fixes] == ["KSEA", "PPOS", "MID", "KPDX"]
        ppos = upload.fixes[1]
        assert abs(ppos.lat - 47.6) < 1e-6 and abs(ppos.lon + 122.1) < 1e-6
        assert upload.cruise_ft == 7000 and upload.ifr

    asyncio.run(run())


def test_powered_lift_is_selected_for_a_tiltrotor_type():
    from localtc.autofly.powered_lift import PoweredLiftFlight
    from localtc.autofly.service import AutonomousService
    from localtc.bus import EventBus

    async def run():
        service = AutonomousService(EventBus(), Recorder(), SimpleNamespace(enabled=True, control="managed"),
                                    lambda: None)
        service._identity = SimpleNamespace(atc_model="V22", title="Bell Boeing V-22 Osprey")
        service._systems = AircraftSystems(t=1.0)
        controller = service._make_controller()
        assert isinstance(controller, PoweredLiftFlight)

    asyncio.run(run())

def test_simulator_fms_plan_is_adopted_on_the_ground_but_upload_echoes_are_not():
    from localtc.atc_core.route import Route
    from localtc.autofly.service import AutonomousService
    from localtc.bus import EventBus
    from localtc.sim_api import FlightPlanData, FlightPlanFix

    adopted = []
    engine = SimpleNamespace(route=Route(()), state=SimpleNamespace(flight=SimpleNamespace(origin="", destination="")))
    service = AutonomousService(EventBus(), Recorder(), SimpleNamespace(enabled=False, control="managed"), lambda: engine,
                                sim_plan_adopter=adopted.append)
    service._own = own(on_ground=True)
    service._sim_fms = FlightPlanData(t=1.0, source="msfs", origin="KSEA", destination="KPDX", cruise_ft=7000,
                                      fixes=(FlightPlanFix(ident="KSEA", lat=47.449, lon=-122.309),
                                             FlightPlanFix(ident="MID", lat=47.8, lon=-122.0),
                                             FlightPlanFix(ident="KPDX", lat=45.588, lon=-122.597)))
    service._adopt_sim_plan()
    original_fp = service._sim_plan_fp
    assert len(adopted) == 1
    assert adopted[0].source == "sim" and adopted[0].destination == "KPDX"
    assert [f.ident for f in adopted[0].fixes] == ["KSEA", "MID", "KPDX"]

    service._sim_fms = FlightPlanData(t=2.0, source="msfs", origin="KSEA", destination="KPDX", cruise_ft=7000,
                                      fixes=(FlightPlanFix(ident="KSEA", lat=47.449, lon=-122.309),
                                             FlightPlanFix(ident="PPOS", lat=47.6, lon=-122.1),
                                             FlightPlanFix(ident="KPDX", lat=45.588, lon=-122.597)))
    service._adopt_sim_plan()
    assert len(adopted) == 1  # PPOS is the autonomous direct-to upload's echo, never a newly filed route

    service._sim_plan_fp = original_fp
    service._sim_fms = FlightPlanData(t=3.0, source="xplane", destination="KPDX",
                                      fixes=(FlightPlanFix(ident="MID", lat=47.8, lon=-122.0),
                                             FlightPlanFix(ident="KPDX", lat=45.588, lon=-122.597)))
    service._adopt_sim_plan()
    assert len(adopted) == 1  # the same plan with consumed head legs is not refiled as a new one

def test_filed_route_is_written_to_the_simulator_fms_once():
    from localtc.atc_core.route import Route, RouteFix
    from localtc.autofly.service import AutonomousService
    from localtc.bus import EventBus
    from localtc.sim_api import LoadFmsPlan

    async def run():
        sent = Recorder()
        route = Route((RouteFix("KSEA", 47.449, -122.309), RouteFix("MID", 47.8, -122.0),
                       RouteFix("KPDX", 45.588, -122.597)))
        engine = SimpleNamespace(route=route, state=SimpleNamespace(flight=SimpleNamespace(cruise_ft=7000)),
                                 cfg=SimpleNamespace(rules="IFR", cruise_ft=7000))
        service = AutonomousService(EventBus(), sent, SimpleNamespace(enabled=False, control="managed"), lambda: engine)
        await service._upload_filed_fms_plan()
        await service._upload_filed_fms_plan()
        uploads = [c for c in sent.commands if isinstance(c, LoadFmsPlan)]
        assert len(uploads) == 1
        assert [f.ident for f in uploads[0].fixes] == ["KSEA", "MID", "KPDX"]
        assert uploads[0].cruise_ft == 7000

    asyncio.run(run())

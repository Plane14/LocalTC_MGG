import asyncio
import random
from types import SimpleNamespace

from localtc.autofly.director import FlightDirector, axis_value
from localtc.atc_core.engine import AtcEngine, EngineConfig
from localtc.autofly.fixed_wing import ChainPlan, FixedWingFlight, FlightContext, aircraft_type_code, choose_chain_destination, clearance_ok
from localtc.autofly.performance import LIGHT, classify
from localtc.sim_api import AircraftSystems, OwnshipState, SendSimEvent, SetSimVar
from localtc.sim_bridge.xplane.controls import Press, Write, translate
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
        ctx = FlightContext(own=own(engine_running=True), systems=None, identity=None, engine=engine)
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
    assert reset_engine_for_chain(engine, ChainPlan("LEBL", "LEMD", 32000))
    assert engine is original
    assert engine.cfg.origin == "LEBL" and engine.cfg.destination == "LEMD"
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
    assert a320.rotate_kt == 140.0
    assert a320.climb_fpm == 2500.0
    assert a320.cruise_kt == 290.0
    assert a320.range_nm == 2700.0
    assert a320.approach_kt == 137.0

    c172 = performance_for("C172", "Cessna 172")
    assert c172.rotate_kt == 55.0
    assert c172.cruise_kt == 115.0
    assert c172.approach_kt == 65.0
    assert c172.range_nm == 430.0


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
    plan = ChainPlan(origin="LEBL", destination="LEMD", cruise_ft=31000, distance_nm=250.0)
    assert reset_engine_for_chain(engine, plan)
    assert engine is before
    assert engine.cfg.origin == "LEBL" and engine.cfg.destination == "LEMD"
    assert engine.state.flight.destination == "LEMD"
    assert engine.managed_traffic is marker
    assert not engine.state.clearances

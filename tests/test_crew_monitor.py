"""The copilot speaking first (crew.monitor): callouts from the sim, relays from ATC, reminders for what the captain
missed, its own side of the cockpit done by itself, never over ATC, as much as the verbosity asks for."""

from types import SimpleNamespace

import pytest

from localtc.atc_core.readback.interpreter import PendingReadback
from localtc.atc_core.session import Assignments, Clearance, CommsState
from localtc.config import PlanPerf
from localtc.crew.monitor import spoken
from localtc.crew.personalities import ways_of
from localtc.crew.pm import PilotMonitoring
from localtc.crew.profiles import load_all
from localtc.sim_api import (
    AircraftIdentity,
    AircraftSystems,
    AircraftVars,
    AtcTransmission,
    ChecklistState,
    CrewAction,
    CrewSpeech,
    IntercomHeard,
    OwnshipState,
    PhaseChanged,
    SendSimEvent,
    SetSimVar,
)

PROFILES = load_all()


def own(t: float, **overrides) -> OwnshipState:
    fields = dict(t=t, lat=47.0, lon=-122.0, alt_msl_ft=400.0, alt_indicated_ft=400.0, alt_agl_ft=0.0,
                  altimeter_inhg=29.92, hdg_mag=90.0, hdg_true=90.0, ias_kt=0.0, gs_kt=0.0, vs_fpm=0.0,
                  on_ground=True, squawk="4553", xpdr_mode="alt", com1_mhz=124.35, com2_mhz=121.5, flaps_index=1,
                  gear_down=True, engine_running=True)
    fields.update(overrides)
    return OwnshipState(**fields)


def systems(t: float, **overrides) -> AircraftSystems:
    fields = dict(t=t, flaps_positions=4, gear_pct=100.0, engines_running=2, light_beacon=True, light_nav=True)
    fields.update(overrides)
    return AircraftSystems(**fields)


class FakeEngine:
    """What the copilot reads of ATC: the flight, the clearances, the assignments."""

    def __init__(self) -> None:
        self.state = SimpleNamespace(
            flight=SimpleNamespace(callsign=None, origin="KSEA", destination="KPDX", cruise_ft=35000, rules="IFR",
                                   aircraft_type="A20N"),
            assignments=Assignments(squawk="4553"), clearances={}, comms=CommsState(), pending=None, issued={},
            phase="PARKED")
        self.cfg = SimpleNamespace(sid="")
        self.facilities = []
        self.route = SimpleNamespace(descent_distance_nm=lambda *a: 100.0)

    def geometry(self, icao):
        return None

    def current_atis(self, icao, kind=None):
        return None

    def clear(self, kind: str) -> None:
        self.state.clearances[kind] = Clearance(kind=kind, instruction_id=kind, controller="tower", issued_t=0.0)


def crew(engine=None, **kw) -> PilotMonitoring:
    pm = PilotMonitoring(engine or FakeEngine(), profiles=PROFILES, **kw)
    pm.observe(AircraftIdentity(t=0.0, title="Airbus A319", atc_model="A319"))
    return pm


def said(outputs) -> list[str]:
    return [o.text for o in outputs if isinstance(o, CrewSpeech)]


def fly(pm: PilotMonitoring, states) -> list:
    out = []
    for ev in states:
        out += pm.observe(ev)
    return out


def test_the_takeoff_speed_calls_v1_and_rotate():
    """One hundred knots, V1 and rotate from the plan's speeds (the pilots asked for them)."""
    pm = crew(perf=PlanPerf(v1=140, vr=145, v2=150), plan_source="simbrief")
    pm.observe(PhaseChanged(t=0.5, previous="RUNWAY_HOLD", phase="TAKEOFF"))
    pm.observe(systems(0.6))
    out = fly(pm, [own(1 + i, on_runway=True, ias_kt=ias, gs_kt=ias) for i, ias in enumerate(range(20, 160, 10))])
    words = said(out)
    assert "One hundred knots." in words and "Eighty knots." not in words  # Airbus: 100 knots
    assert any(w.startswith(ways_of("V1.")) for w in words) and any(w.startswith(ways_of("Rotate.")) for w in words)


def test_v1_and_rotate_the_same_is_called_rotate_alone():
    pm = crew(perf=PlanPerf(v1=140, vr=141, v2=150), plan_source="simbrief")
    pm.observe(PhaseChanged(t=0.5, previous="RUNWAY_HOLD", phase="TAKEOFF"))
    pm.observe(systems(0.6))
    words = said(fly(pm, [own(1 + i, on_runway=True, ias_kt=ias, gs_kt=ias) for i, ias in enumerate(range(20, 160, 10))]))
    assert any(w.startswith(ways_of("Rotate.")) for w in words)
    assert not any("V1" in w for w in words)


def test_positive_rate_then_the_copilot_raises_the_gear_itself():
    pm = crew()
    pm.observe(PhaseChanged(t=0.5, previous="TAKEOFF", phase="DEPARTURE"))
    pm.observe(systems(0.6))
    out = fly(pm, [own(1, on_ground=True, ias_kt=150, gs_kt=150)]
              + [own(2 + i, on_ground=False, alt_agl_ft=40 + 60 * i, alt_indicated_ft=440 + 60 * i, vs_fpm=1800,
                     ias_kt=155, gs_kt=155) for i in range(14)])
    assert "Positive rate." in said(out)
    assert any(isinstance(o, SendSimEvent) and o.name == "GEAR_UP" for o in out)
    assert "Gear up." not in said(out)  # said once the gear's seen coming up, not as the lever's sent
    assert said(pm.observe(systems(16.5, gear_pct=0.6))) == ["Gear up."]


def test_a_switch_that_doesnt_move_is_asked_of_the_pilot_not_said_as_done():
    """"Ten thousand. Seatbelt sign off." was said as the switch was sent, then "Seatbelt sign off sent, but I can't
    see it on this aircraft. Check it." The call waits for the switch; the pilot's asked for one that didn't move."""
    from localtc.crew.pm import CHECK_S

    pm = crew()
    pm.observe(PhaseChanged(t=0.5, previous="TAKEOFF", phase="DEPARTURE"))
    pm.observe(systems(0.6, seatbelt=True))
    out = fly(pm, [own(1 + i, on_ground=False, alt_agl_ft=9000 + 200 * i, alt_indicated_ft=9500 + 200 * i,
                       alt_msl_ft=9500 + 200 * i, vs_fpm=2000, ias_kt=250, gs_kt=250, flaps_index=0, gear_down=False)
                   for i in range(6)])
    assert any(isinstance(o, CrewAction) and o.action == "seatbelt" and o.outcome == "sent" for o in out)
    assert not any("Seatbelt" in w for w in said(out))
    late = said(pm.observe(own(7 + CHECK_S, on_ground=False, alt_agl_ft=11000, alt_indicated_ft=11500, alt_msl_ft=11500,
                               vs_fpm=2000, ias_kt=250, gs_kt=250, flaps_index=0, gear_down=False)))
    assert late == ["Ten thousand. I couldn't get seatbelt sign off from here. Can you do it?"]


def test_the_pilots_own_gear_call_comes_first():
    pm = crew()
    pm.observe(PhaseChanged(t=0.5, previous="TAKEOFF", phase="DEPARTURE"))
    pm.observe(systems(0.6))
    fly(pm, [own(1, ias_kt=150, gs_kt=150), own(2, on_ground=False, alt_agl_ft=50, vs_fpm=1800, ias_kt=155)])
    pm.observe(IntercomHeard(t=2.5, text="gear up"))
    out = fly(pm, [own(3 + i, on_ground=False, alt_agl_ft=100 + 60 * i, vs_fpm=1800, ias_kt=155) for i in range(6)])
    assert [o for o in out if isinstance(o, SendSimEvent) and o.name == "GEAR_UP"] == []  # done once, by the pilot's call


def test_with_calls_only_the_copilot_touches_nothing():
    pm = crew(hands="calls")
    pm.observe(PhaseChanged(t=0.5, previous="TAKEOFF", phase="DEPARTURE"))
    pm.observe(systems(0.6))
    out = fly(pm, [own(1, ias_kt=150, gs_kt=150)]
              + [own(2 + i, on_ground=False, alt_agl_ft=40 + 80 * i, vs_fpm=1800, ias_kt=155) for i in range(10)])
    assert not [o for o in out if isinstance(o, SendSimEvent)]
    assert "Gear's still down." in said(out)


def test_never_over_atc_but_safety_cuts_in():
    pm = crew()
    pm.observe(systems(0.1))
    pm.observe(own(0.2))
    pm.observe(AtcTransmission(t=1.0, station="Seattle Tower", frequency_mhz=119.9, controller="tower",
                               text="Alaska 123, wind 160 at 8, runway 16L, cleared for takeoff, and a long tail of words."))
    pm.monitor._call("routine", 2, 1.0, "Something routine.")
    pm.monitor._call("safety", 3, 1.0, "Config!")
    assert said(pm.observe(own(1.5))) == ["Config!"]
    assert said(pm.observe(own(2.5))) == []  # ATC is still talking
    assert "Something routine." in said(fly(pm, [own(4 + i) for i in range(12)]))


@pytest.mark.parametrize("verbosity, heard", [("quiet", 0), ("standard", 1), ("chatty", 1)])
def test_verbosity(verbosity, heard):
    engine = FakeEngine()
    engine.clear("landing")
    pm = crew(engine, verbosity=verbosity)
    pm.observe(PhaseChanged(t=0.5, previous="ARRIVAL", phase="APPROACH"))
    pm.observe(systems(0.6, flaps_positions=4))
    stable = dict(on_ground=False, gear_down=True, flaps_index=4, vs_fpm=-750, ias_kt=140)
    out = fly(pm, [own(1 + i, alt_agl_ft=1100 - 20 * i, **stable) for i in range(12)])
    assert len([w for w in said(out) if w in ("One thousand, stable.", "Thousand, stable.")]) == heard


def test_not_configured_at_a_thousand_and_not_cleared_at_five_hundred():
    pm = crew(verbosity="quiet")  # safety calls come whatever the verbosity
    pm.observe(PhaseChanged(t=0.5, previous="ARRIVAL", phase="APPROACH"))
    pm.observe(systems(0.6, flaps_positions=4))
    descent = dict(on_ground=False, vs_fpm=-800, ias_kt=140)
    out = fly(pm, [own(1 + i, alt_agl_ft=1100 - 50 * i, gear_down=False, flaps_index=2, **descent) for i in range(14)])
    words = said(out)
    assert "Gear! We're not down!" in words
    assert any(w.startswith("One thousand, not stable: gear, flaps") for w in words)
    assert "We're not cleared to land!" in words


def test_an_aircraft_without_a_type_checklist_gets_its_class_flow():
    """Meridian's class cards are the floor: a type with no card of its own is not left without checklist discipline."""
    pm = PilotMonitoring(FakeEngine(), profiles=PROFILES)
    pm.observe(AircraftIdentity(t=0.0, title="Concorde", atc_model="CONC"))
    pm.observe(PhaseChanged(t=0.5, previous="TAXI_OUT", phase="RUNWAY_HOLD"))
    fly(pm, [own(1 + i) for i in range(40)])
    answer = said(pm.observe(IntercomHeard(t=50, text="before takeoff checklist")))
    assert answer and answer != ["I don't have a checklist for this aircraft."]


def test_an_aircrafts_own_type_checklist_beats_the_family_one():
    """The A320neo's own checklist (flightchecklist.app's) outranks the A320 family's: the closest match wins."""
    pm = PilotMonitoring(FakeEngine(), profiles=PROFILES)
    pm.observe(AircraftIdentity(t=0.0, title="Airbus A320neo", atc_model="A20N"))
    pm.observe(PhaseChanged(t=0.5, previous="TAXI_OUT", phase="RUNWAY_HOLD"))
    out = pm.observe(IntercomHeard(t=2, text="before takeoff checklist"))
    assert " ".join(said(out)).startswith("Before takeoff checklist. Flight controls?")


def test_the_airbus_line_up_checklist_is_its_real_one_challenge_and_response():
    """The A320's own normal checklist (the QRH's): its items read in order, the captain's asked and waited for
    (the transponder's mode too: the copilot only does its code)."""
    pm = crew(perf=PlanPerf(takeoff_flaps="1+F"))
    pm.observe(PhaseChanged(t=0.5, previous="TAXI_OUT", phase="RUNWAY_HOLD"))
    pm.observe(systems(0.6))
    pm.observe(own(1, flaps_index=1, xpdr_mode="on"))
    out = pm.observe(IntercomHeard(t=2, text="line up checklist"))
    assert " ".join(said(out)) == "Line-up checklist. Takeoff runway?"
    states = [o for o in out if isinstance(o, ChecklistState)]
    assert states and states[0].status == "started" and "QRH" in states[0].source
    out = pm.observe(IntercomHeard(t=3, text="one six right, both"))
    assert " ".join(said(out)) == "TCAS?"
    assert not [o for o in out if isinstance(o, SetSimVar) and o.name == "TRANSPONDER STATE:1"]
    assert said(pm.observe(IntercomHeard(t=3.5, text="TA RA"))) == ["Packs 1 and 2?"]
    out = pm.observe(IntercomHeard(t=4, text="on"))
    assert said(out) == ["Line-up checklist complete."]
    assert [o.status for o in out if isinstance(o, ChecklistState)][-1] == "completed"


def test_an_item_the_aircraft_shows_wrong_holds_the_checklist():
    pm = crew()
    pm.observe(PhaseChanged(t=0.5, previous="PARKED", phase="PARKED"))
    pm.observe(systems(0.6, light_beacon=False))
    pm.observe(own(1, parking_brake=False))
    assert said(pm.observe(IntercomHeard(t=2, text="before start checklist")))[0] == "Before start checklist. Parking brake?"
    out = pm.observe(IntercomHeard(t=3, text="set"))
    assert said(out) == ["Parking brake shows released. Holding the checklist till it's right."]
    out = fly(pm, [own(4 + i, parking_brake=True) for i in range(6)])
    assert " ".join(said(out)).startswith("Parking brake, set. Takeoff speeds and thrust?")
    out = pm.observe(IntercomHeard(t=20, text="skip"))
    assert " ".join(said(out)).startswith("Skipped.")


def test_the_checklist_can_be_paused_and_resumed():
    pm = crew()
    pm.observe(PhaseChanged(t=0.5, previous="PARKED", phase="PARKED"))
    pm.observe(systems(0.6))
    pm.observe(own(1, parking_brake=True))
    pm.observe(IntercomHeard(t=2, text="before start checklist"))
    assert said(pm.observe(IntercomHeard(t=3, text="hold the checklist"))) == ["Before start checklist on hold."]
    assert said(pm.observe(IntercomHeard(t=9, text="resume the checklist")))[0].startswith("Before start checklist, continuing.")



def test_a_handoff_leaves_the_pilots_radio_alone_and_reminds_only_when_late():
    engine = FakeEngine()
    pm = crew(engine)
    pm.observe(systems(0.1))
    pm.observe(own(0.2, on_ground=False, alt_indicated_ft=8000, alt_agl_ft=7500, ias_kt=250, gs_kt=250, flaps_index=0,
                   gear_down=False))
    engine.state.comms.expected = SimpleNamespace(station="Seattle Center", mhz=128.5, controller="center")
    pm.observe(AtcTransmission(t=1.0, station="Seattle Departure", frequency_mhz=119.2, controller="departure",
                               instruction_id="departure.handoff_center", text="Alaska 123, contact Seattle Center 128.5."))
    out = fly(pm, [own(2 + i, on_ground=False, alt_indicated_ft=8000, alt_agl_ft=7500, ias_kt=250, gs_kt=250,
                       flaps_index=0, gear_down=False) for i in range(8)])
    assert not [o for o in out if isinstance(o, SendSimEvent)] and not said(out)  # the radios are the pilot's
    out = fly(pm, [own(70 + i, on_ground=False, alt_indicated_ft=8000, alt_agl_ft=7500, ias_kt=250, gs_kt=250,
                       flaps_index=0, gear_down=False) for i in range(10)])
    assert not said(out)  # a minute isn't late: the pilot may be busy (it nagged after one)
    out = fly(pm, [own(190 + i, on_ground=False, alt_indicated_ft=8000, alt_agl_ft=7500, ias_kt=250, gs_kt=250,
                       flaps_index=0, gear_down=False) for i in range(10)])
    assert "We should be with Seattle Center on 128.5 by now." in said(out)


def test_the_parking_brake_and_the_lights_are_the_captains_the_copilot_only_says():
    engine = FakeEngine()
    pm = crew(engine)
    pm.monitor.f.landing_t = 10.0
    pm.observe(PhaseChanged(t=11, previous="LANDING", phase="TAXI_IN"))
    pm.observe(systems(12, engines_running=2, light_beacon=True))
    pm.observe(own(13, parking_brake=False))
    out = pm.observe(systems(20, engines_running=0, light_beacon=True))
    out += fly(pm, [own(21 + i, parking_brake=False) for i in range(30)])
    assert any(s in ("Parking brake?", "Parking brake on?", "Brakes set?") for s in said(out))  # (in one of its wordings)
    assert not [o for o in out if isinstance(o, SendSimEvent) and o.name == "PARKING_BRAKE_SET"]
    assert not [o for o in out if isinstance(o, SendSimEvent) and o.name == "BEACON_LIGHTS_SET"]  # the captain's too


def test_each_call_once():
    pm = crew()
    cruise = dict(on_ground=False, alt_indicated_ft=35000, alt_agl_ft=34000, ias_kt=270, gs_kt=450, flaps_index=0, gear_down=False)
    out = fly(pm, [PhaseChanged(t=0.5, previous="DEPARTURE", phase="CRUISE"), own(1, **cruise),
                   PhaseChanged(t=5.5, previous="DEPARTURE", phase="CRUISE")]
              + [own(6 + i, **cruise) for i in range(20)])
    level = (*ways_of("Level at FL350."), *ways_of("Top of climb, level FL350."))  # (in one of its wordings)
    assert sum(said(out).count(w) for w in set(level)) == 1


def test_the_fuel_is_checked_against_the_plan_once_the_engines_start():
    """Not in the greeting (an add-on's tanks are filled after the flight loads: 2,000 kilos "on board" at the
    gate), and only when it's off."""
    engine = FakeEngine()
    pm = crew(engine, perf=PlanPerf(block_fuel_lb=20000), plan_source="simbrief")
    pm.observe(systems(0.5, engines_running=0))
    out = fly(pm, [own(1 + i, fuel_lb=4500, engine_running=False) for i in range(26)])
    greeting = said(out)[0]
    assert "KSEA to KPDX" in greeting and "pounds" not in greeting and "fuel" not in greeting.lower()
    pm.observe(own(29, fuel_lb=17000))  # fuelled at the gate
    out = pm.observe(systems(30, engines_running=1))
    out += fly(pm, [own(31 + i, fuel_lb=17000) for i in range(30)])
    assert "Fuel's 17,000 pounds, 3,000 pounds under the plan's block." in said(out)
    pm2 = crew(FakeEngine(), perf=PlanPerf(block_fuel_lb=20000), plan_source="simbrief")
    pm2.observe(systems(0.5, engines_running=0))
    pm2.observe(own(1, fuel_lb=19800, engine_running=False))
    out = pm2.observe(systems(2, engines_running=1)) + fly(pm2, [own(3 + i, fuel_lb=19800) for i in range(40)])
    assert not [w for w in said(out) if "Fuel" in w]  # it matches: nothing said


def test_a_readback_left_waiting_is_atcs_business():
    engine = FakeEngine()
    pm = crew(engine)
    pm.observe(own(0.1, on_ground=False, alt_indicated_ft=12000, alt_agl_ft=11000))
    engine.state.pending = PendingReadback(instruction_id="common.climb", controller="center", expected={}, required=(),
                                           issued_t=1.0)
    pm.observe(AtcTransmission(t=1.0, station="Seattle Center", frequency_mhz=128.5, controller="center",
                               instruction_id="common.climb", text="Alaska 123, climb and maintain FL240."))
    out = fly(pm, [own(2 + i, on_ground=False, alt_indicated_ft=12000, alt_agl_ft=11000) for i in range(40)])
    assert not [w for w in said(out) if "readback" in w]  # ATC asks for it itself; the copilot doesn't nag


def test_briefing_and_status_on_request():
    engine = FakeEngine()
    engine.state.assignments = Assignments(squawk="4553", altitude_ft=5000, departure_runway="16L")
    pm = crew(engine, perf=PlanPerf(v1=140, vr=145, v2=150, takeoff_flaps="1+F"))
    pm.observe(own(1))
    text = " ".join(said(pm.observe(IntercomHeard(t=2, text="brief the departure"))))
    assert text.startswith("Departure briefing. KSEA runway 16L, initial 5,000, squawk 4553.")
    assert "V1 140, rotate 145, V2 150." in text and "Flaps 1 plus F." in text
    assert said(pm.observe(IntercomHeard(t=3, text="quiet please"))) == ["Copy, only what matters."]
    assert pm.monitor.verbosity == "quiet"


def test_the_words_as_said():
    assert spoken("Level at FL350.") == "Level at flight level three five zero."
    assert spoken("Squawk 4157 set.") == "Squawk four one five seven set."
    assert spoken("Seattle Center, 128.5, in standby.") == "Seattle Center, one two eight point five, in standby."
    assert spoken("Transition level, QNH 1013 set.") == "Transition level, Q N H one zero one three set."
    assert spoken("Departing KSEA.", ("KSEA",)) == "Departing kilo sierra echo alpha."
    assert spoken("Gear up.") == ""  # nothing to say differently


def test_a_whole_recorded_flight_with_the_copilot_listening():
    """San Diego to Phoenix as flown, the copilot on the radio too: what it says by itself, and never a nag."""
    from pathlib import Path

    from localtc.config import load_config, with_recorded
    from localtc.replay import Recording
    from localtc.scenario import Scenario, ScenarioMeta, run

    flight = Path(__file__).parent / "fixtures" / "real_ksan_kphx"
    cfg = with_recorded(load_config(), Recording(flight).header.config)
    scenario = Scenario(scenario=ScenarioMeta(recording=str(flight), copilot="full"), flight=cfg.flight, atc=cfg.atc)

    class Crew:  # made with the engine the scenario builds
        pm = None

        def observe(self, ev):
            return self.pm.observe(ev)

    listening = Crew()
    import localtc.scenario as scenarios

    real = scenarios.AtcEngine

    def engine(*a, **kw):
        made = real(*a, **kw)
        listening.pm = PilotMonitoring(made, profiles=PROFILES, radio_mode=lambda: "full")
        return made

    scenarios.AtcEngine = engine
    try:
        result = run(scenario, flight, recording=flight, crew=listening)
    finally:
        scenarios.AtcEngine = real
    words = [o.text for o in result.outputs if isinstance(o, CrewSpeech)]
    # Replayed, nothing the copilot sends ever shows in the recording: after two, it stops reaching (said once).
    assert words.count("My switches aren't reaching this aircraft. I'll leave them to you and call.") == 1
    for expected in ("Positive rate.", "Ten thousand.", "Level at FL350.", "Seventy knots."):
        ways = (*ways_of(expected), *ways_of(expected.replace("Level at", "Top of climb, level")))
        assert any(w.startswith(ways) for w in words), expected
    greeting = next(w for w in words if w.startswith(("Hi,", "Hey.", "Morning.")))  # once settled, not at once
    assert "San Diego" in greeting
    # Nothing said over and over, and no "one thousand to go" (pilots found it noise).
    assert max(words.count(w) for w in set(words)) <= 2 and "One thousand to go." not in words


def test_the_transition_is_called_and_the_altimeter_left_to_the_pilot():
    """ "Just get rid of all altimeter actions because it's so inconsistent on these planes": the copilot calls the
    transition and sets nothing."""
    pm = crew()
    pm.observe(PhaseChanged(t=0.5, previous="TAKEOFF", phase="DEPARTURE"))
    pm.observe(systems(0.6))
    out = fly(pm, [own(1 + i, on_ground=False, alt_agl_ft=17000 + 300 * i, alt_indicated_ft=17500 + 300 * i,
                       alt_msl_ft=17500 + 300 * i, vs_fpm=2000, ias_kt=280, gs_kt=280, gear_down=False, flaps_index=0)
                   for i in range(5)])
    assert "Transition, standard." in said(out)
    assert not any(getattr(o, "name", "") in ("KOHLSMAN_SET", "INSTRUMENT_QNH_CPT_PULL") for o in out)


def test_no_anti_ice_question_in_cloud():
    pm = crew()
    pm.observe(PhaseChanged(t=0.5, previous="DEPARTURE", phase="CRUISE"))
    pm.observe(systems(0.6))
    out = fly(pm, [own(1 + i, on_ground=False, alt_agl_ft=9000, alt_indicated_ft=9400, in_cloud=True,
                       temperature_c=1.0, ias_kt=250, gs_kt=250, gear_down=False, flaps_index=0) for i in range(5)])
    assert not any("anti-ice" in w for w in said(out))


def test_a_held_item_answered_with_what_the_aircraft_shows_goes_on():
    """Flaps 1+F with the plan's 2: "one plus F" is the captain's call, said once, and the checklist goes on (held, the
    answer went unheard and the checklist never moved again). "Continue the checklist" asks the held item again."""
    from localtc.crew.monitor import _says

    assert _says("1 plus f.", "1+F") and _says("Yes, that's the same thing. I said one plus F", "1+F")
    assert not _says("set", "released") and not _says("two", "1+F")
    pm = crew()
    pm.observe(PhaseChanged(t=0.5, previous="PARKED", phase="PARKED"))
    pm.observe(systems(0.6, light_beacon=False))
    pm.observe(own(1, parking_brake=False))
    pm.observe(IntercomHeard(t=2, text="before start checklist"))
    pm.observe(IntercomHeard(t=3, text="set"))  # held: it shows released
    out = pm.observe(IntercomHeard(t=5, text="can we continue the checklist?"))
    assert said(out) in (["Parking brake?"], ["Parking brake on?"], ["Brakes set?"])
    out = pm.observe(IntercomHeard(t=7, text="released"))
    assert " ".join(said(out)).startswith("Parking brake released.") and "complete" not in " ".join(said(out))


def test_taxiing_in_the_apu_is_started_then_its_bleed_put_on():
    """Started coming up to the gate, not on a timer from the landing (a minute and a half after touchdown, nowhere
    near the gate)."""
    engine = FakeEngine()
    pm = crew(engine)
    pm.observe(PhaseChanged(t=0.5, previous="LANDING", phase="TAXI_IN"))
    pm.observe(systems(0.6, apu_pct=0.0))
    out = fly(pm, [own(1 + i * 5, on_ground=True, gs_kt=15.0, alt_agl_ft=0.0) for i in range(30)])  # no gate given
    assert not set(ways_of("Starting the APU.")) & set(said(out))
    engine.assigned_gate_position = lambda: (47.0, -121.996)  # 300 m ahead
    out = fly(pm, [own(200 + i * 5, on_ground=True, gs_kt=15.0, alt_agl_ft=0.0) for i in range(3)])
    assert set(ways_of("Starting the APU.")) & set(said(out))
    assert [o for o in out if getattr(o, "name", "") in ("APU_STARTER", "AIRLINER_APU_START")]
    pm.observe(systems(260, apu_pct=1.0))
    out = fly(pm, [own(261 + i, on_ground=True, gs_kt=10.0, alt_agl_ft=0.0) for i in range(10)])
    assert "APU's running. APU bleed on." in said(out)


def test_minimums_are_called_above_the_touchdown_zone_and_can_be_the_captains():
    from localtc.crew.commands import Command, parse

    assert parse("minimums 280") == [Command("minimums", "280")]
    pm = crew()
    pm.monitor._touchdown_elev = lambda: 100.0
    assert pm.monitor.set_minimums(380) == 280  # a decision altitude: the height above the touchdown zone
    assert pm.monitor.set_minimums(250) == 250  # a height


def test_level_a_moment_in_the_climb_is_not_still_level():
    """A TCAS resolution levelled the climb at 15,700 for a few seconds: "we're cleared to 17,000, still level at
    15,700" came the first second of it. Level for a while, it's said; and no "one thousand to go" on the way."""
    engine = FakeEngine()
    engine.state.assignments.altitude_ft = 17000
    pm = crew(engine)
    pm.observe(PhaseChanged(t=0.5, previous="TAKEOFF", phase="DEPARTURE"))
    pm.monitor.f.takeoff_t = 0.0
    climb = [own(1.0 + i, on_ground=False, alt_indicated_ft=12000 + 33 * i, alt_msl_ft=12000 + 33 * i, alt_agl_ft=11500,
                 ias_kt=300, gs_kt=350, vs_fpm=2000) for i in range(130)]
    paused = [own(131.0 + i, on_ground=False, alt_indicated_ft=15700, alt_msl_ft=15700, alt_agl_ft=15200, ias_kt=300,
                  gs_kt=350, vs_fpm=0) for i in range(20)]
    words = said(fly(pm, climb + paused))
    assert not any("still level" in w for w in words) and "One thousand to go." not in words
    held = [own(151.0 + i, on_ground=False, alt_indicated_ft=15700, alt_msl_ft=15700, alt_agl_ft=15200, ias_kt=300,
                gs_kt=350, vs_fpm=0) for i in range(0, 140, 2)]
    assert any("still level at 15,700" in w for w in said(fly(pm, held)))


def test_no_turbulence_call_for_the_aircraft_being_flown_about():
    """Hands on through a TCAS resolution (the climb stopped, then 4,000 fpm): the g all over the place, "severe
    turbulence!" for it. The same bumps with the climb steady are turbulence still."""

    def flown(vs_and_g):
        pm = crew()
        pm.observe(PhaseChanged(t=0.5, previous="TAKEOFF", phase="DEPARTURE"))
        out, t = [], 1.0
        up = dict(on_ground=False, alt_agl_ft=14000, alt_indicated_ft=14000, alt_msl_ft=14000, ias_kt=280, gs_kt=330,
                  flaps_index=0, gear_down=False)
        for _ in range(40):  # climbing steadily
            pm.observe(systems(t, g_force=1.0, gear_pct=0.0))
            out += pm.observe(own(t, vs_fpm=2000, **up))
            t += 1.0
        for vs, g in vs_and_g:
            pm.observe(systems(t, g_force=g, gear_pct=0.0))
            out += pm.observe(own(t, vs_fpm=vs, **up))
            t += 2.0
        for _ in range(30):
            pm.observe(systems(t, g_force=1.0, gear_pct=0.0))
            out += pm.observe(own(t, vs_fpm=2000, **up))
            t += 1.0
        return [w for w in said(out) if "turbulence" in w.lower()]

    jolts = [1.35, 0.6, 1.2, 0.85, 1.25, 1.7, 0.9, 0.9] * 2
    assert not flown(list(zip([-100, 900, -600, -450, 0, 3800, 3900, 2200] * 2, jolts)))
    assert flown([(2000, g) for g in jolts])  # climbing on through them: the air


def test_the_brake_set_after_the_push_isnt_the_push_forgotten():
    """"We're cleared to push; parking brake's still set" came the moment the push was done and the brake set."""
    engine = FakeEngine()
    engine.clear("pushback")
    pm = crew(engine)
    pm.monitor.first_t = 0.0
    pm.observe(PhaseChanged(t=0.5, previous="PARKED", phase="PUSHBACK"))
    fly(pm, [own(1.0 + i, gs_kt=2.0, parking_brake=False) for i in range(30)])
    pm.observe(PhaseChanged(t=40.0, previous="PUSHBACK", phase="PARKED"))
    words = said(fly(pm, [own(41.0 + i * 5, parking_brake=True) for i in range(40)]))
    assert not any("parking brake's still set" in w for w in words)


def test_an_answer_of_off_is_the_brake_shown_released():
    from localtc.crew.monitor import _says

    assert _says("Off.", "released") and _says("set", "SET") and not _says("on", "released")
    assert _says("one plus F", "1+F") and _says("up", "0")


def test_the_777_is_the_triple_seven():
    from localtc.crew.monitor import _aircraft_name

    assert _aircraft_name("777-200ER PW") == "triple seven"
    assert _aircraft_name("FSLabs A321-211 - Air Canada") == "A321" and _aircraft_name("A320neo V2") == "A320neo"


def test_no_engine_failure_on_the_landing_rollout():
    """Reversers out at Denver, one reading of an engine fewer: "Engine failure! Below V1." on the landing roll."""
    pm = crew(perf=PlanPerf(v1=140, vr=145, v2=150), plan_source="simbrief")
    pm.observe(PhaseChanged(t=0.5, previous="APPROACH", phase="LANDING"))
    pm.monitor.f.landing_t = 0.6
    pm.observe(own(1, ias_kt=110, gs_kt=110, on_runway=True))
    pm.observe(systems(1.5))
    out = pm.observe(systems(2, engines_running=1)) + fly(pm, [own(3, ias_kt=100, gs_kt=100, on_runway=True)])
    assert not [w for w in said(out) if "Engine failure" in w]
    pm = crew(perf=PlanPerf(v1=140, vr=145, v2=150), plan_source="simbrief")
    pm.observe(PhaseChanged(t=0.5, previous="RUNWAY_HOLD", phase="TAKEOFF"))
    pm.observe(own(1, ias_kt=110, gs_kt=110, on_runway=True))
    pm.observe(systems(1.5))
    out = pm.observe(systems(2, engines_running=1)) + fly(pm, [own(3, ias_kt=112, gs_kt=112, on_runway=True)])
    assert any("Engine failure! Below V1." in w for w in said(out))


def test_the_seatbelt_sign_stays_on_until_the_engines_are_off_at_the_gate():
    """Stopped on a taxiway with the brake set, taxiing in: "Seatbelt sign off." It waits for the engines."""
    pm = crew(hands="pm")
    pm.monitor.f.landing_t = 1.0
    pm.observe(PhaseChanged(t=1.5, previous="LANDING", phase="TAXI_IN"))
    pm.observe(systems(2, seatbelt=True))
    out = fly(pm, [own(3 + i, parking_brake=True) for i in range(5)])
    assert not [w for w in said(out) if "Seatbelt sign off" in w]


def test_an_apu_reading_stuck_at_full_all_through_the_cruise_isnt_taken_for_a_running_apu():
    """The iniBuilds A330's read 100% from gate to gate: "APU's running" was said at the stand with it off."""
    engine = FakeEngine()
    pm = crew(engine)
    pm.observe(PhaseChanged(t=0.5, previous="DEPARTURE", phase="CRUISE"))
    pm.observe(systems(0.6, apu_pct=1.0))
    fly(pm, [own(1 + i * 60, on_ground=False, alt_agl_ft=35000, alt_indicated_ft=37000, ias_kt=260, gs_kt=480,
                 gear_down=False, flaps_index=0) for i in range(25)])
    pm.observe(PhaseChanged(t=2000, previous="LANDING", phase="TAXI_IN"))
    engine.assigned_gate_position = lambda: (47.0, -121.996)
    out = fly(pm, [own(2001 + i * 5, on_ground=True, gs_kt=15.0, alt_agl_ft=0.0) for i in range(12)])
    assert set(ways_of("Starting the APU.")) & set(said(out))
    out = fly(pm, [own(2100 + i * 10, on_ground=True, gs_kt=10.0, alt_agl_ft=0.0) for i in range(30)])
    assert "APU's running. APU bleed on." not in said(out)
    assert any("can't read it" in w for w in said(out)), said(out)


# --- a light aircraft ----------------------------------------------------------------------------------------------


def _descending_through_ten_thousand(pm, piston: bool) -> list[str]:
    pm.observe(PhaseChanged(t=0.5, previous="CRUISE", phase="ARRIVAL"))
    pm.observe(systems(0.6, seatbelt=False, piston=piston, engines_running=1))
    return said(fly(pm, [own(1 + i, on_ground=False, alt_agl_ft=10600 - 300 * i, alt_indicated_ft=11000 - 300 * i,
                             alt_msl_ft=11000 - 300 * i, vs_fpm=-800, ias_kt=140, gs_kt=150, flaps_index=0, gear_down=False)
                         for i in range(6)]))


def test_no_seatbelt_sign_and_ten_thousand_in_a_piston_single():
    """"Ten thousand. Seatbelt sign on." in a Cessna 210 on a VFR flight ("okie buddie *flips imaginary switch*")."""
    for piston in (True, False):
        pm = crew()
        heard = _descending_through_ten_thousand(pm, piston=piston)
        assert not [w for w in heard if "Seatbelt" in w] or not piston
        assert ("10k_descent" in pm.monitor.f.said) is not piston  # (the call's made, said with the next update)


def test_the_sims_overspeed_warning_isnt_believed_in_a_piston_single():
    """At FL210 the T210's warning came on at 136 knots, well in the green: "Overspeed!" five times."""
    for piston, heard in ((True, False), (False, True)):
        pm = crew()
        pm.observe(systems(0.5, piston=piston, engines_running=1))
        fly(pm, [own(1, on_ground=False, alt_agl_ft=20000, alt_indicated_ft=21000, ias_kt=136, gs_kt=200)])
        out = pm.observe(systems(2, piston=piston, engines_running=1, overspeed_warning=True))
        out += fly(pm, [own(3, on_ground=False, alt_agl_ft=20000, alt_indicated_ft=21000, ias_kt=136, gs_kt=200)])
        assert ("Overspeed!" in said(out)) is heard, piston


def test_an_engine_reading_stopped_for_a_second_isnt_a_failure():
    """The T210's engine read as stopped for a second, twice in a flight: "Engine failure!" each time."""
    pm = crew()
    pm.observe(systems(0.5, engines_running=1, piston=True))
    air = lambda t: own(t, on_ground=False, alt_agl_ft=5000, alt_indicated_ft=5500, ias_kt=110, gs_kt=110)
    out = pm.observe(air(1)) + pm.observe(systems(2, engines_running=0, piston=True)) + pm.observe(air(2.5))
    out += pm.observe(systems(3, engines_running=1, piston=True)) + fly(pm, [air(4 + i) for i in range(8)])
    assert not [w for w in said(out) if "Engine failure" in w]
    out = pm.observe(systems(20, engines_running=0, piston=True)) + fly(pm, [air(21 + i) for i in range(8)])
    assert "Engine failure!" in said(out)  # (no further systems reading: the sim sends them only on a change)


def test_auto_checklist_performs_and_verifies_the_aircrafts_authored_action():
    from localtc.crew.checklist_db import Checklist, ChecklistSet, Line

    pm = crew(checklist_mode="auto")
    card = Checklist(id="test", name="Test", phase="before_start",
                     lines=(Line("TEST SWITCH", "ON", action=("TEST_SWITCH_SET", 1)),))
    pm.monitor.set_checklists(ChecklistSet(name="Test aircraft", source="test", origin="aircraft", checklists=(card,)))
    out = pm.observe(IntercomHeard(t=2, text="before start checklist"))
    assert any(isinstance(o, SendSimEvent) and o.name == "TEST_SWITCH_SET" and o.value == 1 for o in out)
    assert pm.monitor.progress is not None and pm.monitor.progress.held
    out = fly(pm, [own(4.5), own(5.0)])
    # Nothing in the sim exposes this test item: after the action has had its moment, the card may move on.
    assert pm.monitor.progress is None
    assert any("complete" in w.lower() for w in said(out))


def test_visible_authored_action_completes_when_the_aircraft_shows_it():
    from localtc.crew.checklist_db import Checklist, ChecklistSet, Line

    pm = crew(checklist_mode="auto")
    card = Checklist(id="test", name="Test", phase="before_start",
                     lines=(Line("TEST SWITCH", "ON", condition=("L:TEST_SWITCH", "==", 1),
                                 action=("TEST_SWITCH_SET", 1)),))
    pm.monitor.set_checklists(ChecklistSet(name="Test aircraft", source="test", origin="aircraft", checklists=(card,)))
    pm.observe(IntercomHeard(t=2, text="before start checklist"))
    assert pm.monitor.progress is not None and pm.monitor.progress.held
    out = fly(pm, [AircraftVars(t=3.0, values={"L:TEST_SWITCH": 1.0}), own(4.0), own(5.0)])
    assert pm.monitor.progress is None
    assert any("complete" in w.lower() for w in said(out))


def test_auto_checklist_verifies_the_converted_cards_engine_conditions():
    from localtc.crew.checklist_db import Checklist, ChecklistSet, Line

    pm = crew(checklist_mode="auto")
    card = Checklist(id="test", name="Test", phase="before_start",
                     lines=(Line("RIGHT CONDITION LEVER", "LOW IDLE", condition=("eng2_condition_pct", "near", 50, 15)),
                            Line("RIGHT GENERATOR", "ON", condition=("eng2_generator_on", "eq", True)),
                            Line("EXTERIOR LIGHTS", "ON",
                                 condition=(("light_nav", "eq", True), ("light_beacon", "eq", True))),))
    pm.monitor.set_checklists(ChecklistSet(name="Test aircraft", source="test", origin="aircraft", checklists=(card,)))
    # Engine two's condition lever at 55% (low idle) with its generator still off: the card reads on to the
    # generator line and holds it as wrong until the aircraft shows it.
    out = fly(pm, [systems(1.0, engine_condition_ratio=(0.0, 0.55), engine_generator=(0, 0)), own(2.0)])
    out += pm.observe(IntercomHeard(t=3, text="before start checklist"))
    out += fly(pm, [systems(4.0, engine_condition_ratio=(0.0, 0.55), engine_generator=(0, 0)), own(5.0)])
    assert pm.monitor.progress is not None and pm.monitor.progress.held
    assert any("generator" in w.lower() for w in said(out))
    out = fly(pm, [systems(6.0, engine_condition_ratio=(0.0, 0.55), engine_generator=(0, 1)), own(7.0)])
    assert pm.monitor.progress is None
    assert any("complete" in w.lower() for w in said(out))


def test_auto_checklist_fixes_a_failed_check_and_holds_until_the_aircraft_shows_it():
    from localtc.crew.checklist_db import Checklist, ChecklistSet, Line

    pm = crew(checklist_mode="auto")
    card = Checklist(id="test", name="Test", phase="before_start",
                     lines=(Line("BOOST PUMPS", "ON", condition=("eng2_fuel_pump_on", "eq", True)),))
    pm.monitor.set_checklists(ChecklistSet(name="Test aircraft", source="test", origin="aircraft", checklists=(card,)))
    out = fly(pm, [systems(1.0, engine_fuel_pump=(0, 0)), own(2.0)])
    out += pm.observe(IntercomHeard(t=3, text="before start checklist"))
    # The failed check produced the pump-on event, and the line held until the sim shows it.
    assert any(isinstance(o, SendSimEvent) and o.name == "ELECT_FUEL_PUMP2_SET" and o.value == 1 for o in out)
    assert pm.monitor.progress is not None and pm.monitor.progress.held
    # The write not landing: the same fix goes out again once the line's looked for a while.
    out = fly(pm, [systems(8.0, engine_fuel_pump=(0, 0)), own(9.0)])
    assert any(isinstance(o, SendSimEvent) and o.name == "ELECT_FUEL_PUMP2_SET" for o in out)
    assert pm.monitor.progress is not None and pm.monitor.progress.held
    out = fly(pm, [systems(12.0, engine_fuel_pump=(0, 1)), own(13.0)])
    out += fly(pm, [systems(16.0, engine_fuel_pump=(0, 1)), own(17.0)])
    assert pm.monitor.progress is None
    assert any("complete" in w.lower() for w in said(out))


def test_auto_checklist_fix_uses_the_aircrafts_own_switch_command_when_its_profile_says_so():
    from localtc.crew.checklist_db import Checklist, ChecklistSet, Line

    pm = crew(checklist_mode="auto")
    pm.observe(AircraftIdentity(t=0.5, title="Beechcraft King Air C90B", atc_model="BE90"))
    card = Checklist(id="test", name="Test", phase="before_start",
                     lines=(Line("IGNITION AND ENGINE START", "OFF", condition=("eng1_ignition_on", "eq", False)),))
    pm.monitor.set_checklists(ChecklistSet(name="Test aircraft", source="test", origin="aircraft", checklists=(card,)))
    # On the C90B the check reads the aircraft's own switch position (the profile's check_vars), which the sim's
    # ignition key does not follow: switch at 1 cranks, so the card's "off" fails and the profile's own down
    # command goes out.
    out = fly(pm, [AircraftVars(t=1.0, values={"laminar/c90/powerplant/switch/ign_start_pos_L": 1.0}), own(2.0)])
    out += pm.observe(IntercomHeard(t=3, text="before start checklist"))
    assert any(isinstance(o, SendSimEvent) and "laminar/c90/powerplant/switch/ign_start_dn_L" in o.name for o in out)
    assert not any(isinstance(o, SendSimEvent) and "TURBINE_IGNITION" in o.name for o in out)
    assert pm.monitor.progress is not None and pm.monitor.progress.held
    out = fly(pm, [AircraftVars(t=8.0, values={"laminar/c90/powerplant/switch/ign_start_pos_L": 0.0}), own(9.0)])
    out += fly(pm, [own(12.0), own(13.0)])
    assert pm.monitor.progress is None
    assert any("complete" in w.lower() for w in said(out))


def test_auto_checklist_on_a_trapped_brake_sends_the_pedals_and_does_not_ask_forever():
    from localtc.crew.checklist_db import Checklist, ChecklistSet, Line

    pm = crew(checklist_mode="auto")
    card = Checklist(id="test", name="Test", phase="before_start",
                     lines=(Line("PARKING BRAKE", "RELEASED", condition=("parking_brake", "eq", False)),))
    pm.monitor.set_checklists(ChecklistSet(name="Test aircraft", source="test", origin="aircraft", checklists=(card,)))
    # A trapped-pressure hydraulic (the King Air's): the trapped pressure still shows the brake set -- nothing a
    # handle write can release -- so the fix is the toe pedals, and the check it can never satisfy is taken as read.
    out = fly(pm, [own(1.0, parking_brake=True, parking_brake_trap=True)])
    out += pm.observe(IntercomHeard(t=2, text="before start checklist"))
    assert any(isinstance(o, SendSimEvent) and o.name == "AXIS_LEFT_BRAKE_SET" and o.value == 0 for o in out)
    assert any(isinstance(o, SendSimEvent) and o.name == "AXIS_RIGHT_BRAKE_SET" and o.value == 0 for o in out)
    assert any(isinstance(o, SendSimEvent) and o.name == "PARKING_BRAKE_SET" and o.value == 0 for o in out)
    assert pm.monitor.progress is not None and pm.monitor.progress.held
    out = fly(pm, [own(6.0, parking_brake=True, parking_brake_trap=True), own(8.0)])
    assert pm.monitor.progress is None
    assert any("complete" in w.lower() for w in said(out))


def test_auto_checklist_skips_the_other_rules_items_and_resolves_the_expected_frequency():
    from localtc.crew.checklist_db import Checklist, ChecklistSet, Line

    pm = crew(checklist_mode="auto")  # the flight is IFR
    pm.engine.state.comms.expected = SimpleNamespace(station="Approach", mhz=119.1, controller="app")
    card = Checklist(id="test", name="Test", phase="descent",
                     lines=(Line("VFR ONLY ITEM", "SET", rules="vfr"),
                            Line("IFR ONLY ITEM", "SET", rules="ifr"),
                            Line("NEXT FREQUENCY", "SET", condition=("com1_standby", "eq", "$frequency")),))
    pm.monitor.set_checklists(ChecklistSet(name="Test aircraft", source="test", origin="aircraft", checklists=(card,)))
    pm.observe(systems(1.0, com1_standby_mhz=0.0))
    out = pm.observe(IntercomHeard(t=2, text="descent checklist"))
    # The VFR item was never read; the $frequency check found COM1 standby not preset and held; the IFR item read.
    assert not any("vfr only" in w.lower() for w in said(out))
    assert any("ifr only" in w.lower() for w in said(out))
    assert pm.monitor.progress is not None and pm.monitor.progress.held
    out = fly(pm, [systems(4.0, com1_standby_mhz=119.1), own(5.0), own(7.0)])
    assert pm.monitor.progress is None


def test_auto_checklist_waits_for_the_written_engine_start_threshold():
    from localtc.crew.checklist_db import Checklist, ChecklistSet, Line

    pm = crew(checklist_mode="auto")
    card = Checklist(id="test", name="Test", phase="before_start",
                     lines=(Line("ENGINE 2 FUEL LEVER", "OPEN AT 25 PERCENT N2", action=("FUEL_VALVE_ENG2", 1)),))
    pm.monitor.set_checklists(ChecklistSet(name="Test aircraft", source="test", origin="aircraft", checklists=(card,)))
    pm.observe(systems(1.0, engine_type=1, engine_n2_pct=(0.0, 20.0), engines_running=0))
    out = pm.observe(IntercomHeard(t=2, text="before start checklist"))
    assert not any(isinstance(o, SendSimEvent) and o.name == "FUEL_VALVE_ENG2" for o in out)
    assert pm.monitor.progress is not None and pm.monitor.progress.held and pm.monitor.progress.procedure_hold
    out = fly(pm, [systems(3.0, engine_type=1, engine_n2_pct=(0.0, 26.0), engines_running=0), own(4.0), own(6.5)])
    assert any(isinstance(o, SendSimEvent) and o.name == "FUEL_VALVE_ENG2" and o.value == 1 for o in out)
    assert pm.monitor.progress is not None and pm.monitor.progress.held and not pm.monitor.progress.procedure_hold


def test_auto_checklist_holds_the_published_shutdown_cooldown():
    from localtc.crew.checklist_db import Checklist, ChecklistSet, Line

    pm = crew(checklist_mode="auto")
    card = Checklist(id="test", name="Test", phase="parking",
                     lines=(Line("ENGINE", "IDLE FOR ONE MINUTE COOLDOWN"),))
    pm.monitor.set_checklists(ChecklistSet(name="Test aircraft", source="test", origin="aircraft", checklists=(card,)))
    out = pm.observe(IntercomHeard(t=2, text="parking checklist"))
    assert pm.monitor.progress is not None and pm.monitor.progress.held and pm.monitor.progress.procedure_hold
    assert any("cooldown" in w.lower() for w in said(out))
    out = fly(pm, [own(4.0), own(8.0), own(20.0)])
    assert pm.monitor.progress is not None and pm.monitor.progress.held
    out = fly(pm, [own(63.0), own(64.0)])
    assert pm.monitor.progress is None


def test_auto_checklist_physically_sweeps_the_flight_controls():
    from localtc.crew.checklist_db import Checklist, ChecklistSet, Line

    pm = crew(checklist_mode="auto")
    card = Checklist(id="test", name="Test", phase="taxi",
                     lines=(Line("FLIGHT CONTROLS", "FREE AND CORRECT"),))
    pm.monitor.set_checklists(ChecklistSet(name="Test aircraft", source="test", origin="aircraft", checklists=(card,)))
    pm.observe(own(1.0))
    out = pm.observe(IntercomHeard(t=2, text="taxi checklist"))
    assert pm.monitor.progress is not None and pm.monitor.progress.control_sweep_step == 0
    assert any(isinstance(o, SendSimEvent) and o.name == "AILERON_SET" for o in out)
    out = []
    for i in range(1, 12):
        out += fly(pm, [own(2.0 + i * 0.8), own(2.0 + i * 0.8 + 0.1)])
    events = [o for o in out if isinstance(o, SendSimEvent)]
    assert any(o.name == "AILERON_SET" and o.value == 16383 for o in events)
    assert any(o.name == "AILERON_SET" and o.value == -16383 for o in events)
    assert any(o.name == "ELEVATOR_SET" and o.value == 16383 for o in events)
    assert any(o.name == "RUDDER_SET" and o.value == -16383 for o in events)
    releases = [o for o in out if isinstance(o, SetSimVar) and o.name.startswith("sim/operation/override/")]
    assert {o.name for o in releases} == {"sim/operation/override/override_joystick_pitch",
                                          "sim/operation/override/override_joystick_roll",
                                          "sim/operation/override/override_joystick_heading"}
    assert all(o.value == 0.0 for o in releases)
    assert pm.monitor.progress is None


def test_auto_checklist_waits_for_positive_climb_before_gear_up():
    from localtc.crew.checklist_db import Checklist, ChecklistSet, Line

    pm = crew(checklist_mode="auto")
    card = Checklist(id="test", name="After takeoff", phase="after_takeoff",
                     lines=(Line("LANDING GEAR", "UP"),))
    pm.monitor.set_checklists(ChecklistSet(name="Test aircraft", source="test", origin="aircraft", checklists=(card,)))
    pm.observe(own(1.0))
    pm.observe(IntercomHeard(t=2, text="after takeoff checklist"))
    assert pm.monitor.progress is not None and pm.monitor.progress.held
    assert pm.monitor.progress.procedure_hold

    airborne = own(3.0, on_ground=False, alt_agl_ft=100.0, vs_fpm=600.0, ias_kt=140.0, gs_kt=140.0)
    fly(pm, [airborne, airborne])
    assert pm.monitor.progress is not None and not pm.monitor.progress.procedure_hold


def test_auto_checklist_waits_for_a_clearance_derived_target():
    from localtc.crew.checklist_db import Checklist, ChecklistSet, Line

    pm = crew(checklist_mode="auto")
    card = Checklist(id="test", name="Before takeoff", phase="line_up",
                     lines=(Line("MCP ALTITUDE", "{altitude} SET"),))
    pm.monitor.set_checklists(ChecklistSet(name="Test aircraft", source="test", origin="aircraft", checklists=(card,)))
    pm.observe(own(1.0))
    pm.observe(IntercomHeard(t=2, text="before takeoff checklist"))
    assert pm.monitor.progress is not None and pm.monitor.progress.procedure_hold

    pm.engine.state.assignments.altitude_ft = 5000
    out = fly(pm, [own(3.0), own(4.0)])
    assert any("5,000" in str(getattr(o, "text", "")) for o in out)
    assert pm.monitor.progress is None


def test_an_item_left_open_is_commanded_again_until_the_aircraft_shows_it():
    """A card put down while still holding a wrong item: the item stays open and the copilot keeps driving it —
    a before-takeoff transponder must not stay blocked because its card was set aside at 'line up now'."""
    from localtc.crew.checklist_db import Checklist, ChecklistSet, Line

    pm = crew(checklist_mode="auto")
    first = Checklist(id="one", name="Before start", phase="before_start",
                      lines=(Line("PITOT HEAT", "ON", condition=("pitot_heat", "eq", True)),))
    second = Checklist(id="two", name="After start", phase="after_start",
                       lines=(Line("BEACON", "ON"),))
    pm.monitor.set_checklists(ChecklistSet(name="Test aircraft", source="test", origin="aircraft",
                                         checklists=(first, second)))
    out = fly(pm, [systems(1.0, pitot_heat=False), own(2.0)])
    out += pm.observe(IntercomHeard(t=3, text="before start checklist"))
    assert any(isinstance(o, SendSimEvent) and o.name == "PITOT_HEAT_SET" for o in out)
    assert pm.monitor.progress is not None and pm.monitor.progress.held
    # The captain puts the card down for the next one: the still-wrong pitot heat is left open.
    out = pm.observe(IntercomHeard(t=8, text="after start checklist"))
    assert pm.monitor.progress is None or pm.monitor.progress.checklist.id == "two"
    assert ("one", 0) in pm.monitor.open_items
    assert pm.monitor.open_items[("one", 0)].reconcile
    # And it is re-commanded on its own, silently, until the aeroplane shows it.
    out = fly(pm, [systems(11.0, pitot_heat=False), own(12.0)])
    assert any(isinstance(o, SendSimEvent) and o.name == "PITOT_HEAT_SET" for o in out)
    out = fly(pm, [systems(15.0, pitot_heat=True), own(16.0), own(19.5)])
    assert ("one", 0) not in pm.monitor.open_items


def test_a_skipped_item_stays_open_but_is_not_recommanded():
    """'Skip it' is the captain's word: the line stays open as a record but the copilot never re-asks the switch."""
    from localtc.crew.checklist_db import Checklist, ChecklistSet, Line

    pm = crew(checklist_mode="auto")
    card = Checklist(id="one", name="Before start", phase="before_start",
                     lines=(Line("PITOT HEAT", "ON", condition=("pitot_heat", "eq", True)),
                            Line("BEACON", "ON"),))
    pm.monitor.set_checklists(ChecklistSet(name="Test aircraft", source="test", origin="aircraft",
                                         checklists=(card,)))
    out = fly(pm, [systems(1.0, pitot_heat=False), own(2.0)])
    out += pm.observe(IntercomHeard(t=3, text="before start checklist"))
    assert pm.monitor.progress is not None and pm.monitor.progress.held
    out = pm.observe(IntercomHeard(t=5, text="skip it"))
    assert any("1 item open" in w for w in said(out))
    assert pm.monitor.progress is None
    assert ("one", 0) in pm.monitor.open_items
    assert not pm.monitor.open_items[("one", 0)].reconcile
    out = fly(pm, [own(t) for t in (6.0, 9.0, 12.0, 15.0)])
    assert not any(isinstance(o, SendSimEvent) and o.name == "PITOT_HEAT_SET" for o in out)
    # The record keeps the captain's call even once the switch is seen right.
    out = fly(pm, [systems(16.0, pitot_heat=True), own(17.0), own(20.5)])
    assert ("one", 0) in pm.monitor.open_items


def test_a_ground_card_still_reading_airborne_moves_nothing():
    """A before-start card still running because its words were slow: airborne, its switches are nobody's to move."""
    from localtc.crew.checklist_db import Checklist, ChecklistSet, Line

    pm = crew(checklist_mode="auto")
    card = Checklist(id="test", name="Before start", phase="before_start",
                     lines=(Line("PITOT HEAT", "ON", condition=("pitot_heat", "eq", True)),
                            Line("TEST SWITCH", "ON", action=("TEST_SWITCH_SET", 1))))
    pm.monitor.set_checklists(ChecklistSet(name="Test aircraft", source="test", origin="aircraft",
                                         checklists=(card,)))
    out = fly(pm, [systems(1.0, pitot_heat=False), own(2.0, on_ground=False, alt_agl_ft=3000.0,
                                                      ias_kt=140.0, gs_kt=140.0)])
    out += pm.observe(IntercomHeard(t=3, text="before start checklist"))
    assert not any(isinstance(o, SendSimEvent) and o.name in ("PITOT_HEAT_SET", "TEST_SWITCH_SET") for o in out)
    assert pm.monitor.progress is not None and pm.monitor.progress.held


def test_a_card_cannot_cut_the_electrics_or_the_levers_unless_parked():
    """The securing asks are parked asks: on the roll, battery-off and mixture-cutoff produce no command."""
    from localtc.crew.checklist_db import Checklist, ChecklistSet, Line

    pm = crew(checklist_mode="auto")
    card = Checklist(id="test", name="After landing", phase="after_landing",
                     lines=(Line("MIXTURE", "CUTOFF", condition=("eng1_mixture_pct", "eq", 0)),
                            Line("BATTERY", "OFF", condition=("battery_master", "eq", False)),))
    pm.monitor.set_checklists(ChecklistSet(name="Test aircraft", source="test", origin="aircraft",
                                         checklists=(card,)))
    out = fly(pm, [systems(1.0, battery=True, engine_mixture_pct=(80.0,)), own(2.0, gs_kt=15.0)])
    out += pm.observe(IntercomHeard(t=3, text="after landing checklist"))
    assert not any(isinstance(o, SendSimEvent) and o.name in ("MIXTURE1_SET", "MASTER_BATTERY_SET") for o in out)
    assert pm.monitor.progress is not None and pm.monitor.progress.held
    # Parked, the same asks are the card's to give.
    out = fly(pm, [own(9.0, gs_kt=0.0), own(10.0, gs_kt=0.0)])
    assert any(isinstance(o, SendSimEvent) and o.name == "MIXTURE1_SET" and o.value == 0 for o in out)


def test_a_toggle_fix_is_asked_once_not_every_four_seconds():
    """The C90B's ignition switch is the profile's own command: sent once — a toggle asked again flips it back."""
    from localtc.crew.checklist_db import Checklist, ChecklistSet, Line

    pm = crew(checklist_mode="auto")
    pm.observe(AircraftIdentity(t=0.5, title="Beechcraft King Air C90B", atc_model="BE90"))
    card = Checklist(id="test", name="Test", phase="before_start",
                     lines=(Line("IGNITION AND ENGINE START", "OFF", condition=("eng1_ignition_on", "eq", False)),))
    pm.monitor.set_checklists(ChecklistSet(name="Test aircraft", source="test", origin="aircraft",
                                         checklists=(card,)))
    switch = {"laminar/c90/powerplant/switch/ign_start_pos_L": 1.0}
    out = fly(pm, [AircraftVars(t=1.0, values=switch), own(2.0)])
    out += pm.observe(IntercomHeard(t=3, text="before start checklist"))
    sends = lambda out: [o for o in out if isinstance(o, SendSimEvent)
                         and "laminar/c90/powerplant/switch/ign_start_dn_L" in o.name]
    assert sends(out)
    assert pm.monitor.progress is not None and pm.monitor.progress.held
    # Still disagreeing four seconds on: the same command is not re-asked — the card holds for the captain.
    out = fly(pm, [AircraftVars(t=8.0, values=switch), own(9.0), own(13.0)])
    assert not sends(out)
    assert any("Holding the checklist" in w for w in said(out))
    assert pm.monitor.progress is not None and pm.monitor.progress.held


def test_control_surface_direction_verification():
    base = {"left": 1.0, "right": -2.0, "elevator": 0.5, "rudder": -1.0}
    roll_right = {"left": 11.0, "right": -12.0, "elevator": 0.5, "rudder": -1.0}
    from localtc.crew.monitor import Monitor
    assert Monitor._control_step_correct(1, roll_right, base) is True
    assert Monitor._control_step_correct(2, roll_right, base) is False
    pitch_up = {"left": 1.0, "right": -2.0, "elevator": -9.0, "rudder": -1.0}
    assert Monitor._control_step_correct(3, pitch_up, base) is True
    yaw_right = {"left": 1.0, "right": -2.0, "elevator": 0.5, "rudder": 8.0}
    assert Monitor._control_step_correct(5, yaw_right, base) is True
    no_evidence = {"left": None, "right": None, "elevator": None, "rudder": None}
    assert Monitor._control_step_correct(1, no_evidence, base) is None


def test_control_sweep_holds_when_a_surface_never_moves():
    from localtc.crew.checklist_db import Checklist, ChecklistSet, Line

    pm = crew(checklist_mode="auto")
    card = Checklist(id="test", name="Test", phase="taxi",
                     lines=(Line("FLIGHT CONTROLS", "FREE AND CORRECT"),))
    pm.monitor.set_checklists(ChecklistSet(name="Test aircraft", source="test", origin="aircraft", checklists=(card,)))
    pm.observe(systems(0.9, surface_left_aileron_deg=0.0, surface_right_aileron_deg=0.0,
                       surface_elevator_deg=0.0, surface_rudder_deg=0.0))
    pm.observe(own(1.0))
    pm.observe(IntercomHeard(t=2, text="taxi checklist"))
    out = []
    for i in range(1, 8):
        out += fly(pm, [own(2.0 + i), systems(2.0 + i, surface_left_aileron_deg=0.0, surface_right_aileron_deg=0.0,
                                              surface_elevator_deg=0.0, surface_rudder_deg=0.0)])
    assert pm.monitor.progress is not None and pm.monitor.progress.control_failed == "roll right"


def test_written_and_combined_turbine_start_percentages_are_the_lines_thresholds():
    from localtc.crew.monitor import Monitor

    assert Monitor._percent_threshold("FUEL LEVER OPEN AT TWENTY FIVE PERCENT N2") == 25.0
    combined = "FUEL AT TWENTY PERCENT, STARTER CUTOUT AT FIFTY ONE PERCENT"
    assert Monitor._percent_threshold(combined) == 20.0
    assert Monitor._percent_threshold(combined, completion=True) == 51.0


def test_turbine_cutoff_waits_for_low_power_stabilization_without_written_dwell():
    from localtc.crew.checklist_db import Checklist, ChecklistSet, Line

    pm = crew(checklist_mode="auto")
    card = Checklist(id="test", name="Test", phase="parking", lines=(Line("CONDITION LEVERS", "CUTOFF"),))
    pm.monitor.set_checklists(ChecklistSet(name="Test aircraft", source="test", origin="aircraft", checklists=(card,)))
    pm.observe(systems(1.0, engine_type=5, engine_count=1, engines_running=1, engine_throttle_pct=(80.0,)))
    pm.observe(systems(1.5, engine_type=5, engine_count=1, engines_running=1, engine_throttle_pct=(0.0,)))
    out = pm.observe(IntercomHeard(t=2, text="parking checklist"))
    assert pm.monitor.progress is not None and pm.monitor.progress.held and pm.monitor.progress.procedure_hold
    assert any("turbine cooling" in w.lower() for w in said(out))
    out = fly(pm, [own(30.0), own(61.0)])
    assert pm.monitor.progress is not None and pm.monitor.progress.held
    out = fly(pm, [own(63.0), own(64.0)])
    assert pm.monitor.progress is None


def test_turbine_cutoff_is_immediate_once_the_cooling_time_has_elapsed():
    from localtc.crew.checklist_db import Checklist, ChecklistSet, Line

    pm = crew(checklist_mode="auto")
    card = Checklist(id="test", name="Test", phase="parking", lines=(Line("CONDITION LEVERS", "CUTOFF"),))
    pm.monitor.set_checklists(ChecklistSet(name="Test aircraft", source="test", origin="aircraft", checklists=(card,)))
    low = systems(1.0, engine_type=5, engine_count=1, engines_running=1, engine_throttle_pct=(0.0,))
    pm.observe(low)
    fly(pm, [own(1.0), own(62.0)])
    pm.observe(IntercomHeard(t=63, text="parking checklist"))
    assert pm.monitor.progress is None


def test_shutdown_battery_cutoff_waits_until_combustion_is_out():
    from localtc.crew.checklist_db import Line

    pm = crew()
    line = Line("Battery", "OFF", action=("MASTER_BATTERY_SET", 0))
    pm.monitor.c.systems = systems(1.0, engines_running=1, engine_type=1)
    assert pm.monitor._battery_cutoff_pending(line, "securing")
    pm.monitor.c.systems = systems(1.0, engines_running=0, engine_type=1)
    assert not pm.monitor._battery_cutoff_pending(line, "securing")
    pm.monitor.c.systems = systems(1.0, engines_running=1, engine_type=6)  # the battery is the power cutoff
    assert not pm.monitor._battery_cutoff_pending(line, "securing")
    pm.monitor.c.systems = systems(1.0, engines_running=0, engine_type=6, rotor_rpm_pct=20.0)
    assert pm.monitor._battery_cutoff_pending(line, "securing")


def test_same_phase_checklists_queue_and_drain_in_order():
    """Converted before-start and engine-start cards share one LocalTC phase but remain two cards, in book order."""
    from localtc.crew.checklist_db import Checklist, ChecklistSet, Line

    pm = crew(checklist_setting="run", checklist_mode="auto")
    first = Checklist(id="before_start", name="Before start", phase="before_start", lines=(Line("TEST ONE", "DONE"),))
    second = Checklist(id="engine_start", name="Engine start", phase="before_start", lines=(Line("TEST TWO", "DONE"),))
    pm.monitor.set_checklists(ChecklistSet(name="Test aircraft", source="test", origin="aircraft",
                                           checklists=(first, second)))
    pm.observe(own(1.0))
    pm.monitor._prompt_checklist("before_start", t=1.0)
    assert "before_start" in pm.monitor.f.checklists
    assert [key for _due, key in pm.monitor.checklist_queue] == ["engine_start"]
    assert pm.monitor.progress is None  # the one-line automatic card has already completed

    fly(pm, [own(2.0), own(4.2)])
    assert "engine_start" in pm.monitor.f.checklists
    assert not pm.monitor.checklist_queue


def test_a_dollar_clearance_reference_in_a_condition_holds_until_atc_has_it():
    from localtc.crew.checklist_db import Checklist, ChecklistSet, Line

    pm = crew(checklist_mode="auto")
    pm.engine.state.assignments.squawk = None
    card = Checklist(id="test", name="Before takeoff", phase="line_up",
                     lines=(Line("TRANSPONDER CODE", "SET", condition=("transponder_code", "eq", "$squawk")),))
    pm.monitor.set_checklists(ChecklistSet(name="Test aircraft", source="test", origin="aircraft", checklists=(card,)))
    pm.observe(own(1.0, squawk="1200"))
    out = pm.observe(IntercomHeard(t=2.0, text="before takeoff checklist"))
    assert pm.monitor.progress is not None and pm.monitor.progress.procedure_hold
    assert any("waiting for the clearance" in w for w in said(out))

    pm.engine.state.assignments.squawk = "4553"
    out = fly(pm, [own(3.0, squawk="4553"), own(4.0, squawk="4553")])
    assert pm.monitor.progress is None
    assert any("complete" in w.lower() for w in said(out))


def test_an_engine_start_threshold_holds_even_without_an_authored_action():
    from localtc.crew.checklist_db import Checklist, ChecklistSet, Line

    pm = crew(checklist_mode="auto")
    card = Checklist(id="engine_start", name="Engine start", phase="before_start",
                     lines=(Line("ENGINE ONE START LEVER", "IDLE AT TWENTY PERCENT N2"),))
    pm.monitor.set_checklists(ChecklistSet(name="Test aircraft", source="test", origin="aircraft", checklists=(card,)))
    pm.observe(systems(1.0, engine_type=1, engine_count=1, engines_running=0, engine_n2_pct=(0.0,)))
    pm.observe(own(1.0))
    out = pm.observe(IntercomHeard(t=2.0, text="engine start checklist"))
    assert pm.monitor.progress is not None and pm.monitor.progress.procedure_hold
    assert any("engine-start threshold" in w for w in said(out))

    out = fly(pm, [systems(3.0, engine_type=1, engine_count=1, engines_running=0, engine_n2_pct=(24.0,)),
                   own(4.0), own(5.0)])
    assert pm.monitor.progress is None
    assert any("complete" in w.lower() for w in said(out))


def test_a_type_overlay_replaces_its_own_cards_and_keeps_the_classs_missing_ones():
    from localtc.crew.checklist_db import Library, bundled

    typed = next(s for s in bundled() if s.name == "Cessna 172" and s.simulator == "msfs")
    book = Library().for_aircraft("Cessna 172 Skyhawk", "C172", simulator="msfs")

    assert book is not None
    assert book.get("before_start") == typed.get("before_start")
    assert typed.get("after_start") is None
    assert book.get("after_start") is not None
    assert book.get("after_start").phase == "after_start"


def test_a_rotorcraft_type_gets_the_rotary_class_cards_its_overlay_does_not_carry():
    from localtc.crew.checklist_db import Library

    book = Library().for_aircraft("Robinson R66", "R66", engine_type=3, engines=1, category="Helicopter")

    assert book is not None
    assert book.class_name == "helicopter"
    assert book.get("confined_area") is not None


def test_a_jet_type_overlay_uses_the_simulators_engine_count_for_its_class():
    from localtc.crew.checklist_db import Library

    book = Library().for_aircraft("FSReborn Phenom 300E", "E55P", engine_type=1, engines=2, simulator="msfs")

    assert book is not None
    assert book.class_name == "business_jet"


def test_an_addon_type_marker_takes_checks_the_addon_does_not_publish_off_the_merged_book():
    from localtc.crew.checklist_db import Library

    stock = Library().for_aircraft("Airbus A320neo Asobo", "A20N", engine_type=1, engines=2, simulator="msfs")
    fenix = Library().for_aircraft("FenixA320 IAE WF SD", "A320", engine_type=1, engines=2, simulator="msfs")

    assert any("parking_brake" in str(line.condition) for card in stock.checklists for line in card.lines)
    assert fenix.no_check
    assert not any("parking_brake" in str(line.condition) for card in fenix.checklists for line in card.lines)
    assert any("parking_brake" in str(line.blind) for card in fenix.checklists for line in card.lines)
    assert fenix.get("after_start") is not None


def test_an_unpublished_addon_check_moves_its_control_without_holding_for_evidence():
    from localtc.crew.actions import Cockpit
    from localtc.crew.checklist_db import Line
    from localtc.crew.checklist_run import fix_pairs

    line = Line("PARKING BRAKE", "SET", blind=("parking_brake", "eq", True))
    pairs = fix_pairs(line, Cockpit(), {}, phase="before_start")

    assert pairs and pairs[0][1].action == "parking_brake" and pairs[0][1].value == "on"

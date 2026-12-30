"""The datarefs LocalTC reads from X-Plane 12, and the events made of them: the same ``OwnshipState``,
``AircraftSystems``, ``AircraftIdentity`` and ``TrafficSnapshot`` the MSFS bridge sends.

Every name here was checked against X-Plane 12.4's own list (``Resources/plugins/DataRefs.txt``) and the running sim.
"""

import math
from typing import Any

from localtc.sim_api.events import AircraftIdentity, AircraftSystems, OwnshipState, TrafficTarget

FT_PER_M, KT_PER_MS, LB_PER_KG, INHG_PER_PA = 3.28084, 1.943844, 2.204623, 1 / 3386.389
TCAS_TARGETS = 64

# key -> dataref
OWNSHIP = {
    "lat": "sim/flightmodel/position/latitude",
    "lon": "sim/flightmodel/position/longitude",
    "elevation_m": "sim/flightmodel/position/elevation",
    "agl_m": "sim/flightmodel/position/y_agl",
    "alt_indicated_ft": "sim/cockpit2/gauges/indicators/altitude_ft_pilot",
    "baro_set_inhg": "sim/cockpit2/gauges/actuators/barometer_setting_in_hg_pilot",
    "qnh_pa": "sim/weather/aircraft/qnh_pas",
    "hdg_mag": "sim/flightmodel/position/mag_psi",
    "hdg_true": "sim/flightmodel/position/true_psi",
    "track_true": "sim/cockpit2/gauges/indicators/ground_track_true_pilot",
    "ias_kt": "sim/flightmodel/position/indicated_airspeed",
    "gs_ms": "sim/flightmodel/position/groundspeed",
    "vs_fpm": "sim/flightmodel/position/vh_ind_fpm",
    "pitch_deg": "sim/flightmodel/position/theta",
    "bank_deg": "sim/flightmodel/position/phi",
    "tas_kt": "sim/flightmodel/position/true_airspeed",
    "pushback_attached": "sim/flightmodel2/misc/tow_in_progress",
    "on_ground": "sim/flightmodel/failures/onground_any",
    "squawk": "sim/cockpit2/radios/actuators/transponder_code",
    "xpdr_mode": "sim/cockpit2/radios/actuators/transponder_mode",
    "xpdr_ident": "sim/cockpit2/radios/indicators/transponder_id",
    "com1_khz": "sim/cockpit2/radios/actuators/com1_frequency_hz_833",
    "com2_khz": "sim/cockpit2/radios/actuators/com2_frequency_hz_833",
    "com1_stby_khz": "sim/cockpit2/radios/actuators/com1_standby_frequency_hz_833",
    "nav1_hz": "sim/cockpit2/radios/actuators/nav1_frequency_hz",
    "com2_stby_khz": "sim/cockpit2/radios/actuators/com2_standby_frequency_hz_833",
    "com_tx": "sim/cockpit2/radios/actuators/audio_com_selection",  # 6 COM1, 7 COM2
    "com2_rx": "sim/cockpit2/radios/actuators/audio_selection_com2",
    "gear_handle": "sim/cockpit2/controls/gear_handle_down",
    "gear_ratio": "sim/flightmodel2/gear/deploy_ratio",
    "flap_handle": "sim/cockpit2/controls/flap_handle_request_ratio",
    "flap_deploy": "sim/cockpit2/controls/flap_system_deploy_ratio",
    "flap_detents": "sim/aircraft/controls/acf_flap_detents",
    "parking_brake": "sim/cockpit2/controls/parking_brake_ratio",
    "parking_brake_trap": "sim/aircraft/gear/acf_park_brake_trap",
    "parking_brake_valve": "sim/cockpit2/controls/park_brake_valve",
    "is_chocked": "sim/flightmodel2/gear/is_chocked",
    "engines": "sim/flightmodel/engine/ENGN_running",
    "engine_count": "sim/aircraft/engine/acf_num_engines",
    "engine_type": "sim/aircraft/prop/acf_en_type",
    "wind_dir": "sim/weather/aircraft/wind_now_direction_degt",
    "wind_ms": "sim/weather/aircraft/wind_now_speed_msc",
    "wind_y_ms": "sim/weather/aircraft/wind_now_y_msc",
    "magvar": "sim/flightmodel/position/magnetic_variation",
    "oat_c": "sim/weather/aircraft/temperature_ambient_deg_c",
    "vis_sm": "sim/weather/aircraft/visibility_reported_sm",
    "rain": "sim/weather/aircraft/precipitation_on_aircraft_ratio",
    "zulu_s": "sim/time/zulu_time_sec",
    "local_s": "sim/time/local_time_sec",
    "paused": "sim/time/paused",
    "replay": "sim/time/is_in_replay",
    "fuel_kg": "sim/flightmodel/weight/m_fuel_total",
    "fuel_flow_kgs": "sim/cockpit2/engine/indicators/fuel_flow_kg_sec",
    "weight_kg": "sim/flightmodel/weight/m_total",
    "frame_period": "sim/operation/misc/frame_rate_period",
}
SYSTEMS = {
    "speedbrake": "sim/cockpit2/controls/speedbrake_ratio",  # -0.5 armed
    "light_landing": "sim/cockpit2/switches/landing_lights_on",
    "light_taxi": "sim/cockpit2/switches/taxi_light_on",
    "light_strobe": "sim/cockpit2/switches/strobe_lights_on",
    "light_beacon": "sim/cockpit2/switches/beacon_on",
    "light_nav": "sim/cockpit2/switches/navigation_lights_on",
    "ap_master": "sim/cockpit2/autopilot/servos_on",
    "fd_mode": "sim/cockpit2/autopilot/flight_director_mode",
    "ap_heading": "sim/cockpit2/autopilot/heading_status",
    "ap_nav": "sim/cockpit2/autopilot/nav_status",
    "ap_approach": "sim/cockpit2/autopilot/approach_status",
    "ap_altitude": "sim/cockpit2/autopilot/altitude_hold_status",
    "ap_vs": "sim/cockpit2/autopilot/vvi_status",
    "ap_flc": "sim/cockpit2/autopilot/speed_status",
    "athr": "sim/cockpit2/autopilot/autothrottle_enabled",
    "ap_heading_sel": "sim/cockpit2/autopilot/heading_dial_deg_mag_pilot",
    "ap_altitude_sel": "sim/cockpit2/autopilot/altitude_dial_ft",
    "ap_speed_sel": "sim/cockpit2/autopilot/airspeed_dial_kts_mach",
    "ap_vs_sel": "sim/cockpit2/autopilot/vvi_dial_fpm",
    "radio_height_ft": "sim/cockpit2/gauges/indicators/radio_altimeter_height_ft_pilot",
    "battery": "sim/cockpit2/electrical/battery_on",
    "mach": "sim/flightmodel/misc/machno",
    "rpm": "sim/cockpit2/engine/indicators/engine_speed_rpm",
    "itt": "sim/flightmodel/engine/ENGN_ITT_c",
    "cht": "sim/flightmodel/engine/ENGN_CHT_c",
    "torque": "sim/flightmodel/engine/ENGN_TRQ",
    "itt_is_c": "sim/aircraft/engine/acf_ITT_is_C",
    "cht_is_c": "sim/aircraft/engine/acf_CHT_is_C",
    "max_rpm_rs": "sim/aircraft/engine/acf_RSC_redline_eng",
    "vso": "sim/aircraft/view/acf_Vso",
    "vs": "sim/aircraft/view/acf_Vs",
    "vno": "sim/aircraft/view/acf_Vno",
    "stall": "sim/cockpit2/annunciators/stall_warning",
    "aoa": "sim/flightmodel/position/alpha",
    "overspeed": "sim/flightmodel/failures/over_vne",
    "loc": "sim/cockpit2/radios/indicators/nav1_display_horizontal",
    "gs": "sim/cockpit2/radios/indicators/nav1_display_vertical",
    "loc_dots": "sim/cockpit2/radios/indicators/hsi_hdef_dots_pilot",
    "gs_dots": "sim/cockpit2/radios/indicators/hsi_vdef_dots_pilot",
    "g": "sim/flightmodel/forces/g_nrml",
    "ice": "sim/flightmodel/failures/frm_ice",
    "anti_ice": "sim/cockpit2/ice/ice_inlet_heat_on_per_engine",
    "autobrake": "sim/cockpit2/switches/auto_brake_level",
    "reversers": "sim/flightmodel2/engines/thrust_reverser_deploy_ratio",
    "seatbelt": "sim/cockpit2/switches/fasten_seat_belts",
    "apu_n1": "sim/cockpit2/electrical/APU_N1_percent",
    "elevator_trim": "sim/cockpit2/controls/elevator_trim",
    "aileron_trim": "sim/cockpit2/controls/aileron_trim",
    "rudder_trim": "sim/cockpit2/controls/rudder_trim",
    "fuel_capacity_kg": "sim/aircraft/weight/acf_m_fuel_tot",
    "fuel_tank_ratios": "sim/aircraft/overflow/acf_tank_rat",
    "steer_deg": "sim/aircraft/overflow/acf_nw_steerdeg1",
    "prop_type": "sim/aircraft/prop/acf_prop_type",
    "n1": "sim/cockpit2/engine/indicators/N1_percent",
    "n2": "sim/cockpit2/engine/indicators/N2_percent",
    "prop_rpm": "sim/cockpit2/engine/indicators/prop_speed_rpm",
    "prop_design_rpm": "sim/aircraft/prop/acf_des_rpm_prp",
    "condition_ratio": "sim/cockpit2/engine/actuators/mixture_ratio",
    "fuel_tank_kg": "sim/flightmodel/weight/m_fuel",
    "throttle_ratio": "sim/cockpit2/engine/actuators/throttle_ratio",
    "fuel_selector": "sim/cockpit2/fuel/fuel_tank_selector",
    "fuel_selector_left": "sim/cockpit2/fuel/fuel_tank_selector_left",
    "fuel_selector_right": "sim/cockpit2/fuel/fuel_tank_selector_right",
    "aileron_surface_deg": "sim/flightmodel2/wing/aileron1_deg",
    "elevator_surface_deg": "sim/flightmodel2/wing/elevator1_deg",
    "rudder_surface_deg": "sim/flightmodel2/wing/rudder1_deg",
    # The panel the checklist cards verify (all stock datarefs; the arrays are per engine).
    "avionics": "sim/cockpit2/switches/avionics_power_on",
    "pitot_heat": "sim/cockpit2/ice/ice_pitot_heat_on_pilot",
    "window_heat": "sim/cockpit2/ice/ice_window_heat_on",
    "wing_heat_electric": "sim/cockpit2/ice/ice_surfce_heat_on",
    "wing_heat_bleed": "sim/cockpit2/ice/ice_surface_hot_bleed_air_on",
    "wing_heat_boots": "sim/cockpit2/ice/ice_surface_boot_on",
    "o2_valve": "sim/cockpit2/oxygen/actuators/o2_valve_on",
    "no_smoking": "sim/cockpit2/switches/no_smoking",
    "yaw_damper": "sim/cockpit/switches/yaw_damper_on",
    "athr_on": "sim/cockpit2/autopilot/autothrottle_on",
    "hyd_pump_eng": "sim/cockpit2/hydraulics/actuators/engine_pump",
    "hyd_pump_elec": "sim/cockpit2/hydraulics/actuators/electric_hydraulic_pump_on",
    "hyd_pressure": "sim/cockpit2/hydraulics/indicators/hydraulic_pressure_1",
    "bus_volts": "sim/cockpit2/electrical/bus_volts",
    "batt_amps": "sim/cockpit2/electrical/battery_amps",
    "suction": "sim/cockpit2/gauges/indicators/suction_1_ratio",
    "wiper": "sim/cockpit2/switches/wiper_speed",
    "doors": "sim/cockpit2/switches/door_open_ratio",
    "brake_left": "sim/cockpit2/controls/left_brake_ratio",
    "brake_right": "sim/cockpit2/controls/right_brake_ratio",
    "minima_ft": "sim/cockpit2/gauges/actuators/radio_altimeter_bug_ft_pilot",
    "cabin_alt": "sim/cockpit2/pressurization/indicators/cabin_altitude_ft",
    "cabin_goal": "sim/cockpit2/pressurization/actuators/cabin_altitude_ft",
    "bleed_mode": "sim/cockpit2/pressurization/actuators/bleed_air_mode",
    "eng_bleed": "sim/cockpit2/bleedair/actuators/engine_bleed_sov",
    "apu_switch": "sim/cockpit2/electrical/APU_starter_switch",
    "apu_running": "sim/cockpit2/electrical/APU_running",
    "apu_gen": "sim/cockpit2/electrical/APU_generator_on",
    "apu_bleed": "sim/cockpit2/bleedair/actuators/apu_bleed",
    "pack_left": "sim/cockpit2/bleedair/actuators/pack_left",
    "pack_right": "sim/cockpit2/bleedair/actuators/pack_right",
    "thrust_vector": "sim/cockpit2/controls/thrust_vector_ratio",
    "prop_ratio": "sim/cockpit2/engine/actuators/prop_ratio",
    "ignition_key": "sim/cockpit2/engine/actuators/ignition_key",
    "igniters": "sim/cockpit2/engine/actuators/igniter_on",
    "starter_hit": "sim/cockpit2/engine/actuators/starter_hit",
    "fuel_pump": "sim/cockpit2/engine/actuators/fuel_pump_on",
    "generator": "sim/cockpit/electrical/generator_on",
    "oil_press": "sim/cockpit2/engine/indicators/oil_pressure_psi",
    "carb_heat": "sim/cockpit2/engine/actuators/carb_heat_ratio",
    "cowl": "sim/flightmodel/engine/ENGN_cowl",
    "prop_deice": "sim/cockpit2/ice/ice_prop_heat_on_per_engine",
    "rotor_brake": "sim/cockpit2/switches/rotor_brake",
    "governor_on": "sim/cockpit2/engine/actuators/governor_on",
    "clutch_ratio": "sim/cockpit2/switches/clutch_ratio",
}
IDENTITY = {
    "icao": "sim/aircraft/view/acf_ICAO",
    "tail": "sim/aircraft/view/acf_tailnum",
    "name": "sim/aircraft/view/acf_ui_name",
}
TRAFFIC = {
    "tcas_count": "sim/cockpit2/tcas/indicators/tcas_num_acf",
    "tcas_lat": "sim/cockpit2/tcas/targets/position/lat",
    "tcas_lon": "sim/cockpit2/tcas/targets/position/lon",
    "tcas_ele": "sim/cockpit2/tcas/targets/position/ele",
    "tcas_psi": "sim/cockpit2/tcas/targets/position/psi",
    "tcas_speed": "sim/cockpit2/tcas/targets/position/V_msc",
    "tcas_wow": "sim/cockpit2/tcas/targets/position/weight_on_wheels",
    "tcas_gear": "sim/cockpit2/tcas/targets/position/gear_deploy",
    "tcas_hex": "sim/cockpit2/tcas/targets/modeS_id",
    "tcas_type": "sim/cockpit2/tcas/targets/icao_type",
    "tcas_flight": "sim/cockpit2/tcas/targets/flight_id",
}
ALL = {**OWNSHIP, **SYSTEMS, **IDENTITY, **TRAFFIC}

# X-Plane's transponder modes (off=0, stdby=1, on=2, alt=3, test=4, GND=5, TA only=6, TA/RA=7), as LocalTC names them
XPDR_MODES = {0: "off", 1: "standby", 2: "on", 3: "alt", 4: "test", 5: "ground", 6: "alt", 7: "alt"}
def simconnect_engine_type(raw: Any) -> int:
    """X-Plane's ``acf_en_type`` as MSFS's engine-type enum (5 is the turboprop in both simulators' events here)."""
    try:
        return {0: 0, 1: 0, 2: 5, 3: 2, 4: 1, 5: 1, 6: 4, 7: 1, 8: 5, 9: 5, 10: 5}.get(int(raw), -1)
    except (TypeError, ValueError, OverflowError):
        return -1


def _first(value: Any, default: float = 0.0) -> float:
    if isinstance(value, list):
        return float(value[0]) if value else default
    return float(value) if value is not None else default


def _num(v: dict[str, Any], key: str, default: float = 0.0) -> float:
    return _first(v.get(key), default)


def squawk_of(value: Any) -> str:
    code = int(_first(value)) % 10000
    return f"{code:04d}"


def flaps_index(handle: float, detents: float) -> int:
    """The flap handle's detent: its ratio over the detents the aircraft has (X-Plane's count of them, beyond up)."""
    n = int(detents)
    return int(round(max(0.0, min(1.0, handle)) * n)) if n > 0 else (1 if handle > 0.05 else 0)



def rotor_rpm_pct(v: dict[str, Any], engine_count: int) -> float:
    """Main-rotor Nr from the rotor prop's own speed/design ratio; never free-turbine N2 or a tail rotor."""
    types = v.get("prop_type") or []
    rpms = v.get("prop_rpm") or []
    designs = v.get("prop_design_rpm") or []
    if not isinstance(types, list):
        types = [types]
    count = max(1, min(len(rpms) if isinstance(rpms, list) else 1, engine_count or 1))
    indices = [i for i in range(min(count, len(types))) if int(round(float(types[i] or 0))) == 3]
    if not indices:
        indices = [i for i in range(min(count, len(types))) if int(round(float(types[i] or 0))) != 5]
    index = indices[0] if indices else 0
    try:
        rpm = float(rpms[index] if isinstance(rpms, list) else rpms)
        design = float(designs[index] if isinstance(designs, list) else designs)
    except (TypeError, ValueError, IndexError):
        return 0.0
    return round(rpm / design * 100.0, 1) if design > 1.0 else 0.0

def ownship(v: dict[str, Any], t: float) -> OwnshipState | None:
    if v.get("lat") is None or v.get("lon") is None:
        return None
    engines = v.get("engines") or []
    count = int(_num(v, "engine_count", len(engines) if isinstance(engines, list) else 1)) or 1
    running = any(bool(e) for e in (engines[:count] if isinstance(engines, list) else [engines]))
    tx = int(_num(v, "com_tx", 6))
    flow = v.get("fuel_flow_kgs") or []
    vis = v.get("vis_sm")
    oat = v.get("oat_c")
    rain = _num(v, "rain")
    precip = (8 if oat is not None and oat < 0 else 4) if rain > 0.05 else 2
    qnh = _num(v, "qnh_pa")
    return OwnshipState(
        t=t,
        lat=round(float(v["lat"]), 6), lon=round(float(v["lon"]), 6),
        alt_msl_ft=round(_num(v, "elevation_m") * FT_PER_M, 1),
        alt_indicated_ft=round(_num(v, "alt_indicated_ft"), 1),
        alt_agl_ft=round(_num(v, "agl_m") * FT_PER_M, 1),
        altimeter_inhg=round(_num(v, "baro_set_inhg", 29.92), 2),
        hdg_mag=round(_num(v, "hdg_mag") % 360, 1), hdg_true=round(_num(v, "hdg_true") % 360, 1),
        track_true_deg=round((_num(v, "track_true") or _num(v, "hdg_true")) % 360, 1),
        ias_kt=round(_num(v, "ias_kt"), 1), gs_kt=round(_num(v, "gs_ms") * KT_PER_MS, 1),
        vs_fpm=round(_num(v, "vs_fpm")),
        on_ground=bool(_num(v, "on_ground")),
        squawk=squawk_of(v.get("squawk", 1200)),
        # X-Plane's selector order is off/standby/on/alt/test/ground, not SimConnect's enum order.
        xpdr_mode=XPDR_MODES.get(int(_num(v, "xpdr_mode", 3)), "alt"),
        xpdr_ident=bool(_num(v, "xpdr_ident")),
        com1_mhz=round(_num(v, "com1_khz") / 1000.0, 3), com2_mhz=round(_num(v, "com2_khz") / 1000.0, 3),
        com1_tx=tx == 6, com2_tx=tx == 7, com2_rx=bool(_num(v, "com2_rx")),
        gear_down=bool(_num(v, "gear_handle", 1)),
        flaps_index=flaps_index(_num(v, "flap_handle"), _num(v, "flap_detents")),
        # XP12's ratio reads the master cylinder's request: toe braking leaves it non-zero without a parking
        # brake selected. On a trapped-pressure system the valve is the parking control and the ratio its
        # pressure, so there the brake is set when either shows; anywhere else the pressure alone says.
        parking_brake=_num(v, "parking_brake") >= 0.5
            or (_num(v, "parking_brake_trap") > 0.5 and _num(v, "parking_brake_valve") > 0.5
                and _num(v, "parking_brake") >= 0.1),
        parking_brake_trap=_num(v, "parking_brake_trap") > 0.5,
        chocked=any(v.get("is_chocked") or ()) if isinstance(v.get("is_chocked"), list)
            else bool(_num(v, "is_chocked")),
        engine_running=running,
        wind_dir_true=round(_num(v, "wind_dir") % 360, 1), wind_kt=round(_num(v, "wind_ms") * KT_PER_MS, 1),
        magvar=round(-_num(v, "magvar"), 1),  # (X-Plane's is west-positive: true = magnetic - variation)
        altimeter_setting_inhg=round(qnh * INHG_PER_PA, 2) if qnh > 0 else 29.92,
        temperature_c=round(float(oat), 1) if oat is not None else None,
        visibility_m=round(float(vis) * 1609.34) if vis is not None else None,
        precip=precip,
        zulu_s=round(_num(v, "zulu_s"), 1), local_s=round(_num(v, "local_s"), 1) if v.get("local_s") is not None else None,
        fuel_lb=round(_num(v, "fuel_kg") * LB_PER_KG, 1),
        fuel_flow_pph=round(_first(flow) * LB_PER_KG * 3600.0, 1),
        gross_weight_lb=round(_num(v, "weight_kg") * LB_PER_KG, 1),
        pitch_deg=round(_num(v, "pitch_deg"), 1), bank_deg=round(_num(v, "bank_deg"), 1),
        tas_kt=round(_num(v, "tas_kt") * KT_PER_MS, 1),
        pushback_attached=bool(_num(v, "pushback_attached")),
    )


def _xplane_selector(value) -> str:
    return {0: "off", 1: "left", 2: "center", 3: "right", 4: "all", 5: "aft"}.get(int(value or 0), "unknown")


def _xplane_fuel_selectors(v: dict[str, Any], count: int) -> list[str]:
    count = max(1, min(4, int(count or 1)))
    if count == 1:
        return [_xplane_selector(v.get("fuel_selector"))]
    out = [_xplane_selector(v.get("fuel_selector_left")), _xplane_selector(v.get("fuel_selector_right"))]
    master = _xplane_selector(v.get("fuel_selector"))
    return (out + [master] * count)[:count]


def _index(values, index: int):
    """One array element rounded for telemetry, or None when X-Plane did not publish the array/index."""
    if not isinstance(values, list) or index >= len(values):
        return None
    try:
        return round(float(values[index]), 1)
    except (TypeError, ValueError, OverflowError):
        return None


def systems(v: dict[str, Any], t: float) -> AircraftSystems:
    brake = _num(v, "speedbrake")
    engines = v.get("engines") or []
    count = int(_num(v, "engine_count", 1)) or 1
    kind = simconnect_engine_type(_first(v.get("engine_type"), 0))
    reversers = v.get("reversers") or []
    flap_detents = int(_num(v, "flap_detents"))
    return AircraftSystems(
        t=t,
        gear_pct=round(_first(v.get("gear_ratio"), 1.0), 2),
        flaps_pct=round(_num(v, "flap_deploy") * 100.0, 1),
        flaps_positions=flap_detents,
        spoilers_pct=round(max(0.0, brake) * 100.0, 1), spoilers_armed=brake < -0.25,
        light_landing=bool(_num(v, "light_landing")), light_taxi=bool(_num(v, "light_taxi")),
        light_strobe=bool(_num(v, "light_strobe")), light_beacon=bool(_num(v, "light_beacon")),
        light_nav=bool(_num(v, "light_nav")),
        ap_master=bool(_num(v, "ap_master")), ap_heading=_num(v, "ap_heading") > 0, ap_nav=_num(v, "ap_nav") > 0,
        ap_approach=_num(v, "ap_approach") > 0, ap_altitude=_num(v, "ap_altitude") > 0, ap_vs=_num(v, "ap_vs") > 0,
        ap_flc=_num(v, "ap_flc") > 0, athr_armed=_num(v, "athr", -1) >= 0,
        ap_heading_sel=round(_num(v, "ap_heading_sel") % 360, 1), ap_altitude_sel=float(round(_num(v, "ap_altitude_sel"))),
        ap_speed_sel=float(round(_num(v, "ap_speed_sel"))), ap_vs_sel=float(round(_num(v, "ap_vs_sel"))),
        com1_standby_mhz=round(_num(v, "com1_stby_khz") / 1000.0, 3), nav1_mhz=round(_num(v, "nav1_hz") / 100.0, 3),
        radio_height_ft=float(round(min(_num(v, "radio_height_ft"), 2500.0), -1)),
        battery=bool(_num(v, "battery")),
        engines_running=sum(1 for e in (engines[:count] if isinstance(engines, list) else [engines]) if e),
        engine_n1_pct=tuple(round(float(x), 1) for x in ((v.get("n1") or [])[:4] if isinstance(v.get("n1"), list) else [v.get("n1") or 0.0])),
        engine_n2_pct=tuple(round(float(x), 1) for x in ((v.get("n2") or [])[:4] if isinstance(v.get("n2"), list) else [v.get("n2") or 0.0])),
        engine_rpm=tuple(round(float(x), 1) for x in ((v.get("rpm") or [])[:4] if isinstance(v.get("rpm"), list) else [v.get("rpm") or 0.0])),
        engine_itt_c=tuple(round(float(x) if _num(v, "itt_is_c", 1) else (float(x) - 32.0) * 5.0 / 9.0, 1)
                           for x in ((v.get("itt") or [])[:4] if isinstance(v.get("itt"), list) else [v.get("itt") or 0.0])),
        engine_cht_c=tuple(round(float(x) if _num(v, "cht_is_c", 1) else (float(x) - 32.0) * 5.0 / 9.0, 1)
                           for x in ((v.get("cht") or [])[:4] if isinstance(v.get("cht"), list) else [v.get("cht") or 0.0])),
        engine_torque_nm=tuple(round(float(x), 1) for x in ((v.get("torque") or [])[:4] if isinstance(v.get("torque"), list) else [v.get("torque") or 0.0])),
        max_rated_rpm=float(round(_num(v, "max_rpm_rs") * 9.54929658551372)),
        mach=round(_num(v, "mach"), 2),
        vs0_kt=float(round(_num(v, "vso"))), vs1_kt=float(round(_num(v, "vs"))), vmo_kt=float(round(_num(v, "vno"))),
        stall_warning=bool(_num(v, "stall")), overspeed_warning=bool(_num(v, "overspeed")),
        aoa_deg=round(_num(v, "aoa"), 1),
        loc_received=bool(_num(v, "loc")), gs_received=bool(_num(v, "gs")),
        # (dots, 2.5 full scale, to MSFS's -127..127 in tens)
        loc_deviation=int(round(max(-127.0, min(127.0, _num(v, "loc_dots") * 127 / 2.5)), -1)),
        gs_deviation=int(round(max(-127.0, min(127.0, _num(v, "gs_dots") * 127 / 2.5)), -1)),
        g_force=round(_num(v, "g", 1.0) * 20) / 20, ice_pct=float(round(max(0.0, _num(v, "ice")) * 100)),
        anti_ice=bool(_first(v.get("anti_ice"))),
        # X-Plane's switch: 0 RTO, 1 off, 2-5 the levels (the profiles read it as it comes)
        autobrake=int(_num(v, "autobrake", -1)),
        reverser_pct=float(round(max([0.0] + [float(r) for r in (reversers[:count] if isinstance(reversers, list) else [])])
                                 * 100, -1)),
        jet=kind == 1, piston=kind == 0,
        seatbelt=bool(_num(v, "seatbelt")), apu_pct=round(max(0.0, min(1.0, _num(v, "apu_n1") / 100.0)), 2),
        elevator_trim_pct=round(_num(v, "elevator_trim") * 100.0, 1),
        aileron_trim_pct=round(_num(v, "aileron_trim") * 100.0, 1),
        rudder_trim_pct=round(_num(v, "rudder_trim") * 100.0, 1),
        engine_count=count, engine_type=kind,
        engine_condition_ratio=tuple(round(float(x), 2) for x in (v.get("condition_ratio") or [])[:4]),
        engine_throttle_pct=tuple(round(float(x) * 100.0, 1) for x in (v.get("throttle_ratio") or [])[:4]),
        fuel_left_gal=round(float((v.get("fuel_tank_kg") or [0.0])[0] if isinstance(v.get("fuel_tank_kg"), list) else 0.0)
                            * LB_PER_KG / (6.7 if kind in (1, 3, 5) else 6.0), 1),
        fuel_right_gal=round(float((v.get("fuel_tank_kg") or [0.0, 0.0])[1]
                                   if isinstance(v.get("fuel_tank_kg"), list) and len(v.get("fuel_tank_kg")) > 1 else 0.0)
                             * LB_PER_KG / (6.7 if kind in (1, 3, 5) else 6.0), 1),
        fuel_selectors=tuple(_xplane_fuel_selectors(v, count)),
        fuel_capacity_lb=round(_num(v, "fuel_capacity_kg") * LB_PER_KG, 1),
        fuel_tank_ratios=tuple(round(float(x), 4) for x in (v.get("fuel_tank_ratios") or [])[:9]),
        fuel_tank_capacities_gal=tuple(
            round(_num(v, "fuel_capacity_kg") * LB_PER_KG * max(0.0, float(x))
                  / (6.7 if kind in (1, 3, 5) else 6.0), 2)
            for x in (v.get("fuel_tank_ratios") or [])[:9]),
        rotor_rpm_pct=rotor_rpm_pct(v, count),
        # X-Plane's surface datarefs already use trailing-edge-down/right as positive. Wing indices 0/1 are the
        # ordinary left/right ailerons, 8 the left elevator and 10 the rudder.
        surface_left_aileron_deg=_index(v.get("aileron_surface_deg"), 0),
        surface_right_aileron_deg=_index(v.get("aileron_surface_deg"), 1),
        surface_elevator_deg=_index(v.get("elevator_surface_deg"), 8),
        surface_rudder_deg=_index(v.get("rudder_surface_deg"), 10),
        avionics=bool(_num(v, "avionics")), pitot_heat=bool(_num(v, "pitot_heat")),
        window_heat=bool(_num(v, "window_heat")),
        wing_heat=bool(_num(v, "wing_heat_electric")) or bool(_num(v, "wing_heat_bleed"))
        or _num(v, "wing_heat_boots") > 0,
        oxygen_on=bool(_num(v, "o2_valve")), no_smoking=bool(_num(v, "no_smoking")),
        yaw_damper=bool(_num(v, "yaw_damper")), autothrottle_active=bool(_num(v, "athr_on")),
        hydraulic_pump=bool(_first(v.get("hyd_pump_elec")))
        or any(bool(x) for x in (v.get("hyd_pump_eng") or [])[:count]),
        hydraulic_pressure=_num(v, "hyd_pressure", -1.0),
        main_bus_volts=_first(v.get("bus_volts"), -1.0), battery_amps=_first(v.get("batt_amps")),
        # The vacuum system's nominal ceiling is about 5 inHg; the published ratio rides on it.
        suction_inhg=round(_num(v, "suction") * 5.0, 2),
        wiper_pos=int(_num(v, "wiper", -1)),
        doors_open_pct=round(max([0.0] + [float(x) for x in (v.get("doors") or [])]) * 100.0, 1),
        brake_left_pct=round(_num(v, "brake_left") * 100.0, 1),
        brake_right_pct=round(_num(v, "brake_right") * 100.0, 1),
        minimums_ft=round(_num(v, "minima_ft"), 1),
        cabin_altitude_ft=round(_num(v, "cabin_alt"), 1), cabin_altitude_goal_ft=round(_num(v, "cabin_goal"), 1),
        bleed_air_on=_num(v, "bleed_mode") > 0,
        apu_on=_num(v, "apu_switch") >= 1 or bool(_num(v, "apu_running")),
        apu_gen=bool(_num(v, "apu_gen")), apu_bleed=bool(_num(v, "apu_bleed")),
        pack_left=bool(_num(v, "pack_left")), pack_right=bool(_num(v, "pack_right")),
        thrust_vector_ratio=round(_num(v, "thrust_vector"), 2),
        engine_prop_ratio=tuple(round(float(x), 2) for x in (v.get("prop_ratio") or [])[:4]),
        # On a turboprop the same channel is the condition lever (``engine_condition_ratio`` is it as a ratio).
        engine_mixture_pct=tuple(round(float(x) * 100.0, 1) for x in (v.get("condition_ratio") or [])[:4]),
        engine_ignition=tuple(round(float(x), 1) for x in (v.get("ignition_key") or [])[:4]),
        engine_igniters=tuple(round(float(x), 1) for x in (v.get("igniters") or [])[:4]),
        engine_starter=tuple(round(float(x), 1) for x in (v.get("starter_hit") or [])[:4]),
        engine_fuel_pump=tuple(round(float(x), 1) for x in (v.get("fuel_pump") or [])[:4]),
        engine_generator=tuple(round(float(x), 1) for x in (v.get("generator") or [])[:4]),
        engine_anti_ice_on=tuple(round(float(x), 1) for x in (v.get("anti_ice") or [])[:4]),
        engine_prop_deice_on=tuple(round(float(x), 1) for x in (v.get("prop_deice") or [])[:4]),
        engine_cowl_pct=tuple(round(float(x) * 100.0, 1) for x in (v.get("cowl") or [])[:4]),
        engine_carb_heat_pct=tuple(round(float(x) * 100.0, 1) for x in (v.get("carb_heat") or [])[:4]),
        engine_oil_pressure_psi=tuple(round(float(x), 1) for x in (v.get("oil_press") or [])[:4]),
        engine_bleed_on=tuple(round(float(x), 1) for x in (v.get("eng_bleed") or [])[:4]),
        rotor_brake=bool(_num(v, "rotor_brake")),
        rotor_governor=bool(_first(v.get("governor_on"))),
        rotor_clutch_ratio=round(_num(v, "clutch_ratio", -1.0), 2),
        collective_ratio=round(_first(v.get("prop_ratio")), 2) if kind == 4 else None,
    )


def identity(v: dict[str, Any], t: float) -> AircraftIdentity:
    icao = str(v.get("icao") or "").strip().upper()
    title = str(v.get("name") or "").strip()
    # The type as a callsign says it, as MSFS's ATC TYPE has it: the maker in the aircraft's name ("Boeing 737-800":
    # "Boeing 6NN"), else the designator (a light aircraft's "C172" is said "Skyhawk" from there)
    first = title.split()[0] if title.split() else ""
    maker = first.title() if first.isalpha() and len(first) >= 3 and first.upper() != icao else icao
    return AircraftIdentity(t=t, title=title, atc_id=str(v.get("tail") or "").strip().upper(), atc_type=maker,
                            atc_model=icao)


def traffic(v: dict[str, Any], types: list[str], flights: list[str]) -> tuple[TrafficTarget, ...]:
    """X-Plane's TCAS targets: its own AI, and a traffic plugin's (LiveTraffic, xPilot ...) where one writes them. The
    first is the user's aircraft."""
    lats, lons = v.get("tcas_lat") or [], v.get("tcas_lon") or []
    count = min(int(_num(v, "tcas_count")), len(lats), len(lons), TCAS_TARGETS)
    out = []
    for i in range(1, count):
        lat, lon = float(lats[i]), float(lons[i])
        if abs(lat) < 1e-6 and abs(lon) < 1e-6:
            continue

        def at(key: str, default: float = 0.0) -> float:
            seq = v.get("tcas_" + key) or []
            return float(seq[i]) if i < len(seq) else default

        hex_ = int(at("hex"))
        flight = flights[i] if i < len(flights) else ""
        out.append(TrafficTarget(
            object_id=hex_ or 10_000_000 + i, atc_id=flight, atc_model=types[i] if i < len(types) else "",
            lat=round(lat, 6), lon=round(lon, 6), alt_ft=round(at("ele") * FT_PER_M, 1), hdg_true=round(at("psi") % 360, 1),
            gs_kt=round(at("speed") * KT_PER_MS, 1), on_ground=bool(at("wow")), gear=at("gear", 1.0)))
    return tuple(out)

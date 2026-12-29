"""Timed holding-pattern execution shared by the fixed-wing and rotorcraft autonomous controllers.

ATC owns the clearance and detects the laps. This module owns only the pilot geometry: cross the fix, turn the
published side, fly the published leg time, then use cross-track correction inbound. It is deliberately independent
of whether the outer controller steers an autopilot heading or helicopter cyclic.
"""

import math

from localtc.autofly.fixed_wing import clamp
from localtc.sim_api.geo import bearing_deg, haversine_nm


def hold_frame(own, hold) -> tuple[float, float, float]:
    """Distance nm, along-track nm past the fix, and cross-track nm right of the inbound course."""
    dist = haversine_nm(own.lat, own.lon, hold.lat, hold.lon)
    east = ((own.lon - hold.lon + 540.0) % 360.0 - 180.0) * 60.0 * math.cos(math.radians((own.lat + hold.lat) / 2.0))
    north = (own.lat - hold.lat) * 60.0
    inbound = math.radians(hold.inbound_true)
    ux, uy = math.sin(inbound), math.cos(inbound)
    along = east * ux + north * uy
    cross = east * uy - north * ux
    return dist, along, cross


def entry_for(hold, heading: float) -> str:
    """The FAA-recommended entry sector at the holding fix: direct, teardrop or parallel.

    ``heading`` is the aircraft's heading crossing the fix. The seventy-degree teardrop line is on the holding side;
    the hundred-and-ten-degree parallel sector is opposite it, reversed for a nonstandard left-turn pattern.
    """
    outbound = (hold.inbound_true + 180.0) % 360.0
    rel = (outbound - heading + 180.0) % 360.0 - 180.0  # positive: outbound to the right of the nose
    if hold.turn == "right":
        if 0.0 <= rel <= 70.0:
            return "teardrop"
        if -110.0 <= rel < 0.0:
            return "parallel"
    else:
        if -70.0 <= rel <= 0.0:
            return "teardrop"
        if 0.0 < rel <= 110.0:
            return "parallel"
    return "direct"


def timed_hold_heading(state, own, hold, t: float) -> float:
    """The next racetrack heading for a state object with ``hold_segment`` and ``hold_segment_t``."""
    dist, along, cross = hold_frame(own, hold)
    inbound = hold.inbound_true % 360.0
    reciprocal = (inbound + 180.0) % 360.0
    turn_sign = 1.0 if hold.turn == "right" else -1.0
    if not state.hold_segment:
        state.hold_segment = "to_fix"
        state.hold_segment_t = t
    if state.hold_segment == "to_fix":
        if dist < 0.65 or (dist < 1.5 and along > 0.15):
            state.hold_entry = entry_for(hold, own.track_true_deg or own.hdg_true)
            state.hold_segment = {"direct": "outbound_turn", "teardrop": "teardrop_out",
                                  "parallel": "parallel_out"}[state.hold_entry]
            state.hold_segment_t = t
        else:
            return bearing_deg(own.lat, own.lon, hold.lat, hold.lon)
    elapsed = t - state.hold_segment_t
    if state.hold_segment == "teardrop_out":
        # Thirty degrees into the holding side for the published minute, then turn back toward the inbound course.
        if elapsed >= max(45.0, hold.leg_min * 60.0):
            state.hold_segment = "inbound_turn"
            state.hold_segment_t = t
            return inbound
        return (reciprocal - 30.0 * turn_sign) % 360.0
    if state.hold_segment == "parallel_out":
        # Parallel the outbound course on the non-holding side for the published minute.
        if elapsed >= max(45.0, hold.leg_min * 60.0):
            state.hold_segment = "parallel_return"
            state.hold_segment_t = t
        return reciprocal
    if state.hold_segment == "parallel_return":
        # Then turn through more than 180 degrees back to the fix/intercept. Position closure is deliberately the
        # test here rather than another fixed-time turn: the wind decides how far the parallel leg drifted.
        if dist < 0.65 or (dist < 1.5 and along > 0.15) or elapsed > 100.0:
            state.hold_segment = "outbound_turn"
            state.hold_segment_t = t
            return (inbound + 90.0 * turn_sign) % 360.0
        bearing = bearing_deg(own.lat, own.lon, hold.lat, hold.lon)
        return (bearing + clamp(-cross * 6.0, -20.0, 20.0)) % 360.0
    if state.hold_segment == "outbound_turn":
        if elapsed >= 42.0:
            state.hold_segment = "outbound"
            state.hold_segment_t = t
            return reciprocal
        # The intermediate ninety-degree line makes the assigned turn side explicit: a 180-degree autopilot
        # heading change has no shortest side and otherwise chooses it at random.
        return (inbound + 90.0 * turn_sign) % 360.0 if elapsed < 20.0 else reciprocal
    if state.hold_segment == "outbound":
        if elapsed >= max(45.0, hold.leg_min * 60.0):
            state.hold_segment = "inbound_turn"
            state.hold_segment_t = t
        return reciprocal
    if state.hold_segment == "inbound_turn":
        if elapsed >= 42.0:
            state.hold_segment = "inbound"
            state.hold_segment_t = t
            return inbound
        return (reciprocal + 90.0 * turn_sign) % 360.0 if elapsed < 20.0 else inbound
    # Inbound: close the cross-track error gently. On the next fix passage the pattern repeats.
    if dist < 0.55 or (dist < 1.4 and along > 0.12):
        state.hold_segment = "outbound_turn"
        state.hold_segment_t = t
        state.hold_entry = "direct"
        return (inbound + 90.0 * turn_sign) % 360.0
    correction = clamp(-cross * 8.0, -30.0, 30.0)
    return (inbound + correction) % 360.0

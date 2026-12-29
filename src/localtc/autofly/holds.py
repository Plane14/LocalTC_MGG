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
    rel = (heading - outbound + 180.0) % 360.0 - 180.0  # positive: nose clockwise of the reciprocal course
    if hold.turn == "right":
        if -70.0 <= rel <= 0.0:
            return "teardrop"
        if 0.0 < rel <= 110.0:
            return "parallel"
    else:
        if 0.0 <= rel <= 70.0:
            return "teardrop"
        if -110.0 <= rel < 0.0:
            return "parallel"
    return "direct"


def wind_corrected_heading(course: float, own) -> float:
    """The heading that makes ``course`` in a steady wind, using the sim's measured wind at the aircraft."""
    wind_kt = float(getattr(own, "wind_kt", 0.0) or 0.0)
    speed = float(getattr(own, "tas_kt", 0.0) or getattr(own, "gs_kt", 0.0) or 0.0)
    if wind_kt < 1.0 or speed < 40.0:
        return course % 360.0
    # Positive crosswind is wind from the right, so the crab is right/positive into it.
    crosswind = wind_kt * math.sin(math.radians(float(getattr(own, "wind_dir_true", 0.0) or 0.0) - course))
    crab = math.degrees(math.asin(clamp(crosswind / max(speed, 1.0), -0.45, 0.45)))
    return (course + crab) % 360.0


def headwind_kt(course: float, own) -> float:
    """Positive headwind component on ``course`` from the sim's horizontal wind."""
    wind_kt = float(getattr(own, "wind_kt", 0.0) or 0.0)
    toward = (float(getattr(own, "wind_dir_true", 0.0) or 0.0) + 180.0) % 360.0
    return -wind_kt * math.cos(math.radians(toward - course))



def holding_turn_seconds(own) -> float:
    """Seconds for the racetrack half-turn: standard rate, or the rate a 25-degree bank gives at high speed."""
    speed = max(70.0, float(getattr(own, "tas_kt", 0.0) or getattr(own, "gs_kt", 0.0) or 100.0))
    rate = min(3.0, 1091.0 * math.tan(math.radians(25.0)) / speed)
    return 180.0 / max(1.2, rate)

def outbound_seconds(hold, own) -> float:
    """The published inbound minute converted to the wind-corrected outbound leg time."""
    nominal = max(45.0, hold.leg_min * 60.0)
    speed = max(70.0, float(getattr(own, "tas_kt", 0.0) or getattr(own, "gs_kt", 0.0) or 100.0))
    outbound = (hold.inbound_true + 180.0) % 360.0
    ground = max(35.0, speed - headwind_kt(outbound, own))
    return nominal * clamp(speed / ground, 0.75, 1.45)


def timed_hold_heading(state, own, hold, t: float, wind_correct: bool = True) -> float:
    """The next racetrack heading for a state object with ``hold_segment`` and ``hold_segment_t``."""
    dist, along, cross = hold_frame(own, hold)
    wch = wind_corrected_heading if wind_correct else lambda course, _own: course % 360.0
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
        if elapsed >= outbound_seconds(hold, own):
            state.hold_segment = "inbound_turn"
            state.hold_segment_t = t
            return wch(inbound, own)
        return wch((reciprocal - 30.0 * turn_sign) % 360.0, own)
    if state.hold_segment == "parallel_out":
        # Turn opposite the pattern onto the outbound course on the non-holding side, then parallel it for the
        # published minute. The first intermediate heading forces the correct side of an otherwise shortest-way
        # autopilot turn; the extra twenty seconds keep the measured parallel leg from being spent inside that turn.
        if elapsed < 20.0:
            return wch((reciprocal - 90.0 * turn_sign) % 360.0, own)
        if elapsed >= outbound_seconds(hold, own) + 20.0:
            state.hold_segment = "parallel_return"
            state.hold_segment_t = t
        return wch(reciprocal, own)
    if state.hold_segment == "parallel_return":
        # Then turn in the pattern's direction through more than 180 degrees back to the fix/inbound course. The
        # first ninety-degree line is forced long enough that an autopilot's shortest-way heading logic cannot turn
        # back the wrong way; after that, position closure rather than another clock decides the return because
        # the wind decides how far the parallel leg drifted.
        if elapsed < 20.0:
            return wch((reciprocal + 90.0 * turn_sign) % 360.0, own)
        if dist < 0.65 or (dist < 1.5 and along > 0.15) or elapsed > 100.0:
            state.hold_segment = "outbound_turn"
            state.hold_segment_t = t
            return (inbound + 90.0 * turn_sign) % 360.0
        bearing = bearing_deg(own.lat, own.lon, hold.lat, hold.lon)
        return (bearing + clamp(-cross * 6.0, -20.0, 20.0)) % 360.0
    if state.hold_segment == "outbound_turn":
        half_turn = holding_turn_seconds(own)
        if elapsed >= half_turn:
            state.hold_segment = "outbound_rollout"
            state.hold_segment_t = t
            return reciprocal
        # The intermediate ninety-degree line makes the assigned turn side explicit: a 180-degree autopilot
        # heading change has no shortest side and otherwise chooses it at random.
        return wch((inbound + 90.0 * turn_sign) % 360.0 if elapsed < half_turn / 2.0 else reciprocal, own)
    if state.hold_segment == "outbound_rollout":
        # The published leg is timed from wings level outbound (abeam the fix where that is later). A clock-only
        # transition starts it inside the turn whenever wind, inertia or a lazy autopilot leaves the nose behind.
        track = float(getattr(own, "track_true_deg", 0.0) or getattr(own, "hdg_true", 0.0) or reciprocal)
        aligned = abs(((track - reciprocal + 540.0) % 360.0) - 180.0) < 30.0
        abeam = along <= 0.05
        if (aligned and abeam) or elapsed >= holding_turn_seconds(own) + 20.0:
            state.hold_segment = "outbound"
            state.hold_segment_t = t
        return wch(reciprocal, own)
    if state.hold_segment == "outbound":
        if elapsed >= outbound_seconds(hold, own):
            state.hold_segment = "inbound_turn"
            state.hold_segment_t = t
        return wch(reciprocal, own)
    if state.hold_segment == "inbound_turn":
        half_turn = holding_turn_seconds(own)
        if elapsed >= half_turn:
            state.hold_segment = "inbound"
            state.hold_segment_t = t
            return inbound
        return wch((reciprocal + 90.0 * turn_sign) % 360.0 if elapsed < half_turn / 2.0 else inbound, own)
    # Inbound: close the cross-track error gently. On the next fix passage the pattern repeats.
    if dist < 0.55 or (dist < 1.4 and along > 0.12):
        state.hold_segment = "outbound_turn"
        state.hold_segment_t = t
        state.hold_entry = "direct"
        return (inbound + 90.0 * turn_sign) % 360.0
    correction = clamp(-cross * 8.0, -30.0, 30.0)
    return wch((inbound + correction) % 360.0, own)

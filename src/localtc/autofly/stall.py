"""Pure stall and spin/spiral recovery decisions for autonomous fixed-wing flight.

Adapted from MeridianATC's stall watch. The wing is unloaded first; power and altitude recovery come only after the
wing is flying again. Fast rotation with the wing stalled is flown as a spin (power off, ailerons neutral, opposite
rudder, nose down), while a fast unstalled spiral remains the UPRT power-roll-pull problem.
"""

from __future__ import annotations

from dataclasses import dataclass

from localtc.autofly.upset import UpsetConfig, UpsetSample, is_spiral_dive

HORN_S = 0.5
SPEED_S = 1.0
MIN_AGL_FT = 50.0
CLEAR_S = 1.5
PUSH = -0.45
WINGS_LEVEL = 0.6


@dataclass(frozen=True)
class StallSample:
    now: float
    on_ground: bool
    agl_ft: float | None
    ias_kt: float
    stall_kt: float
    heading_deg: float
    pitch_deg: float
    bank_deg: float
    stall_warning: bool = False
    aoa_deg: float | None = None
    stall_aoa_deg: float = 0.0
    roll_rate_degs: float | None = None


@dataclass
class StallState:
    since: float = 0.0
    clear_since: float = 0.0
    recovering: bool = False
    warned: bool = False
    count: int = 0
    last_heading: float | None = None
    last_heading_t: float = 0.0
    last_yaw_rate: float = 0.0

    def reset(self) -> None:
        self.since = self.clear_since = 0.0
        self.recovering = self.warned = False
        self.last_heading = None
        self.last_heading_t = 0.0
        self.last_yaw_rate = 0.0


@dataclass(frozen=True)
class StallCommand:
    aileron: float
    elevator: float
    rudder: float
    throttle: float
    spoilers: bool = False
    spin: bool = False
    spiral: bool = False
    finished: bool = False


def trigger(sample: StallSample) -> str:
    """Which instrument is calling the stall: horn, alpha, or the book-speed fallback."""
    high = (9999.0 if sample.agl_ft is None else float(sample.agl_ft)) > MIN_AGL_FT
    if high and sample.stall_warning:
        return "horn"
    if high and sample.stall_aoa_deg > 0.0 and sample.aoa_deg is not None and sample.aoa_deg >= sample.stall_aoa_deg:
        return "alpha"
    if high and sample.stall_kt > 0.0 and 0.0 < sample.ias_kt < sample.stall_kt * 0.97:
        return "speed"
    return ""


def wing_clear(sample: StallSample) -> bool:
    """Every published instrument agreeing that the wing is flying again."""
    if sample.stall_warning:
        return False
    if sample.aoa_deg is not None:
        ceiling = sample.stall_aoa_deg - 2.0 if sample.stall_aoa_deg > 2.0 else 8.0
        if sample.aoa_deg >= ceiling:
            return False
    return not (sample.stall_kt > 0.0 and sample.ias_kt < sample.stall_kt * 1.15)


def monitor(sample: StallSample, state: StallState) -> bool:
    """Update stall persistence and recovery hysteresis; True while the recovery owns the aircraft."""
    if sample.on_ground:
        state.reset()
        return False
    if state.recovering:
        if not wing_clear(sample):
            state.clear_since = 0.0
            return True
        if not state.clear_since:
            state.clear_since = sample.now
            return True
        if sample.now - state.clear_since >= CLEAR_S:
            state.reset()
            return False
        return True

    trig = trigger(sample)
    if not trig:
        state.since = 0.0
        state.warned = False
        return False
    if not state.since:
        state.since = sample.now
        return False
    if sample.now - state.since < (SPEED_S if trig == "speed" else HORN_S):
        return False
    state.recovering = True
    state.count += 1
    state.clear_since = 0.0
    state.last_heading = None
    state.last_heading_t = 0.0
    state.last_yaw_rate = 0.0
    return True


def yaw_rate(sample: StallSample, state: StallState) -> float:
    """Heading change per second, held between distinct telemetry samples."""
    hdg = float(sample.heading_deg)
    last = state.last_heading
    if last is None or sample.now <= state.last_heading_t:
        state.last_heading, state.last_heading_t, state.last_yaw_rate = hdg, sample.now, 0.0
        return 0.0
    dt = sample.now - state.last_heading_t
    if abs(hdg - last) < 1e-4:
        if dt < 0.6:
            return state.last_yaw_rate
        state.last_heading, state.last_heading_t, state.last_yaw_rate = hdg, sample.now, 0.0
        return 0.0
    if dt < 0.15:
        return state.last_yaw_rate
    delta = (hdg - last + 540.0) % 360.0 - 180.0
    rate = delta / dt
    state.last_heading, state.last_heading_t, state.last_yaw_rate = hdg, sample.now, rate
    return rate


def recovery_command(sample: StallSample, state: StallState) -> StallCommand:
    """One tick of the recovery itself.

    In a spin the controls are power off, ailerons neutral, rudder opposite the rotation and elevator down. In a
    high-speed spiral those spin inputs are wrong; level the wings first, then pull only when the bank gate opens.
    """
    yaw = yaw_rate(sample, state)
    if abs(yaw) > 40.0:
        spiral_sample = UpsetSample(
            now=sample.now, on_ground=sample.on_ground, ias_kt=sample.ias_kt, pitch_deg=sample.pitch_deg,
            bank_deg=sample.bank_deg, stall_warning=sample.stall_warning, aoa_deg=sample.aoa_deg,
            roll_rate_degs=sample.roll_rate_degs,
        )
        if is_spiral_dive(spiral_sample, UpsetConfig(stall_kt=sample.stall_kt, stall_aoa_deg=sample.stall_aoa_deg)):
            roll_rate = sample.roll_rate_degs or 0.0
            rate_want = max(-25.0, min(25.0, -sample.bank_deg * 1.2))
            aileron = max(-0.9, min(0.9, (rate_want - roll_rate) / 25.0))
            abs_bank = abs(sample.bank_deg)
            elevator = 0.0
            if abs_bank < 45.0:
                pull_scale = 1.0 if abs_bank <= 15.0 else (45.0 - abs_bank) / 30.0
                elevator = max(0.0, min(0.4, (5.0 - sample.pitch_deg) * 0.045)) * pull_scale
            return StallCommand(aileron, elevator, 0.0, 0.0, spiral=True)
        return StallCommand(0.0, PUSH * 1.6, -1.0 if yaw > 0.0 else 1.0, 0.0, spin=True)

    wing_flying = sample.stall_kt > 0.0 and sample.ias_kt >= sample.stall_kt * 1.05
    throttle = 1.0 if wing_flying and sample.pitch_deg < 5.0 else 0.4
    push = PUSH
    if wing_flying and sample.pitch_deg < -8.0:
        push = 0.18  # ease out of the dive first; do not keep diving to an arbitrary speed margin
    elif sample.pitch_deg < -5.0 or (wing_flying and sample.pitch_deg < 5.0):
        push = 0.0
    if sample.agl_ft is not None and sample.agl_ft < 500.0:
        push = max(push, -0.25)
    aileron = -max(-1.0, min(1.0, sample.bank_deg / 40.0)) * WINGS_LEVEL
    return StallCommand(aileron, push, 0.0, throttle)

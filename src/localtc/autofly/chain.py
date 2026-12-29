"""Preparing the next leg of a chained autonomous flight without replacing the ATC engine object."""

from __future__ import annotations

import dataclasses
import logging

from localtc.atc_core.engine import AtcEngine
from localtc.atc_core.route import Route

from .fixed_wing import ChainPlan

log = logging.getLogger(__name__)


def reset_engine_for_chain(engine: AtcEngine, plan: ChainPlan) -> bool:
    """Reset ``engine`` in place for the next leg.

    ATC, the radio copilot, the monitoring pilot and the UI all hold the same engine object, so replacing the object
    would leave them flying the old leg. A fresh engine is built and its state moved into the live object instead.
    """
    try:
        cfg = dataclasses.replace(
            engine.cfg,
            origin=plan.origin,
            destination=plan.destination,
            cruise_ft=plan.cruise_ft,
            rules=plan.rules,
            route=(),
            dep_runway="",
            arr_runway="",
            approach="auto",
        )
        fresh = AtcEngine(cfg, library=engine.libraries["faa"], interpreter=engine.interpreter, phraser=engine.phraser)
        # These are live-application connections, not leg state: the traffic manager's object IDs, the gate cache,
        # the ramp frequency and the voice queue. Moving a fresh engine's state over the live object must not cut them.
        carried = {name: getattr(engine, name) for name in (
            "managed_traffic", "static_traffic", "route_of", "planned_stands", "gate_source", "ramp_mhz",
            "voices_behind", "said_ahead", "copilot_ahead", "real_weather_coming",
        ) if hasattr(engine, name)}
        # The configured destination belongs to the new leg. The origin is still deliberately not written into the
        # session here: the engine's nearest-airport logic confirms it from the aircraft's real position on the first
        # state update, which also covers a pilot who taxied to a different airport before the chain loaded.
        engine.__dict__.clear()
        engine.__dict__.update(fresh.__dict__)
        engine.route = Route(cfg.route)
        engine.cfg = cfg
        for name, value in carried.items():
            setattr(engine, name, value)
        log.info("Prepared chained flight %s -> %s at %d ft", plan.origin, plan.destination, plan.cruise_ft)
        return True
    except Exception:
        log.exception("Could not prepare chained flight %s -> %s", plan.origin, plan.destination)
        return False


__all__ = ["reset_engine_for_chain"]

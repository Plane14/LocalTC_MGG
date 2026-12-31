"""Keep the simulator's FMS on the same leg as autonomous flight, adapted from MeridianATC.

A vector or direct-to is not only flown on the heading bug: the box's active leg is rewritten from present position,
so a later "resume own navigation" does not steer back to a fix already behind the aircraft.
"""

from __future__ import annotations

from localtc.atc_core.fms_plan import FmsRoute, direct_from_present, payload_route
from localtc.sim_api import LoadFmsPlan


def route_payload(ctx) -> FmsRoute | None:
    """The live ATC route, or the simulator plan read back where no route was filed into LocalTC."""
    engine_route = getattr(ctx.engine, "route", None) if ctx.engine is not None else None
    if engine_route is not None and getattr(engine_route, "fixes", ()):
        flight = getattr(ctx.engine.state, "flight", None) if ctx.engine is not None else None
        cfg = getattr(ctx.engine, "cfg", None)
        return payload_route(engine_route, cruise_ft=float(getattr(flight, "cruise_ft", 0) or 0),
                             ifr=str(getattr(flight, "rules", "IFR") or "IFR").upper() != "VFR",
                             sid=str(getattr(cfg, "sid", "") or ""), sid_runway=str(getattr(cfg, "dep_runway", "") or ""),
                             star=str(getattr(cfg, "star", "") or ""), star_runway=str(getattr(cfg, "arr_runway", "") or ""))
    sim_plan = getattr(ctx, "sim_fms", None)
    if sim_plan is not None and getattr(sim_plan, "fixes", ()) and not getattr(sim_plan, "own", False):
        return FmsRoute(fixes=tuple(sim_plan.fixes), origin=sim_plan.origin, destination=sim_plan.destination,
                        cruise_ft=sim_plan.cruise_ft)
    return None


async def sync_direct(ctx, director, state, *, initial: bool = False) -> bool:
    """Upload present-position-direct-active-fix once after takeoff, and once per new ATC vector.

    ``state`` carries ``fms_initial_done`` and ``fms_vector_heading``; both deliberately live in the aircraft
    controller so a new leg starts with a fresh upload.
    """
    own = ctx.own
    if own.on_ground:
        return False
    assignments = getattr(ctx.engine.state, "assignments", None) if ctx.engine is not None else None
    vector = getattr(assignments, "heading", None) if assignments is not None else None
    vector = float(vector) if vector is not None else None
    vector_due = False
    if vector is not None and getattr(state, "fms_vector_heading", None) != vector:
        vector_due = True
    elif vector is None:
        state.fms_vector_heading = None
    initial_due = bool(initial and not getattr(state, "fms_initial_done", False))
    if not vector_due and not initial_due:
        return False
    route = route_payload(ctx)
    if route is None or len(route.fixes) < 2:
        return False  # the initial upload stays due until the live route exists
    target_ident = ""
    if hasattr(state, "route_target_ident"):
        target_ident = str(getattr(state, "route_target_ident", "") or "")
    if not target_ident:
        target_ident = route.destination or route.fixes[-1].ident
    trimmed = direct_from_present(route, own.lat, own.lon, target_ident)
    if trimmed is None:
        return False
    await director.send_command(LoadFmsPlan(fixes=trimmed.fixes, origin=trimmed.origin, destination=trimmed.destination,
                                            cruise_ft=trimmed.cruise_ft, ifr=trimmed.ifr, cycle=trimmed.cycle, sid=trimmed.sid,
                                            sid_runway=trimmed.sid_runway, star=trimmed.star,
                                            star_runway=trimmed.star_runway))
    if initial_due:
        state.fms_initial_done = True
    if vector_due:
        state.fms_vector_heading = vector
    return True


def route_fixes(ctx) -> list:
    """Route fixes for navigation: ATC's filed route first, the simulator's readback where there is no filed one."""
    route = getattr(ctx.engine, "route", None) if ctx.engine is not None else None
    if route is not None and getattr(route, "fixes", ()):
        return list(route.fixes)
    sim_plan = getattr(ctx, "sim_fms", None)
    return list(getattr(sim_plan, "fixes", ()) or ()) if sim_plan is not None and not getattr(sim_plan, "own", False) else []


__all__ = ["route_fixes", "route_payload", "sync_direct"]

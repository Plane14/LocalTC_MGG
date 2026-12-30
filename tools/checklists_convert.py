"""Convert MeridianATC's per-aircraft checklist JSONs to LocalTC's bundled TOML checklists.

Each item carries its check over as the TOML item's third element: ["var", "op", value(, tolerance)], or a list of
those when every one must hold ("engN_<var>" is engine N). An item's "rules" ("ifr"/"vfr") goes fourth. Meridian's
other keys don't carry over: "accept" (the crew senses the item, it doesn't pattern answers), "execution" (a check
that resolves is verified either way), "note" (author commentary, emitted as a comment), "action" (a precondition
check — appended to the item's conditions).

    python tools/checklists_convert.py <meridian checklists dir> [<meridian checklists dir>/types]

Writes one .toml per JSON into src/localtc/crew/checklist_data/.
"""

import hashlib
import json
import re
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "src/localtc/crew/checklist_data"

# Meridian's list names to LocalTC's flight phases. Abnormal cards keep their own non-flow phase: they can be asked
# for by name, but no normal flight-phase trigger reads them unasked.
PHASES = {

    "preflight": "cockpit_prep",
    "before_start": "before_start",
    "engine_start": "before_start",
    "after_start": "after_start",
    "taxi": "taxi",
    "before_takeoff": "line_up",
    "takeoff": "line_up",
    "after_takeoff": "after_takeoff",
    "climb": "climb",
    "cruise": "cruise",
    "descent": "descent",
    "approach": "approach",
    "before_landing": "approach",
    "landing": "landing",
    "after_landing": "after_landing",
    "shutdown": "parking",
    "securing": "securing",
    "go_around": "go_around",
    "confined_area": "confined_area",
    "emergency_engine": "emergency_engine",
    "emergency_engine_out": "emergency_engine_out",
    "emergency_fire": "emergency_fire",
    "emergency_electrical": "emergency_electrical",
    "emergency_fuel": "emergency_fuel",
    "engine_failure": "engine_failure",
    "engine_fire": "engine_fire",
    "hydraulic_failure": "hydraulic_failure",
    "generator_failure": "generator_failure",
    "depressurisation": "depressurisation",
    "gear_alternate_extension": "gear_alternate_extension",
}

CLASS_FILES = {"piston_single", "piston_twin", "turboprop_single", "turboprop_twin", "business_jet", "airliner",
               "helicopter", "powered_lift"}

# A bare maker or half a type's name is a substring hit on every aircraft of that make ("airbus" on Airbus
# Helicopters' H125, "beechcraft" on the Baron): no card beats the wrong card, so they never match.
GENERIC = {"a2a", "aerosoft", "air", "airbus", "asobo", "avro", "bae", "beechcraft", "bell", "black", "boeing",
           "bombardier", "cessna", "cirrus", "diamond", "douglas", "embraer", "fenix", "flight", "flightsim",
           "flybywire", "fokker", "fsreborn", "grumman", "ifly", "inibuilds", "jets", "just", "king", "leonardo",
           "mcdonnell", "microsoft", "nemeth", "pilatus", "piper", "pmdg", "robinson", "square", "studio",
           "taog", "toliss", "xplane", "super", "g1000", "nxi", "preflight", "daher", "avro", "piaggio", "honda",
           "dornier", "eurocopter"}

VENDORS = ("blacksquare", "flightfx", "pmdg", "fenix", "flybywire", "ifly", "a2a", "fsreborn", "inibuilds",
           "toliss", "aerosoft", "nemeth", "taog", "justflight", "flightsimstudio", "carenado", "synaptic",
           "devinci", "leonardo", "zibo")


def compact(text: str) -> str:
    return "".join(ch for ch in str(text or "").lower() if ch.isalnum())


def vendors_of(path: Path, data: dict) -> list[str]:
    keys = {compact(m) for m in data.get("match") or []}
    stem = compact(path.stem)
    out = {v for v in VENDORS if stem.startswith(v) or any(k == v or k.startswith(v) for k in keys)}
    if {"just", "flight"} <= keys:
        out.add("justflight")
    if {"flightsim", "studio"} <= keys:
        out.add("flightsimstudio")
    return sorted(out)


def matches(data: dict) -> list[str]:
    # Titles mix spaces and dashes where a match writes one ("pilatus-pc-12" for "Pilatus PC-12"): every
    # separator spelling of each fragment has to be there.
    out = []
    for m in data.get("match") or []:
        m = str(m).strip()
        if m.lower() in GENERIC:
            continue
        seps = [i for i, ch in enumerate(m) if ch in " -"][:4]
        for combo in range(1 << len(seps)):
            chars = list(m)
            for bit, i in enumerate(seps):
                chars[i] = "-" if combo & (1 << bit) else " "
            out.append("".join(chars))
    return list(dict.fromkeys(out))


def text(value) -> str:
    """A field's English text: it may come as a {"en", "fr", ...} dict."""
    if isinstance(value, dict):
        return str(value.get("en") or next((str(v) for v in value.values() if v), ""))
    return str(value or "")


def q(text: str) -> str:
    """A TOML basic string."""
    return json.dumps(" ".join(str(text).split()), ensure_ascii=False)


def cond_of(item: dict):
    """The item's conditions: ["var", "op", value(, tol)] or a list of them (every one must hold). An engine index
    becomes the "engN_" prefix; the "action" precondition joins the item's own checks; a value of None is no check.
    A "manual" item is the captain's word either way — its check isn't verified even when the source wrote one."""
    if str(item.get("execution") or "").lower() == "manual":
        return None
    # The source loader overwrites a transponder_state check's expected state from the response's words: Transponder
    # ON (state 3) is not ALT reporting (state 4), and "ALT OFF" is its own panel position.
    mode = text(item.get("response")).strip().lower()
    xpdr = None
    if "alt off" in mode:
        xpdr = 3
    elif re.search(r"\balt\b|\baltitude\b|\bmode c\b|\bmode charlie\b|\bta\s*/\s*ra\b|\bta\s+ra\b", mode):
        xpdr = 4
    elif re.search(r"\bon\b|operating", mode):
        xpdr = 3
    elif re.search(r"\bstandby\b|\bstby\b", mode):
        xpdr = 1
    entries = []
    for key in ("check", "action"):
        c = item.get(key)
        for e in (c if isinstance(c, list) else [c] if c else []):
            var, op, value = e.get("var"), e.get("op"), e.get("value")
            if not var or not op or value is None:
                continue
            if var == "transponder_state" and xpdr is not None:
                op, value = "eq", xpdr
            engine = e.get("engine")
            if engine and int(engine) > 1 and not str(var).startswith("eng"):
                var = f"eng{int(engine)}_{var}"
            entry = [str(var), str(op), value]
            if e.get("tolerance") is not None:
                entry.append(e["tolerance"])
            entries.append(entry)
    if not entries:
        return None
    return entries[0] if len(entries) == 1 else entries


def name_of(path: Path, data: dict) -> str:
    # The most name-like of the match fragments: the type's own ("pa-28-warrior-ii") before its maker's or a vendor's.
    best = ""
    for m in matches(data):
        if not re.search(r"[a-zA-Z]", m):
            continue
        if re.search(r"\d", m) and len(m) > len(best):
            best = m
    if not best:
        best = next((m for m in matches(data) if re.search(r"[a-zA-Z]", m)), "")
    return re.sub(r"[_-]+", " ", best).title() if best else re.sub(r"[_-]+", " ", path.stem).title()


def convert(path: Path) -> str | None:
    data = json.loads(path.read_text(encoding="utf-8"))
    match = matches(data)
    class_name = path.stem if path.stem in CLASS_FILES else ""
    if not match and not class_name:
        return None
    lists = []
    for key, cl in (data.get("checklists") or {}).items():
        phase = PHASES.get(key)
        if phase is None:
            continue
        title = text(cl.get("title") or key).strip()
        items = []
        for it in cl.get("items") or []:
            challenge = text(it.get("challenge")).strip()
            if not challenge:
                continue
            parts = [q(challenge).upper(), q(text(it.get("response"))).upper()]
            cond = cond_of(it)
            rules = str(it.get("rules") or "").strip().lower()
            if rules and not cond:
                parts.append("[]")
            if cond:
                parts.append(json.dumps(cond, ensure_ascii=False))
            if rules:
                parts.append(q(rules))
            note = text(it.get("note")).strip()
            items.append(("  [" + ", ".join(parts) + "],",
                          f"  # note: {' '.join(note.split())}" if note else ""))
        if items:
            lists.append((key, title, phase, items))
    if not lists and not data.get("no_check"):
        return None
    head = [f"# {data.get('_comment') or 'Converted from MeridianATC ' + path.name}"]
    src = data.get("source") or ""
    lines = head + [
        "[set]",
        f"name = {q(name_of(path, data))}",
        f"source = {q(src or ('MeridianATC ' + path.name))}",
        f"match = {json.dumps(match, ensure_ascii=False)}",
        "meridian = true",
    ]
    if class_name:
        lines.append(f"class = {q(class_name)}")
    if data.get("no_check"):
        lines.append(f"no_check = {json.dumps(data.get('no_check') or [], ensure_ascii=False)}")
    if data.get("simulator"):
        lines.append(f"simulator = {q(data.get('simulator'))}")
    vendors = vendors_of(path, data)
    if vendors:
        lines.append(f"vendors = {json.dumps(vendors, ensure_ascii=False)}")
        lines.append(f"require_vendor = {str(bool(data.get('require_vendor', True))).lower()}")
    lines.append("")
    for key, title, phase, items in lists:
        lines += ["[[list]]", f"id = {q(key)}", f"name = {q(title.capitalize())}", f"phase = {q(phase)}",
                  "items = ["]
        for row, note in items:
            if note:
                lines.append(note)
            lines.append(row)
        lines += ["]", ""]
    return "\n".join(lines)


def main() -> None:
    out = 0
    paths = [path for arg in sys.argv[1:] for path in sorted(Path(arg).glob("*.json"))]
    names = {}
    for path in paths:
        names.setdefault(path.stem.replace("-", "_"), []).append(path.stem)
    for path in paths:
        text = convert(path)
        if text is None:
            print(f"  (skipped, no normal checklists: {path.name})")
            continue
        stem = path.stem.replace("-", "_")
        if len(set(names[stem])) > 1 and path.stem != stem:
            stem += "_" + hashlib.sha1(path.stem.encode()).hexdigest()[:6]
        (OUT / (stem + ".toml")).write_text(text, encoding="utf-8")
        out += 1
    print(f"{out} checklists written to {OUT}")


if __name__ == "__main__":
    main()

"""Convert MeridianATC's per-aircraft checklist JSONs to LocalTC's bundled TOML checklists.

Meridian keeps a richer card (accept words, sensed checks, execution hints) in its own variable vocabulary; LocalTC's
cards are challenge/response — the copilot senses an item by what the challenge names, and the autonomous first
officer reads the card's words for its engine-start timing. What doesn't carry over is dropped, not invented.

    python tools/checklists_convert.py <meridian checklists dir> [<meridian checklists dir>/types]

Writes one .toml per JSON into src/localtc/crew/checklist_data/.
"""

import json
import re
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "src/localtc/crew/checklist_data"

# Meridian's list names to LocalTC's flight phases. Abnormal cards (emergencies, go-around, confined-area work) are
# deliberately not mapped: they are not the flow, and under a normal phase they would run unasked.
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
}

# A bare maker or half a type's name is a substring hit on every aircraft of that make ("airbus" on Airbus
# Helicopters' H125, "beechcraft" on the Baron): no card beats the wrong card, so they never match.
GENERIC = {"air", "airbus", "avro", "bae", "beechcraft", "bell", "boeing", "bombardier", "cessna", "cirrus",
           "diamond", "embraer", "fokker", "king", "leonardo", "mcdonnell", "pilatus", "piper", "robinson"}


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


def q(text: str) -> str:
    """A TOML basic string."""
    return json.dumps(" ".join(str(text).split()), ensure_ascii=False)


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
    if not match:
        return None
    lists = []
    for key, cl in (data.get("checklists") or {}).items():
        phase = PHASES.get(key)
        if phase is None:
            continue
        title = str(cl.get("title") or key).strip()
        items = [[q(it.get("challenge") or ""), q(it.get("response") or "")]
                 for it in cl.get("items") or [] if str(it.get("challenge") or "").strip()]
        items = [[a.upper(), b.upper()] for a, b in items]
        if items:
            lists.append((key, title, phase, items))
    if not lists:
        return None
    head = [f"# {data.get('_comment') or 'Converted from MeridianATC ' + path.name}"]
    src = data.get("source") or ""
    lines = head + [
        "[set]",
        f"name = {q(name_of(path, data))}",
        f"source = {q(src or ('MeridianATC ' + path.name))}",
        f"match = {json.dumps(match, ensure_ascii=False)}",
        "",
    ]
    for key, title, phase, items in lists:
        lines += ["[[list]]", f"id = {q(key)}", f"name = {q(title.capitalize())}", f"phase = {q(phase)}",
                  "items = [", *[f"  [{a}, {b}]," for a, b in items], "]", ""]
    return "\n".join(lines)


def main() -> None:
    out = 0
    for arg in sys.argv[1:]:
        folder = Path(arg)
        for path in sorted(folder.glob("*.json")):
            text = convert(path)
            if text is None:
                print(f"  (skipped, no normal checklists: {path.name})")
                continue
            (OUT / (path.stem.replace("-", "_") + ".toml")).write_text(text, encoding="utf-8")
            out += 1
    print(f"{out} checklists written to {OUT}")


if __name__ == "__main__":
    main()

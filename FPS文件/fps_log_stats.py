"""Summarise one AGX FPS training.jsonl (or .jsonl.gz) without uploading it.

Usage:  python3 fps_log_stats.py training-xxxx.jsonl
Prints: result, faults, fire rate when enemies are visible, view jitter,
deaths, purchases and a per-round table. Standard library only.
"""
import gzip
import json
import math
import sys
from collections import Counter


def open_any(path):
    return gzip.open(path, "rt") if path.endswith(".gz") else open(path)


def main(path):
    meta = outcome = None
    first = prev = prev_action = None
    faults = live = visible = fires = flips = deaths = 0
    buys = Counter()
    uses = Counter()
    rounds = {}
    for line in open_any(path):
        row = json.loads(line)
        if row.get("type") == "metadata":
            meta = row
            continue
        if row.get("type") == "outcome":
            outcome = row
            continue
        if "observation" not in row:
            continue
        o = row["observation"]
        a = row.get("action") or {}
        m = o["me"]
        if first is None:
            first = o
        if row.get("fault"):
            faults += 1
        r = o["round_index"]
        rd = rounds.setdefault(r, {"side": o["side"], "start": o["round_wins"],
                                   "died": False, "vis": 0, "fire": 0, "buys": []})
        if a.get("buy"):
            buys[a["buy"]] += 1
            rd["buys"].append(a["buy"])
        is_live = o["phase"] == "live" and m["alive"]
        if is_live:
            live += 1
            if o["visible"]:
                visible += 1
                rd["vis"] += 1
                if a.get("fire"):
                    fires += 1
                    rd["fire"] += 1
            if a.get("use"):
                uses[a["use"]] += 1
            if prev_action is not None:
                y0, y1 = prev_action.get("yaw_rate", 0), a.get("yaw_rate", 0)
                if abs(y0) > 0.3 and abs(y1) > 0.3 and y0 * y1 < 0:
                    flips += 1
        if (prev is not None and prev["me"]["alive"] and not m["alive"]
                and prev["round_index"] == r):
            deaths += 1
            rd["died"] = True
        prev = o
        prev_action = a if is_live else None

    team = first["team"]
    print("seat", first["seat"], "team", team, "map", first.get("map_id"))
    if meta:
        print("version_id", meta["participants"][0].get("version_id"))
    if outcome:
        rw = outcome["round_wins"]
        print("result:", "WIN" if outcome["winner"] == team else
              ("DRAW" if outcome.get("winner") is None else "LOSS"),
              f"{rw[team]}:{rw[1 - team]}")
    print("faults:", faults)
    print(f"fire when enemy visible: {fires}/{visible} = "
          f"{fires / max(visible, 1):.1%}")
    print(f"view jitter (yaw direction flips): {flips}")
    print(f"deaths: {deaths}/{len(rounds)} rounds")
    print("buys:", dict(buys))
    print("uses:", dict(uses))
    print("\nround side    W/L died  vis fire buys")
    for r in sorted(rounds):
        rd = rounds[r]
        nxt = rounds.get(r + 1)
        end = nxt["start"] if nxt else (outcome["round_wins"] if outcome else None)
        won = "?" if end is None else ("W" if end[team] > rd["start"][team] else "L")
        print(f"{r:>3}  {rd['side']:<7} {won:<3} {str(rd['died']):<5} "
              f"{rd['vis']:>4} {rd['fire']:>4} {rd['buys'][:4]}")


if __name__ == "__main__":
    main(sys.argv[1])

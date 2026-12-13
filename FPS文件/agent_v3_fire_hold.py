"""Improved FPS player built on the AGX platform starter.

Each change is behind a flag so versions differ by one idea at a time:
  v0 = platform starter (all flags False)
  v1 = SMART_BUY + ADAPTIVE_FIRE + SMART_TARGET
  v2 = v1 + PREAIM_MEMORY + BUY_HELMET + STOP_TO_SHOOT + SMART_RETAKE
       + SAFE_FALLBACK
  v3 = v2 + FIRE_TUNING (lead, body-width tolerance, spray)
       + ENGAGE_HOLD (hold the angle on a flickering enemy), from log analysis
"""
import math
import gc
from collections import deque

# ---------------------------------------------------------------- flags
SMART_BUY = True        # rifle > armor > kit; save when a rifle is unaffordable
ADAPTIVE_FIRE = True    # fire tolerance from target size and distance
SMART_TARGET = True     # shoot the enemy needing the smallest turn; head when close
PREAIM_MEMORY = True    # look toward where an enemy was last seen while moving
BUY_HELMET = True       # buy a helmet once rifle + armor are owned (head x4 damage)
STOP_TO_SHOOT = True    # counter-strafe; rifles fire only when nearly still
SMART_RETAKE = True     # skip a retake that cannot finish before the fuse
SAFE_FALLBACK = True    # never let an exception disable the seat; return {}
FIRE_TUNING = True      # v3: lead moving targets, body-width tolerance, keep spraying
ENGAGE_HOLD = True      # v3: keep aiming at a flickering enemy instead of walking off

RIFLE_PRICE = {"attack": ("ak47", 2700), "defend": ("m4a1", 2900)}
ARMOR_PRICE, KIT_PRICE = 650, 400
HEIGHTS = {"head": 1.64, "chest": 1.18, "abdomen": 0.88}
RADIUS = {"head": 0.12, "chest": 0.22, "abdomen": 0.20}
HEAD_RANGE = 15.0       # metres: aim for the head inside this range
MEMORY_TICKS = 90       # how long a last-seen enemy position stays useful
# Rifles whose moving spread is far larger than standing spread (catalogue).
MOVE_PENALTY_GUNS = {"ak47", "m4a1", "m4a4", "galilar", "sg553",
                     "awp", "ssg08", "scar20"}
STILL_SPEED = 1.5       # m/s: below this a rifle shot is accurate enough
MAX_WAIT_TICKS = 30     # stop waiting for full stop after 0.5 s and shoot anyway
RUN_SPEED = 5.0         # m/s, rough travel speed for retake timing
LEAD_TICKS = 4          # aim where the target will be when the action lands
HALF_WIDTH_BODY = 0.25  # m, horizontal half-width when chest/abdomen visible
HALF_WIDTH_HEAD = 0.13  # m, when only the head is visible
MIN_TOL = 0.012         # rad
HOLD_TICKS = 45         # 0.75 s: hold the angle after the enemy disappears
SPRAY_MAX = 8           # keep an automatic rifle firing for at most this many decisions
AUTO_GUNS = {"ak47", "m4a1", "m4a4", "galilar", "sg553", "mp9", "mp7",
             "mac10", "bizon", "scar20"}


def clip(value):
    return max(-1.0, min(1.0, value))


def distance(a, b):
    return math.sqrt(sum((x - y)**2 for x, y in zip(a, b)))


def angle(value):
    return (value + math.pi) % (2 * math.pi) - math.pi


class Player:
    def __init__(self):
        self.nodes, self.edges, self.sites = {}, {}, []
        self.pending_map = None
        self.path, self.goal = [], None
        self.round = None
        self.last_position, self.stuck = None, 0
        self.anchor, self.anchor_tick = None, 0
        self.escape_until, self.escape_yaw, self.escapes = 0, 0.0, 0
        self.last_seen, self.last_seen_tick = None, -10**9
        self.engage_start, self.last_combat_tick = 0, -10**9
        self.enemy_track = {}      # seat -> (tick, x, y, z)
        self.spray = 0

    def load_map(self, row):
        self.sites = row["sites"]
        self.nodes = {n["id"]: n["position"]
                      for n in row["nav"]["nodes"]}
        self.edges = {key: [] for key in self.nodes}
        for edge in row["nav"]["edges"]:
            if edge["kind"] != "ladder":
                self.edges[edge["from"]].append(edge["to"])
                if edge["kind"] == "walk":
                    self.edges[edge["to"]].append(edge["from"])

    def route(self, start, goal):
        if not self.nodes:
            return [goal]
        first = min(self.nodes,
                    key=lambda k: distance(start, self.nodes[k]))
        last = min(self.nodes,
                   key=lambda k: distance(goal, self.nodes[k]))
        queue, parent = deque([first]), {first: None}
        while queue and last not in parent:
            here = queue.popleft()
            for there in self.edges[here]:
                if there not in parent:
                    parent[there] = here
                    queue.append(there)
        if last not in parent:
            return [goal]
        path, cursor = [goal], last
        while cursor is not None:
            path.append(self.nodes[cursor])
            cursor = parent[cursor]
        return list(reversed(path))

    # ------------------------------------------------------------ buy
    def buy(self, o):
        m, side = o["me"], o["side"]
        cash = m["cash"]
        rifle, price = RIFLE_PRICE.get(side, ("m4a1", 2900))
        has_rifle = m["weapons"][0] is not None
        if not SMART_BUY:
            # Platform starter order: kit first.
            if side == "defend" and not m["has_kit"] and cash >= KIT_PRICE:
                return {"buy": "defusekit"}
            if not has_rifle and cash >= price:
                return {"buy": rifle}
            if m["armor"] < 50 and cash >= ARMOR_PRICE:
                return {"buy": "armor"}
            return {}
        pistol_round = o["round_index"] % 12 == 0
        if not has_rifle and cash >= price:
            return {"buy": rifle}
        if (m["armor"] < 50 and cash >= ARMOR_PRICE
                and (has_rifle or pistol_round)):
            return {"buy": "armor"}
        if (side == "defend" and not m["has_kit"] and has_rifle
                and cash >= KIT_PRICE):
            return {"buy": "defusekit"}
        if (BUY_HELMET and has_rifle and m["armor"] >= 50
                and not m.get("helmet") and cash >= 1000):
            return {"buy": "helmet"}
        return {}   # cannot afford a rifle: save for the next round

    # ------------------------------------------------------------ combat
    def aim_at(self, o, enemy, gun):
        """Return (yaw error, pitch error, horizontal distance, part)."""
        m = o["me"]
        ex, ey = enemy["x"], enemy["y"]
        mx, my = m["x"], m["y"]
        if FIRE_TUNING:
            track = self.enemy_track.get(enemy.get("seat"))
            tick = o["match_tick"]
            if track and 0 < tick - track[0] <= 9:
                dt = tick - track[0]
                ex += (enemy["x"] - track[1]) / dt * LEAD_TICKS
                ey += (enemy["y"] - track[2]) / dt * LEAD_TICKS
            mx += (m.get("vx") or 0.0) * LEAD_TICKS / 60.0
            my += (m.get("vy") or 0.0) * LEAD_TICKS / 60.0
        dx, dy = ex - mx, ey - my
        flat = max(0.1, math.hypot(dx, dy))
        order = ("chest", "head", "abdomen")
        if SMART_TARGET and flat < HEAD_RANGE:
            order = ("head", "chest", "abdomen")
        parts = enemy.get("parts") or []
        part = next((p for p in order if p in parts), "chest")
        height = HEIGHTS[part] * (0.6 if enemy.get("crouch") else 1.0)
        eye = 0.95 if m["crouch"] else 1.62
        dz = enemy["z"] + height - m["z"] - eye
        punch = (gun.get("aim_punch") or {}) if gun else {}
        yaw = angle(math.atan2(-dy, dx) - m["yaw"]
                    - 2 * punch.get("yaw", 0.0))
        pitch = math.atan2(dz, flat)
        pitch -= m["pitch"] + 2 * punch.get("pitch", 0.0)
        return yaw, pitch, flat, part

    def combat(self, o, action, gun):
        m = o["me"]
        if SMART_TARGET:
            enemy = min(o["visible"],
                        key=lambda e: abs(self.aim_at(o, e, gun)[0]))
        else:
            enemy = min(o["visible"], key=lambda e:
                        (e["x"]-m["x"])**2 + (e["y"]-m["y"])**2)
        yaw, pitch, flat, part = self.aim_at(o, enemy, gun)
        self.last_seen = [enemy["x"], enemy["y"], enemy["z"]]
        self.last_seen_tick = o["match_tick"]
        ready = bool(gun and gun["ammo"]
                     and not gun["reload_until"])
        # Release the trigger between pistol shots.
        trigger = (action["weapon_slot"] == 0
                   or (o["match_tick"] // 3) % 4 == 0)
        if ADAPTIVE_FIRE:
            tol = max(0.01, min(0.08, math.atan2(RADIUS[part], flat)))
        else:
            tol = 0.04
        tol_yaw = tol_pitch = tol
        if FIRE_TUNING:
            parts = enemy.get("parts") or []
            half = (HALF_WIDTH_BODY if ("chest" in parts or "abdomen" in parts)
                    else HALF_WIDTH_HEAD)
            tol_yaw = max(MIN_TOL, min(0.1, math.atan2(half, flat)))
            tol_pitch = max(MIN_TOL, min(0.1, math.atan2(RADIUS[part], flat)))
        tick = o["match_tick"]
        if tick - self.last_combat_tick > 6:
            self.engage_start = tick
        self.last_combat_tick = tick
        steady = True
        if STOP_TO_SHOOT:
            vx, vy = m.get("vx") or 0.0, m.get("vy") or 0.0
            speed = math.hypot(vx, vy)
            if speed > 0.3:
                # Counter-strafe: press against our own velocity.
                # View-relative axes: forward (cos y, -sin y), right (sin y, cos y).
                cy, sy = math.cos(m["yaw"]), math.sin(m["yaw"])
                v_fwd = vx * cy - vy * sy
                v_right = vx * sy + vy * cy
                action.update(move_forward=clip(-v_fwd / 2.0),
                              move_right=clip(-v_right / 2.0))
            gun_id = gun.get("id") if gun else None
            if (gun_id in MOVE_PENALTY_GUNS and speed > STILL_SPEED
                    and tick - self.engage_start < MAX_WAIT_TICKS):
                steady = False
        on_target = abs(yaw) < tol_yaw and abs(pitch) < tol_pitch
        if FIRE_TUNING:
            gun_id = gun.get("id") if gun else None
            near = abs(yaw) < 2.5 * tol_yaw and abs(pitch) < 2.5 * tol_pitch
            if (not on_target and near and gun_id in AUTO_GUNS
                    and 0 < self.spray < SPRAY_MAX):
                on_target = True    # keep spraying instead of releasing
        fire = bool(ready and trigger and steady and on_target)
        self.spray = self.spray + 1 if fire else 0
        for e in o["visible"]:
            if e.get("seat") is not None:
                self.enemy_track[e["seat"]] = (tick, e["x"], e["y"], e["z"])
        action.update(yaw_rate=clip(yaw / 0.15),
                      pitch_rate=clip(pitch / 0.1), crouch=True, fire=fire)
        return action

    # ------------------------------------------------------------ move
    def look_yaw(self, o, pos, travel_yaw):
        """Where to point the view while walking: last-seen enemy if fresh."""
        if not PREAIM_MEMORY or self.last_seen is None:
            return travel_yaw
        if o["match_tick"] - self.last_seen_tick > MEMORY_TICKS:
            return travel_yaw
        if math.dist(pos[:2], self.last_seen[:2]) < 2.0:
            return travel_yaw
        return angle(math.atan2(-(self.last_seen[1] - pos[1]),
                                self.last_seen[0] - pos[0]) - o["me"]["yaw"])

    def move(self, o, goal, action):
        m = o["me"]
        pos = [m["x"], m["y"], m["z"]]
        tick = o["match_tick"]
        if tick < self.escape_until:
            yaw = angle(self.escape_yaw - m["yaw"])
            return dict(action, move_forward=0.9 * math.cos(yaw),
                        move_right=-0.9 * math.sin(yaw),
                        yaw_rate=clip(yaw / 0.15),
                        pitch_rate=clip(-m["pitch"] / 0.1), walk=False,
                        jump=bool(m["grounded"] and tick % 30 == 0))
        if self.goal != goal or not self.path:
            self.path, self.goal = self.route(pos, goal), list(goal)
        # Navmesh samples can be above the actual foot position on a slope.
        while (len(self.path) > 1 and
               math.dist(pos[:2], self.path[0][:2]) < 1.0 and
               abs(pos[2] - self.path[0][2]) < 2.0):
            self.path.pop(0)
        point = self.path[0]
        dx, dy = point[0]-pos[0], point[1]-pos[1]
        # Travel direction relative to the current view; movement keys are
        # view-relative, so the view can point elsewhere while we travel.
        yaw = angle(math.atan2(-dy, dx) - m["yaw"])
        view = self.look_yaw(o, pos, yaw)
        moved = (self.last_position is None
                 or distance(pos, self.last_position) > 0.01)
        self.stuck = 0 if moved else self.stuck + 1
        self.last_position = pos
        action.update(move_forward=0.75 * math.cos(yaw),
                      move_right=-0.75 * math.sin(yaw),
                      yaw_rate=clip(view / 0.15),
                      pitch_rate=clip(-m["pitch"] / 0.1), walk=False)
        if self.anchor is None or math.dist(pos[:2], self.anchor[:2]) > 0.6:
            self.anchor, self.anchor_tick = pos, tick
        if tick >= self.escape_until and tick - self.anchor_tick > 60:
            # Commit to leaving a blocked corner; small sidesteps must not
            # immediately reset recovery and send us into the same obstacle.
            self.escapes += 1
            turn = (1 if (o["seat"] + self.escapes) % 2 else -1)
            self.escape_yaw = m["yaw"] + turn * (1.2 + 0.4 * (self.escapes % 3))
            self.escape_until = tick + 120
            self.anchor, self.anchor_tick = pos, self.escape_until
            self.path = []
        if tick < self.escape_until:
            yaw = angle(self.escape_yaw - m["yaw"])
            action.update(move_forward=0.9 * math.cos(yaw),
                          move_right=-0.9 * math.sin(yaw),
                          yaw_rate=clip(yaw / 0.15),
                          jump=bool(m["grounded"] and tick % 30 == 0))
        elif point[2] - pos[2] > 0.45 and math.hypot(dx, dy) < 1.8:
            action["jump"] = bool(m["grounded"] and tick % 24 == 0)
        return action

    # ------------------------------------------------------------ act
    def act(self, o):
        if "map" in o:
            self.pending_map = o["map"]
        # The opening observation is large. Build the navigation graph on a
        # later buy callback so JSON decoding and graph work use separate budgets.
        if self.pending_map is not None and ("map" not in o or o["phase"] == "live"):
            self.load_map(self.pending_map)
            self.pending_map = None
        if self.round != o["round_index"]:
            self.round = o["round_index"]
            self.path, self.goal = [], None
            self.last_position, self.stuck = None, 0
            self.anchor, self.anchor_tick = None, 0
            self.escape_until, self.escapes = 0, 0
            self.last_seen, self.last_seen_tick = None, -10**9
            self.engage_start, self.last_combat_tick = 0, -10**9
            self.enemy_track, self.spray = {}, 0
        m = o["me"]
        if not m["alive"] or o["phase"] not in ("buy", "live"):
            return {}
        if o["phase"] == "buy":
            return self.buy(o)
        if not self.sites:
            return {}
        slot = 0 if m["weapons"][0] is not None else 1
        gun = m["weapons"][slot]
        action = {"weapon_slot": slot}
        if gun and gun["ammo"] == 0 and gun["reserve"]:
            action["reload"] = True
        pos = [m["x"], m["y"], m["z"]]
        bomb = o["bomb"]
        patrol = 0 if m["carrying_bomb"] else o["round_tick"] // 1800
        index = (o["round_index"] + o["seat"] % 2 + patrol) % len(self.sites)
        site = self.sites[index]
        goal = list(site["center"])
        planted = bomb["state"] == "planted"
        if planted and bomb.get("position"):
            goal = list(bomb["position"])
        if o["side"] == "attack" and bomb["state"] == "world" and bomb.get("position"):
            goal = list(bomb["position"])
            if distance(pos, goal) < 1.2:
                return dict(action, use="pickup", pickup_id=bomb["id"])
        if (o["side"] == "defend" and planted
                and bomb.get("position")
                and distance(pos, goal) < 2.0):
            return dict(action, use="defuse")
        hopeless = False
        if (SMART_RETAKE and o["side"] == "defend" and planted
                and bomb.get("position") and bomb.get("fuse_end_tick")):
            left = bomb["fuse_end_tick"] - o["match_tick"]
            need = ((300 if m["has_kit"] else 600) + 30
                    + distance(pos, goal) / RUN_SPEED * 60)
            hopeless = left < need
        radius = site["radius"] * 0.5
        at_site = distance(pos, site["center"]) < radius
        if m["carrying_bomb"] and at_site:
            return dict(action, use="plant")
        if o["visible"] and not m["blind_ticks"]:
            return self.combat(o, action, gun)
        self.spray = 0
        if (ENGAGE_HOLD and self.last_seen is not None
                and o["match_tick"] - self.last_seen_tick <= HOLD_TICKS
                and not m["carrying_bomb"] and not hopeless
                and not (o["side"] == "defend" and planted)):
            # Hold the angle: stay still, keep the crosshair where the enemy was.
            tx, ty, tz = self.last_seen
            dx, dy = tx - m["x"], ty - m["y"]
            flat = max(0.1, math.hypot(dx, dy))
            eye = 0.95 if m["crouch"] else 1.62
            yaw = angle(math.atan2(-dy, dx) - m["yaw"])
            pitch = math.atan2(tz + HEIGHTS["chest"] - m["z"] - eye, flat) - m["pitch"]
            return dict(action, yaw_rate=clip(yaw / 0.15),
                        pitch_rate=clip(pitch / 0.1), crouch=True)
        if hopeless:
            # Cannot defuse in time: keep the weapon for next round.
            return action
        if (o["side"] == "attack" and planted
                and distance(pos, goal) < 8):
            return dict(action, yaw_rate=0.15, walk=True)
        # Give each teammate room to leave its spawn before entering a narrow route.
        if o["round_tick"] < 360 + (o["seat"] % 5) * 90:
            return action
        return self.move(o, goal, action)


_player = Player()


def init(context):
    global _player
    # Observations and this policy use acyclic containers; reference counting
    # releases them without repeatedly scanning the large public map.
    gc.disable()
    _player = Player()


def act(observation):
    if not SAFE_FALLBACK:
        return _player.act(observation)
    try:
        return _player.act(observation)
    except Exception:
        # An exception would disable this seat for the whole match;
        # an empty action is always legal.
        return {}

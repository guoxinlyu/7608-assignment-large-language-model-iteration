"""Rule-based FPS player, improved from the course starter.

Each improvement is behind a flag so it can be switched on/off per version
and compared in the report (one idea per version, as in Autoresearch).
"""
import math
from collections import deque

# ---------------------------------------------------------------- flags
SMART_BUY = False        # v1: rifle > armor > kit, save when a rifle is unaffordable
ADAPTIVE_FIRE = False    # v1: fire tolerance from target size and distance
SMART_TARGET = False     # v1: shoot the enemy needing the smallest turn, head at close range
RUN_WHEN_FAR = False     # v2: run when far from the goal, walk only near it
PREAIM_MEMORY = False    # v2: remember where an enemy was last seen and look there
SAME_SITE_ATTACK = False  # v3 candidate: every attacker goes to the same site

RIFLE_PRICE = {"attack": ("ak47", 2700), "defend": ("m4a1", 2900)}
ARMOR_PRICE, KIT_PRICE = 650, 400
HEIGHTS = {"head": 1.64, "chest": 1.18, "abdomen": 0.88}
RADIUS = {"head": 0.12, "chest": 0.22, "abdomen": 0.20}
MEMORY_TICKS = 90       # how long a last-seen position stays useful
WALK_RADIUS = 15.0      # metres from the goal where we switch to walking


def clip(value):
    return max(-1.0, min(1.0, value))


def distance(a, b):
    return math.sqrt(sum((x - y)**2 for x, y in zip(a, b)))


def angle(value):
    return (value + math.pi) % (2 * math.pi) - math.pi


class Player:
    def __init__(self):
        self.nodes, self.edges, self.sites = {}, {}, []
        self.path, self.goal = [], None
        self.round = None
        self.last_position, self.stuck = None, 0
        self.last_seen, self.last_seen_tick = None, -10**9

    # ------------------------------------------------------------ map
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
            # Original starter order: kit first.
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
        return {}   # cannot afford a rifle: save for the next round

    # ------------------------------------------------------------ combat
    def aim_at(self, o, enemy, gun):
        """Return (yaw error, pitch error, horizontal distance, part)."""
        m = o["me"]
        dx, dy = enemy["x"] - m["x"], enemy["y"] - m["y"]
        flat = max(0.1, math.hypot(dx, dy))
        order = ("chest", "head", "abdomen")
        if SMART_TARGET and flat < 15:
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
            scored = [(abs(self.aim_at(o, e, gun)[0]), i, e)
                      for i, e in enumerate(o["visible"])]
            enemy = min(scored)[2]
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
        action.update(yaw_rate=clip(yaw / 0.15),
                      pitch_rate=clip(pitch / 0.1), crouch=True,
                      fire=ready and trigger and abs(yaw) < tol
                      and abs(pitch) < tol)
        return action

    # ------------------------------------------------------------ move
    def look_target(self, o, pos):
        """Last-seen enemy position if it is still fresh, else None."""
        if not PREAIM_MEMORY or self.last_seen is None:
            return None
        if o["match_tick"] - self.last_seen_tick > MEMORY_TICKS:
            return None
        if distance(pos, self.last_seen) < 2.0:
            return None
        return self.last_seen

    def move(self, o, goal, action):
        m = o["me"]
        pos = [m["x"], m["y"], m["z"]]
        if self.goal != goal or not self.path:
            self.path, self.goal = self.route(pos, goal), list(goal)
        while (len(self.path) > 1
               and distance(pos, self.path[0]) < 1.0):
            self.path.pop(0)
        point = self.path[0]
        dx, dy = point[0]-pos[0], point[1]-pos[1]
        # Direction of travel relative to where we are looking.
        yaw = angle(math.atan2(-dy, dx) - m["yaw"])
        look_yaw = yaw
        target = self.look_target(o, pos)
        if target is not None:
            look_yaw = angle(math.atan2(-(target[1]-pos[1]),
                                        target[0]-pos[0]) - m["yaw"])
        moved = (self.last_position is None
                 or distance(pos, self.last_position) > 0.01)
        self.stuck = 0 if moved else self.stuck + 1
        self.last_position = pos
        walk = True
        if RUN_WHEN_FAR and distance(pos, goal) > WALK_RADIUS:
            walk = False
        action.update(move_forward=0.75 * math.cos(yaw),
                      move_right=-0.75 * math.sin(yaw),
                      yaw_rate=clip(look_yaw / 0.15),
                      pitch_rate=clip(-m["pitch"] / 0.1), walk=walk)
        if self.stuck > 20:
            # A public graph edge may be blocked; try to recover.
            side = 0.7 if (o["match_tick"] // 30) % 2 else -0.7
            jump = bool(m["grounded"] and self.stuck % 12 == 0)
            action.update(move_forward=-0.2,
                          move_right=side, jump=jump)
            if self.stuck > 80:
                self.path, self.stuck = [], 0
        return action

    # ------------------------------------------------------------ act
    def act(self, o):
        if "map" in o:
            self.load_map(o["map"])
        if self.round != o["round_index"]:
            self.round = o["round_index"]
            self.path, self.goal = [], None
            self.last_position, self.stuck = None, 0
            self.last_seen, self.last_seen_tick = None, -10**9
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
        if SAME_SITE_ATTACK and o["side"] == "attack":
            index = o["round_index"] % len(self.sites)
        else:
            index = (o["round_index"] + o["seat"] % 2) % len(self.sites)
        site = self.sites[index]
        goal = list(site["center"])
        planted = bomb["state"] == "planted"
        if planted and bomb.get("position"):
            goal = list(bomb["position"])
            if (o["side"] == "defend"
                    and distance(pos, goal) < 2.0):
                return dict(action, use="defuse")
        radius = site["radius"] * 0.5
        at_site = distance(pos, site["center"]) < radius
        if m["carrying_bomb"] and at_site:
            return dict(action, use="plant")
        if o["visible"] and not m["blind_ticks"]:
            return self.combat(o, action, gun)
        if (o["side"] == "attack" and planted
                and distance(pos, goal) < 8):
            return dict(action, yaw_rate=0.15, walk=True)
        return self.move(o, goal, action)


_player = Player()


def init(context):
    global _player
    _player = Player()


def act(observation):
    try:
        return _player.act(observation)
    except Exception:
        # Never crash the match: an empty action is always legal.
        return {}

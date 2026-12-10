"""Scripted scares and set pieces.

Random scares (rare, never during a chase): a door slams by itself, a whisper in one ear, footsteps
running behind you, knocking from inside a closet, the Martyr standing at the end of the hall.

Set pieces:
  * First sighting (the Oubliette): before it ever hunts you, you glimpse it at the far end of a hallway.
  * The finale (the Keep): when the last lock gives, it bursts in behind you. Run.
"""
import math
import random

from . import config as C


class Scares:
    def __init__(self, game):
        self.g = game
        self.rng = random.Random(game.level.seed * 13 + 5 if game.level.seed else 5)
        self.cool = 45.0                 # no scare in the first 45 s
        self.sector_t = 0.0
        self.sighted = False
        self.finale_done = False
        self.used = set()

    # ------------------------------------------------------------ helpers
    def _hall_ahead(self, min_len=8):
        """A straight hall running away from where you look (for a glimpse at its far end)."""
        g, p, lv = self.g, self.g.player, self.g.level
        fx, fz = p.forward()
        d = (1, 0) if abs(fx) > abs(fz) and fx > 0 else (-1, 0) if abs(fx) > abs(fz) else (0, 1) if fz > 0 else (0, -1)
        if abs(fx * d[0] + fz * d[1]) < 0.85:
            return None
        cx, cy = int(p.x), int(p.z)
        n = 0
        while lv.is_floor(cx + d[0] * (n + 1), cy + d[1] * (n + 1)) and not lv.blocked(cx + d[0] * (n + 1), cy + d[1] * (n + 1)) and n < 16:
            n += 1
        if n < min_len:
            return None
        k = min(n, 8)
        return cx + 0.5 + d[0] * k, cy + 0.5 + d[1] * k, d

    # ------------------------------------------------------------ per frame
    def update(self, dt):
        g, p, m = self.g, self.g.player, self.g.monster
        self.sector_t += dt
        self.cool -= dt
        g.update_phantom(dt)
        calm = m.state in ("dormant", "wander") and g.dread < 0.15 and p.hidden is None and p.alive and \
            g.action is None and g.phantom is None
        # ---- set piece: first sighting, in the first depth, before it starts hunting
        if not self.sighted and g.sector == 0 and 8.0 < self.sector_t and not m.active and calm:
            if self._glimpse(3.2):
                self.sighted = True
                g.msg("...what was that?", 3)
                self.cool = max(self.cool, 40.0)
        # ---- random scares
        if self.cool <= 0 and calm and self.sector_t > 30:
            self.cool = self.rng.uniform(55, 110)
            kinds = ["door", "whisper", "steps", "knock", "glimpse"]
            self.rng.shuffle(kinds)
            for k in kinds:
                if getattr(self, "_" + k)():
                    break

    def new_sector(self):
        self.sector_t = 0.0
        self.cool = max(self.cool, 35.0)

    # ------------------------------------------------------------ the scares
    def _door(self):
        g, p = self.g, self.g.player
        fx, fz = p.forward()
        best = None
        for d in g.level.room_doors:
            if d.sector != g.sector or d.broken or d.target < 0.5:
                continue
            dx, dz = d.x - p.x, d.z - p.z
            dist = math.hypot(dx, dz)
            if 4 < dist < 12 and (dx * fx + dz * fz) / dist < -0.2:     # behind you
                best = d
                break
        if best is None:
            return False
        best.target, best.slam = 0.0, True
        g.sound_at("door_slam", best.x, best.z, 30, 0.9)
        return True

    def _whisper(self):
        g = self.g
        side = self.rng.choice((-1.0, 1.0))
        g.audio.play("whisper_%d" % self.rng.randint(1, 2), 0.35, side * 0.9)
        return True

    def _steps(self):
        g, p = self.g, self.g.player
        fx, fz = p.forward()
        bx, bz = p.x - fx * 4.5, p.z - fz * 4.5
        if not g.level.is_floor(int(bx), int(bz)):
            return False
        g.pending_steps = [(0.0, bx, bz), (0.28, bx - fx * 0.7, bz - fz * 0.7), (0.56, bx - fx * 1.4, bz - fz * 1.4),
                           (0.84, bx - fx * 2.1, bz - fz * 2.1)]
        return True

    def _knock(self):
        g, p = self.g, self.g.player
        for h in g.level.hides:
            if h.sector == g.sector and h.kind == "closet" and 2.5 < math.hypot(h.x - p.x, h.z - p.z) < 8:
                g.sound_at("knocks", h.x, h.z, 14, 0.8)
                return True
        return False

    def _glimpse(self, life=2.6):
        if self.g.monster.active and math.hypot(self.g.monster.x - self.g.player.x,
                                                self.g.monster.z - self.g.player.z) < 25:
            return False
        h = self._hall_ahead()
        if h is None:
            return False
        g = self.g
        x, z, d = h
        g.phantom = {"x": x, "z": z, "yaw": math.atan2(-d[0], d[1]), "sector": g.sector, "t": 0.0,
                     "dir": (-d[0], -d[1]), "life": life, "speed": 0.4}
        g.audio.play("stinger", 0.55)
        return True

    # ------------------------------------------------------------ the finale
    def finale(self):
        """The last lock gives: it bursts out of the dark behind you."""
        if self.finale_done:
            return
        self.finale_done = True
        g, p, m = self.g, self.g.player, self.g.monster
        fx, fz = p.forward()
        spot = None
        for dist in (14, 12, 10, 8):
            x, z = p.x - fx * dist, p.z - fz * dist
            if g.level.is_floor(int(x), int(z)) and m.find_path(p.x, p.z) is not None:
                spot = (x, z)
                break
        m.spawn(g.sector, p.x, p.z, delay=0)
        m.dormant_t = 0.0
        if spot is not None:
            m.x, m.z = spot
        m.state = "chase"
        m.last_seen = (p.x, p.z)
        m.path = []
        g.audio.play("stinger", 0.9)
        g.sound_at("shriek_spotted" if "shriek_spotted" in g.audio.s else "shriek", m.x, m.z, 40, 1.0)
        g.msg("RUN.", 4)

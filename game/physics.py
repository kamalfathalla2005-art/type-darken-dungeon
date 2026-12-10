"""Collision (circle vs grid walls and furniture boxes) and line-of-sight tests."""
import math
from . import config as C


class Physics:
    def __init__(self, level):
        self.level = level
        self.dynamic = []      # movable props (barrels, crates...): they hide you too
        # spatial hash of furniture boxes by cell for fast lookup
        self.buckets = {}
        for p in level.props:
            if not p.solid and not p.occluder:
                continue
            x0, z0, x1, z1 = p.aabb
            for cx in range(int(x0 // C.CELL), int(x1 // C.CELL) + 1):
                for cy in range(int(z0 // C.CELL), int(z1 // C.CELL) + 1):
                    self.buckets.setdefault((cx, cy), []).append(p)

    def props_near(self, x, z):
        cx, cy = int(x // C.CELL), int(z // C.CELL)
        seen = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for p in self.buckets.get((cx + dx, cy + dy), ()):
                    if p not in seen:
                        seen.append(p)
        return seen

    @staticmethod
    def _push_out(x, z, r, x0, z0, x1, z1):
        px = min(max(x, x0), x1)
        pz = min(max(z, z0), z1)
        dx, dz = x - px, z - pz
        d2 = dx * dx + dz * dz
        if d2 >= r * r:
            return x, z, False
        if d2 < 1e-10:
            # centre inside the box: push out along the shallowest axis
            pens = [(x - x0 + r, -1, 0), (x1 - x + r, 1, 0), (z - z0 + r, 0, -1), (z1 - z + r, 0, 1)]
            pen, sx, sz = min(pens)
            return x + sx * pen, z + sz * pen, True
        d = math.sqrt(d2)
        push = r - d
        return x + dx / d * push, z + dz / d * push, True

    def move(self, x, z, dx, dz, r, use_props=True):
        """Slide a circle through the world. Sub-steps keep fast movement from tunnelling."""
        steps = max(1, int(math.hypot(dx, dz) / (r * 0.5)) + 1)
        for _ in range(steps):
            x += dx / steps
            z += dz / steps
            for _ in range(2):
                x, z = self._resolve(x, z, r, use_props)
        return x, z

    def _resolve(self, x, z, r, use_props):
        lv = self.level
        cx, cy = int(x // C.CELL), int(z // C.CELL)
        for ox in (-1, 0, 1):
            for oy in (-1, 0, 1):
                nx, ny = cx + ox, cy + oy
                if lv.blocked(nx, ny):
                    x, z, _ = self._push_out(x, z, r, nx * C.CELL, ny * C.CELL, (nx + 1) * C.CELL, (ny + 1) * C.CELL)
        if use_props:
            for p in self.props_near(x, z):
                if p.solid:
                    x, z, _ = self._push_out(x, z, r, *p.aabb)
        return x, z

    def wall_between(self, x0, z0, x1, z1):
        """Grid DDA: True if a wall/closed door cell lies on the segment."""
        lv = self.level
        dx, dz = x1 - x0, z1 - z0
        dist = math.hypot(dx, dz)
        if dist < 1e-6:
            return False
        steps = int(dist / 0.25) + 1
        for i in range(1, steps):
            t = i / steps
            if lv.blocked(int((x0 + dx * t) // C.CELL), int((z0 + dz * t) // C.CELL)):
                return True
        return False

    def walls_between(self, x0, z0, x1, z1):
        """How many separate walls / closed doors a straight line crosses (for muffling sound)."""
        lv = self.level
        dx, dz = x1 - x0, z1 - z0
        dist = math.hypot(dx, dz)
        if dist < 1e-6:
            return 0
        steps = int(dist / 0.25) + 1
        count, inside = 0, False
        for i in range(1, steps):
            t = i / steps
            blocked = lv.blocked(int((x0 + dx * t) // C.CELL), int((z0 + dz * t) // C.CELL))
            if blocked and not inside:
                count += 1
            inside = blocked
        return count

    def line_of_sight(self, a, b):
        """3D segment test against walls and occluding furniture (for hiding behind objects)."""
        x0, y0, z0 = a
        x1, y1, z1 = b
        if self.wall_between(x0, z0, x1, z1):
            return False
        dist = math.hypot(x1 - x0, z1 - z0)
        steps = int(dist / 0.12) + 1
        cand = {}
        for i in range(0, steps + 1, 8):
            t = i / steps
            for p in self.props_near(x0 + (x1 - x0) * t, z0 + (z1 - z0) * t):
                if p.occluder:
                    cand[id(p)] = p
        lo_x, hi_x = min(x0, x1) - 0.5, max(x0, x1) + 0.5
        lo_z, hi_z = min(z0, z1) - 0.5, max(z0, z1) + 0.5
        dyn = []
        for m in self.dynamic:
            if m.support is None and m.r > 0.15 and m.state in ("standing", "fallen"):
                cx, cz = m.centre()
                if lo_x <= cx <= hi_x and lo_z <= cz <= hi_z:
                    dyn.append((cx, cz, m.r * m.r, m.h if m.state == "standing" else m.r * 2))
        if not cand and not dyn:
            return True
        cand = list(cand.values())
        for i in range(1, steps):
            t = i / steps
            x, y, z = x0 + (x1 - x0) * t, y0 + (y1 - y0) * t, z0 + (z1 - z0) * t
            for p in cand:
                bx0, bz0, bx1, bz1 = p.aabb
                if bx0 <= x <= bx1 and bz0 <= z <= bz1 and y <= p.h:
                    return False
            for cx, cz, r2, h in dyn:
                if (x - cx) ** 2 + (z - cz) ** 2 < r2 and y <= h:
                    return False
        return True

    def ray_hits_wall_dist(self, x, y, z, dx, dy, dz, maxd):
        """Distance along a ray to the first wall (used to stop interaction through walls)."""
        lv = self.level
        t = 0.0
        while t < maxd:
            px, pz = x + dx * t, z + dz * t
            if lv.blocked(int(px // C.CELL), int(pz // C.CELL)):
                return t
            t += 0.05
        return maxd

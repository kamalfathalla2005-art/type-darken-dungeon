"""Small movable objects: stools, buckets, crates, barrels, small tables, and the glass on them.

Not a physics engine, just a few simple rules:
  * walking into something nudges it (a scrape or bump the monster can hear nearby);
  * sprinting into it tips it over (a louder crash);
  * crouching is gentle: things move quietly and never fall;
  * glass on a table falls and shatters if the table is shoved or tipped (heard across the level),
    and the broken glass stays on the floor and crunches under your boots;
  * bottles and jars can be picked up and thrown as a decoy;
  * a barrel, small table or crate pushed against a shut door makes the monster ram it once more;
  * the monster knocks things flying when it charges past, so you can hear where it is.
"""
import math
import numpy as np

from . import config as C
from . import meshes as MS
from . import mathutil as M
from .gl import Mesh

GLASS_GREEN = (0.10, 0.22, 0.13)
GLASS_BROWN = (0.26, 0.13, 0.05)
GLASS_PALE = (0.40, 0.46, 0.42)
WAX = (0.85, 0.80, 0.66)
PEWTER = (0.40, 0.40, 0.42)
PARCHMENT = (0.62, 0.55, 0.40)
G = MS.MAT_GLASS

# kind: radius, height, push (how easily it slides: 1 = freely), tips when sprinted into,
#       fall sound, fall noise radius, bump sound, bump noise radius, can barricade a door, glass, can be thrown
SPEC = {
    "barrel":      (0.38, 1.00, 0.45, True,  "prop_fall_heavy", 12.0, "prop_scrape", 4.0, True,  False, False),
    "small_table": (0.33, 0.70, 0.70, True,  "prop_fall_heavy", 10.0, "prop_scrape", 4.0, True,  False, False),
    "crate_small": (0.27, 0.46, 0.80, True,  "prop_fall_light", 7.0,  "prop_scrape", 3.0, True,  False, False),
    "stool":       (0.21, 0.46, 1.00, True,  "prop_fall_light", 6.0,  "prop_bump",   3.0, False, False, False),
    "bucket":      (0.17, 0.30, 1.00, True,  "metal_fall",      7.0,  "prop_bump",   3.0, False, False, False),
    "bottle":      (0.06, 0.28, 1.00, True,  "glass_shatter",   18.0, "glass_clink", 3.0, False, True,  True),
    "jar":         (0.08, 0.18, 1.00, True,  "glass_shatter",   18.0, "glass_clink", 3.0, False, True,  True),
    "candlestick": (0.07, 0.30, 1.00, True,  "metal_fall",      9.0,  "glass_clink", 2.0, False, False, False),
    "mug":         (0.07, 0.15, 1.00, True,  "metal_fall",      8.0,  "glass_clink", 2.0, False, False, False),
}
FLOOR_KINDS = ["stool", "stool", "bucket", "crate_small"]
GLASS_KINDS = ["bottle", "bottle", "jar", "candlestick", "mug"]


# ------------------------------------------------------------------ meshes (origin at the base)
def _stool(b):
    """Three-legged milking stool: a worn round seat, splayed legs, a stretcher ring."""
    b.lathe([(0.0, 0.40), (0.175, 0.40), (0.19, 0.415), (0.19, 0.44), (0.175, 0.46), (0.0, 0.46)], 14, MS.WOOD,
            cap_bot=False)
    for k, a in enumerate((0.6, 2.7, 4.8)):
        x, z = math.cos(a), math.sin(a)
        b.limb((x * 0.17, 0.0, z * 0.17), (x * 0.1, 0.41, z * 0.1), 0.024, 0.019, MS.WOOD_DARK, segs=6)
        a2 = a + 2.1
        b.limb((x * 0.145, 0.16, z * 0.145), (math.cos(a2) * 0.145, 0.16, math.sin(a2) * 0.145), 0.011, 0.011,
               MS.WOOD_OLD, segs=5)


def _bucket(b):
    """Staved wooden bucket, two iron hoops, a rope handle."""
    n = 14
    for i in range(n):
        a0, a1 = 2 * math.pi * i / n, 2 * math.pi * (i + 1) / n - 0.03
        tone = 0.85 + 0.3 * ((i * 37) % 7) / 7
        col = (0.30 * tone, 0.21 * tone, 0.13 * tone)
        b.lathe([(0.13, 0.0), (0.16, 0.28 + 0.01 * (i % 3))], 1, col, cap_bot=False, a0=a0, a1=a1)
    b.lathe([(0.125, 0.02), (0.152, 0.27)], n, (0.10, 0.07, 0.05), cap_bot=False)        # dark inside
    b.prism(0, 0.0, 0, 0.13, 0.13, 0.025, n, MS.WOOD_DARK)
    for y in (0.05, 0.22):
        r = 0.132 + y * 0.107
        b.lathe([(r + 0.006, y), (r + 0.006, y + 0.028)], n, MS.IRON, cap_bot=False)
    for side in (-1, 1):
        b.cbox(side * 0.163, 0.2, 0, 0.02, 0.07, 0.03, MS.WOOD_DARK)                       # lugs
    for k in range(8):
        t0, t1 = math.pi * k / 8, math.pi * (k + 1) / 8
        b.limb((-math.cos(t0) * 0.16, 0.27 + math.sin(t0) * 0.14, 0), (-math.cos(t1) * 0.16, 0.27 + math.sin(t1) * 0.14, 0),
               0.009, 0.009, (0.42, 0.35, 0.22), segs=4)


def _crate_small(b):
    plank_crate(b, 0.46, 0.44, 0.46, seed=3)


def _bottle(b):
    """Dark green wine bottle: blown body, shoulder, long neck, lip, a cork and a stained label."""
    prof = [(0.0, 0.0), (0.042, 0.002), (0.049, 0.012), (0.05, 0.03), (0.05, 0.165), (0.047, 0.183), (0.035, 0.2),
            (0.021, 0.215), (0.017, 0.232), (0.016, 0.262), (0.0195, 0.265), (0.0195, 0.275), (0.015, 0.277)]
    b.lathe(prof, 16, GLASS_GREEN, emit=G, cap_bot=False)
    b.lathe([(0.0, 0.004), (0.03, 0.012), (0.0, 0.03)], 10, GLASS_GREEN, emit=G, cap_bot=False)   # punt
    b.prism(0, 0.27, 0, 0.0135, 0.0145, 0.022, 8, (0.50, 0.37, 0.22))                           # cork
    b.lathe([(0.0508, 0.06), (0.0508, 0.13)], 9, PARCHMENT, cap_bot=False, a0=-1.1, a1=1.1)      # label
    b.lathe([(0.0512, 0.085), (0.0512, 0.1)], 5, (0.30, 0.20, 0.12), cap_bot=False, a0=-0.5, a1=0.4)


def _jar(b):
    """A preserving jar: murky contents, a cloth cover tied with string."""
    b.lathe([(0.0, 0.0), (0.066, 0.003), (0.074, 0.02), (0.075, 0.08)], 14, (0.20, 0.17, 0.07), emit=G, cap_bot=False)
    b.lathe([(0.075, 0.08), (0.074, 0.12), (0.066, 0.135), (0.058, 0.14), (0.058, 0.152), (0.062, 0.156)], 14,
            GLASS_PALE, emit=G, cap_bot=False)
    b.lathe([(0.0, 0.17), (0.05, 0.168), (0.066, 0.158), (0.072, 0.14), (0.074, 0.125)], 12, (0.55, 0.48, 0.36),
            cap_bot=False)
    b.ring(0, 0.148, 0, 0.061, 0.004, (0.40, 0.32, 0.20), segs=12, tube=4)


def _candlestick(b):
    """Brass candlestick with a drip pan, a half-burnt candle running with wax."""
    b.lathe([(0.0, 0.0), (0.072, 0.0), (0.072, 0.008), (0.05, 0.02), (0.02, 0.03), (0.016, 0.05), (0.024, 0.06),
             (0.016, 0.07), (0.013, 0.16), (0.02, 0.17), (0.014, 0.18), (0.045, 0.19), (0.047, 0.2), (0.02, 0.2),
             (0.02, 0.215), (0.0, 0.215)], 14, MS.BRASS)
    b.prism(0, 0.215, 0, 0.017, 0.016, 0.075, 10, WAX)
    rng = np.random.default_rng(2)
    for k in range(5):
        a = rng.uniform(0, 6.28)
        ln = rng.uniform(0.02, 0.06)
        b.limb((math.cos(a) * 0.016, 0.288, math.sin(a) * 0.016), (math.cos(a) * 0.018, 0.288 - ln, math.sin(a) * 0.018),
               0.004, 0.003, (0.80, 0.75, 0.60), segs=4)
    b.sphere(0.03, 0.2, 0.0, 0.012, (0.80, 0.75, 0.60), rings=2, segs=5, sy=0.4)       # wax pooled in the pan
    b.limb((0, 0.29, 0), (0.002, 0.305, 0), 0.002, 0.0015, (0.05, 0.04, 0.03), segs=3)  # wick, snuffed


def _mug(b):
    """Pewter tankard, dented, with a curled handle."""
    b.lathe([(0.0, 0.0), (0.05, 0.0), (0.054, 0.01), (0.05, 0.02), (0.046, 0.13), (0.05, 0.14), (0.048, 0.145),
             (0.042, 0.145), (0.04, 0.02), (0.0, 0.02)], 16, PEWTER, cap_bot=False)
    pts = [(0.046, 0.12), (0.08, 0.125), (0.095, 0.1), (0.092, 0.06), (0.075, 0.035), (0.048, 0.03)]
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        b.limb((x0, y0, 0), (x1, y1, 0), 0.008, 0.008, PEWTER, segs=5)
    b.ring(0, 0.075, 0, 0.0475, 0.003, (0.32, 0.32, 0.34), segs=16, tube=4)


def _shards(b):
    """Broken glass: a scatter of flat, sharp pieces and one big curved piece (the bottle's base)."""
    rng = np.random.default_rng(4)
    for _ in range(16):
        cx, cz = rng.uniform(-0.38, 0.38, 2)
        a = rng.uniform(0, 6.28)
        s = rng.uniform(0.015, 0.06)
        col = (GLASS_GREEN, GLASS_PALE, GLASS_BROWN, (0.5, 0.52, 0.5))[int(rng.integers(0, 4))]
        h = rng.uniform(0.004, 0.018)
        p0 = (cx + math.cos(a) * s, 0.005, cz + math.sin(a) * s)
        p1 = (cx + math.cos(a + 2.4) * s * 0.6, 0.005, cz + math.sin(a + 2.4) * s * 0.6)
        p2 = (cx + math.cos(a + 4.0) * s * 0.45, h, cz + math.sin(a + 4.0) * s * 0.45)
        b.tri(p0, p2, p1, col, emit=G)
        b.tri(p0, p1, p2, col, emit=G)
    b.lathe([(0.03, 0.0), (0.05, 0.012), (0.05, 0.04)], 7, GLASS_GREEN, emit=G, cap_bot=False, a0=0.3, a1=3.6)


def plank_crate(b, sx, sy, sz, seed=0, brace=True):
    """A crate of rough planks with gaps, corner battens and an X brace. Origin at the base centre."""
    rng = np.random.default_rng(seed)
    x0, x1, z0, z1 = -sx / 2, sx / 2, -sz / 2, sz / 2
    b.box(x0 + 0.01, 0.0, z0 + 0.01, x1 - 0.01, sy - 0.01, z1 - 0.01, (0.07, 0.05, 0.03))       # dark inside
    n = max(3, int(sy / 0.11))
    ph = sy / n
    for k in range(n):
        y0, y1 = k * ph + 0.005, (k + 1) * ph - 0.005
        for face in range(4):
            t = 0.8 + 0.35 * rng.random()
            col = (0.40 * t, 0.27 * t, 0.15 * t)
            if face == 0:
                b.box(x0, y0, z0, x1, y1, z0 + 0.018, col)
            elif face == 1:
                b.box(x0, y0, z1 - 0.018, x1, y1, z1, col)
            elif face == 2:
                b.box(x0, y0, z0, x0 + 0.018, y1, z1, col)
            else:
                b.box(x1 - 0.018, y0, z0, x1, y1, z1, col)
    for lx in (0, 1):                                                         # lid planks
        for k in range(3):
            w = sx / 3
            t = 0.8 + 0.35 * rng.random()
            b.box(x0 + k * w + 0.004, sy - 0.02, z0, x0 + (k + 1) * w - 0.004, sy, z1, (0.38 * t, 0.25 * t, 0.14 * t))
        break
    for cx_ in (x0, x1):                                                      # corner battens
        for cz_ in (z0, z1):
            b.box(cx_ - 0.022, 0.0, cz_ - 0.022, cx_ + 0.022, sy + 0.004, cz_ + 0.022, MS.WOOD_DARK)
    if brace:
        for zz, sgn in ((z0 - 0.012, -1), (z1 + 0.012, 1)):
            ln = math.hypot(sx - 0.06, sy - 0.06)
            ang = math.atan2(sy - 0.06, sx - 0.06)
            b.push(M.translate(x0 + 0.03, 0.03, zz) @ M.rot_z(ang))
            b.box(0, -0.025, -0.008, ln, 0.025, 0.008, MS.WOOD_DARK)
            b.pop()
        for k, (xa, za) in enumerate(((x0 + 0.03, z0 - 0.022), (x1 - 0.03, z1 + 0.022))):
            b.cbox(xa, 0.03, za, 0.012, 0.012, 0.004, (0.15, 0.15, 0.165))


def build_meshes():
    def mk(fn, smooth=False):
        b = MS.MeshBuilder(jitter=0.02, seed=7)
        fn(b)
        arr = b.array()
        return Mesh(MS.smooth_normals(arr) if smooth else arr, MS.LAYOUT)
    return {"barrel": mk(MS.build_barrel), "small_table": mk(MS.build_small_table), "stool": mk(_stool),
            "bucket": mk(_bucket), "crate_small": mk(_crate_small), "bottle": mk(_bottle, True), "jar": mk(_jar, True),
            "candlestick": mk(_candlestick), "mug": mk(_mug), "shards": mk(_shards)}


def _rot_about(axis, ang):
    """4x4 rotation about a unit axis through the origin (Rodrigues)."""
    x, y, z = axis
    c, s = math.cos(ang), math.sin(ang)
    t = 1 - c
    R = np.identity(4, dtype=np.float32)
    R[:3, :3] = [[t * x * x + c, t * x * y - s * z, t * x * z + s * y],
                 [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
                 [t * x * z - s * y, t * y * z + s * x, t * z * z + c]]
    return R


class Movable:
    def __init__(self, kind, x, y, z, yaw, sector):
        self.kind = kind
        (self.r, self.h, self.push, self.tips, self.fall_snd, self.fall_noise, self.bump_snd,
         self.bump_noise, self.barricade, self.glass, self.throwable) = SPEC[kind]
        self.x, self.y, self.z, self.yaw, self.sector = x, y, z, yaw, sector
        self.state = "standing"        # standing | falling | fallen | drop | gone
        self.lean = 0.0
        self.lean_v = 0.0
        self.fall_dir = (1.0, 0.0)
        self.wob = 0.0
        self.wob_dir = (1.0, 0.0)
        self.jolt = 0.0
        self.touching = False
        self.bump_cd = 0.0
        self.support = None            # the movable it stands on, or ("static", prop)
        self.carry = []                # things standing on top of it (glass, pickups)
        self.vy = 0.0
        self.by_player = False

    def centre(self):
        """Collision centre: a fallen thing lies along the direction it fell."""
        if self.state == "fallen":
            return self.x + self.fall_dir[0] * self.h * 0.45, self.z + self.fall_dir[1] * self.h * 0.45
        return self.x, self.z


class PropSystem:
    def __init__(self, level, phys, rng):
        self.level, self.phys, self.rng = level, phys, rng
        self.items = []
        self.shards = []               # (x, z, sector, yaw)
        self.flying = []               # thrown bottles: dict(pos, vel, kind, sector)
        self.crunch_acc = 0.0
        self.meshes = None
        self._populate()

    # ------------------------------------------------------------ placing things
    def _free_cells(self, s):
        lv = self.level
        bad = set()
        for d in lv.room_doors:
            if d.sector == s:
                c = lv.cell_of(d.x, d.z)
                for i in range(-1, 2):
                    for j in range(-1, 2):
                        bad.add((c[0] + i, c[1] + j))
        out_room, out_hall = [], []
        for c in lv.floor_cells(s):
            cx, cy = c
            if c in bad or lv.used[c] or lv.reserved[c] or lv.is_stair[c] or lv.door_at(cx, cy) is not None:
                continue
            if any(lv.door_at(cx + i, cy + j) is not None for i in (-1, 0, 1) for j in (-1, 0, 1)):
                continue
            walls = sum(1 for i, j in ((1, 0), (-1, 0), (0, 1), (0, -1)) if not lv.is_floor(cx + i, cy + j))
            if lv.is_hall[c]:
                if walls >= 1:
                    out_hall.append(c)
            else:
                out_room.append(c)
        return out_room, out_hall

    def _populate(self):
        lv, rng = self.level, self.rng
        # barrels and small tables from the room presets
        for kind, x, z, yaw, s in getattr(lv, "movable_spawns", []):
            self.items.append(Movable(kind, x, 0.0, z, yaw, s))
        sectors = sorted({s for *_, s in getattr(lv, "movable_spawns", [])} | {p.sector for p in lv.pickups} | {0})
        for s in sectors:
            rooms, halls = self._free_cells(s)
            rng.shuffle(rooms)
            rng.shuffle(halls)
            for c in rooms[:max(3, len(rooms) // 9)] + halls[:max(2, len(halls) // 14)]:
                x, z = lv.cell_center(*c)
                x += rng.uniform(-0.2, 0.2)
                z += rng.uniform(-0.2, 0.2)
                kind = "bottle" if (lv.is_hall[c] and rng.random() < 0.3) else rng.choice(FLOOR_KINDS)
                self.items.append(Movable(kind, x, 0.0, z, rng.uniform(0, 6.28), s))
                lv.used[c] = True
        # pickups resting on small tables ride along with them
        tables = [m for m in self.items if m.kind == "small_table"]
        for it in lv.pickups:
            for t in tables:
                if t.sector == it.sector and abs(it.x - t.x) < 0.08 and abs(it.z - t.z) < 0.08 and abs(it.y - 0.7) < 0.15:
                    t.carry.append(it)
        # glass and candlesticks on free surfaces: tables, chests of drawers, small tables, barrel lids
        taken = [(it.x, it.z) for it in lv.pickups]
        for (x, y, z, s) in lv.surfaces:
            if any(abs(x - a) < 0.15 and abs(z - b) < 0.15 for a, b in taken) or rng.random() > 0.45:
                continue
            kind = rng.choice(GLASS_KINDS)
            ox, oz = rng.uniform(-0.12, 0.12), rng.uniform(-0.12, 0.12)
            g = Movable(kind, x + ox, y, z + oz, rng.uniform(0, 6.28), s)
            sup = next((t for t in tables if t.sector == s and abs(t.x - x) < 0.1 and abs(t.z - z) < 0.1), None)
            if sup is not None:
                g.support = sup
                sup.carry.append(g)
            else:
                prop = next((p for p in self.phys.props_near(x, z)
                             if p.aabb[0] - 0.05 <= x <= p.aabb[2] + 0.05 and p.aabb[1] - 0.05 <= z <= p.aabb[3] + 0.05), None)
                if prop is None:
                    continue
                g.support = ("static", prop)
            self.items.append(g)
        for b in [m for m in self.items if m.kind == "barrel"]:
            if rng.random() < 0.25:
                g = Movable(rng.choice(["bottle", "jar", "candlestick"]), b.x + rng.uniform(-0.1, 0.1), 1.0,
                            b.z + rng.uniform(-0.1, 0.1), rng.uniform(0, 6.28), b.sector)
                g.support = b
                b.carry.append(g)
                self.items.append(g)

    # ------------------------------------------------------------ moving things
    def _cell_ok(self, x, z, r):
        lv = self.level
        for ox, oz in ((0, 0), (r, 0), (-r, 0), (0, r), (0, -r)):
            cx, cy = lv.cell_of(x + ox, z + oz)
            if not lv.is_floor(cx, cy) or lv.blocked(cx, cy) or lv.is_stair[cx, cy] or \
                    lv.room_door_at(cx, cy) is not None or lv.door_at(cx, cy) is not None:
                return False
        return True

    def _move(self, m, dx, dz, depth=0):
        """Slide m by (dx, dz) if it can go there. Returns how far it actually moved."""
        if m.support is not None or m.state in ("falling", "drop", "gone"):
            return 0.0
        cx, cz = m.centre()
        nx, nz = self.phys.move(cx, cz, dx, dz, m.r, use_props=True)
        if not self._cell_ok(nx, nz, m.r * 0.9):
            return 0.0
        mx, mz = nx - cx, nz - cz
        moved = math.hypot(mx, mz)
        if moved < 1e-5:
            return 0.0
        # shove whatever it runs into (one level deep), or stop
        for o in self.items:
            if o is m or o.sector != m.sector or o.support is not None or o.state not in ("standing", "fallen"):
                continue
            ox, oz = o.centre()
            d = math.hypot(ox - nx, oz - nz)
            need = o.r + m.r
            if d < need:
                if depth > 0:
                    return 0.0
                n = ((ox - nx) / d, (oz - nz) / d) if d > 1e-4 else (dx / moved, dz / moved)
                got = self._move(o, n[0] * (need - d) * o.push, n[1] * (need - d) * o.push, depth + 1)
                if got < (need - d) * 0.6:
                    return 0.0
        m.x += mx
        m.z += mz
        for c in m.carry:
            c.x += mx
            c.z += mz
        return moved

    def tip(self, m, ux, uz, game, by_player):
        """Knock it over in direction (ux, uz). Whatever stands on it falls off."""
        if m.state != "standing" or m.support is not None:
            return
        m.state, m.fall_dir, m.lean_v, m.by_player = "falling", (ux, uz), 1.5, by_player
        self._spill(m, ux, uz, game, by_player)

    def _spill(self, m, ux, uz, game, by_player):
        for c in list(m.carry):
            if isinstance(c, Movable):
                self.drop(c, ux, uz, by_player)
            else:   # a pickup: it ends up on the floor beside the table
                c.x += ux * 0.55
                c.z += uz * 0.55
                c.y = 0.03
        m.carry = []

    def drop(self, g, ux, uz, by_player):
        """Something small falls off what it was standing on."""
        if g.state != "standing":
            return
        if isinstance(g.support, Movable) and g in g.support.carry:
            g.support.carry.remove(g)
        g.support = None
        g.state, g.vy, g.fall_dir, g.by_player = "drop", 0.5, (ux, uz), by_player

    def _land(self, m, game):
        """It hit the floor: crash (and maybe a noise the monster hears)."""
        game.sound_at(m.fall_snd, m.x, m.z, 30 if m.glass else 24, 1.0 if m.glass else 0.8)
        if m.by_player:
            game.player_noise(m.x, m.z, m.fall_noise)
        if m.glass:
            if m.by_player:
                game.stats["glass"] = game.stats.get("glass", 0) + 1
            m.state = "gone"
            self.shards.append((m.x, m.z, m.sector, self.rng.uniform(0, 6.28)))
        else:
            m.state = "fallen"
            m.lean = math.pi / 2

    # ------------------------------------------------------------ per frame
    def update(self, dt, game, moved):
        p, lv = game.player, self.level
        s = game.sector
        for m in self.items:
            if m.sector != s:
                continue
            m.bump_cd = max(0.0, m.bump_cd - dt)
            m.wob = max(0.0, m.wob - dt * 1.8)
            if m.state == "falling":
                m.lean_v += 9.0 * dt
                m.lean += m.lean_v * dt
                if m.lean >= math.pi / 2:
                    self._land(m, game)
            elif m.state == "drop":
                m.vy -= 9.8 * dt
                m.y += m.vy * dt
                m.x += m.fall_dir[0] * 0.8 * dt
                m.z += m.fall_dir[1] * 0.8 * dt
                m.lean = min(math.pi / 2, m.lean + dt * 6)
                if m.y <= 0.0:
                    m.y = 0.0
                    self._land(m, game)
        self._player_contacts(dt, game, moved)
        self._update_flying(dt, game)
        # broken glass crunches underfoot (crouch to step through quietly)
        if p.moving and not p.crouch and p.hidden is None and any(
                sh[2] == s and (sh[0] - p.x) ** 2 + (sh[1] - p.z) ** 2 < 0.5 ** 2 for sh in self.shards):
            self.crunch_acc += moved
            if self.crunch_acc > 0.45:
                self.crunch_acc = 0.0
                game.audio.play("glass_crunch", 0.55)
                game.player_noise(p.x, p.z, C.GLASS_CRUNCH_NOISE)
        else:
            self.crunch_acc = 0.45

    def _player_contacts(self, dt, game, moved):
        p = game.player
        if p.hidden is not None or not p.alive:
            for m in self.items:
                m.touching = False
            return
        speed = moved / max(dt, 1e-4)
        R = C.PLAYER_RADIUS
        for m in self.items:
            if m.sector != game.sector or m.state not in ("standing", "fallen"):
                m.touching = False
                continue
            if m.support is not None:
                # glass on a heavy piece of furniture: running into the furniture knocks it off
                if isinstance(m.support, tuple) and m.state == "standing":
                    x0, z0, x1, z1 = m.support[1].aabb
                    qx, qz = min(max(p.x, x0), x1), min(max(p.z, z0), z1)
                    touching = (p.x - qx) ** 2 + (p.z - qz) ** 2 < (R + 0.06) ** 2
                    if touching and not m.touching and not p.crouch:
                        ux, uz = m.x - p.x, m.z - p.z
                        d = math.hypot(ux, uz) or 1.0
                        if p.sprinting and speed > 3.5:
                            self.drop(m, ux / d, uz / d, True)
                        elif m.bump_cd <= 0:
                            m.wob, m.bump_cd = 1.0, 1.0
                            game.sound_at("glass_clink", m.x, m.z, 12, 0.5)
                            game.player_noise(m.x, m.z, 2.0)
                    m.touching = touching
                continue
            cx, cz = m.centre()
            dx, dz = cx - p.x, cz - p.z
            d = math.hypot(dx, dz)
            need = R + m.r
            if d >= need or d < 1e-5:
                m.touching = False
                continue
            n = (dx / d, dz / d)
            overlap = need - d
            first = not m.touching
            m.touching = True
            if not p.crouch and m.state == "standing" and m.tips and p.sprinting and speed > 3.5:
                if m.glass:            # sprinting into a bottle on the floor: it smashes
                    m.by_player = True
                    self._land(m, game)
                else:
                    self.tip(m, n[0], n[1], game, True)
                p.x -= n[0] * overlap * 0.6
                p.z -= n[1] * overlap * 0.6
                continue
            k = m.push * (0.5 if p.crouch else 1.0)
            got = self._move(m, n[0] * overlap * k, n[1] * overlap * k)
            rest = overlap - got
            if rest > 0:
                p.x, p.z = self.phys.move(p.x, p.z, -n[0] * rest, -n[1] * rest, R)
            if got > 1e-3:
                m.wob, m.wob_dir = 1.0, n
                m.jolt += got
                if not p.crouch:
                    if m.bump_cd <= 0 or first:
                        m.bump_cd = 0.55
                        game.sound_at(m.bump_snd, cx, cz, 14, 0.6)
                        game.player_noise(cx, cz, m.bump_noise)
                    # shoving a table hard enough knocks what's on it to the floor
                    if m.jolt > 0.18:
                        for c in [c for c in m.carry if isinstance(c, Movable)]:
                            self.drop(c, n[0], n[1], True)
                    elif any(isinstance(c, Movable) and c.glass for c in m.carry) and m.bump_cd > 0.5:
                        game.sound_at("glass_clink", cx, cz, 12, 0.5)
            else:
                m.jolt = max(0.0, m.jolt - dt * 0.2)

    def monster_contacts(self, monster, game, dt):
        """It doesn't walk around things: it barges through them."""
        if not monster.active or monster.state == "dormant":
            return
        last = getattr(self, "_mlast", (monster.x, monster.z))
        speed = math.hypot(monster.x - last[0], monster.z - last[1]) / max(dt, 1e-4)
        self._mlast = (monster.x, monster.z)
        for m in self.items:
            if m.sector != monster.sector or m.support is not None or m.state not in ("standing", "fallen"):
                continue
            cx, cz = m.centre()
            dx, dz = cx - monster.x, cz - monster.z
            d = math.hypot(dx, dz)
            need = 0.42 + m.r
            if d >= need or d < 1e-5:
                continue
            n = (dx / d, dz / d)
            if m.state == "standing" and m.tips and speed > 2.3:
                if m.glass:
                    m.by_player = False
                    self._land(m, game)
                else:
                    self.tip(m, n[0], n[1], game, False)
            else:
                got = self._move(m, n[0] * (need - d), n[1] * (need - d))
                if got > 0.01 and m.bump_cd <= 0:
                    m.bump_cd = 0.6
                    m.wob = 1.0
                    game.sound_at(m.bump_snd, cx, cz, 14, 0.6)

    # ------------------------------------------------------------ doors
    def barricade_bonus(self, door):
        return 1 if any(m.barricade and m.sector == door.sector and m.state in ("standing", "fallen") and
                        math.hypot(m.centre()[0] - door.x, m.centre()[1] - door.z) < 1.35 for m in self.items) else 0

    def door_rammed(self, door, monster, game, broke):
        for m in self.items:
            if m.sector != door.sector or m.support is not None or m.state not in ("standing", "fallen"):
                continue
            cx, cz = m.centre()
            d = math.hypot(cx - door.x, cz - door.z)
            if d > (1.9 if broke else 1.4):
                continue
            ux, uz = cx - monster.x, cz - monster.z
            l = math.hypot(ux, uz) or 1.0
            ux, uz = ux / l, uz / l
            if broke and m.state == "standing" and m.tips:
                self.tip(m, ux, uz, game, False)
            else:
                self._move(m, ux * (0.35 if broke else 0.08), uz * (0.35 if broke else 0.08))
                m.wob, m.wob_dir = 1.0, (ux, uz)
                if not broke and any(isinstance(c, Movable) for c in m.carry) and self.rng.random() < 0.5:
                    for c in [c for c in m.carry if isinstance(c, Movable)]:
                        self.drop(c, ux, uz, False)

    # ------------------------------------------------------------ picking up and throwing
    def candidates(self, game):
        p = game.player
        if p.held is not None:
            return []
        out = []
        for m in self.items:
            if m.throwable and m.state == "standing" and m.sector == game.sector and \
                    (m.x - p.x) ** 2 + (m.z - p.z) ** 2 < 4.0:
                out.append(((m.x, m.y + m.h * 0.6, m.z), "Take the " + m.kind, ("prop", m)))
        return out

    def take(self, m, game):
        if isinstance(m.support, Movable) and m in m.support.carry:
            m.support.carry.remove(m)
        m.support = None
        m.state = "gone"
        game.player.held = m.kind
        game.audio.play("glass_clink", 0.5)

    def throw(self, game):
        p = game.player
        if p.held is None or not p.alive or p.hidden is not None:
            return False
        lx, ly, lz = p.look_vector()
        pos = [p.x + lx * 0.4, p.eye + ly * 0.4 - 0.1, p.z + lz * 0.4]
        vel = [lx * C.THROW_SPEED, ly * C.THROW_SPEED + 2.2, lz * C.THROW_SPEED]
        self.flying.append({"pos": pos, "vel": vel, "kind": p.held, "sector": game.sector, "t": 0.0, "spin": 0.0})
        p.held = None
        game.throw_anim = 0.35
        return True

    def _update_flying(self, dt, game):
        lv = self.level
        for f in list(self.flying):
            f["t"] += dt
            f["spin"] += dt * 14
            hit = None
            for _ in range(4):
                h = dt / 4
                f["vel"][1] -= 9.8 * h
                nx, ny, nz = (f["pos"][0] + f["vel"][0] * h, f["pos"][1] + f["vel"][1] * h, f["pos"][2] + f["vel"][2] * h)
                cx, cy = lv.cell_of(nx, nz)
                if lv.blocked(cx, cy) or not lv.is_floor(cx, cy) or ny > C.WALL_H - 0.1:
                    hit = f["pos"]
                    break
                if ny <= 0.03:
                    hit = [nx, 0.03, nz]
                    break
                for p_ in self.phys.props_near(nx, nz):
                    x0, z0, x1, z1 = p_.aabb
                    if p_.solid and x0 <= nx <= x1 and z0 <= nz <= z1 and ny <= p_.h:
                        hit = f["pos"]
                        break
                if hit:
                    break
                for m in self.items:
                    if m.sector == f["sector"] and m.state == "standing" and m.support is None and not m.glass:
                        mx, mz = m.centre()
                        if (mx - nx) ** 2 + (mz - nz) ** 2 < m.r ** 2 and ny <= m.h:
                            l = math.hypot(f["vel"][0], f["vel"][2]) or 1.0
                            self.tip(m, f["vel"][0] / l, f["vel"][2] / l, game, False)
                            hit = [nx, ny, nz]
                            break
                if hit:
                    break
                f["pos"] = [nx, ny, nz]
            if hit is None and f["t"] > 4.0:
                hit = f["pos"]
            if hit is not None:
                self.flying.remove(f)
                x, z = hit[0], hit[2]
                game.sound_at("glass_shatter", x, z, 34, 1.0)
                game.monster.hear(x, z, C.THROWN_GLASS_NOISE)     # a decoy: not where you are
                game.stats["glass"] = game.stats.get("glass", 0) + 1
                self.shards.append((x, z, f["sector"], self.rng.uniform(0, 6.28)))

    # ------------------------------------------------------------ drawing
    def draw(self, game, near):
        if self.meshes is None:
            self.meshes = build_meshes()
        B = game.level.base
        t = game.t
        for m in self.items:
            if m.state == "gone" or abs(m.sector - game.sector) > 1 or not near(m.x, m.z):
                continue
            base = M.translate(m.x, m.y + B(m.sector), m.z) @ M.rot_y(m.yaw)
            lean = m.lean
            ux, uz = m.fall_dir
            if m.state == "standing" and m.wob > 0:
                lean = m.wob * 0.06 * math.sin(t * 24)
                ux, uz = m.wob_dir
            if abs(lean) > 1e-3:
                # tip over the bottom edge on the side it falls towards
                px, pz = m.x + ux * m.r, m.z + uz * m.r
                py = m.y + B(m.sector)
                axis = (uz, 0.0, -ux)      # up x u, so the top swings towards u
                R = _rot_about(axis, lean)
                model = M.translate(px, py, pz) @ R @ M.translate(-px, -py, -pz) @ base
            else:
                model = base
            game.draw_obj(self.meshes[m.kind], model, (1.0, 1.0, 1.0))
        for x, z, s, yaw in self.shards:
            if abs(s - game.sector) <= 1 and near(x, z):
                game.draw_obj(self.meshes["shards"], M.translate(x, B(s), z) @ M.rot_y(yaw), (1.4, 1.4, 1.4))
        for f in self.flying:
            x, y, z = f["pos"]
            game.draw_obj(self.meshes[f["kind"]], M.translate(x, y + B(f["sector"]), z) @ M.rot_x(f["spin"]) @
                          M.translate(0, -0.12, 0), (1.0, 1.0, 1.0))


class Dust:
    """Specks of dust drifting through the lantern light (tiny camera-facing quads)."""
    N = 140

    def __init__(self):
        self.rng = np.random.default_rng(11)
        self.p = None
        self.mesh = None

    def draw(self, game, cam_right, cam_up, lantern_pos, strength, torches=()):
        from .gl import Mesh
        p = game.player
        base = game.level.base(game.sector)
        centre = np.array([p.x, base + p.eye - 0.3, p.z], dtype=np.float32)
        if self.p is None:
            self.p = centre + self.rng.uniform(-3, 3, (self.N, 3)).astype(np.float32)
            self.v = self.rng.normal(0, 0.04, (self.N, 3)).astype(np.float32)
        dt = 1 / 60
        self.v += self.rng.normal(0, 0.01, (self.N, 3)).astype(np.float32)
        self.v *= 0.98
        self.v[:, 1] -= 0.0004
        self.p += self.v * dt
        far = np.linalg.norm(self.p - centre, axis=1) > 3.2
        if far.any():   # respawn specks that drift out of range, around you
            self.p[far] = centre + self.rng.uniform(-2.6, 2.6, (far.sum(), 3)).astype(np.float32)
        lp = np.array(lantern_pos, dtype=np.float32)
        d = np.linalg.norm(self.p - lp, axis=1)
        glow = np.clip(1.0 - d / 2.6, 0, 1) ** 2 * strength
        col = np.ones((self.N, 3), dtype=np.float32) * np.array([1.0, 0.85, 0.6], dtype=np.float32) * glow[:, None]
        for tp, tc in torches:          # wall torches light up the specks drifting near them too
            dt_ = np.linalg.norm(self.p - np.array(tp, dtype=np.float32), axis=1)
            g = np.clip(1.0 - dt_ / 2.2, 0, 1) ** 2 * 0.7
            col += g[:, None] * (np.array(tc, dtype=np.float32) / 1.6)[None, :]
            glow = np.maximum(glow, g)
        cam = np.array([p.x, base + p.eye, p.z], dtype=np.float32)
        glow *= np.linalg.norm(self.p - cam, axis=1) > 0.6        # specks right at your eye would look like blocks
        r = np.array(cam_right, dtype=np.float32) * 0.005
        u = np.array(cam_up, dtype=np.float32) * 0.005
        corners = [(-r - u), (r - u), (r + u), (-r - u), (r + u), (-r + u)]
        verts = np.zeros((self.N, 6, 10), dtype=np.float32)
        for k, c in enumerate(corners):
            verts[:, k, 0:3] = self.p + c
        verts[:, :, 3:6] = (0, 1, 0)
        verts[:, :, 6:9] = col[:, None, :]
        verts[:, :, 9] = (glow > 0.02)[:, None] * 1.0
        data = verts.reshape(-1)
        if self.mesh is None:
            self.mesh = Mesh(data, MS.LAYOUT, dynamic=True)
        else:
            self.mesh.update(data)
        return self.mesh

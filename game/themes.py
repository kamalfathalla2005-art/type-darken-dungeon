"""Each of the four depths has its own look, light and sound.

  The Oubliette  - wet, cramped cells: green-grey stone stained by damp, chains and manacles, puddles, drips.
  The Catacombs  - dry, dusty, bone-lined: sandy stone, skulls in niches, rows of bones, guttering candles.
  The Undercroft - half drowned: cold blue stone, a dark waterline on every wall, flooded halls (see twists).
  The Keep       - the old fortress: warm stone, red banners, carpet runners, wind and a distant bell.
"""
import math
import numpy as np

from . import meshes as MS
from . import mathutil as M

THEMES = [
    dict(name="The Oubliette", wet=0.55, ambient_snd="amb_oubliette",
         tint=(0.78, 0.90, 0.84), add=(0.0, 0.005, 0.005), low=(0.50, 0.68, 0.56), low_h=0.65,
         fog_col=(0.006, 0.010, 0.009), fog_mul=1.0, ambient=(0.040, 0.046, 0.044),
         torch=(1.0, 0.62, 0.32), grade=(0.94, 1.02, 0.98), sat=0.85),
    dict(name="The Catacombs", wet=0.0, ambient_snd="amb_catacombs",
         tint=(1.10, 1.00, 0.82), add=(0.03, 0.025, 0.01), low=(0.95, 0.88, 0.74), low_h=0.25,
         fog_col=(0.016, 0.012, 0.008), fog_mul=1.12, ambient=(0.050, 0.044, 0.036),
         torch=(1.0, 0.78, 0.42), grade=(1.04, 0.98, 0.88), sat=0.80),
    dict(name="The Undercroft", wet=0.85, ambient_snd="amb_undercroft",
         tint=(0.58, 0.74, 1.05), add=(0.0, 0.0, 0.015), low=(0.40, 0.55, 0.48), low_h=0.9,
         fog_col=(0.004, 0.008, 0.016), fog_mul=1.25, ambient=(0.032, 0.040, 0.056),
         torch=(0.85, 0.75, 0.62), grade=(0.88, 0.97, 1.08), sat=0.75),
    dict(name="The Keep", wet=0.12, ambient_snd="amb_keep",
         tint=(1.04, 0.92, 0.84), add=(0.01, 0.0, 0.0), low=(0.85, 0.75, 0.68), low_h=0.3,
         fog_col=(0.014, 0.006, 0.004), fog_mul=0.9, ambient=(0.050, 0.040, 0.036),
         torch=(1.0, 0.55, 0.26), grade=(1.08, 0.95, 0.86), sat=0.95),
]


def theme(s):
    return THEMES[max(0, min(len(THEMES) - 1, s))]


def recolor(arr, s, base_y):
    """Tint a sector's static geometry (vertex colours) and stain the bottom of the walls."""
    if arr.size == 0:
        return arr
    t = theme(s)
    v = arr.reshape(-1, 10)
    glow = v[:, 9] >= 0.05                       # leave flames and glowing things alone
    col = v[:, 6:9]
    y = v[:, 1] - base_y
    tint = np.array(t["tint"], dtype=np.float32)
    add = np.array(t["add"], dtype=np.float32)
    new = col * tint + add
    low = (y < t["low_h"]) & (y > 0.02) & (np.abs(v[:, 4]) < 0.5)   # walls only (not floor/ceiling)
    k = np.clip((t["low_h"] - y) / max(t["low_h"], 1e-3), 0, 1)[:, None]
    stained = new * (1 - k * 0.6) + new * np.array(t["low"], dtype=np.float32) * k * 0.6
    new = np.where(low[:, None], stained, new)
    v[:, 6:9] = np.where(glow[:, None], col, np.clip(new, 0, 1))
    return arr


# ---------------------------------------------------------------- decorations (local frame:
# origin on the wall face at floor level, +Z points out of the wall into the room, X along the wall)
def _chain(b, rng):
    top = rng.uniform(2.1, 2.4)
    n = int((top - rng.uniform(1.0, 1.4)) / 0.075)
    b.cbox(0, top, 0.03, 0.10, 0.06, 0.06, MS.IRON)
    for i in range(n):
        y = top - 0.075 * (i + 1)
        if i % 2:
            b.cbox(0, y, 0.05, 0.05, 0.07, 0.015, MS.IRON)
        else:
            b.cbox(0, y, 0.05, 0.015, 0.07, 0.05, MS.IRON)
    y = top - 0.075 * (n + 1) - 0.08
    b.prism(0, y, 0.07, 0.07, 0.07, 0.04, 8, MS.RUST, caps=False)      # the manacle


def _skull(b, x, y, z, s=1.0):
    b.sphere(x, y + 0.08 * s, z, 0.085 * s, MS._BONE, rings=4, segs=7, sy=1.05)
    b.cbox(x, y, z + 0.02 * s, 0.09 * s, 0.05 * s, 0.09 * s, MS._BONE)
    for ex in (-0.032, 0.032):
        b.sphere(x + ex * s, y + 0.085 * s, z + 0.07 * s, 0.022 * s, (0.04, 0.03, 0.02), rings=2, segs=4)


def _niche(b, rng):
    y0 = rng.uniform(0.75, 1.05)
    b.box(-0.32, y0, 0.0, 0.32, y0 + 0.40, 0.05, (0.05, 0.045, 0.04))         # the dark recess
    b.box(-0.36, y0 - 0.05, 0.0, 0.36, y0, 0.09, MS.STONE)                  # sill
    b.box(-0.36, y0 + 0.40, 0.0, 0.36, y0 + 0.45, 0.09, MS.STONE)
    for i in range(rng.integers(1, 4)):
        _skull(b, -0.18 + 0.18 * i + rng.uniform(-0.03, 0.03), y0 + 0.005, 0.07, rng.uniform(0.85, 1.1))


def _bone_row(b, rng):
    for row in range(3):
        y = 0.08 + row * 0.07
        for i in range(5):
            x = -0.36 + i * 0.18 + rng.uniform(-0.02, 0.02)
            b.limb((x - 0.08, y, 0.06 + rng.uniform(0, 0.03)), (x + 0.08, y + rng.uniform(-0.01, 0.01), 0.07),
                   0.02, 0.018, MS._BONE, segs=4)
    if rng.random() < 0.7:
        _skull(b, rng.uniform(-0.2, 0.2), 0.29, 0.09, 1.0)


def _candles(b, rng):
    for i in range(rng.integers(2, 5)):
        x, z = rng.uniform(-0.25, 0.25), rng.uniform(0.08, 0.25)
        h = rng.uniform(0.06, 0.2)
        b.prism(x, 0, z, 0.025, 0.025, h, 6, (0.80, 0.74, 0.60))
        b.prism(x, h, z, 0.010, 0.0, 0.035, 4, (1.0, 0.75, 0.35), emit=1.0)


def _puddle(b, rng, x, z):
    r = rng.uniform(0.25, 0.5)
    b.prism(x, 0.006, z, r, r, 0.004, 10, (0.03, 0.045, 0.05), emit=0.06, caps=True)


def _banner(b, rng):
    red = (0.42, 0.05, 0.05) if rng.random() < 0.7 else (0.10, 0.12, 0.28)
    gold = (0.70, 0.55, 0.22)
    top, bot = 2.45, rng.uniform(1.0, 1.3)
    b.limb((-0.45, top + 0.04, 0.06), (0.45, top + 0.04, 0.06), 0.02, 0.02, MS.WOOD_DARK, segs=5)
    b.quad_facing((-0.36, bot + 0.15, 0.05), (0.36, bot + 0.15, 0.05), (0.36, top, 0.05), (-0.36, top, 0.05),
                  (0, 0, 1), red)
    b.tri((-0.36, bot + 0.15, 0.05), (0.0, bot - 0.05, 0.05), (0.36, bot + 0.15, 0.05), red)   # swallow-tail point
    for x in (-0.36, 0.33):
        b.box(x, bot + 0.15, 0.05, x + 0.03, top, 0.06, gold)
    b.cbox(0, top - 0.75, 0.055, 0.22, 0.30, 0.01, gold)                     # the crest


def _cells(level, s):
    """Floor cells of sector s (works while the level is still being built)."""
    from .level import FLOOR
    x0 = level.ox(s)
    x1 = x0 + level.stride if s < len(THEMES) - 1 else level.GW
    return [(x, y) for x in range(x0, min(x1, level.GW)) for y in range(level.GH) if level.grid[x, y] == FLOOR]


def _wall_spots(level, s, rng, halls_only=True):
    """(x, z, inward_x, inward_z) points on wall faces, away from doors and stairs."""
    out = []
    lv = level
    near_door = set()
    for d in lv.room_doors:
        if d.sector == s:
            cx, cy = int(d.x), int(d.z)
            for i in range(-1, 2):
                for j in range(-1, 2):
                    near_door.add((cx + i, cy + j))
    for d in lv.doors:
        for c in d.cells:
            for i in range(-2, 3):
                for j in range(-2, 3):
                    near_door.add((c[0] + i, c[1] + j))
    for c in _cells(lv, s):
        x, y = c
        if c in near_door or lv.is_stair[c] or (halls_only and not lv.is_hall[c]):
            continue
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            if not lv.is_floor(x + dx, y + dy) and not lv.is_stair[x, y]:
                out.append((x + 0.5 + dx * 0.5, y + 0.5 + dy * 0.5, -dx, -dy))
    rng.shuffle(out)
    return out


def _place(b, x, z, ix, iz, fn, *args):
    # turn local +Z to face (ix, iz)
    yaw = math.atan2(ix, iz)
    b.push(M.translate(x, 0, z) @ M.rot_y(yaw))
    fn(b, *args)
    b.pop()


def _bone_pile(b, rng):
    """A drift of old bones across the floor (local origin = pile centre)."""
    for i in range(14):
        a = rng.uniform(0, 6.28)
        r = rng.uniform(0, 0.5)
        x, z = math.cos(a) * r, math.sin(a) * r
        d = rng.uniform(0, 6.28)
        ln = rng.uniform(0.12, 0.3)
        b.limb((x - math.cos(d) * ln / 2, 0.02, z - math.sin(d) * ln / 2),
               (x + math.cos(d) * ln / 2, 0.025 + rng.uniform(0, 0.03), z + math.sin(d) * ln / 2),
               0.022, 0.016, MS._BONE, segs=4)
    for i in range(rng.integers(1, 3)):
        _skull(b, rng.uniform(-0.3, 0.3), 0.0, rng.uniform(-0.3, 0.3), rng.uniform(0.9, 1.1))


def _flood(level, s, rng):
    """Pick stretches of hallway that are under black water (the Undercroft)."""
    cells = [c for c in _cells(level, s) if level.is_hall[c] and not level.is_stair[c]]
    if not cells:
        return set()
    hall = set(cells)
    flooded = set()
    seeds = [cells[i] for i in rng.permutation(len(cells))[:7]]
    for sd in seeds:
        frontier, seen = [sd], {sd}
        while frontier and len(seen) < 38:
            c = frontier.pop(0)
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                n = (c[0] + dx, c[1] + dy)
                if n in hall and n not in seen:
                    seen.add(n)
                    frontier.append(n)
        flooded |= seen
    for d in level.doors:          # keep the sealed doors themselves dry
        for c in d.cells:
            for i in range(-2, 3):
                for j in range(-2, 3):
                    flooded.discard((c[0] + i, c[1] + j))
    return flooded


def water_mesh_data(level, s):
    """The water surface over the flooded cells, as one mesh (drawn see-through by the game)."""
    cells = getattr(level, "flooded", {}).get(s, set())
    if not cells:
        return None
    b = MS.MeshBuilder(jitter=0.0, seed=1)
    y = WATER_Y
    for (x, z) in cells:
        b.quad_facing((x, y, z), (x + 1, y, z), (x + 1, y, z + 1), (x, y, z + 1), (0, 1, 0), (0.05, 0.09, 0.10),
                      emit=0.05)
    arr = b.array()
    arr.reshape(-1, 10)[:, 1] += level.base(s)
    return arr


WATER_Y = 0.22


def decorate(level, b, s, rng):
    """Add this depth's decorations to its static mesh (before it's lifted to the sector's height)."""
    spots = _wall_spots(level, s, rng)
    used = set()

    def take(n, spacing=2.5):
        got = []
        for sp in spots:
            if len(got) >= n:
                break
            if any((sp[0] - u[0]) ** 2 + (sp[1] - u[1]) ** 2 < spacing ** 2 for u in used):
                continue
            used.add((sp[0], sp[1]))
            got.append(sp)
        return got

    if s == 0:
        for sp in take(22, 3.0):
            _place(b, *sp, _chain, rng)
        cells = _cells(level, s)
        for i in rng.permutation(len(cells))[:30]:
            c = cells[i]
            if level.is_hall[c]:
                _puddle(b, rng, c[0] + rng.uniform(0.2, 0.8), c[1] + rng.uniform(0.2, 0.8))
    elif s == 1:
        for sp in take(26, 2.2):
            _place(b, *sp, _niche, rng)
        for sp in take(30, 1.5):
            _place(b, *sp, _bone_row, rng)
        for sp in take(14, 3.0):
            _place(b, *sp, _candles, rng)
        # drifts of bones across the hall floors: they crunch underfoot (see twists.py)
        piles = []
        halls = [c for c in _cells(level, s) if level.is_hall[c] and not level.is_stair[c]]
        for i in rng.permutation(len(halls)):
            c = halls[i]
            x, z = c[0] + 0.5, c[1] + 0.5
            if any((x - px) ** 2 + (z - pz) ** 2 < 4.5 ** 2 for px, pz in piles):
                continue
            if any(abs(c[0] - dc[0]) <= 2 and abs(c[1] - dc[1]) <= 2 for d in level.doors for dc in d.cells):
                continue
            piles.append((x, z))
            b.push(M.translate(x, 0, z))
            _bone_pile(b, rng)
            b.pop()
            if len(piles) >= 22:
                break
        level.bone_piles = piles
    elif s == 2:
        for sp in take(10, 4.0):
            _place(b, *sp, _chain, rng)
        if not hasattr(level, "flooded"):
            level.flooded = {}
        level.flooded[s] = _flood(level, s, rng)
    else:
        for sp in take(20, 3.5):
            _place(b, *sp, _banner, rng)
        _carpets(level, b, s)


def _carpets(level, b, s):
    lv = level
    red, edge = (0.30, 0.04, 0.04), (0.55, 0.42, 0.16)
    for c in _cells(lv, s):
        x, y = c
        if not lv.is_hall[c] or lv.is_stair[c]:
            continue
        hall = lambda i, j: lv.is_floor(i, j) and lv.is_hall[i, j]
        along_x = hall(x, y - 1) and hall(x, y + 1) and not lv.is_floor(x, y - 2) and not lv.is_floor(x, y + 2)
        along_z = hall(x - 1, y) and hall(x + 1, y) and not lv.is_floor(x - 2, y) and not lv.is_floor(x + 2, y)
        if along_x and not along_z:
            b.quad_facing((x, 0.008, y + 0.12), (x + 1, 0.008, y + 0.12), (x + 1, 0.008, y + 0.88),
                          (x, 0.008, y + 0.88), (0, 1, 0), red)
            for zz in (0.12, 0.84):
                b.quad_facing((x, 0.009, y + zz), (x + 1, 0.009, y + zz), (x + 1, 0.009, y + zz + 0.04),
                              (x, 0.009, y + zz + 0.04), (0, 1, 0), edge)
        elif along_z and not along_x:
            b.quad_facing((x + 0.12, 0.008, y), (x + 0.12, 0.008, y + 1), (x + 0.88, 0.008, y + 1),
                          (x + 0.88, 0.008, y), (0, 1, 0), red)
            for xx in (0.12, 0.84):
                b.quad_facing((x + xx, 0.009, y), (x + xx, 0.009, y + 1), (x + xx + 0.04, 0.009, y + 1),
                              (x + xx + 0.04, 0.009, y), (0, 1, 0), edge)

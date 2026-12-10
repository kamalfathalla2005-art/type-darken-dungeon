"""Procedural low-poly geometry.

MeshBuilder emits flat-shaded triangles (one normal per face, no shared vertices), which is
what gives the faceted low-poly look. Every model in the game is built here from boxes,
prisms, cones and spheres, with a little per-face colour jitter.
Vertex layout: position(3) normal(3) colour(3) emissive(1).
"""
import math
import random
import numpy as np
from . import mathutil as M

LAYOUT = [3, 3, 3, 1]


class MeshBuilder:
    def __init__(self, jitter=0.06, seed=None):
        self.detail = 1.0            # >1 = rounder spheres and limbs (the monster is built at higher detail)
        self.data = []
        self.stack = [np.identity(4, dtype=np.float32)]
        self.jitter = jitter
        self.rng = random.Random(seed)

    # -------- transform stack --------
    def push(self, m):
        self.stack.append(self.stack[-1] @ m)

    def pop(self):
        self.stack.pop()

    def _xf(self, p):
        m = self.stack[-1]
        v = m @ np.array([p[0], p[1], p[2], 1.0], dtype=np.float32)
        return v[:3]

    # -------- primitives --------
    def tri(self, a, b, c, col, emit=0.0, j=None):
        if len(self.stack) > 1:
            a, b, c = self._xf(a), self._xf(b), self._xf(c)
        ux, uy, uz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
        vx, vy, vz = c[0] - a[0], c[1] - a[1], c[2] - a[2]
        nx, ny, nz = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
        ln = math.sqrt(nx * nx + ny * ny + nz * nz)
        if ln < 1e-12:
            return
        n = (nx / ln, ny / ln, nz / ln)
        if j is None:
            j = 1.0 + self.rng.uniform(-self.jitter, self.jitter)
        cc = (min(col[0] * j, 1.5), min(col[1] * j, 1.5), min(col[2] * j, 1.5))
        for p in (a, b, c):
            self.data.extend((p[0], p[1], p[2], n[0], n[1], n[2], cc[0], cc[1], cc[2], emit))

    def quad_facing(self, a, b, c, d, normal, col, emit=0.0):
        """Quad whose winding is fixed up so its face normal points along `normal`."""
        ux, uy, uz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
        vx, vy, vz = c[0] - a[0], c[1] - a[1], c[2] - a[2]
        n = (uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx)
        if n[0] * normal[0] + n[1] * normal[1] + n[2] * normal[2] < 0:
            a, b, c, d = d, c, b, a
        self.quad(a, b, c, d, col, emit)

    def quad(self, a, b, c, d, col, emit=0.0):
        """Counter-clockwise quad a-b-c-d (seen from the front). One shade per quad."""
        j = 1.0 + self.rng.uniform(-self.jitter, self.jitter)
        self.tri(a, b, c, col, emit, j)
        self.tri(a, c, d, col, emit, j)

    def box(self, x0, y0, z0, x1, y1, z1, col, emit=0.0, skip=()):
        p = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
             (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
        faces = {
            "-z": ((1, 0, 3, 2), (0, 0, -1)), "+z": ((4, 5, 6, 7), (0, 0, 1)),
            "-x": ((0, 4, 7, 3), (-1, 0, 0)), "+x": ((5, 1, 2, 6), (1, 0, 0)),
            "-y": ((0, 1, 5, 4), (0, -1, 0)), "+y": ((3, 7, 6, 2), (0, 1, 0)),
        }
        for k, ((a, b, c, d), n) in faces.items():
            if k in skip:
                continue
            self.quad_facing(p[a], p[b], p[c], p[d], n, col, emit)

    def cbox(self, cx, cy, cz, sx, sy, sz, col, emit=0.0):
        """Box centred on x/z, sitting on cy (bottom), size sx,sy,sz."""
        self.box(cx - sx / 2, cy, cz - sz / 2, cx + sx / 2, cy + sy, cz + sz / 2, col, emit)

    def prism(self, cx, y0, cz, r0, r1, h, segs, col, emit=0.0, caps=True, rot=0.0):
        """Cylinder / truncated cone along +Y. r1 = 0 makes a cone."""
        y1 = y0 + h
        for i in range(segs):
            a0 = rot + 2 * math.pi * i / segs
            a1 = rot + 2 * math.pi * (i + 1) / segs
            b0 = (cx + math.cos(a0) * r0, y0, cz + math.sin(a0) * r0)
            b1 = (cx + math.cos(a1) * r0, y0, cz + math.sin(a1) * r0)
            t0 = (cx + math.cos(a0) * r1, y1, cz + math.sin(a0) * r1)
            t1 = (cx + math.cos(a1) * r1, y1, cz + math.sin(a1) * r1)
            if r1 > 1e-5:
                self.quad(b1, b0, t0, t1, col, emit)
                if caps:
                    self.tri((cx, y1, cz), t1, t0, col, emit)
            else:
                self.tri(b1, b0, (cx, y1, cz), col, emit)
            if caps:
                self.tri((cx, y0, cz), b0, b1, col, emit)

    def lathe(self, prof, segs, col, emit=0.0, cx=0.0, cz=0.0, cap_bot=True, cap_top=False, a0=0.0, a1=2 * math.pi):
        """Surface of revolution around +Y through (cx, cz). prof = [(radius, y), ...] from bottom to top."""
        full = abs(a1 - a0 - 2 * math.pi) < 1e-6
        for i in range(segs):
            t0 = a0 + (a1 - a0) * i / segs
            t1 = a0 + (a1 - a0) * (i + 1) / segs
            c0, s0, c1, s1 = math.cos(t0), math.sin(t0), math.cos(t1), math.sin(t1)
            for (ra, ya), (rb, yb) in zip(prof[:-1], prof[1:]):
                p0 = (cx + c0 * ra, ya, cz + s0 * ra)
                p1 = (cx + c1 * ra, ya, cz + s1 * ra)
                q0 = (cx + c0 * rb, yb, cz + s0 * rb)
                q1 = (cx + c1 * rb, yb, cz + s1 * rb)
                if ra < 1e-6:
                    self.tri(q1, (cx, ya, cz), q0, col, emit)
                elif rb < 1e-6:
                    self.tri(p1, p0, (cx, yb, cz), col, emit)
                else:
                    self.quad(p1, p0, q0, q1, col, emit)
            if full and cap_bot and prof[0][0] > 1e-6:
                r, y = prof[0]
                self.tri((cx, y, cz), (cx + c0 * r, y, cz + s0 * r), (cx + c1 * r, y, cz + s1 * r), col, emit)
            if full and cap_top and prof[-1][0] > 1e-6:
                r, y = prof[-1]
                self.tri((cx, y, cz), (cx + c1 * r, y, cz + s1 * r), (cx + c0 * r, y, cz + s0 * r), col, emit)

    def ring(self, cx, cy, cz, R, r, col, segs=16, tube=5, emit=0.0):
        """A torus lying flat (hoops, chandelier rings, chain links)."""
        for i in range(segs):
            u0, u1 = 2 * math.pi * i / segs, 2 * math.pi * (i + 1) / segs
            for j in range(tube):
                v0, v1 = 2 * math.pi * j / tube, 2 * math.pi * (j + 1) / tube
                def P(u, v):
                    return (cx + (R + r * math.cos(v)) * math.cos(u), cy + r * math.sin(v),
                            cz + (R + r * math.cos(v)) * math.sin(u))
                self.quad(P(u0, v0), P(u0, v1), P(u1, v1), P(u1, v0), col, emit)

    def sphere(self, cx, cy, cz, r, col, emit=0.0, rings=4, segs=6, sy=1.0):
        rings, segs = max(rings, int(round(rings * self.detail))), max(segs, int(round(segs * self.detail)))
        for i in range(rings):
            p0 = math.pi * i / rings - math.pi / 2
            p1 = math.pi * (i + 1) / rings - math.pi / 2
            for j in range(segs):
                a0 = 2 * math.pi * j / segs
                a1 = 2 * math.pi * (j + 1) / segs

                def pt(p, a):
                    return (cx + r * math.cos(p) * math.cos(a), cy + r * sy * math.sin(p),
                            cz + r * math.cos(p) * math.sin(a))
                a, b, c, d = pt(p0, a0), pt(p0, a1), pt(p1, a1), pt(p1, a0)
                if i == 0:
                    self.tri(a, d, c, col, emit)
                elif i == rings - 1:
                    self.tri(a, d, b, col, emit)
                else:
                    self.quad(a, d, c, b, col, emit)

    def limb(self, a, b, r0, r1, col, segs=4, emit=0.0):
        """Tapered prism between two points (arms, legs, claws)."""
        segs = max(segs, int(round(segs * self.detail)))
        a = np.array(a, dtype=np.float32)
        b = np.array(b, dtype=np.float32)
        d = b - a
        ln = float(np.linalg.norm(d))
        if ln < 1e-6:
            return
        d /= ln
        up = np.array([0, 1, 0], dtype=np.float32)
        # rotation taking +Y to d
        v = np.cross(up, d)
        s = float(np.linalg.norm(v))
        cth = float(np.dot(up, d))
        if s < 1e-6:
            R = np.identity(4, dtype=np.float32)
            if cth < 0:
                R = M.rot_x(math.pi)
        else:
            v /= s
            K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]], dtype=np.float32)
            R3 = np.identity(3, dtype=np.float32) + K * s + K @ K * (1 - cth)
            R = np.identity(4, dtype=np.float32)
            R[:3, :3] = R3
        self.push(M.translate(*a) @ R)
        self.prism(0, 0, 0, r0, r1, ln, segs, col, emit)
        self.pop()

    def array(self):
        arr = np.array(self.data, dtype=np.float32)
        if arr.size:
            # anything wood-coloured and not glowing is tagged as wood, so the shader draws grain on it
            v = arr.reshape(-1, 10)
            r, g, bl = v[:, 6], v[:, 7], v[:, 8]
            wood = (v[:, 9] == 0) & (r > 0.12) & (r / np.maximum(g, 1e-3) > 1.35) & (r / np.maximum(g, 1e-3) < 2.0) & \
                   (g / np.maximum(bl, 1e-3) > 1.3) & (g / np.maximum(bl, 1e-3) < 2.3)
            v[wood, 9] = MAT_WOOD
            iron = (v[:, 9] == 0) & (np.abs(r - g) < 0.02) & (bl > r) & (bl - r < 0.05) & (r < 0.33) & (r > 0.12)
            v[iron, 9] = MAT_IRON
        return arr


# material codes, carried in the emission channel as negative numbers (the shader decodes them)
MAT_WALL, MAT_FLOOR, MAT_WOOD, MAT_IRON, MAT_CEIL, MAT_GLASS = -1.0, -2.0, -3.0, -4.0, -6.0, -7.0

# ================================================================== palette
STONE = (0.42, 0.40, 0.38)
STONE_DARK = (0.30, 0.29, 0.28)
FLOOR = (0.33, 0.29, 0.25)
CEIL = (0.22, 0.21, 0.20)
WOOD = (0.40, 0.26, 0.15)
WOOD_DARK = (0.27, 0.17, 0.10)
IRON = (0.22, 0.22, 0.24)
BRASS = (0.70, 0.55, 0.25)
CLOTH = (0.35, 0.10, 0.10)
LINEN = (0.55, 0.52, 0.45)
FLESH = (0.38, 0.34, 0.30)
BONE = (0.72, 0.68, 0.58)


# ================================================================== furniture models
# Every builder works in local space: origin at floor centre, facing -Z (front).

WOOD_OLD = (0.33, 0.21, 0.12)          # weathered boards, between WOOD and WOOD_DARK
IRON_DARK = (0.15, 0.15, 0.165)
STRAW = (0.46, 0.40, 0.27)             # old straw mattress ticking
STAIN = (0.24, 0.13, 0.08)


def _nails(b, pts, z, r=0.009):
    for x, y in pts:
        b.cbox(x, y - r, z, r * 2, r * 2, abs(r * 1.4) if z < 0 else r * 1.4, IRON_DARK)


def _panel_frame(b, x0, y0, x1, y1, z, outward, col=WOOD_DARK, rail=0.06, depth=0.015):
    """A raised-panel frame (stiles and rails) laid on a flat face. outward = -1 for a -Z face."""
    z0, z1 = (z - depth, z) if outward < 0 else (z, z + depth)
    b.box(x0, y0, z0, x0 + rail, y1, z1, col)
    b.box(x1 - rail, y0, z0, x1, y1, z1, col)
    b.box(x0 + rail, y0, z0, x1 - rail, y0 + rail, z1, col)
    b.box(x0 + rail, y1 - rail, z0, x1 - rail, y1, z1, col)


def build_closet(b):
    """An old louvred wardrobe. Front at -Z; the slats stay open enough to watch the room from inside."""
    w, d, h = 1.2, 0.7, 2.2
    t = 0.06
    fz = -d / 2
    b.box(-w / 2 - 0.03, 0, fz - 0.03, w / 2 + 0.03, 0.12, d / 2 + 0.01, WOOD_DARK)      # plinth
    b.box(-w / 2 - 0.045, 0.1, fz - 0.045, w / 2 + 0.045, 0.13, d / 2 + 0.02, WOOD_OLD)
    b.box(-w / 2, 0.12, -d / 2, w / 2, 0.12 + t, d / 2, WOOD_DARK)                        # floor
    b.box(-w / 2, h - t, -d / 2, w / 2, h, d / 2, WOOD_DARK)                              # roof
    b.box(-w / 2, 0.12, d / 2 - t, w / 2, h, d / 2, WOOD_OLD)                             # back
    b.box(-w / 2, 0.12, -d / 2, -w / 2 + t, h, d / 2, WOOD)                               # sides
    b.box(w / 2 - t, 0.12, -d / 2, w / 2, h, d / 2, WOOD)
    # raised panels on both sides
    for sx in (-1, 1):
        x = sx * w / 2
        b.push(M.translate(x, 0, 0) @ M.rot_y(-sx * math.pi / 2))
        _panel_frame(b, -d / 2 + 0.02, 0.2, d / 2 - 0.02, 1.15, 0.0, -1)
        _panel_frame(b, -d / 2 + 0.02, 1.2, d / 2 - 0.02, h - 0.08, 0.0, -1)
        b.pop()
    # stepped cornice
    b.box(-w / 2 - 0.03, h, fz - 0.03, w / 2 + 0.03, h + 0.04, d / 2 + 0.02, WOOD_DARK)
    b.box(-w / 2 - 0.07, h + 0.04, fz - 0.07, w / 2 + 0.07, h + 0.08, d / 2 + 0.04, WOOD_OLD)
    b.box(-w / 2 - 0.05, h + 0.08, fz - 0.05, w / 2 + 0.05, h + 0.11, d / 2 + 0.03, WOOD_DARK)
    for k in range(9):                                                                    # dentil blocks
        x = -w / 2 + 0.06 + k * (w - 0.12) / 8
        b.cbox(x, h - 0.035, fz - 0.03, 0.04, 0.035, 0.03, WOOD_DARK)
    # two louvred doors
    gap = 0.008
    for side in (-1, 1):
        x0 = gap / 2 if side > 0 else -w / 2 + t * 0.5
        x1 = w / 2 - t * 0.5 if side > 0 else -gap / 2
        st = 0.075
        sl, sr = (0.035, st) if side > 0 else (st, 0.035)                                 # thin meeting stiles
        b.box(x0, 0.18, fz - 0.035, x0 + sl, h - t, fz + 0.005, WOOD_DARK)               # stiles
        b.box(x1 - sr, 0.18, fz - 0.035, x1, h - t, fz + 0.005, WOOD_DARK)
        b.box(x0 + st, 0.18, fz - 0.035, x1 - st, 0.36, fz + 0.005, WOOD_DARK)           # bottom rail
        b.box(x0 + st, h - t - 0.13, fz - 0.035, x1 - st, h - t, fz + 0.005, WOOD_DARK)  # top rail
        b.box(x0 + st, 0.78, fz - 0.035, x1 - st, 0.86, fz + 0.005, WOOD_DARK)           # lock rail (below eye level)
        _panel_frame(b, x0 + st + 0.01, 0.2, x1 - st - 0.01, 0.34, fz - 0.035, -1, WOOD_OLD, 0.025, 0.01)
        broken = 5 if side < 0 else -1
        for (ya, yb) in ((0.38, 0.76), (0.88, h - t - 0.15)):
            y, k = ya + 0.02, 0
            while y < yb - 0.03:
                if k != broken:
                    b.push(M.translate((x0 + x1) / 2, y, fz - 0.015) @ M.rot_x(-0.32))
                    b.box(-(x1 - x0) / 2 + 0.03, -0.006, -0.022, (x1 - x0) / 2 - 0.03, 0.006, 0.022, WOOD)
                    b.pop()
                y += 0.1
                k += 1
        # iron strap hinges on the outer edge, with nail heads
        ox = x1 if side > 0 else x0
        for hy in (0.45, h - 0.45):
            sx0, sx1 = (ox - 0.2, ox + 0.01) if side > 0 else (ox - 0.01, ox + 0.2)
            b.box(sx0, hy - 0.025, fz - 0.045, sx1, hy + 0.025, fz - 0.035, IRON)
            b.cbox(ox, hy - 0.06, fz - 0.04, 0.03, 0.12, 0.03, IRON_DARK)                # knuckle
            _nails(b, [(sx0 + 0.04, hy), (sx0 + 0.11, hy), (sx1 - 0.04, hy)], fz - 0.047, 0.007)
        # pull handle on the meeting edge
        hx = (x0 + 0.06) if side > 0 else (x1 - 0.06)
        b.cbox(hx, 1.0, fz - 0.045, 0.035, 0.22, 0.01, IRON)                               # back plate
        b.limb((hx, 1.03, fz - 0.05), (hx, 1.03, fz - 0.085), 0.008, 0.008, IRON_DARK, segs=4)
        b.limb((hx, 1.17, fz - 0.05), (hx, 1.17, fz - 0.085), 0.008, 0.008, IRON_DARK, segs=4)
        b.limb((hx, 1.025, fz - 0.085), (hx, 1.175, fz - 0.085), 0.009, 0.009, IRON, segs=5)
    # keyhole on the right door, and claw marks gouged into the left one
    b.cbox(0.035, 0.9, fz - 0.046, 0.03, 0.05, 0.006, BRASS)
    b.cbox(0.035, 0.905, fz - 0.05, 0.008, 0.022, 0.006, (0.02, 0.02, 0.02))
    for k in range(3):
        b.push(M.translate(-0.22 + k * 0.035, 1.35, fz - 0.038) @ M.rot_z(0.25))
        b.box(-0.004, -0.2, -0.004, 0.004, 0.2, 0.0, (0.12, 0.08, 0.05))
        b.pop()


def build_bed(b):
    """A sagging wooden bed on turned posts, straw mattress, stained sheets. Foot at -Z.
    Underneath stays open (you hide there): only the slats, the side blanket and the posts."""
    w, l = 1.1, 1.9
    hgt = 0.55
    # turned posts: short at the foot, tall at the head, with knobs
    for x in (-w / 2 + 0.05, w / 2 - 0.05):
        for z, top in ((-l / 2 + 0.05, 0.86), (l / 2 - 0.05, 1.3)):
            b.prism(x, 0, z, 0.045, 0.04, 0.08, 6, WOOD_DARK)
            b.prism(x, 0.08, z, 0.035, 0.045, top - 0.16, 8, WOOD_DARK)
            b.prism(x, top - 0.08, z, 0.05, 0.05, 0.03, 8, WOOD_OLD)
            b.sphere(x, top - 0.01, z, 0.045, WOOD_DARK, rings=4, segs=8)
    # rails and slats (the slats are what you stare at from underneath)
    b.box(-w / 2 + 0.02, hgt - 0.1, -l / 2 + 0.08, -w / 2 + 0.07, hgt - 0.02, l / 2 - 0.08, WOOD)
    b.box(w / 2 - 0.07, hgt - 0.1, -l / 2 + 0.08, w / 2 - 0.02, hgt - 0.02, l / 2 - 0.08, WOOD)
    for k in range(9):
        z = -l / 2 + 0.16 + k * (l - 0.32) / 8
        sag = 0.012 * math.sin(math.pi * k / 8)
        b.box(-w / 2 + 0.07, hgt - 0.07 - sag, z - 0.045, w / 2 - 0.07, hgt - 0.045 - sag, z + 0.045, WOOD_OLD)
    for z in (-0.3, 0.35):                                                    # ropes lashing a split slat
        b.limb((-0.2, hgt - 0.08, z), (-0.2, hgt - 0.04, z + 0.02), 0.008, 0.008, (0.38, 0.32, 0.22), segs=4)
    # straw mattress, sagging in the middle, lumpy
    rng = random.Random(41)
    n = 8
    for k in range(n):
        z0 = -l / 2 + 0.06 + k * (l - 0.12) / n
        z1 = z0 + (l - 0.12) / n + 0.002
        sag = 0.035 * math.sin(math.pi * (k + 0.5) / n)
        top = hgt + 0.15 - sag + rng.uniform(-0.008, 0.008)
        b.box(-w / 2 + 0.06, hgt - 0.045, z0, w / 2 - 0.06, top, z1, STRAW)
    for k in range(5):                                                          # ticking stripes
        x = -w / 2 + 0.16 + k * 0.2
        b.box(x - 0.012, hgt + 0.02, -l / 2 + 0.061, x + 0.012, hgt + 0.1, -l / 2 + 0.065, (0.36, 0.31, 0.21))
    # the stain: something soaked through and dried a long time ago
    ellipsoid(b, (0.12, hgt + 0.118, -0.12), (0.22, 0.012, 0.3), STAIN, 3, 10)
    ellipsoid(b, (-0.08, hgt + 0.116, 0.2), (0.12, 0.01, 0.14), STAIN, 3, 8)
    # pillow, flattened and dented
    ellipsoid(b, (0, hgt + 0.19, l / 2 - 0.27), (0.38, 0.06, 0.17), LINEN, 4, 10)
    ellipsoid(b, (0.04, hgt + 0.235, l / 2 - 0.27), (0.12, 0.03, 0.08), (0.42, 0.40, 0.34), 3, 8)
    # blanket: thrown back in folds over the foot half, hanging down the sides
    b.push(M.translate(0, hgt + 0.13, -0.18) @ M.rot_x(0.06))
    b.box(-w / 2 - 0.02, 0, -0.62, w / 2 + 0.02, 0.05, 0.12, CLOTH)
    b.pop()
    for k in range(3):                                                         # rolled folds
        ellipsoid(b, (0, hgt + 0.19, -0.02 + k * 0.1), (w / 2 + 0.01, 0.045, 0.05), (0.30, 0.08, 0.08), 3, 10)
    for sx in (-1, 1):
        x0, x1 = (-w / 2 - 0.035, -w / 2 - 0.015) if sx < 0 else (w / 2 + 0.015, w / 2 + 0.035)
        for k in range(7):                                                     # ragged hem, strips of different lengths
            z0 = -l / 2 + 0.08 + k * 0.105
            drop = 0.28 + 0.06 * math.sin(k * 2.3 + sx)
            b.box(x0, hgt - drop, z0, x1, hgt + 0.17, z0 + 0.106, CLOTH)
    # headboard: rails with spindles
    hz = l / 2 - 0.05
    b.box(-w / 2 + 0.06, 1.02, hz - 0.03, w / 2 - 0.06, 1.14, hz + 0.03, WOOD_DARK)
    b.box(-w / 2 + 0.06, hgt + 0.05, hz - 0.03, w / 2 - 0.06, hgt + 0.2, hz + 0.03, WOOD_DARK)
    for k in range(7):
        x = -w / 2 + 0.17 + k * (w - 0.34) / 6
        if k == 4:
            b.limb((x, hgt + 0.2, hz), (x + 0.05, hgt + 0.5, hz), 0.016, 0.014, WOOD_OLD, segs=6)   # snapped spindle
            continue
        b.prism(x, hgt + 0.2, hz, 0.018, 0.018, 1.02 - hgt - 0.2, 6, WOOD_OLD)
    # footboard: leaves the gap below open so you can watch the floor from under the bed
    fz = -l / 2 + 0.05
    b.box(-w / 2 + 0.06, 0.42, fz - 0.03, w / 2 - 0.06, 0.5, fz + 0.03, WOOD_DARK)
    b.box(-w / 2 + 0.06, 0.72, fz - 0.03, w / 2 - 0.06, 0.8, fz + 0.03, WOOD_DARK)
    for k in range(5):
        x = -w / 2 + 0.2 + k * (w - 0.4) / 4
        b.prism(x, 0.5, fz, 0.016, 0.016, 0.22, 6, WOOD_OLD)


def build_table(b, w=1.6, d=0.9, h=0.8, cloth=True):
    b.box(-w / 2, h - 0.07, -d / 2, w / 2, h, d / 2, WOOD)
    for x in (-w / 2 + 0.08, w / 2 - 0.08):
        for z in (-d / 2 + 0.08, d / 2 - 0.08):
            b.cbox(x, 0, z, 0.08, h - 0.07, 0.08, WOOD_DARK)
    if cloth:
        b.box(-w / 2 - 0.03, h - 0.35, -d / 2 - 0.03, w / 2 + 0.03, h + 0.01, -d / 2 - 0.01, CLOTH)
        b.box(-w / 2 - 0.03, h - 0.35, d / 2 + 0.01, w / 2 + 0.03, h + 0.01, d / 2 + 0.03, CLOTH)


def build_small_table(b):
    """Round side table: a thick top with a rounded edge, a turned column, three splayed feet."""
    b.lathe([(0.0, 0.62), (0.36, 0.62), (0.38, 0.635), (0.38, 0.655), (0.365, 0.67), (0.0, 0.67)], 18, WOOD,
            cap_bot=False)
    b.lathe([(0.06, 0.12), (0.045, 0.16), (0.035, 0.22), (0.05, 0.27), (0.03, 0.32), (0.028, 0.5), (0.045, 0.56),
             (0.06, 0.62)], 10, WOOD_DARK, cap_bot=False)
    for a in (0.3, 2.4, 4.5):
        x, z = math.cos(a), math.sin(a)
        b.limb((x * 0.03, 0.16, z * 0.03), (x * 0.3, 0.02, z * 0.3), 0.03, 0.022, WOOD_DARK, segs=6)
        b.sphere(x * 0.3, 0.02, z * 0.3, 0.03, WOOD_DARK, rings=3, segs=6, sy=0.7)


def build_barrel(b):
    """Oak barrel: bulging staves with dark seams, four iron hoops with rivets, a planked lid."""
    n = 18
    H = 1.0

    def rad(y):
        return 0.34 + 0.065 * math.sin(math.pi * y / H)
    ys = [H * k / 10 for k in range(11)]
    for i in range(n):
        a0 = 2 * math.pi * i / n + 0.012
        a1 = 2 * math.pi * (i + 1) / n - 0.012
        t = 0.82 + 0.3 * ((i * 53) % 11) / 11
        col = (0.40 * t, 0.26 * t, 0.15 * t)
        b.lathe([(rad(y), y) for y in ys], 1, col, cap_bot=False, a0=a0, a1=a1)
    b.lathe([(rad(y) - 0.006, y) for y in ys], n, (0.08, 0.05, 0.03), cap_bot=False)            # seams show dark
    for y in (0.05, 0.27, 0.73, 0.95):
        r = rad(y) + 0.006
        b.lathe([(r, y - 0.025), (r + 0.002, y), (r, y + 0.025)], n, IRON, cap_bot=False)
        for k in range(6):
            a = 2 * math.pi * k / 6 + y
            b.sphere(math.cos(a) * (r + 0.002), y, math.sin(a) * (r + 0.002), 0.008, IRON_DARK, rings=2, segs=4)
    # lid: planks set below the rim (the chime)
    for k in range(5):
        x0 = -0.3 + k * 0.12
        t = 0.85 + 0.25 * ((k * 31) % 5) / 5
        b.box(x0 + 0.004, H - 0.035, -math.sqrt(max(0.0, 0.33 ** 2 - (x0 + 0.06) ** 2)) + 0.01,
              x0 + 0.116, H - 0.02, math.sqrt(max(0.0, 0.33 ** 2 - (x0 + 0.06) ** 2)) - 0.01, (0.36 * t, 0.24 * t, 0.13 * t))
    b.prism(0, H - 0.05, 0, 0.335, 0.335, 0.03, n, (0.10, 0.07, 0.04), caps=True)
    b.lathe([(rad(H) - 0.02, H), (rad(H), H)], n, WOOD_DARK, cap_bot=False)
    b.prism(0.12, H - 0.02, 0.0, 0.03, 0.03, 0.012, 8, WOOD_DARK)                              # bung
    b.lathe([(0.0, 0.0), (rad(0.0) - 0.01, 0.0)], n, WOOD_DARK, cap_bot=False)


def build_crates(b, rng):
    from .props import plank_crate
    sd = int(rng.integers(0, 1000)) if hasattr(rng, "integers") else rng.randint(0, 1000)
    plank_crate(b, 0.8, 0.78, 0.8, seed=sd)
    if rng.random() < 0.6:
        b.push(M.translate(rng.uniform(-0.08, 0.08), 0.78, rng.uniform(-0.08, 0.08)) @ M.rot_y(rng.uniform(-0.4, 0.4)))
        plank_crate(b, 0.55, 0.48, 0.55, seed=sd + 1)
        b.pop()


def build_pole(b):
    b.prism(0, 0, 0, 0.22, 0.22, 0.25, 6, STONE_DARK)
    b.prism(0, 0.25, 0, 0.16, 0.14, 2.5, 6, STONE)
    b.prism(0, 2.75, 0, 0.22, 0.26, 0.25, 6, STONE_DARK)


def build_cabinet(b, ndrawers=3, w=0.9, d=0.5, h=1.3, ncols=1):
    """Front at -Z. Drawers are separate meshes (they slide); here the carcass, face frame, top and feet."""
    fz = -d / 2 + 0.02
    b.box(-w / 2, 0.06, fz, w / 2, h, d / 2, WOOD)
    # bracket feet and a plinth
    b.box(-w / 2 - 0.015, 0.03, fz - 0.015, w / 2 + 0.015, 0.065, d / 2 + 0.01, WOOD_DARK)
    for sx in (-1, 1):
        for zz in (fz - 0.015, d / 2 - 0.065):
            xa = w / 2 + 0.015 if sx > 0 else -w / 2 - 0.015
            b.box(min(xa, xa - sx * 0.075), 0, zz, max(xa, xa - sx * 0.075), 0.035, zz + 0.075, WOOD_DARK)
    # face frame between the drawers
    n = max(1, ndrawers)
    dh = (h - 0.12) / n
    b.box(-w / 2, 0.06, fz - 0.012, -w / 2 + 0.025, h, fz, WOOD_DARK)
    b.box(w / 2 - 0.025, 0.06, fz - 0.012, w / 2, h, fz, WOOD_DARK)
    for i in range(n + 1):
        y = 0.06 + dh * i
        b.box(-w / 2, y - 0.012, fz - 0.012, w / 2, y + 0.012, fz, WOOD_DARK)
    if ncols == 2:
        b.box(-0.012, 0.06, fz - 0.012, 0.012, h - 0.06, fz, WOOD_DARK)
    # panelled sides
    for sx in (-1, 1):
        b.push(M.translate(sx * w / 2, 0, 0) @ M.rot_y(-sx * math.pi / 2))
        _panel_frame(b, fz + 0.02, 0.1, d / 2 - 0.02, h - 0.05, 0.0, -1, WOOD_DARK, 0.045, 0.01)
        b.pop()
    # overhanging top with a moulded edge
    b.box(-w / 2 - 0.02, h, fz - 0.025, w / 2 + 0.02, h + 0.02, d / 2 + 0.01, WOOD_DARK)
    b.box(-w / 2 - 0.035, h + 0.02, fz - 0.04, w / 2 + 0.035, h + 0.05, d / 2 + 0.02, WOOD)


def build_drawer(b, w, h):
    """A drawer front with its box behind it; local origin at the front-centre of the opening."""
    b.box(-w / 2, -h / 2, -0.03, w / 2, h / 2, 0.0, WOOD_DARK)        # front panel
    # raised centre panel
    ph = max(0.02, h - 0.07)
    b.box(-w / 2 + 0.035, -ph / 2, -0.038, w / 2 - 0.035, ph / 2, -0.03, WOOD_OLD)
    b.box(-w / 2 + 0.03, -h / 2 + 0.02, 0.0, w / 2 - 0.03, -h / 2 + 0.05, 0.4, WOOD)   # bottom
    b.box(-w / 2 + 0.03, -h / 2 + 0.02, 0.0, -w / 2 + 0.05, h / 2 - 0.04, 0.4, WOOD)
    b.box(w / 2 - 0.05, -h / 2 + 0.02, 0.0, w / 2 - 0.03, h / 2 - 0.04, 0.4, WOOD)
    b.box(-w / 2 + 0.03, -h / 2 + 0.02, 0.38, w / 2 - 0.03, h / 2 - 0.04, 0.4, WOOD)
    # tarnished bail pull on two round posts, and a keyhole escutcheon above it
    hy = -0.015
    for sx in (-1, 1):
        b.cbox(sx * 0.055, hy - 0.016, -0.046, 0.03, 0.032, 0.008, BRASS)
        b.limb((sx * 0.055, hy, -0.04), (sx * 0.055, hy, -0.06), 0.006, 0.006, BRASS, segs=4)
    b.push(M.translate(0, hy - 0.012, -0.062) @ M.rot_x(0.5))
    b.limb((-0.06, 0, 0), (0.06, 0, 0), 0.006, 0.006, BRASS, segs=4)
    b.pop()
    if h > 0.16:
        b.cbox(0, hy + 0.035, -0.04, 0.024, 0.034, 0.006, BRASS)
        b.cbox(0, hy + 0.04, -0.044, 0.006, 0.016, 0.004, (0.02, 0.02, 0.02))


CRYSTAL = (0.55, 0.58, 0.60)
CANDLE_TOPS = []          # chandelier candle-flame positions (local), filled by build_chandelier


def _chain(b, y0, n, link=0.07):
    for k in range(n):
        y = y0 + k * link * 0.8
        b.push(M.translate(0, y + link / 2, 0) @ M.rot_x(math.pi / 2) @ (M.rot_z(math.pi / 2) if k % 2 else np.identity(4, dtype=np.float32)))
        b.ring(0, 0, 0, link * 0.42, 0.007, IRON_DARK, segs=8, tube=3)
        b.pop()


def _crystal(b, x, y, z, ln=0.07):
    """A cut glass drop hanging from a hook."""
    b.limb((x, y, z), (x, y - 0.015, z), 0.002, 0.002, BRASS, segs=3)
    yt = y - 0.015
    w = ln * 0.28
    top, mid, bot = (x, yt, z), y - 0.015 - ln * 0.35, (x, yt - ln, z)
    ring_ = [(x + math.cos(a) * w, mid, z + math.sin(a) * w) for a in (0.0, 1.571, 3.1416, 4.712)]
    for i in range(4):
        q0, q1 = ring_[i], ring_[(i + 1) % 4]
        b.tri(top, q1, q0, CRYSTAL, emit=MAT_GLASS)
        b.tri(bot, q0, q1, CRYSTAL, emit=MAT_GLASS)


def build_chandelier(b, broken=False):
    """Wrought-iron chandelier: two hoops, scrolled arms, eight candles, a fringe of glass drops."""
    del CANDLE_TOPS[:]
    rng = random.Random(5)
    R1, R2 = 0.55, 0.3
    b.lathe([(0.0, -0.18), (0.03, -0.16), (0.05, -0.1), (0.04, -0.04), (0.06, 0.0), (0.05, 0.06), (0.03, 0.1),
             (0.035, 0.16), (0.025, 0.22), (0.0, 0.24)], 10, IRON)                       # turned central stem
    b.ring(0, 0.0, 0, R1, 0.016, IRON, segs=28, tube=5)                                 # lower hoop
    b.ring(0, 0.0, 0, R1 - 0.05, 0.008, IRON_DARK, segs=28, tube=4)
    b.ring(0, 0.16, 0, R2, 0.012, IRON, segs=20, tube=4)                                # upper hoop
    for i in range(8):
        a = i * math.pi / 4
        ca, sa = math.cos(a), math.sin(a)
        # scrolled arm: from the stem, out and down to the hoop, curling up to the candle cup
        pts = [(0.05, 0.05), (0.2, 0.09), (0.36, 0.06), (0.48, 0.0), (R1, 0.0)]
        for (r0, y0), (r1, y1) in zip(pts[:-1], pts[1:]):
            b.limb((ca * r0, y0, sa * r0), (ca * r1, y1, sa * r1), 0.011, 0.011, IRON, segs=4)
        b.push(M.translate(ca * 0.26, 0.085, sa * 0.26) @ M.rot_y(-a) @ M.rot_x(math.pi / 2))
        b.ring(0, 0, 0, 0.035, 0.006, IRON_DARK, segs=10, tube=3)                        # curl
        b.pop()
        b.limb((ca * R2, 0.16, sa * R2), (ca * R1, 0.0, sa * R1), 0.008, 0.008, IRON_DARK, segs=4)
        # drip pan, cup, candle with runs of wax
        cx, cz = ca * R1, sa * R1
        b.lathe([(0.0, 0.0), (0.05, 0.005), (0.055, 0.015), (0.022, 0.02), (0.02, 0.05), (0.026, 0.055)], 10, IRON,
                cx=cx, cz=cz)
        ch = 0.08 + 0.06 * rng.random()
        b.prism(cx, 0.05, cz, 0.018, 0.017, ch, 8, WAX_OLD)
        for k in range(3):
            aa = rng.uniform(0, 6.28)
            b.limb((cx + math.cos(aa) * 0.018, 0.05 + ch, cz + math.sin(aa) * 0.018),
                   (cx + math.cos(aa) * 0.02, 0.05 + ch - rng.uniform(0.02, 0.06), cz + math.sin(aa) * 0.02),
                   0.004, 0.003, WAX_OLD, segs=3)
        b.limb((cx, 0.05 + ch, cz), (cx, 0.065 + ch, cz), 0.002, 0.0015, (0.04, 0.03, 0.02), segs=3)
        CANDLE_TOPS.append((cx, 0.065 + ch, cz))
    # glass drops hanging all round the lower hoop
    for i in range(24):
        a = i * math.pi / 12 + 0.13
        _crystal(b, math.cos(a) * (R1 - 0.01), -0.01, math.sin(a) * (R1 - 0.01), 0.06 + 0.03 * (i % 2))
    for i in range(8):
        a = i * math.pi / 4 + 0.39
        _crystal(b, math.cos(a) * 0.08, -0.16, math.sin(a) * 0.08, 0.09)
    # chain up to the ceiling (long; mostly hidden in the dark)
    for k in range(4):
        a = k * math.pi / 2 + 0.39
        b.limb((math.cos(a) * R2, 0.16, math.sin(a) * R2), (0, 0.5, 0), 0.005, 0.005, IRON_DARK, segs=3)
    b.ring(0, 0.5, 0, 0.03, 0.007, IRON, segs=8, tube=3)
    _chain(b, 0.5, 14)


def build_chandelier_broken(b):
    """What is left after it hits the floor: the hoop bent and buckled, arms snapped, candles rolled away."""
    rng = random.Random(9)
    R1 = 0.55
    b.push(M.rot_z(0.12) @ M.rot_x(-0.08))
    for i in range(28):
        a0, a1 = 2 * math.pi * i / 28, 2 * math.pi * (i + 1) / 28
        def P(a):
            r = R1 * (1.0 - 0.25 * max(0.0, math.cos(a - 0.8)) ** 3)
            y = 0.02 + 0.08 * max(0.0, math.sin(a * 2.0 + 0.3)) ** 2
            return (math.cos(a) * r, y, math.sin(a) * r)
        b.limb(P(a0), P(a1), 0.016, 0.016, IRON, segs=4)
    b.lathe([(0.0, 0.0), (0.05, 0.02), (0.06, 0.08), (0.04, 0.14), (0.0, 0.16)], 8, IRON)
    for i in range(8):
        a = i * math.pi / 4
        ca, sa = math.cos(a), math.sin(a)
        if i in (2, 5):                                                               # snapped arms
            b.limb((ca * 0.05, 0.05, sa * 0.05), (ca * 0.3, 0.2 + 0.1 * (i % 3), sa * 0.3), 0.011, 0.011, IRON, segs=4)
            continue
        b.limb((ca * 0.05, 0.06, sa * 0.05), (ca * R1 * 0.9, 0.03, sa * R1 * 0.9), 0.011, 0.011, IRON, segs=4)
    for k in range(6):                                                                # candles rolled away
        a = rng.uniform(0, 6.28)
        r = rng.uniform(0.6, 1.3)
        x, z = math.cos(a) * r, math.sin(a) * r
        d = rng.uniform(0, 6.28)
        ln = rng.uniform(0.06, 0.13)
        b.limb((x, 0.018, z), (x + math.cos(d) * ln, 0.018, z + math.sin(d) * ln), 0.018, 0.017, WAX_OLD, segs=6)
    for k in range(10):                                                               # a few drops survived
        a = rng.uniform(0, 6.28)
        r = rng.uniform(0.3, 1.1)
        b.push(M.translate(math.cos(a) * r, 0.015, math.sin(a) * r) @ M.rot_z(math.pi / 2) @ M.rot_y(rng.uniform(0, 3)))
        _crystal(b, 0, 0.04, 0, 0.06)
        b.pop()
    b.pop()


WAX_OLD = (0.80, 0.74, 0.58)
RAG = (0.36, 0.29, 0.19)
CHAR = (0.09, 0.07, 0.06)


def build_torch(b, flame=True):
    """An iron wall sconce holding a rag-wrapped torch. The flame itself is drawn live (build_flame)."""
    # back plate with a pointed top and rivets
    b.box(-0.055, -0.17, 0.0, 0.055, 0.12, 0.03, IRON)
    b.push(M.translate(0, 0.12, 0.015) @ M.rot_z(math.pi / 4))
    b.box(-0.039, -0.039, -0.015, 0.039, 0.039, 0.015, IRON)
    b.pop()
    for y in (-0.14, 0.09):
        b.sphere(0, y, -0.003, 0.011, IRON_DARK, rings=2, segs=5)
    # bracket: an arm out to a ring, and a curled brace underneath
    b.limb((0, 0.0, 0.0), (0, 0.03, -0.2), 0.012, 0.012, IRON, segs=5)
    b.limb((0, -0.13, 0.0), (0, -0.05, -0.12), 0.01, 0.01, IRON, segs=5)
    b.limb((0, -0.05, -0.12), (0, 0.03, -0.19), 0.01, 0.01, IRON, segs=5)
    b.push(M.translate(0, -0.09, -0.07) @ M.rot_z(math.pi / 2))
    b.ring(0, 0, 0, 0.03, 0.006, IRON_DARK, segs=10, tube=3)
    b.pop()
    b.ring(0, 0.03, -0.21, 0.035, 0.008, IRON, segs=12, tube=4)                    # holding ring
    # the torch: a rough stick, its head wrapped in pitch-soaked rags, charred at the top
    b.limb((0, -0.14, -0.18), (0, 0.18, -0.225), 0.019, 0.024, WOOD_DARK, segs=6)
    b.push(M.translate(0, 0.16, -0.222) @ M.rot_x(-0.14))
    b.lathe([(0.026, 0.0), (0.038, 0.01), (0.041, 0.035), (0.036, 0.045), (0.042, 0.06), (0.039, 0.08),
             (0.03, 0.1), (0.016, 0.108)], 9, RAG, cap_bot=True, cap_top=True)
    b.lathe([(0.04, 0.062), (0.039, 0.08), (0.031, 0.1), (0.017, 0.109), (0.0, 0.112)], 9, CHAR, cap_bot=False)
    b.ring(0, 0.03, 0, 0.041, 0.004, CHAR, segs=9, tube=3)
    b.pop()


FLAME_TIP = (0.0, 0.27, -0.236)     # where the live flame sits on a torch (local space)


def build_flame(b, layer):
    """One layer of a flame: an irregular teardrop with licking tongues. layer 0 = outer, 1 = middle, 2 = core."""
    scale = (1.0, 0.72, 0.42)[layer]
    col = ((1.0, 0.32, 0.06), (1.0, 0.58, 0.16), (1.0, 0.86, 0.55))[layer]
    prof = [(0.0, 0.0), (0.03, 0.012), (0.042, 0.04), (0.038, 0.075), (0.026, 0.12), (0.012, 0.17), (0.0, 0.21)]
    segs = 10
    for i in range(segs):
        a0, a1 = 2 * math.pi * i / segs, 2 * math.pi * (i + 1) / segs
        for (ra, ya), (rb, yb) in zip(prof[:-1], prof[1:]):
            def P(r, y, a):
                k = 1.0 + 0.28 * math.sin(3 * a + y * 25.0 + layer) * min(1.0, y / 0.06)
                return (math.cos(a) * r * k * scale, y * scale * (1.0 if layer < 2 else 1.15),
                        math.sin(a) * r * k * scale)
            p0, p1, q0, q1 = P(ra, ya, a0), P(ra, ya, a1), P(rb, yb, a0), P(rb, yb, a1)
            if ra < 1e-6:
                b.tri(q1, p0, q0, col, 1.0)
            elif rb < 1e-6:
                b.tri(p1, p0, q0, col, 1.0)
            else:
                b.quad(p1, p0, q0, q1, col, 1.0)


def build_torch_flame(b):
    """Old static flame (kept for anything that still asks for one)."""
    b.push(M.translate(*FLAME_TIP))
    build_flame(b, 0)
    b.pop()


def build_lockpick(b):
    b.box(-0.08, 0, -0.006, 0.06, 0.006, 0.006, (0.6, 0.6, 0.62))
    b.box(0.06, 0, -0.006, 0.09, 0.006, 0.02, (0.6, 0.6, 0.62))
    b.box(-0.12, 0, -0.012, -0.08, 0.012, 0.012, WOOD_DARK)


def build_medicine(b):
    b.prism(0, 0, 0, 0.035, 0.035, 0.09, 6, (0.25, 0.45, 0.3), emit=0.15)
    b.prism(0, 0.09, 0, 0.015, 0.015, 0.03, 5, WOOD)


def build_gem(b, color, emit=0.35):
    """A round brilliant-cut stone: table on top (+Y), crown facets, girdle, deep pavilion to a point."""
    n = 16
    tab, gir, cul = 0.05, 0.09, -0.075
    top = [(math.cos(2 * math.pi * (i + 0.5) / n) * tab, 0.065, math.sin(2 * math.pi * (i + 0.5) / n) * tab) for i in range(n)]
    g0 = [(math.cos(2 * math.pi * i / n) * gir, 0.025, math.sin(2 * math.pi * i / n) * gir) for i in range(n)]
    g1 = [(x, 0.012, z) for x, _, z in g0]
    hi = tuple(min(1.0, c * 1.35 + 0.05) for c in color)
    lo = tuple(c * 0.6 for c in color)
    for i in range(n):
        j = (i + 1) % n
        b.tri((0, 0.065, 0), top[j], top[i], hi, emit)                       # table
        b.tri(top[i], top[j], g0[j], color, emit)                            # crown facets
        b.tri(top[i], g0[j], g0[i], hi if i % 2 else color, emit)
        b.quad(g0[i], g0[j], g1[j], g1[i], lo, emit)                         # girdle
        b.tri(g1[i], g1[j], (0, cul, 0), lo if i % 2 else color, emit)       # pavilion


def build_pedestal(b):
    b.prism(0, 0, 0, 0.3, 0.3, 0.12, 6, STONE_DARK)
    b.prism(0, 0.12, 0, 0.16, 0.14, 0.8, 6, STONE)
    b.prism(0, 0.92, 0, 0.26, 0.26, 0.08, 6, STONE_DARK)


def build_bones(b, rng):
    for _ in range(rng.randint(2, 4)):
        a = rng.uniform(0, math.pi)
        x, z = rng.uniform(-0.3, 0.3), rng.uniform(-0.3, 0.3)
        l = rng.uniform(0.2, 0.4)
        b.limb((x, 0.03, z), (x + math.cos(a) * l, 0.03, z + math.sin(a) * l), 0.025, 0.02, BONE)
    if rng.random() < 0.6:
        x, z = rng.uniform(-0.2, 0.2), rng.uniform(-0.2, 0.2)
        b.sphere(x, 0.1, z, 0.1, BONE, rings=3, segs=6, sy=0.9)
        b.cbox(x, 0.0, z - 0.05, 0.1, 0.06, 0.08, BONE)


def build_cell_bars(b, length):
    """Iron bars along X, used as decoration in some rooms."""
    n = int(length / 0.18)
    for i in range(n + 1):
        x = -length / 2 + i * length / n
        b.prism(x, 0, 0, 0.025, 0.025, 2.4, 4, IRON)
    b.box(-length / 2, 2.35, -0.04, length / 2, 2.45, 0.04, IRON)
    b.box(-length / 2, 0.1, -0.04, length / 2, 0.18, 0.04, IRON)


# ================================================================== the sealed door
ARCH_STONE = (0.46, 0.43, 0.40)
ARCH_DARK = (0.32, 0.30, 0.28)
RUST = (0.38, 0.22, 0.14)


MEDALLION_Z = -0.30      # front face of the gem medallion, frame-local (the frame's front is -Z)


def build_exit_door_frame(b, width):
    """Stone arch around the double doors. Local front is -Z, opening spans X = +-width/2."""
    hw = width / 2 + 0.2
    rng = random.Random(int(width * 100))
    # jambs: half-columns with a plinth and a carved capital, set against stacked, chamfered blocks
    for side in (-1, 1):
        y, k = 0.0, 0
        while y < 2.6:
            h = 0.42 if k % 2 else 0.36
            inset = 0.04 if k % 2 else 0.0
            x0, x1 = sorted((side * hw, side * (hw + 0.42 - inset)))
            col = ARCH_STONE if k % 2 else ARCH_DARK
            b.box(x0, y, -0.22, x1, min(2.6, y + h - 0.02), 0.22, col)
            b.box(x0 + 0.02, y + 0.02, -0.235, x1 - 0.02, min(2.6, y + h - 0.04), -0.22, col)   # dressed face
            y += h
            k += 1
        cx = side * (hw + 0.06)
        b.box(cx - 0.13, 0.0, -0.36, cx + 0.13, 0.28, -0.1, ARCH_DARK)                       # plinth
        b.box(cx - 0.11, 0.28, -0.34, cx + 0.11, 0.34, -0.12, ARCH_STONE)
        b.push(M.translate(cx, 0.34, -0.23))
        b.lathe([(0.095, 0.0), (0.085, 0.06), (0.08, 2.0), (0.09, 2.04), (0.11, 2.1), (0.13, 2.16)], 10,
                ARCH_STONE, cap_bot=False)
        b.pop()
        b.box(cx - 0.15, 2.5, -0.38, cx + 0.15, 2.6, -0.08, ARCH_DARK)                         # capital
    # lintel of voussoir blocks with a keystone, and a moulded cornice
    n = 9
    for i in range(n):
        x0 = -hw - 0.42 + i * (2 * hw + 0.84) / n
        x1 = x0 + (2 * hw + 0.84) / n - 0.02
        drop = 0.0 if i != n // 2 else -0.1
        col = ARCH_STONE if i % 2 else ARCH_DARK
        b.box(x0, 2.6 + drop, -0.24, x1, 3.2, 0.24, col)
        b.box(x0 + 0.02, 2.62 + drop, -0.255, x1 - 0.02, 3.18, -0.24, col)
    b.box(-hw - 0.5, 3.2, -0.32, hw + 0.5, 3.27, 0.24, ARCH_DARK)
    b.box(-hw - 0.46, 3.27, -0.28, hw + 0.46, 3.32, 0.24, ARCH_STONE)
    # the medallion: a carved bronze disc standing proud of the keystone, with a cup for the gem
    b.push(M.translate(0, 2.86, -0.24) @ M.rot_x(-math.pi / 2))
    bronze, bronze_d = (0.34, 0.26, 0.14), (0.20, 0.15, 0.08)
    b.lathe([(0.0, 0.0), (0.29, 0.0), (0.29, 0.02), (0.27, 0.035), (0.26, 0.045), (0.2, 0.05), (0.19, 0.06)], 24,
            bronze, cap_bot=False)
    b.ring(0, 0.035, 0, 0.27, 0.009, bronze_d, segs=24, tube=4)
    b.ring(0, 0.05, 0, 0.165, 0.007, bronze_d, segs=20, tube=4)
    # the cup: a dark recess with prongs that will close on the stone
    b.lathe([(0.105, 0.06), (0.1, 0.055), (0.07, 0.03), (0.0, 0.025)], 16, (0.04, 0.03, 0.03), cap_bot=False)
    b.ring(0, 0.06, 0, 0.105, 0.008, bronze, segs=16, tube=4)
    for i in range(6):
        a = i * math.pi / 3 + 0.26
        b.limb((math.cos(a) * 0.11, 0.06, math.sin(a) * 0.11), (math.cos(a) * 0.085, 0.085, math.sin(a) * 0.085),
               0.008, 0.005, bronze, segs=4)
    # little skulls / bosses at the quarters
    for i in range(4):
        a = i * math.pi / 2 + math.pi / 4
        b.sphere(math.cos(a) * 0.225, 0.05, math.sin(a) * 0.225, 0.022, bronze_d, rings=3, segs=6)
    b.pop()
    # threshold step
    b.box(-hw, 0.0, -0.3, hw, 0.06, 0.25, ARCH_DARK)


def build_runes(b):
    """Twelve rune cuts around the medallion; drawn separately so they can glow when the gem is set."""
    b.push(M.translate(0, 2.86, -0.24) @ M.rot_x(-math.pi / 2))
    for i in range(12):
        a = i * math.pi / 6 + 0.13
        c, s_ = math.cos(a), math.sin(a)
        r = 0.215
        b.push(M.translate(c * r, 0.048, s_ * r) @ M.rot_y(-a))
        shape = i % 3
        b.box(-0.004, 0.0, -0.022, 0.004, 0.006, 0.022, (1.0, 0.25, 0.12), 1.0)
        if shape == 0:
            b.box(-0.016, 0.0, -0.004, 0.016, 0.006, 0.004, (1.0, 0.25, 0.12), 1.0)
        elif shape == 1:
            b.box(0.0, 0.0, -0.022, 0.016, 0.006, -0.014, (1.0, 0.25, 0.12), 1.0)
            b.box(-0.016, 0.0, 0.014, 0.0, 0.006, 0.022, (1.0, 0.25, 0.12), 1.0)
        else:
            b.box(-0.014, 0.0, -0.022, 0.0, 0.006, -0.012, (1.0, 0.25, 0.12), 1.0)
            b.box(0.0, 0.0, 0.012, 0.014, 0.006, 0.022, (1.0, 0.25, 0.12), 1.0)
        b.pop()
    b.pop()


def build_exit_door_leaf(b, width=1.3):
    """One heavy leaf. Hinge at the origin, runs along +X, 2.6 m tall. Decorated on both faces."""
    h = 2.6
    rng = random.Random(3)
    b.box(0.01, 0.0, -0.04, width - 0.01, h, 0.04, (0.06, 0.04, 0.03))                 # dark core shows in the gaps
    planks = 7
    for i in range(planks):
        x0 = i * width / planks
        t = 0.8 + 0.3 * rng.random()
        col = (0.30 * t, 0.19 * t, 0.11 * t)
        bulge = rng.uniform(-0.003, 0.003)
        b.box(x0 + 0.005, 0.0, -0.06 + bulge, x0 + width / planks - 0.005, h - rng.uniform(0, 0.02), 0.06 + bulge, col)
    for z, sg in ((-0.06, -1), (0.06, 1)):
        zo = z + sg * 0.012
        # iron border round the whole leaf
        b.box(0.0, 0.0, min(z, zo), width, 0.06, max(z, zo), IRON_DARK)
        b.box(0.0, h - 0.06, min(z, zo), width, h, max(z, zo), IRON_DARK)
        b.box(width - 0.05, 0.0, min(z, zo), width, h, max(z, zo), IRON_DARK)
        # three bands with studs
        for y in (0.3, 1.25, 2.2):
            b.box(0.0, y, min(z, z + sg * 0.016), width - 0.02, y + 0.12, max(z, z + sg * 0.016), IRON)
            for k in range(7):
                x = 0.08 + k * (width - 0.2) / 6
                b.sphere(x, y + 0.06, z + sg * 0.018, 0.016, IRON_DARK, rings=3, segs=6, sy=0.7)
        # a grid of clavos (studs) in the panels between the bands
        for (ya, yb) in ((0.42, 1.25), (1.37, 2.2)):
            for r_ in range(3):
                for c_ in range(5):
                    x = 0.14 + c_ * (width - 0.3) / 4
                    y = ya + (yb - ya) * (r_ + 0.5) / 3
                    b.sphere(x, y, z + sg * 0.008, 0.012, (0.18, 0.18, 0.195), rings=2, segs=6, sy=0.6)
    # long strap hinges from the hinge side, ending in spear points
    for y in (0.36, 2.26):
        for z, sg in ((-0.06, -1), (0.06, 1)):
            z0, z1 = sorted((z + sg * 0.016, z + sg * 0.03))
            b.box(-0.04, y - 0.04, z0, 0.62, y + 0.04, z1, IRON)
            b.push(M.translate(0.66, y, (z0 + z1) / 2) @ M.rot_z(-math.pi / 2))
            b.prism(0, -0.04, 0, 0.055, 0.0, 0.1, 4, IRON, rot=math.pi / 4)
            b.pop()
        b.prism(-0.02, y - 0.12, 0.0, 0.035, 0.035, 0.24, 8, IRON_DARK)                # hinge barrel
    # ring knockers on round bosses near the seam
    for z, sg in ((-0.075, -1), (0.075, 1)):
        b.push(M.translate(width - 0.24, 1.45, z) @ M.rot_x(sg * math.pi / 2))
        b.lathe([(0.0, 0.0), (0.075, 0.0), (0.07, 0.012), (0.04, 0.025), (0.02, 0.04), (0.0, 0.042)], 12, IRON)
        b.pop()
        b.push(M.translate(width - 0.24, 1.38, z + sg * 0.045) @ M.rot_x(math.pi / 2))
        b.ring(0, 0, 0, 0.07, 0.011, IRON_DARK, segs=18, tube=5)
        b.pop()


BRASS_LOCK = (0.60, 0.46, 0.20)
BRASS_DARK = (0.34, 0.25, 0.10)
STEEL = (0.60, 0.60, 0.64)
WHEEL_R = 0.026
WHEEL_W = 0.029
PL_WHEEL_X = (-0.054, -0.018, 0.018, 0.054)


def build_padlock_body(b, shackle_up=0.0):
    """Brass combination padlock, front +Z, centred on the row of number wheels (which are separate)."""
    w, top, bot, back, front = 0.088, 0.062, -0.078, -0.03, 0.03
    win = 0.021
    # the body, built around a window the four wheels show through
    b.box(-w, win, back, w, top, front, BRASS_LOCK)                                  # top block
    b.box(-w, bot, back, w, -win, front, BRASS_LOCK)                                 # bottom block
    b.box(-w, -win, back, w, win, back + 0.006, BRASS_DARK)                          # back of the window
    b.box(-w, -win, back, -0.0715, win, front, BRASS_LOCK)                           # sides
    b.box(0.0715, -win, back, w, win, front, BRASS_LOCK)
    for x in (-0.036, 0.0, 0.036):                                                   # dividers between wheels
        b.box(x - 0.0035, -win, back, x + 0.0035, win, front - 0.001, BRASS_DARK)
    # rounded edges and an engraved border
    for y in (top, bot):
        b.push(M.translate(0, y, 0) @ M.rot_z(math.pi / 2))
        b.prism(0, -w, 0, 0.03, 0.03, 2 * w, 10, BRASS_LOCK)
        b.pop()
    b.box(-w + 0.008, top - 0.012, front, w - 0.008, top - 0.009, front + 0.0015, BRASS_DARK)
    b.box(-w + 0.008, win + 0.004, front, w - 0.008, win + 0.007, front + 0.0015, BRASS_DARK)
    b.box(-w + 0.008, -win - 0.007, front, w - 0.008, -win - 0.004, front + 0.0015, BRASS_DARK)
    for x in PL_WHEEL_X:                                                             # little pointers above each wheel
        b.push(M.translate(x, win + 0.012, front + 0.0012))
        b.tri((-0.004, 0.004, 0), (0.004, 0.004, 0), (0.0, -0.002, 0), BRASS_DARK)
        b.pop()
    # maker's plate and rivets on the bottom block
    b.box(-0.03, -0.062, front, 0.03, -0.042, front + 0.002, (0.48, 0.36, 0.15))
    for x in (-0.07, 0.07):
        for y in (-0.064, 0.048):
            b.sphere(x, y, front + 0.001, 0.004, BRASS_DARK, rings=2, segs=5)
    # shackle: a thick steel U
    y0 = top + 0.02 + shackle_up
    for x in (-0.052, 0.052):
        b.limb((x, top - 0.01 + (shackle_up if x < 0 else 0.0), 0), (x, y0 + 0.055, 0), 0.0115, 0.0115, STEEL, segs=8)
    for i in range(10):
        a0, a1 = math.pi * i / 10, math.pi * (i + 1) / 10
        b.limb((math.cos(a0) * 0.052, y0 + 0.055 + math.sin(a0) * 0.052, 0),
               (math.cos(a1) * 0.052, y0 + 0.055 + math.sin(a1) * 0.052, 0), 0.0115, 0.0115, STEEL, segs=8)


def build_dial_wheel(b):
    """One number wheel; turns about local X. Ten flat faces; face k points along rot_x(k*36 deg) @ +Z."""
    al = 2 * math.pi / 10
    ap = WHEEL_R * math.cos(al / 2)
    hh = WHEEL_R * math.sin(al / 2)
    hw = WHEEL_W / 2
    face = (0.13, 0.12, 0.11)
    for k in range(10):
        b.push(M.rot_x(k * al))
        b.quad((-hw, -hh, ap), (hw, -hh, ap), (hw, hh, ap), (-hw, hh, ap), face)
        b.pop()
    for x in (-hw, hw):                                                             # knurled rims
        b.push(M.translate(x, 0, 0) @ M.rot_z(math.pi / 2))
        b.prism(0, -0.002, 0, WHEEL_R + 0.0012, WHEEL_R + 0.0012, 0.004, 20, (0.42, 0.32, 0.13))
        b.pop()


def build_hasp_and_padlock(b, shackle_up=0.0):
    """The padlock hanging on its hasp on the door (origin at the wheel row, front -Z)."""
    b.push(M.rot_y(math.pi))
    build_padlock_body(b, shackle_up)
    for x in PL_WHEEL_X:
        b.push(M.translate(x, 0, 0))
        build_dial_wheel(b)
        b.pop()
    b.pop()
    # the hasp: a hinged iron strap over a staple
    b.box(-0.24, 0.13, -0.012, -0.02, 0.17, 0.03, IRON)
    b.box(0.02, 0.13, -0.012, 0.24, 0.17, 0.03, IRON)
    for x in (-0.2, -0.08, 0.08, 0.2):
        b.sphere(x, 0.15, -0.014, 0.008, IRON_DARK, rings=2, segs=5)
    b.push(M.translate(0, 0.15, -0.005) @ M.rot_y(math.pi / 2))
    b.ring(0, 0, 0, 0.02, 0.006, IRON_DARK, segs=10, tube=4)
    b.pop()


def build_key(b):
    """Old iron skeleton key. Origin at the collar; the shaft and bit run along +X (into the lock), the bow
    sits at -X (in your fingers)."""
    k_col, k_dark = (0.42, 0.36, 0.26), (0.24, 0.20, 0.15)
    b.push(M.rot_z(-math.pi / 2))                                                    # +Y -> +X
    b.lathe([(0.0055, 0.0), (0.0055, 0.13), (0.0, 0.132)], 8, k_col, cap_bot=False)      # shaft
    b.lathe([(0.0, -0.004), (0.010, -0.004), (0.011, 0.0), (0.010, 0.004), (0.007, 0.006)], 10, k_col)   # collar
    b.lathe([(0.009, -0.012), (0.009, -0.007)], 10, k_dark, cap_bot=False)
    b.lathe([(0.0065, -0.035), (0.0055, -0.012)], 8, k_col, cap_bot=False)              # neck
    b.pop()
    # the bit, with notched wards
    for y0, y1, x0, x1 in ((-0.006, -0.032, 0.098, 0.106), (-0.006, -0.022, 0.106, 0.114),
                           (-0.006, -0.032, 0.114, 0.122), (-0.026, -0.032, 0.106, 0.114)):
        b.box(x0, y1, -0.003, x1, y0, 0.003, k_col)
    # the bow: a ring with a quatrefoil inside
    b.push(M.translate(-0.06, 0, 0) @ M.rot_x(math.pi / 2))
    b.ring(0, 0, 0, 0.024, 0.0055, k_col, segs=18, tube=5)
    for i in range(4):
        a = i * math.pi / 2 + math.pi / 4
        b.ring(math.cos(a) * 0.009, 0, math.sin(a) * 0.009, 0.0075, 0.0025, k_dark, segs=10, tube=3)
    b.sphere(0, 0, 0, 0.004, k_col, rings=2, segs=5)
    b.pop()


def build_keyplate(b):
    """Blackened iron escutcheon with a shield outline, brass rivets and a deep keyhole. Front -Z, on the door face."""
    plate = (0.17, 0.165, 0.18)
    b.box(-0.055, -0.12, -0.01, 0.055, 0.04, 0.0, plate)
    b.push(M.translate(0, 0.04, -0.005) @ M.rot_x(math.pi / 2))
    b.prism(0, -0.005, 0, 0.055, 0.055, 0.01, 14, plate)
    b.pop()
    b.push(M.translate(0, -0.12, -0.005) @ M.rot_x(math.pi / 2) @ M.rot_y(math.pi / 4))
    b.prism(0, -0.005, 0, 0.039, 0.039, 0.01, 4, plate)
    b.pop()
    b.box(-0.06, -0.125, -0.006, 0.06, -0.115, 0.0, IRON_DARK)
    for (x, y) in ((-0.04, 0.06), (0.04, 0.06), (-0.04, -0.1), (0.04, -0.1), (0.0, 0.085), (0.0, -0.15)):
        b.sphere(x, y, -0.011, 0.0055, BRASS, rings=2, segs=6)
    # raised rim round the keyhole, and the hole itself (round top, slot below)
    b.push(M.translate(0, 0.0, -0.01) @ M.rot_x(math.pi / 2))
    b.ring(0, 0, 0, 0.016, 0.0035, IRON, segs=14, tube=4)
    b.prism(0, -0.002, 0, 0.0105, 0.0105, 0.0025, 12, (0.005, 0.004, 0.004))
    b.pop()
    b.box(-0.0055, -0.036, -0.0122, 0.0055, -0.004, -0.0098, (0.005, 0.004, 0.004))


def build_old_lock(b):
    """Rusted rim lock with a brass cylinder face. Front -Z."""
    b.box(-0.14, -0.12, -0.08, 0.14, 0.12, 0.0, RUST)
    b.box(-0.15, -0.13, -0.085, 0.15, -0.1, 0.0, (0.3, 0.17, 0.1))
    b.box(-0.15, 0.1, -0.085, 0.15, 0.13, 0.0, (0.3, 0.17, 0.1))
    for x in (-0.11, 0.11):
        for y in (-0.08, 0.08):
            b.sphere(x, y, -0.085, 0.012, (0.4, 0.38, 0.36), rings=2, segs=6, sy=0.6)
    b.push(M.translate(0, 0, -0.08) @ M.rot_x(math.pi / 2))
    b.prism(0, -0.012, 0, 0.042, 0.042, 0.012, 16, (0.30, 0.24, 0.16))
    b.prism(0, -0.016, 0, 0.032, 0.032, 0.004, 16, (0.55, 0.42, 0.18))
    b.pop()
    b.box(-0.004, -0.024, -0.0965, 0.004, 0.024, -0.095, (0.01, 0.01, 0.01))


# ---------- lockpicking close-up (all front +Z, the keyway axis is Z)
def build_lp_housing(b):
    """The old lock seen up close: a rusted iron face plate round a recessed brass cylinder."""
    rust, rust_d = (0.42, 0.26, 0.16), (0.30, 0.18, 0.11)
    b.box(-0.11, -0.11, -0.03, 0.11, 0.11, 0.0, rust)
    b.box(-0.105, -0.105, 0.0, 0.105, -0.085, 0.006, rust_d)
    b.box(-0.105, 0.085, 0.0, 0.105, 0.105, 0.006, rust_d)
    for x in (-0.085, 0.085):
        for y in (-0.085, 0.085):
            b.sphere(x, y, 0.004, 0.009, (0.36, 0.33, 0.30), rings=3, segs=7, sy=0.6)
    b.push(M.rot_x(math.pi / 2))
    b.lathe([(0.062, -0.006), (0.062, 0.004), (0.054, 0.009), (0.046, 0.009), (0.044, 0.004)], 28, (0.30, 0.25, 0.18))
    b.pop()
    # scratches round the keyway from years of keys
    rng = random.Random(4)
    for k in range(14):
        a = rng.uniform(0, 6.28)
        r = rng.uniform(0.05, 0.08)
        b.push(M.translate(math.cos(a) * r, math.sin(a) * r, 0.0005) @ M.rot_z(a + rng.uniform(-0.6, 0.6)))
        b.box(-0.012, -0.0006, 0.0, 0.012, 0.0006, 0.0004, (0.55, 0.42, 0.30))
        b.pop()


def build_lp_plug(b):
    """The brass plug that turns; the keyway is a dark slot through it."""
    b.push(M.rot_x(math.pi / 2))
    b.lathe([(0.0, -0.016), (0.043, -0.016), (0.043, 0.002), (0.041, 0.005), (0.0, 0.005)], 28, (0.60, 0.46, 0.20))
    b.pop()
    b.box(-0.0055, -0.024, -0.016, 0.0055, 0.024, 0.0056, (0.01, 0.008, 0.006))      # keyway
    b.box(-0.011, 0.006, -0.016, 0.0, 0.013, 0.0056, (0.01, 0.008, 0.006))
    b.box(0.0, -0.016, -0.016, 0.011, -0.009, 0.0056, (0.01, 0.008, 0.006))
    b.box(-0.0015, 0.032, 0.005, 0.0015, 0.04, 0.0062, (0.25, 0.18, 0.08))            # index mark


def build_lp_pick(b):
    """A hook pick: steel shaft from the keyway up and out to a cloth-wrapped grip (frame: tip at origin, +Y out)."""
    st = (0.70, 0.70, 0.74)
    b.limb((0.0, 0.004, -0.012), (0.0, 0.006, 0.0), 0.0016, 0.0016, st, segs=4)        # hook, inside
    b.limb((0.0, 0.006, 0.0), (0.0, 0.11, 0.035), 0.0018, 0.0022, st, segs=4)
    b.limb((0.0, 0.11, 0.035), (0.0, 0.2, 0.07), 0.0065, 0.0075, (0.30, 0.22, 0.14), segs=7)   # grip
    for k in range(6):
        y = 0.115 + k * 0.015
        b.ring(0, y, 0.037 + (y - 0.11) * 0.39, 0.0078, 0.0018, (0.20, 0.14, 0.09), segs=8, tube=3)


def build_lp_driver(b):
    """A thin flat screwdriver used as the tension tool (frame: blade tip at origin in the keyway, -Y out)."""
    st = (0.62, 0.62, 0.66)
    b.box(-0.004, -0.006, -0.01, 0.004, 0.0, 0.0, st)                                # blade in the slot
    b.limb((0.0, -0.004, 0.0), (0.0, -0.08, 0.03), 0.0028, 0.0028, st, segs=6)
    b.limb((0.0, -0.08, 0.03), (0.0, -0.17, 0.065), 0.012, 0.0135, (0.42, 0.10, 0.06), segs=8)  # handle
    b.limb((0.0, -0.17, 0.065), (0.0, -0.18, 0.069), 0.0135, 0.008, (0.30, 0.07, 0.04), segs=8)



# ================================================================== the monster
def build_monster(pose):
    """Returns vertex data for the monster in a given pose.

    pose: dict(walk=phase radians, stride=0..1, reach=0..1, jaw=0..1, twitch=float)
    Tall emaciated thing: hunched spine, elongated skull with no nose, too-long arms with
    claws, digitigrade legs, glowing pinprick eyes.
    """
    b = MeshBuilder(jitter=0.08, seed=7)
    ph = pose.get("walk", 0.0)
    st = pose.get("stride", 0.0)
    reach = pose.get("reach", 0.0)
    jaw = pose.get("jaw", 0.2)
    tw = pose.get("twitch", 0.0)

    skin = (0.30, 0.27, 0.25)
    skin_dark = (0.17, 0.14, 0.13)
    gum = (0.35, 0.06, 0.06)
    tooth = (0.8, 0.76, 0.62)

    bob = abs(math.sin(ph)) * 0.06 * st
    # ---- legs (digitigrade): hip -> knee (forward) -> ankle (back) -> toe
    for side, phase in ((-1, 0.0), (1, math.pi)):
        s = math.sin(ph + phase) * st
        hip = (side * 0.17, 1.2 + bob, 0.0)
        knee = (side * 0.2, 0.75 + bob * 0.5, -0.18 + s * 0.25)
        ankle = (side * 0.2, 0.25 + max(0.0, -s) * 0.12, 0.12 + s * 0.35)
        toe = (side * 0.2, 0.0 + max(0.0, -s) * 0.08, -0.12 + s * 0.4)
        b.limb(hip, knee, 0.09, 0.06, skin)
        b.limb(knee, ankle, 0.06, 0.04, skin_dark)
        b.limb(ankle, toe, 0.045, 0.02, skin_dark)
        for k in (-1, 0, 1):
            b.limb(toe, (toe[0] + k * 0.05, 0.0, toe[2] - 0.12), 0.015, 0.0, tooth, segs=3)

    # ---- pelvis + hunched spine (vertebrae bumps)
    b.cbox(0, 1.12 + bob, 0, 0.4, 0.2, 0.22, skin_dark)
    spine = []
    for i in range(7):
        t = i / 6.0
        y = 1.25 + t * 0.85 + bob
        z = -0.05 - math.sin(t * math.pi * 0.9) * 0.35 - t * 0.15
        spine.append((0, y, z))
    for i in range(6):
        a, c = spine[i], spine[i + 1]
        r = 0.16 + 0.06 * math.sin(i / 5 * math.pi)
        b.limb(a, c, r, r * 0.95, skin, segs=6)
        b.sphere(c[0], c[1] + 0.02, c[2] + r * 0.9, 0.05, skin_dark, rings=2, segs=4)
    # ribs visible through skin
    for i in range(2, 5):
        a = spine[i]
        for side in (-1, 1):
            b.limb((a[0] + side * 0.12, a[1], a[2] - 0.05), (side * 0.2, a[1] - 0.1, a[2] - 0.2), 0.02, 0.015, (0.5, 0.45, 0.38), segs=3)

    top = spine[-1]
    shoulders = [(side * 0.32, top[1] - 0.12, top[2] + 0.05) for side in (-1, 1)]
    b.limb(shoulders[0], shoulders[1], 0.08, 0.08, skin_dark)

    # ---- arms: very long, hanging, reach forward when attacking
    for idx, side in enumerate((-1, 1)):
        sh = shoulders[idx]
        sw = math.sin(ph + (math.pi if side > 0 else 0)) * 0.3 * st
        el = (sh[0] + side * 0.12, sh[1] - 0.55 + reach * 0.4, sh[2] - 0.1 - reach * 0.55 + sw * 0.4)
        wr = (sh[0] + side * 0.08, sh[1] - 1.05 + reach * 0.9, sh[2] - 0.2 - reach * 1.0 + sw * 0.6)
        b.limb(sh, el, 0.065, 0.05, skin)
        b.limb(el, wr, 0.05, 0.035, skin_dark)
        # long fingers / claws
        for k in range(4):
            spread = (k - 1.5) * 0.045
            f1 = (wr[0] + spread, wr[1] - 0.18 + reach * 0.1, wr[2] - 0.06 - reach * 0.15)
            f2 = (wr[0] + spread * 1.4, wr[1] - 0.38 + reach * 0.25, wr[2] - 0.04 - reach * 0.32)
            b.limb(wr, f1, 0.02, 0.016, skin_dark, segs=3)
            b.limb(f1, f2, 0.016, 0.0, tooth, segs=3)

    # ---- neck + head: long skull jutting forward, tilted with a twitch
    neck_top = (0, top[1] + 0.12, top[2] - 0.22)
    b.limb(top, neck_top, 0.09, 0.07, skin)
    b.push(M.translate(*neck_top) @ M.rot_z(0.25 * math.sin(tw * 13.0) * 0.4 + 0.18) @ M.rot_x(-0.5))
    b.sphere(0, 0.12, 0.02, 0.17, skin, rings=4, segs=7, sy=1.25)          # cranium
    b.box(-0.12, -0.02, -0.26, 0.12, 0.12, 0.0, skin)                       # face plate
    b.box(-0.10, 0.05, -0.27, -0.03, 0.10, -0.25, (0.02, 0.0, 0.0))         # eye sockets
    b.box(0.03, 0.05, -0.27, 0.10, 0.10, -0.25, (0.02, 0.0, 0.0))
    b.sphere(-0.065, 0.075, -0.27, 0.018, (1.0, 0.95, 0.6), emit=3.0, rings=2, segs=4)
    b.sphere(0.065, 0.075, -0.27, 0.018, (1.0, 0.95, 0.6), emit=3.0, rings=2, segs=4)
    # jaw hanging open, too wide, rows of teeth
    ja = 0.25 + jaw * 0.6
    b.push(M.translate(0, -0.02, -0.02) @ M.rot_x(-ja))
    b.box(-0.13, -0.06, -0.26, 0.13, 0.0, 0.0, skin_dark)
    b.box(-0.11, -0.005, -0.24, 0.11, 0.005, -0.02, gum)
    for k in range(7):
        x = -0.1 + k * 0.033
        b.limb((x, 0.0, -0.24), (x, 0.07, -0.25), 0.012, 0.0, tooth, segs=3)
    b.pop()
    b.box(-0.12, -0.03, -0.25, 0.12, -0.02, -0.03, gum)
    for k in range(7):
        x = -0.1 + k * 0.033
        b.limb((x, -0.02, -0.25), (x, -0.09, -0.255), 0.012, 0.0, tooth, segs=3)
    b.pop()
    return b.array()


# ================================================================== room doors
def build_room_door_leaf(b):
    """Heavy plank door, hinge at the local origin, leaf runs along +X (0.9 m), 2.05 m tall.
    -Z face: iron strap hinges, ring pull, barred spy-hole. +Z face: ledges and a diagonal brace."""
    w, h = 0.9, 2.05
    rng = random.Random(7)
    cols = (WOOD, WOOD_OLD, (0.37, 0.24, 0.14), WOOD_OLD, WOOD)
    nplank = 5
    b.box(0.01, 0.02, -0.012, w - 0.01, h - 0.01, 0.012, (0.08, 0.05, 0.03))        # dark gaps between planks
    for i in range(nplank):
        x0 = i * w / nplank
        bulge = rng.uniform(-0.004, 0.004)
        top = h - rng.uniform(0.0, 0.025)
        b.box(x0 + 0.004, 0.02, -0.03 + bulge, x0 + w / nplank - 0.004, top, 0.03 + bulge, cols[i])
    # spy-hole: a dark recess with three iron bars, at eye height
    b.box(0.33, 1.46, -0.031, 0.57, 1.64, 0.031, (0.015, 0.012, 0.01))
    b.box(0.31, 1.44, -0.038, 0.59, 1.46, -0.03, IRON)
    b.box(0.31, 1.64, -0.038, 0.59, 1.66, -0.03, IRON)
    b.box(0.31, 1.44, -0.038, 0.33, 1.66, -0.03, IRON)
    b.box(0.57, 1.44, -0.038, 0.59, 1.66, -0.03, IRON)
    for bx in (0.39, 0.45, 0.51):
        b.limb((bx, 1.46, -0.034), (bx, 1.64, -0.034), 0.008, 0.008, IRON_DARK, segs=5)
    # -Z face: long strap hinges with nail heads
    for hy in (0.32, 1.72):
        b.box(0.0, hy - 0.035, -0.042, 0.68, hy + 0.035, -0.03, IRON)
        b.box(0.6, hy - 0.05, -0.042, 0.7, hy + 0.05, -0.03, IRON)                      # spear-shaped end
        _nails(b, [(0.08 + k * 0.13, hy) for k in range(5)], -0.044, 0.008)
        b.prism(0.0, hy - 0.08, 0.0, 0.022, 0.022, 0.16, 6, IRON_DARK)                 # hinge knuckle
    # ring pull and keyhole plate on both faces
    for side in (-1, 1):
        z = side * 0.034
        b.cbox(w - 0.13, 0.98, z + side * 0.004, 0.09, 0.15, 0.008, IRON)
        b.cbox(w - 0.13, 0.94, z + side * 0.01, 0.012, 0.03, 0.004, (0.02, 0.02, 0.02))
        rc = (w - 0.13, 1.0, z + side * 0.025)
        for k in range(10):
            a0 = k / 10 * 2 * math.pi
            a1 = (k + 1) / 10 * 2 * math.pi
            b.limb((rc[0] + math.sin(a0) * 0.05, rc[1] - 0.05 + math.cos(a0) * 0.05 - 0.0, rc[2]),
                   (rc[0] + math.sin(a1) * 0.05, rc[1] - 0.05 + math.cos(a1) * 0.05 - 0.0, rc[2]),
                   0.007, 0.007, IRON_DARK, segs=4)
    # +Z face: ledges and a diagonal brace (the back of an old door)
    for y0 in (0.25, 1.75):
        b.box(0.03, y0, 0.03, w - 0.03, y0 + 0.12, 0.05, WOOD_DARK)
        _nails(b, [(0.1 + k * 0.175, y0 + 0.06) for k in range(5)], 0.052, 0.007)
    ln = math.hypot(w - 0.14, 1.75 - 0.37)
    ang = math.atan2(1.75 - 0.37, w - 0.14)
    b.push(M.translate(0.07, 0.37, 0.04) @ M.rot_z(ang))
    b.box(0, -0.05, -0.01, ln, 0.05, 0.01, WOOD_DARK)
    b.pop()


# ================================================================== the player
COAT = (0.18, 0.16, 0.15)
TROUSERS = (0.20, 0.18, 0.16)
BOOT = (0.10, 0.08, 0.07)
SKIN = (0.62, 0.47, 0.38)
SLEEVE = (0.22, 0.19, 0.17)


def build_player_legs(phase, stride, crouch):
    """Lower body seen when looking down. Origin under the hips, front -Z."""
    b = MeshBuilder(jitter=0.04, seed=11)
    hip_y = 0.55 if crouch else 0.95
    for side, ph in ((-1, 0.0), (1, math.pi)):
        s = math.sin(phase + ph) * stride
        lift = max(0.0, math.cos(phase + ph)) * 0.12 * stride
        hip = (side * 0.11, hip_y, 0.0)
        if crouch:
            knee = (side * 0.13, 0.5 + lift, -0.42 + s * 0.12)
            ankle = (side * 0.13, 0.1 + lift, -0.12 + s * 0.15)
        else:
            knee = (side * 0.12, 0.5 + lift, -0.06 + s * 0.22)
            ankle = (side * 0.12, 0.09 + lift, 0.06 + s * 0.38)
        b.limb(hip, knee, 0.085, 0.07, TROUSERS, segs=5)
        b.limb(knee, ankle, 0.07, 0.055, TROUSERS, segs=5)
        b.box(ankle[0] - 0.055, ankle[1] - 0.09, ankle[2] - 0.2, ankle[0] + 0.055, ankle[1] + 0.05, ankle[2] + 0.06, BOOT)
    b.box(-0.2, hip_y - 0.05, -0.11, 0.2, hip_y + 0.3, 0.11, COAT)          # hips / coat tail
    b.box(-0.21, hip_y + 0.08, -0.12, 0.21, hip_y + 0.13, 0.12, (0.12, 0.09, 0.06))   # belt
    b.cbox(0.0, hip_y + 0.08, -0.125, 0.06, 0.05, 0.01, BRASS)
    return b.array()


KNUCKLE = (0.64, 0.45, 0.37)
CUFF = (0.15, 0.12, 0.10)


def _finger(b, base, lengths, bends, radius, side_tilt=0.0):
    """A jointed finger: segments start at base pointing along -Z and bend down (-Y) by the given angles."""
    p = base
    a = 0.0
    r = radius
    for i, (ln, bend) in enumerate(zip(lengths, bends)):
        a += bend
        d = (math.sin(side_tilt) * math.cos(a), -math.sin(a), -math.cos(a) * math.cos(side_tilt))
        q = (p[0] + d[0] * ln, p[1] + d[1] * ln, p[2] + d[2] * ln)
        b.limb(p, q, r, r * 0.88, SKIN if i else KNUCKLE, segs=6)
        b.sphere(q[0], q[1], q[2], r * 0.86, SKIN, rings=3, segs=6)        # rounded joint / fingertip
        p, r = q, r * 0.88
    return p


def _hand(b, sx, curl=(0.55, 1.15, 0.95), index_curl=None, thumb=None, finger_r=0.0088):
    """Palm-down hand: back of the hand faces +Y, fingers point along -Z, thumb on the inside (-sx)."""
    # palm and back of the hand, a little tapered toward the knuckles
    ellipsoid(b, (0.0, 0.001, -0.024), (0.038, 0.017, 0.043), SKIN, 5, 10)            # rounded palm
    ellipsoid(b, (0.0, 0.002, -0.058), (0.034, 0.0135, 0.013), KNUCKLE, 4, 10)        # knuckle row
    for k in range(4):                                                                  # tendons on the back
        x = -0.0255 + k * 0.017
        b.limb((x * 0.6, 0.016, -0.005), (x, 0.013, -0.055), 0.0035, 0.003, SKIN, segs=4)
    b.sphere(-sx * 0.022, -0.016, -0.012, 0.018, SKIN, rings=3, segs=6, sy=0.7)    # ball of the thumb
    xs = (-0.0255, -0.0085, 0.0085, 0.0255)
    lens = ((0.030, 0.020, 0.017), (0.034, 0.023, 0.019), (0.032, 0.022, 0.018), (0.025, 0.017, 0.015))
    order = list(range(4)) if sx > 0 else list(range(3, -1, -1))     # index finger sits next to the thumb
    tips = []
    for rank, i in enumerate(order):
        x = xs[i] * (-1)
        # rank 0 = index (next to the thumb at -sx)
        xx = -sx * 0.0255 + sx * rank * 0.017
        bends = index_curl if (rank == 0 and index_curl is not None) else curl
        tips.append(_finger(b, (xx, 0.003, -0.062), lens[rank], bends, finger_r * (1.0 if rank < 3 else 0.86),
                            side_tilt=sx * (rank - 1.5) * 0.04))
    th = thumb or ((-sx * 0.05, -0.024, -0.04), (-sx * 0.044, -0.034, -0.07))
    b.limb((-sx * 0.03, -0.008, -0.008), th[0], 0.012, 0.0105, SKIN, segs=6)
    b.sphere(*th[0], 0.0105, SKIN, rings=3, segs=6)
    b.limb(th[0], th[1], 0.0105, 0.0088, SKIN, segs=6)
    b.sphere(*th[1], 0.0088, SKIN, rings=3, segs=6)
    return tips


def _sleeve(b, sx, wrist=(0.0, -0.01, 0.06), elbow=None):
    elbow = elbow or (sx * 0.07, -0.13, 0.44)
    b.limb(wrist, (wrist[0], wrist[1] + 0.004, wrist[2] - 0.05), 0.032, 0.035, SKIN, segs=7)       # wrist
    b.limb(elbow, (wrist[0] + sx * 0.004, wrist[1] - 0.004, wrist[2] + 0.02), 0.055, 0.046, SLEEVE, segs=8)
    b.limb((wrist[0] + sx * 0.004, wrist[1] - 0.004, wrist[2] + 0.035), (wrist[0], wrist[1], wrist[2] + 0.012),
           0.05, 0.049, CUFF, segs=8)                                                              # turned cuff


def build_arm(right=False, glove=False):
    """Forearm + hand gripping (a handle, a tool). Palm centre at the origin, forearm runs back toward the
    camera (+Z) and down. Low-poly but properly jointed: knuckles, three-segment fingers, a two-part thumb."""
    b = MeshBuilder(jitter=0.02, seed=12 + right)
    sx = 1 if right else -1
    _sleeve(b, sx)
    _hand(b, sx)
    return b.array()


def build_hand_point(right=True):
    """Index finger out, the others curled: the fingertip is the origin, the finger runs back along +Z."""
    b = MeshBuilder(jitter=0.02, seed=21)
    sx = 1 if right else -1
    # build the hand in the arm frame, then shift it so the index fingertip lands on the origin
    hb = MeshBuilder(jitter=0.0, seed=21)
    tips = _hand(hb, sx, curl=(0.9, 1.4, 1.0), index_curl=(0.05, 0.08, 0.06))
    tip = tips[0]
    b.push(M.translate(-tip[0], -tip[1], -tip[2]))
    _sleeve(b, sx, elbow=(sx * 0.09, -0.2, 0.26))
    _hand(b, sx, curl=(0.9, 1.4, 1.0), index_curl=(0.05, 0.08, 0.06))
    b.pop()
    return b.array()


def build_hand_pinch(right=True):
    """Thumb and index pinching: the pinch point is the origin, fingers point along -Z, wrist back along +Z."""
    b = MeshBuilder(jitter=0.02, seed=22)
    sx = 1 if right else -1
    hb = MeshBuilder(jitter=0.0, seed=22)
    tips = _hand(hb, sx, curl=(0.8, 1.3, 1.0), index_curl=(0.35, 0.55, 0.4),
                 thumb=((-sx * 0.04, -0.03, -0.045), (-sx * 0.022, -0.026, -0.08)))
    tip = tips[0]
    b.push(M.translate(-tip[0], -tip[1] + 0.006, -tip[2]))
    _sleeve(b, sx, elbow=(sx * 0.06, -0.19, 0.25))
    _hand(b, sx, curl=(0.8, 1.3, 1.0), index_curl=(0.35, 0.55, 0.4),
          thumb=((-sx * 0.04, -0.03, -0.045), (-sx * 0.022, -0.026, -0.08)))
    b.pop()
    return b.array()


TIN = (0.30, 0.29, 0.26)
LANTERN_RED = (0.36, 0.09, 0.06)


def build_lantern(lit):
    """Hurricane lantern; origin at the top of the wire bail you hold. Glass globe glows when lit."""
    b = MeshBuilder(jitter=0.01, seed=13)
    # wire bail with a little wooden grip
    for i in range(10):
        a0, a1 = math.pi * i / 10, math.pi * (i + 1) / 10
        b.limb((math.cos(a0) * 0.075, -0.1 + math.sin(a0) * 0.1, 0), (math.cos(a1) * 0.075, -0.1 + math.sin(a1) * 0.1, 0),
               0.0032, 0.0032, IRON, segs=4)
    b.limb((-0.022, -0.005, 0), (0.022, -0.005, 0), 0.0085, 0.0085, WOOD_DARK, segs=6)
    # top: chimney cap with vents, then the bell
    b.lathe([(0.0, -0.085), (0.018, -0.087), (0.022, -0.1), (0.04, -0.106), (0.058, -0.118), (0.066, -0.127),
             (0.06, -0.132), (0.034, -0.134)], 14, TIN)
    for k in range(8):
        a = k * math.pi / 4
        b.box(math.cos(a) * 0.045 - 0.006, -0.113, math.sin(a) * 0.045 - 0.006,
              math.cos(a) * 0.045 + 0.006, -0.109, math.sin(a) * 0.045 + 0.006, (0.05, 0.04, 0.03))
    # the side tubes that feed air down to the burner
    for sx in (-1, 1):
        b.limb((sx * 0.062, -0.13, 0), (sx * 0.074, -0.2, 0), 0.0065, 0.0065, TIN, segs=5)
        b.limb((sx * 0.074, -0.2, 0), (sx * 0.068, -0.29, 0), 0.0065, 0.0065, TIN, segs=5)
    # the glass globe: brightest round the flame when lit
    prof = [(0.03, -0.134), (0.042, -0.15), (0.052, -0.175), (0.055, -0.2), (0.052, -0.228), (0.044, -0.255),
            (0.036, -0.27)]
    if lit:
        warm = (1.0, 0.66, 0.30)
        glow = (0.6, 1.1, 1.9, 2.4, 1.9, 1.3)
        for (ra, ya), (rb, yb), g in zip(prof[:-1], prof[1:], glow):
            b.lathe([(ra, ya), (rb, yb)], 16, warm, emit=g, cap_bot=False)
        # the flame itself, seen through the glass as a brighter core
        b.lathe([(0.0, -0.245), (0.009, -0.24), (0.011, -0.226), (0.007, -0.21), (0.0, -0.195)], 8,
                (1.0, 0.85, 0.5), emit=4.0, cap_bot=False)
    else:
        b.lathe(prof, 16, (0.16, 0.18, 0.17), emit=MAT_GLASS, cap_bot=False)
        b.lathe([(0.0, -0.245), (0.008, -0.24), (0.006, -0.23)], 6, (0.08, 0.06, 0.05), cap_bot=False)   # charred wick
    # wire guard round the globe
    for k in range(4):
        a = k * math.pi / 2 + math.pi / 4
        c, s_ = math.cos(a), math.sin(a)
        for (ra, ya), (rb, yb) in zip(prof[:-1], prof[1:]):
            b.limb((c * (ra + 0.007), ya, s_ * (ra + 0.007)), (c * (rb + 0.007), yb, s_ * (rb + 0.007)), 0.0022, 0.0022,
                   IRON_DARK, segs=3)
    for y, r in ((-0.175, 0.059), (-0.228, 0.056)):
        b.ring(0, y, 0, r, 0.0022, IRON_DARK, segs=16, tube=3)
    # burner collar, wick knob, and the painted fuel tank
    b.lathe([(0.04, -0.27), (0.046, -0.272), (0.046, -0.286), (0.04, -0.288)], 14, BRASS, cap_bot=False)
    b.push(M.translate(0.045, -0.279, 0.0) @ M.rot_z(-math.pi / 2))
    b.prism(0, 0.0, 0, 0.003, 0.003, 0.012, 5, BRASS)
    b.prism(0, 0.012, 0, 0.009, 0.009, 0.004, 10, BRASS)
    b.pop()
    b.lathe([(0.045, -0.288), (0.066, -0.296), (0.074, -0.31), (0.072, -0.322), (0.062, -0.33), (0.0, -0.331)], 16,
            LANTERN_RED)
    b.prism(-0.04, -0.3, 0.05, 0.008, 0.008, 0.006, 6, TIN)                       # filler cap
    return b.array()


def build_mask():
    """The bone mask, faces -Z when worn. Origin at the bridge of the nose."""
    b = MeshBuilder(jitter=0.03, seed=14)
    ivory = (0.78, 0.74, 0.64)
    inner = (0.35, 0.30, 0.24)
    rx, ry = 0.095, 0.125
    segs = 14
    # dome-shaped face plate: concentric rings of quads, pushed back toward the edge
    rings = [0.0, 0.35, 0.65, 0.88, 1.0]

    def P(t, a):
        x, y = math.cos(a) * rx * t, math.sin(a) * ry * t - 0.01
        return (x, y, 0.045 * t * t)

    holes = [(-0.04, 0.012), (0.04, 0.012)]
    for ri in range(len(rings) - 1):
        for j in range(segs):
            a0, a1 = 2 * math.pi * j / segs, 2 * math.pi * (j + 1) / segs
            p = [P(rings[ri], a0), P(rings[ri], a1), P(rings[ri + 1], a1), P(rings[ri + 1], a0)]
            cx = sum(q[0] for q in p) / 4
            cy = sum(q[1] for q in p) / 4
            if any(math.hypot((cx - hx) / 1.25, cy - hy) < 0.022 for hx, hy in holes):
                continue                                                   # eye holes
            b.quad_facing(p[0], p[1], p[2], p[3], (0, 0, -1), ivory)
            b.quad_facing(tuple((q[0], q[1], q[2] + 0.006) for q in p[3::-1])[0],
                          tuple((q[0], q[1], q[2] + 0.006) for q in p[3::-1])[1],
                          tuple((q[0], q[1], q[2] + 0.006) for q in p[3::-1])[2],
                          tuple((q[0], q[1], q[2] + 0.006) for q in p[3::-1])[3], (0, 0, 1), inner)
    # brow ridge, nose, red ritual markings
    b.box(-0.075, 0.04, -0.012, 0.075, 0.052, 0.0, (0.66, 0.62, 0.52))
    b.limb((0, 0.03, -0.005), (0, -0.035, -0.022), 0.012, 0.008, ivory, segs=3)
    for sx in (-1, 1):
        b.box(sx * 0.045 - 0.004, -0.08, -0.004, sx * 0.045 + 0.004, -0.01, 0.0, (0.55, 0.05, 0.04), emit=0.2)
    b.box(-0.03, -0.075, -0.003, 0.03, -0.068, 0.0, (0.1, 0.05, 0.04))     # mouth slit
    return b.array()


# ================================================================== lamp oil, lighter, crucifix
def build_oil_flask(b):
    """Small glass flask of lamp oil with a cork; origin at its base."""
    amber = (0.75, 0.45, 0.12)
    b.prism(0, 0, 0, 0.045, 0.05, 0.08, 7, amber, emit=0.25)
    b.prism(0, 0.08, 0, 0.05, 0.02, 0.04, 7, amber, emit=0.2)
    b.prism(0, 0.12, 0, 0.014, 0.014, 0.03, 5, (0.55, 0.42, 0.25))
    b.prism(0, 0.03, 0, 0.051, 0.051, 0.03, 7, (0.55, 0.50, 0.40))       # paper label


def build_lighter(flame):
    """Brass flip-top lighter; origin at its base. Lid hinged at the back (+X side), open when lit."""
    brass, brass_d = (0.70, 0.55, 0.26), (0.46, 0.35, 0.15)
    chrome = (0.62, 0.62, 0.65)
    b = MeshBuilder(jitter=0.0, seed=21)
    w, d, hb, hl = 0.0185, 0.0095, 0.038, 0.017
    # case with rounded corners
    b.box(-w + 0.003, 0.0, -d, w - 0.003, hb, d, brass)
    for x in (-w + 0.003, w - 0.003):
        b.box(x - 0.003 if x < 0 else x, 0.002, -d + 0.002, x if x < 0 else x + 0.003, hb - 0.002, d - 0.002, brass)
    b.box(-w, hb - 0.0012, -d - 0.0004, w, hb, d + 0.0004, brass_d)                 # seam
    # chimney with holes, flint wheel and its cam
    b.box(-0.012, hb, -0.0068, 0.008, hb + 0.019, 0.0068, chrome)
    for r_ in range(2):
        for c_ in range(3):
            b.box(-0.0095 + c_ * 0.0055, hb + 0.005 + r_ * 0.0065, -0.0072, -0.0065 + c_ * 0.0055, hb + 0.0085 + r_ * 0.0065,
                  -0.0068, (0.03, 0.03, 0.03))
            b.box(-0.0095 + c_ * 0.0055, hb + 0.005 + r_ * 0.0065, 0.0068, -0.0065 + c_ * 0.0055, hb + 0.0085 + r_ * 0.0065,
                  0.0072, (0.03, 0.03, 0.03))
    b.push(M.translate(0.012, hb + 0.012, 0) @ M.rot_x(math.pi / 2))
    b.prism(0, -0.004, 0, 0.0058, 0.0058, 0.008, 12, (0.28, 0.28, 0.3))           # knurled wheel
    b.pop()
    b.box(0.009, hb, -0.0045, 0.016, hb + 0.006, 0.0045, chrome)
    b.box(-0.0013, hb + 0.013, -0.0016, 0.0013, hb + 0.019, 0.0016, (0.85, 0.82, 0.70))     # wick
    # the hinge and the lid
    b.push(M.translate(w, hb, 0) @ M.rot_x(math.pi / 2))
    b.prism(0, -d, 0, 0.0022, 0.0022, 2 * d, 6, brass_d)
    b.pop()
    lid_angle = 2.3 if flame else 0.0
    b.push(M.translate(w, hb, 0) @ M.rot_z(-lid_angle))
    b.box(-2 * w, 0.0, -d, 0.0, hl, d, brass)
    b.box(-2 * w + 0.0015, 0.0, -d + 0.0015, -0.0015, hl - 0.0015, d - 0.0015, brass_d) if flame else None
    b.pop()
    if flame:
        b.push(M.translate(0.0, hb + 0.019, 0.0))
        for layer, sc in ((0, 0.13), (1, 0.125), (2, 0.12)):
            b.push(M.scale(sc, sc * 1.25, sc))
            build_flame(b, layer)
            b.pop()
        b.lathe([(0.0, 0.0), (0.004, 0.003), (0.0, 0.009)], 6, (0.4, 0.6, 1.0), emit=2.5, cap_bot=False)   # blue base
        b.pop()
    return b.array()


def build_cross(b):
    """A small iron crucifix bound with a brass wire; origin at the foot, faces -Z."""
    iron = (0.30, 0.28, 0.27)
    gold = (0.80, 0.64, 0.30)
    b.box(-0.011, 0.0, -0.008, 0.011, 0.19, 0.008, iron)
    b.box(-0.055, 0.115, -0.008, 0.055, 0.137, 0.008, iron)
    b.box(-0.012, 0.115, -0.010, 0.012, 0.137, 0.010, gold, emit=0.35)
    for y in (0.03, 0.17):
        b.box(-0.013, y, -0.010, 0.013, y + 0.008, 0.010, gold, emit=0.25)
    b.prism(0, -0.03, 0, 0.006, 0.006, 0.03, 4, (0.25, 0.18, 0.1))          # short handle cord


# ================================================================== human monster designs
# Three variants, all human-shaped: deformed face hidden under cloth with ONE bulging eye poking
# through, and a torn-open chest showing the ribcage.
#   "prisoner" - The Shrouded Prisoner: gaunt, burlap sack tied over the head, dislocated jaw hanging
#                below it, rags, an iron shackle with a dragging chain.
#   "monk"     - The Hanged Monk: tall, in a tattered robe torn open at the chest, hood and veil, neck
#                broken so the head lolls sideways.
#   "butcher"  - The Butcher: heavy and broad, head wrapped in filthy bandages, lipless teeth bared,
#                leather apron, ribcage split down the side.
MONSTER_DESIGNS = ["prisoner", "monk", "butcher"]


def _monster_style(design):
    if design == "monk":
        return dict(skin=(0.42, 0.38, 0.35), skin_dark=(0.26, 0.22, 0.20), cloth=(0.13, 0.11, 0.10),
                    cloth2=(0.20, 0.17, 0.15), height=1.08, width=1.0, limb=1.0, tilt=0.95, hunch=0.12)
    if design == "butcher":
        return dict(skin=(0.46, 0.36, 0.32), skin_dark=(0.30, 0.22, 0.19), cloth=(0.62, 0.56, 0.44),
                    cloth2=(0.28, 0.18, 0.12), height=1.0, width=1.35, limb=1.45, tilt=0.12, hunch=0.22)
    return dict(skin=(0.44, 0.41, 0.37), skin_dark=(0.27, 0.24, 0.22), cloth=(0.50, 0.40, 0.26),
                cloth2=(0.30, 0.24, 0.18), height=1.03, width=0.95, limb=0.85, tilt=0.25, hunch=0.28)


def _ribcage(b, cy, cz, w, h, st):
    """Torn-open chest: dark wet cavity with curved ribs closing over it, a few snapped."""
    bone = (0.80, 0.75, 0.62)
    gore = (0.30, 0.04, 0.04)
    b.box(-w * 0.55, cy - h * 0.5, cz - 0.02, w * 0.55, cy + h * 0.5, cz + 0.06, gore, emit=0.08)
    b.sphere(0.03, cy - 0.02, cz + 0.0, 0.05, (0.40, 0.05, 0.05), emit=0.12, rings=3, segs=5)   # the heart
    n = 6
    for i in range(n):
        y = cy + h * 0.42 - i * h * 0.16
        span = w * (0.55 - 0.05 * abs(i - 2))
        for side in (-1, 1):
            a = (side * w * 0.62, y + 0.015, cz + 0.08)
            m_ = (side * span, y, cz - 0.05)
            broken = (i * 7 + (side > 0) * 3) % 5 == 0
            e = (side * span * (0.65 if broken else 0.22), y - 0.03, cz - 0.075 - (0.05 if broken else 0.0))
            b.limb(a, m_, 0.013, 0.012, bone, segs=4)
            b.limb(m_, e, 0.012, 0.008 if broken else 0.01, bone, segs=4)
    # torn skin flaps around the opening
    skin_edge = (0.55, 0.30, 0.28)
    for side in (-1, 1):
        for k in range(4):
            y0 = cy - h * 0.45 + k * h * 0.25
            x = side * w * 0.58
            b.tri((x, y0, cz - 0.03), (x, y0 + h * 0.22, cz - 0.03), (x - side * 0.05, y0 + h * 0.1, cz - 0.07), skin_edge)


def _the_eye(b, x, y, z):
    """One bloodshot eye bulging through a tear in the cloth."""
    b.prism(x, y, z + 0.004, 0.034, 0.034, 0.006, 8, (0.06, 0.03, 0.03), caps=True)       # ragged hole
    b.push(M.translate(0, 0, 0))
    b.sphere(x, y, z - 0.012, 0.027, (0.92, 0.86, 0.78), emit=0.35, rings=4, segs=7)
    b.sphere(x, y, z - 0.036, 0.012, (0.85, 0.15, 0.05), emit=2.6, rings=2, segs=5)          # glowing iris
    b.sphere(x, y, z - 0.044, 0.005, (0.02, 0.0, 0.0), rings=2, segs=4)
    for k in range(3):                                                                         # red veins
        a = k * 2.1
        b.limb((x + math.cos(a) * 0.012, y + math.sin(a) * 0.012, z - 0.033),
               (x + math.cos(a) * 0.024, y + math.sin(a) * 0.024, z - 0.02), 0.002, 0.001, (0.6, 0.05, 0.05), segs=3)
    b.pop()


def build_monster_human(pose, design="prisoner"):
    st_ = _monster_style(design)
    b = MeshBuilder(jitter=0.08, seed=17)
    ph = pose.get("walk", 0.0)
    st = pose.get("stride", 0.0)
    reach = pose.get("reach", 0.0)
    jaw = pose.get("jaw", 0.2)
    H, W, L = st_["height"], st_["width"], st_["limb"]
    skin, skin_dark, cloth, cloth2 = st_["skin"], st_["skin_dark"], st_["cloth"], st_["cloth2"]
    bob = abs(math.sin(ph)) * 0.05 * st
    lurch = math.sin(ph) * 0.06 * st                   # uneven, limping gait

    # ---- legs (human knees)
    hip_w = 0.10 * W
    for side, phase in ((-1, 0.0), (1, math.pi)):
        s = math.sin(ph + phase) * st
        lift = max(0.0, math.cos(ph + phase)) * 0.14 * st
        hip = (side * hip_w, 0.98 * H + bob, 0.0)
        knee = (side * hip_w * 1.05, 0.52 * H + bob * 0.5 + lift * 0.6, -0.08 - s * 0.2)
        ankle = (side * hip_w, 0.08 + lift, 0.04 + s * 0.32)
        b.limb(hip, knee, 0.07 * L, 0.055 * L, skin if design != "monk" else cloth, segs=5)
        b.limb(knee, ankle, 0.05 * L, 0.035 * L, skin_dark, segs=5)
        b.box(ankle[0] - 0.045, ankle[1] - 0.08, ankle[2] - 0.2, ankle[0] + 0.045, ankle[1] - 0.02, ankle[2] + 0.04,
              skin_dark)
        for k in range(4):                                        # long toes / nails
            x = ankle[0] - 0.03 + k * 0.02
            b.limb((x, ankle[1] - 0.06, ankle[2] - 0.19), (x, ankle[1] - 0.075, ankle[2] - 0.25), 0.008, 0.0,
                   (0.15, 0.12, 0.10), segs=3)

    # ---- torso, hunched forward
    hb = st_["hunch"]
    pelvis_y = 0.98 * H + bob
    chest_y = 1.32 * H + bob
    sh_y = 1.52 * H + bob
    cz = -0.05 - hb * 0.4
    shz = -0.08 - hb * 0.9
    b.box(-0.15 * W, pelvis_y - 0.08, -0.08, 0.15 * W, pelvis_y + 0.08, 0.08, skin_dark)
    b.limb((0, pelvis_y, 0.0), (0, chest_y - 0.12, cz + 0.06), 0.09 * W, 0.08 * W, skin, segs=6)  # gaunt belly
    # back and flanks around the open chest
    b.box(-0.19 * W, chest_y - 0.16, cz + 0.06, 0.19 * W, sh_y, cz + 0.13, skin)
    for side in (-1, 1):
        b.box(side * 0.19 * W - 0.025, chest_y - 0.16, cz - 0.04, side * 0.19 * W + 0.025, sh_y - 0.02, cz + 0.1,
              skin)
    _ribcage(b, chest_y, cz, 0.30 * W, 0.30, st)
    shoulders = [(side * 0.22 * W, sh_y, shz) for side in (-1, 1)]
    b.limb(shoulders[0], shoulders[1], 0.07 * W, 0.07 * W, skin)

    # ---- arms: hang low, reach out for you when close
    for idx, side in enumerate((-1, 1)):
        sh = shoulders[idx]
        sw = math.sin(ph + (math.pi if side > 0 else 0)) * 0.3 * st
        el = (sh[0] + side * 0.06, sh[1] - 0.36 + reach * 0.28, sh[2] - 0.05 - reach * 0.42 + sw * 0.25)
        wr = (sh[0] + side * 0.04, sh[1] - 0.72 + reach * 0.62, sh[2] - 0.08 - reach * 0.78 + sw * 0.4)
        b.limb(sh, el, 0.055 * L, 0.045 * L, skin)
        b.limb(el, wr, 0.045 * L, 0.035 * L, skin_dark)
        b.box(wr[0] - 0.035, wr[1] - 0.1, wr[2] - 0.03, wr[0] + 0.035, wr[1], wr[2] + 0.02, skin_dark)
        for k in range(4):
            sp = (k - 1.5) * 0.02
            f1 = (wr[0] + sp, wr[1] - 0.17 + reach * 0.05, wr[2] - 0.03 - reach * 0.08)
            f2 = (wr[0] + sp * 1.3, wr[1] - 0.26 + reach * 0.12, wr[2] - 0.02 - reach * 0.18)
            b.limb((wr[0] + sp, wr[1] - 0.09, wr[2]), f1, 0.011, 0.009, skin_dark, segs=3)
            b.limb(f1, f2, 0.009, 0.0, (0.12, 0.10, 0.08), segs=3)          # black nails
        if design == "prisoner" and side < 0:
            # iron shackle and a length of chain dragging behind
            b.prism(wr[0], wr[1] - 0.02, wr[2], 0.05, 0.05, 0.05, 7, IRON)
            px, py, pz = wr[0], wr[1] - 0.03, wr[2]
            for k in range(7):
                nx_, ny_, nz_ = px + 0.01, max(0.03, py - 0.12), pz + 0.07
                b.limb((px, py, pz), (nx_, ny_, nz_), 0.012, 0.012, (0.28, 0.27, 0.27), segs=4)
                px, py, pz = nx_, ny_, nz_
        if design == "butcher":
            b.limb((el[0], el[1] + 0.05, el[2]), (wr[0], wr[1] + 0.05, wr[2]), 0.05 * L, 0.04 * L, cloth, segs=5)

    # ---- clothing
    if design == "prisoner":
        b.box(-0.17 * W, pelvis_y - 0.22, -0.1, 0.17 * W, pelvis_y + 0.05, 0.1, cloth2)       # loincloth
        for k in range(6):                                                                   # rag strips
            x = -0.15 * W + k * 0.06 * W
            ln = 0.18 + (k * 37 % 5) * 0.05
            b.quad_facing((x, sh_y - 0.02, cz - 0.03), (x + 0.04, sh_y - 0.02, cz - 0.03),
                          (x + 0.035, sh_y - ln - 0.15, cz - 0.07), (x + 0.01, sh_y - ln - 0.15, cz - 0.07),
                          (0, 0, -1), cloth2) if abs(x) > 0.1 * W else None
    elif design == "monk":
        # long robe from the waist, swaying, ragged hem; open over the chest
        sway = math.sin(ph) * 0.05 * st
        segs = 10
        for i in range(segs):
            a0, a1 = 2 * math.pi * i / segs, 2 * math.pi * (i + 1) / segs
            r_top, r_bot = 0.2 * W, 0.34 * W
            y_top, y_bot = pelvis_y + 0.25, 0.06 + (i % 3) * 0.04
            p0 = (math.cos(a0) * r_top, y_top, math.sin(a0) * r_top * 0.8)
            p1 = (math.cos(a1) * r_top, y_top, math.sin(a1) * r_top * 0.8)
            p2 = (math.cos(a1) * r_bot + sway, y_bot, math.sin(a1) * r_bot * 0.8)
            p3 = (math.cos(a0) * r_bot + sway, y_bot, math.sin(a0) * r_bot * 0.8)
            col = cloth if i % 2 else cloth2
            b.quad(p0, p1, p2, p3, col)
            b.quad(p3, p2, p1, p0, col)
        for side in (-1, 1):                                                                 # robe over shoulders
            b.box(side * 0.24 * W - 0.06, chest_y - 0.18, cz - 0.02, side * 0.24 * W + 0.06, sh_y + 0.06, cz + 0.16,
                  cloth)
        b.box(-0.2 * W, pelvis_y + 0.18, -0.13, 0.2 * W, pelvis_y + 0.24, 0.13, (0.25, 0.18, 0.1))   # rope belt
    else:  # butcher's apron
        b.box(-0.2 * W, pelvis_y - 0.45, -0.15 - hb * 0.2, 0.2 * W, chest_y - 0.18, -0.12 - hb * 0.2, cloth2)
        b.box(-0.19 * W, pelvis_y - 0.3, -0.155 - hb * 0.2, 0.0, pelvis_y - 0.1, -0.15 - hb * 0.2, (0.35, 0.06, 0.05))

    # ---- neck and head under the cloth
    neck_top = (0, sh_y + 0.14, shz - 0.06)
    b.limb((0, sh_y - 0.02, shz + 0.02), neck_top, 0.055 * W, 0.045 * W, skin, segs=5)
    tw = pose.get("twitch", 0.0)
    tilt = st_["tilt"] + 0.08 * math.sin(tw * 9.0)
    b.push(M.translate(*neck_top) @ M.rot_z(tilt) @ M.rot_x(0.15))
    hy = 0.1
    if design == "prisoner":
        # burlap sack pulled over the head, tied at the neck; the jaw hangs out below it
        b.sphere(0, hy + 0.02, 0, 0.135, cloth, rings=4, segs=7, sy=1.15)
        b.prism(0, -0.03, 0, 0.07, 0.11, 0.06, 7, cloth2)                                     # gathered fabric
        b.prism(0, -0.035, 0, 0.065, 0.065, 0.025, 7, (0.35, 0.28, 0.15))                    # rope
        for k in range(5):                                                                   # stitches
            b.box(-0.06 + k * 0.03, hy + 0.11, -0.128, -0.05 + k * 0.03, hy + 0.115, -0.12, (0.15, 0.1, 0.05))
        _the_eye(b, -0.045, hy + 0.04, -0.13)
        ja = 0.3 + jaw * 0.7
        b.push(M.translate(0, -0.04, -0.05) @ M.rot_x(-ja))
        b.box(-0.06, -0.035, -0.12, 0.06, 0.0, 0.0, skin_dark)                               # dislocated jaw
        for k in range(6):
            x = -0.05 + k * 0.02
            b.limb((x, 0.0, -0.11), (x + 0.005, 0.03 + (k % 2) * 0.012, -0.115), 0.007, 0.0, (0.75, 0.70, 0.55), segs=3)
        b.pop()
    elif design == "monk":
        b.sphere(0, hy, 0, 0.115, skin_dark, rings=4, segs=7, sy=1.2)
        # hood
        b.sphere(0, hy + 0.03, 0.02, 0.16, cloth, rings=4, segs=8, sy=1.25)
        b.prism(0, hy + 0.12, 0.06, 0.08, 0.0, 0.14, 6, cloth)
        # ragged veil hanging in front of the face, stirring as it walks
        flap = math.sin(ph * 2) * 0.012 * st
        veil = (0.24, 0.21, 0.18)
        pts = [(-0.12, -0.17), (-0.08, -0.25), (-0.03, -0.19), (0.02, -0.28), (0.07, -0.2), (0.11, -0.24)]
        top_l, top_r = (-0.115, hy + 0.11, -0.15), (0.115, hy + 0.11, -0.15)
        for i in range(len(pts) - 1):
            (xa, ya), (xb, yb) = pts[i], pts[i + 1]
            ta = (-0.115 + 0.23 * i / 5, hy + 0.11, -0.15)
            tb = (-0.115 + 0.23 * (i + 1) / 5, hy + 0.11, -0.15)
            ba = (xa + flap, hy + ya, -0.13)
            bb = (xb + flap, hy + yb, -0.13)
            b.quad_facing(ta, tb, bb, ba, (0, 0, -1), veil if i % 2 else (0.20, 0.18, 0.15))
            b.quad_facing(ba, bb, tb, ta, (0, 0, 1), (0.12, 0.10, 0.09))
        _the_eye(b, 0.04, hy + 0.03, -0.16)
    else:  # butcher: bandage-wrapped skull, lipless grin bared beneath
        b.sphere(0, hy, 0, 0.13, skin, rings=4, segs=7, sy=1.1)
        for k in range(6):
            yy = hy - 0.06 + k * 0.035
            ang = 0.15 * ((k % 3) - 1)
            b.push(M.translate(0, yy, 0) @ M.rot_z(ang))
            b.prism(0, -0.012, 0, 0.138 - abs(k - 3) * 0.01, 0.138 - abs(k - 3) * 0.01, 0.024, 9,
                    cloth if k % 2 else (0.52, 0.46, 0.36), caps=False)
            b.pop()
        _the_eye(b, 0.05, hy + 0.035, -0.135)
        # no lips: gums and two rows of teeth across the lower face
        b.box(-0.07, hy - 0.115, -0.13, 0.07, hy - 0.07, -0.1, (0.45, 0.08, 0.08))
        ja = 0.1 + jaw * 0.35
        for k in range(8):
            x = -0.06 + k * 0.017
            b.limb((x, hy - 0.08, -0.13), (x, hy - 0.1, -0.135), 0.008, 0.002, (0.78, 0.72, 0.58), segs=3)
            b.limb((x, hy - 0.115 - ja * 0.05, -0.13), (x, hy - 0.095 - ja * 0.05, -0.135), 0.008, 0.002,
                   (0.70, 0.64, 0.50), segs=3)
    b.pop()
    return b.array()


# ================================================================== the hooded designs (round two)
# All three share: a cloth pulled tight over the whole head and gathered in folds at the neck (the
# face pressing through it), soaked in blood, ONE eye bulging through a tear, a crown of thorns, a
# mangled body with an open ribcage, and a heavy DRAGGING walk - one ruined leg scrapes along the
# floor while the body lurches over it.
#   "penitent" - The Penitent: red hood, crown of thorn branches, whip-lashed bare torso, ribs cracked
#                open, broken left leg with the shin bone through the skin, right arm torn out of its
#                socket hanging to the knee.
#   "saint"    - The Weeping Saint: bloody white shroud over the head draped down to the waist, a crown
#                of barbed wire, starved and half-flayed, wrists bound together in front, shuffles on
#                both dragging feet.
#   "martyr"   - The Martyr: big and heavy, black-red hood with iron spikes driven through it into the
#                skull, crown of thorns, chains wound around the chest, stakes through the body, and
#                a heavy chain with a meat hook dragging along the floor behind it.
HOODED_DESIGNS = ["penitent", "saint", "martyr"]

_BLOOD = (0.32, 0.015, 0.015)
_BLOOD_WET = (0.48, 0.02, 0.02)
_BONE = (0.82, 0.77, 0.64)


def _drip(b, x, y, z, length, nz=-1, w=0.008):
    """A thin run of blood down a surface facing nz."""
    b.box(x - w / 2, y - length, z + nz * 0.004, x + w / 2, y, z + nz * 0.009, _BLOOD)
    b.sphere(x, y - length, z + nz * 0.006, w * 0.9, _BLOOD_WET, rings=2, segs=4)


def _thorn_crown(b, y, r, rng, wire=False, spikes=26):
    """Two or three twisted strands around the head with thorns sticking out at angles."""
    col = (0.34, 0.33, 0.34) if wire else (0.24, 0.15, 0.08)
    strands = 2 if wire else 3
    n = 22
    for k in range(strands):
        pts = []
        for i in range(n + 1):
            a = 2 * math.pi * i / n
            rr = r + 0.012 * math.sin(3 * a + k * 2.1)
            pts.append((math.cos(a) * rr, y + 0.012 * math.sin(4 * a + k * 1.7), math.sin(a) * rr))
        for p0, p1 in zip(pts, pts[1:]):
            b.limb(p0, p1, 0.007 if wire else 0.011, 0.007 if wire else 0.011, col, segs=3)
    for i in range(spikes):
        a = 2 * math.pi * i / spikes + rng.uniform(-0.1, 0.1)
        base = (math.cos(a) * r, y + rng.uniform(-0.015, 0.015), math.sin(a) * r)
        out = rng.uniform(0.6, 1.0)
        up = rng.uniform(-0.3, 0.9)
        ln = rng.uniform(0.035, 0.07) if not wire else rng.uniform(0.02, 0.035)
        tip = (base[0] + math.cos(a) * ln * out, base[1] + ln * up, base[2] + math.sin(a) * ln * out)
        b.limb(base, tip, 0.007 if not wire else 0.004, 0.0, col if not wire else (0.5, 0.5, 0.52), segs=3)
        if rng.random() < 0.35:                        # thorns that went in leave a trickle of blood
            b.box(base[0] * 0.95 - 0.004, y - rng.uniform(0.05, 0.11), base[2] * 0.95 - 0.004,
                  base[0] * 0.95 + 0.004, y - 0.01, base[2] * 0.95 + 0.004, _BLOOD)


def _hood(b, hy, cloth, cloth_dark, rng, eye_side=1, long_shroud=False, spikes=False):
    """Head under a tight cloth: skull, brow, nose and gaping mouth pressing through, gathered neck."""
    # skull + face shapes under the fabric
    b.sphere(0, hy + 0.02, 0.01, 0.125, cloth, rings=5, segs=9, sy=1.18)
    b.sphere(0, hy + 0.055, -0.085, 0.07, cloth, rings=3, segs=6, sy=0.55)            # brow ridge
    b.sphere(0.005, hy - 0.005, -0.118, 0.022, cloth, rings=3, segs=5, sy=1.3)         # nose
    b.sphere(-0.03, hy - 0.06, -0.1, 0.045, cloth, rings=3, segs=6, sy=0.8)           # swollen cheek
    b.sphere(0.0, hy - 0.08, -0.105, 0.032, (0.10, 0.0, 0.0), rings=3, segs=6, sy=1.2)  # mouth agape
    # blood soaking through in blotches, darkest around the mouth and the eye
    for k in range(10):
        a = rng.uniform(0, 2 * math.pi)
        e = rng.uniform(-0.6, 0.9)
        x, y, z = math.cos(a) * math.cos(e) * 0.125, hy + 0.02 + math.sin(e) * 0.14, math.sin(a) * math.cos(e) * 0.125
        b.sphere(x * 1.02, y, z * 1.02 + 0.01, rng.uniform(0.025, 0.05), cloth_dark, rings=3, segs=5)
    b.sphere(0.0, hy - 0.08, -0.1, 0.05, cloth_dark, rings=3, segs=5, sy=0.9)
    # fabric gathered and twisted around the neck in heavy folds
    for k in range(4):
        y0 = hy - 0.11 - k * 0.035
        rr = 0.085 + k * 0.022
        b.push(M.translate(0, y0, 0.01) @ M.rot_y(k * 0.7) @ M.rot_z(0.12 * (k % 2 - 0.5)))
        b.prism(0, 0, 0, rr, rr + 0.012, 0.038, 9, cloth if k % 2 else cloth_dark)
        b.pop()
    if long_shroud:
        # the cloth hangs on down over the shoulders, ragged and blood-soaked at the hem
        for i in range(12):
            a0, a1 = 2 * math.pi * i / 12, 2 * math.pi * (i + 1) / 12
            top_r, bot_r = 0.15, 0.3
            hem = hy - 0.62 - (0.08 if i % 2 else 0.0) - (0.05 if i % 3 == 0 else 0.0)
            p0 = (math.cos(a0) * top_r, hy - 0.2, math.sin(a0) * top_r)
            p1 = (math.cos(a1) * top_r, hy - 0.2, math.sin(a1) * top_r)
            p2 = (math.cos(a1) * bot_r, hem, math.sin(a1) * bot_r)
            p3 = (math.cos(a0) * bot_r, hem, math.sin(a0) * bot_r)
            col = cloth if (i * 7) % 5 not in (0, 3) else (cloth_dark if i % 2 else (0.55, 0.30, 0.26))
            if -0.6 < math.sin((a0 + a1) / 2) < 0.6 or math.cos((a0 + a1) / 2) > -2:
                b.quad(p0, p1, p2, p3, col)
                b.quad(p3, p2, p1, p0, (0.2, 0.05, 0.05))
    # the eye, bulging through a torn hole, weeping blood
    ex, ey, ez = 0.045 * eye_side, hy + 0.03, -0.112
    b.sphere(ex, ey, ez + 0.006, 0.036, (0.08, 0.0, 0.0), rings=3, segs=7)               # torn, bloody rim
    b.sphere(ex, ey, ez - 0.012, 0.028, (0.90, 0.80, 0.72), emit=0.3, rings=4, segs=8)
    b.sphere(ex, ey + 0.002, ez - 0.037, 0.013, (0.9, 0.18, 0.05), emit=2.8, rings=2, segs=6)
    b.sphere(ex, ey + 0.002, ez - 0.046, 0.0055, (0.0, 0.0, 0.0), rings=2, segs=4)
    for k in range(4):
        a = k * 1.6 + 0.3
        b.limb((ex + math.cos(a) * 0.013, ey + math.sin(a) * 0.013, ez - 0.034),
               (ex + math.cos(a) * 0.026, ey + math.sin(a) * 0.026, ez - 0.02), 0.0025, 0.001, (0.7, 0.05, 0.05), segs=3)
    _drip(b, ex + 0.004, ey - 0.03, ez + 0.004, 0.11, w=0.01)
    _drip(b, ex - 0.012, ey - 0.03, ez + 0.008, 0.07, w=0.007)
    if spikes:
        # iron spikes driven through the hood into the skull
        for (sx, sy, sz, dx, dy, dz) in ((0.06, 0.12, 0.05, 0.5, 0.6, 0.3), (-0.08, 0.08, 0.02, -0.7, 0.4, 0.1),
                                         (0.02, 0.15, 0.06, 0.1, 0.9, 0.4), (-0.03, 0.05, 0.1, -0.2, 0.2, 0.9)):
            base = (sx, hy + sy, sz)
            tip = (sx + dx * 0.14, hy + sy + dy * 0.14, sz + dz * 0.14)
            b.limb(base, tip, 0.012, 0.009, (0.30, 0.28, 0.27), segs=4)
            b.box(tip[0] - 0.018, tip[1] - 0.006, tip[2] - 0.018, tip[0] + 0.018, tip[1] + 0.006, tip[2] + 0.018,
                  (0.26, 0.24, 0.23))
            _drip(b, sx, hy + sy - 0.01, sz, 0.08)


def build_monster_hooded(pose, design="penitent"):
    import random as _r
    rng = _r.Random(31)
    b = MeshBuilder(jitter=0.07, seed=23)
    ph = pose.get("walk", 0.0)
    st = pose.get("stride", 0.0)
    reach = pose.get("reach", 0.0)
    jaw = pose.get("jaw", 0.2)

    if design == "saint":
        skin, skin_dark = (0.58, 0.50, 0.46), (0.40, 0.32, 0.30)
        cloth, cloth_dark = (0.66, 0.60, 0.52), (0.42, 0.04, 0.03)
        W, H = 0.9, 1.0
    elif design == "martyr":
        skin, skin_dark = (0.44, 0.36, 0.33), (0.30, 0.22, 0.20)
        cloth, cloth_dark = (0.30, 0.02, 0.02), (0.14, 0.0, 0.0)
        W, H = 1.3, 1.04
    else:
        skin, skin_dark = (0.62, 0.48, 0.42), (0.42, 0.30, 0.27)
        cloth, cloth_dark = (0.62, 0.04, 0.04), (0.30, 0.01, 0.01)
        W, H = 1.0, 1.03
    muscle = (0.45, 0.08, 0.07)

    # ---- the drag: the good (right) leg steps; the ruined (left) leg is hauled along behind
    s = math.sin(ph) * st
    heave = -abs(math.sin(ph)) * 0.06 * st                 # the whole body drops onto the good leg
    sway = math.sin(ph) * 0.06 * st                          # and lurches sideways over it
    roll = math.sin(ph) * 0.10 * st + 0.08                   # always listing toward the bad side
    pelvis_y = 0.96 * H + heave
    # good leg
    lift = max(0.0, math.cos(ph)) * 0.16 * st
    hip = (0.11 * W, pelvis_y, 0.0)
    knee = (0.12 * W, 0.5 * H + lift * 0.6, -0.08 - s * 0.24)
    ankle = (0.12 * W, 0.08 + lift, 0.03 + s * 0.34)
    b.limb(hip, knee, 0.075 * W, 0.058 * W, skin, segs=6)
    b.limb(knee, ankle, 0.055 * W, 0.04 * W, skin_dark, segs=6)
    b.box(ankle[0] - 0.045, 0.0 + lift * 0.4, ankle[2] - 0.2, ankle[0] + 0.045, 0.07 + lift * 0.4, ankle[2] + 0.04,
          skin_dark)
    # ruined leg: knee caved inward, foot twisted over and dragged on its toes
    drag_z = 0.22 - s * 0.12
    if design == "saint":
        hip_l = (-0.11 * W, pelvis_y, 0.0)
        knee_l = (-0.1 * W, 0.5 * H + lift * 0.3, -0.06 + s * 0.2)
        ankle_l = (-0.12 * W, 0.08 + lift * 0.3, 0.03 - s * 0.3)
    else:
        hip_l = (-0.11 * W, pelvis_y, 0.0)
        knee_l = (-0.05 * W, 0.48 * H, 0.02 + drag_z * 0.3)
        ankle_l = (-0.13 * W, 0.12, drag_z)
    b.limb(hip_l, knee_l, 0.075 * W, 0.058 * W, skin, segs=6)
    b.limb(knee_l, ankle_l, 0.055 * W, 0.04 * W, skin_dark, segs=6)
    b.push(M.translate(*ankle_l) @ M.rot_x(-1.1 if design != "saint" else 0.0) @ M.rot_z(0.5 if design != "saint" else 0))
    b.box(-0.045, -0.07, -0.18, 0.045, 0.0, 0.04, skin_dark)                    # foot, rolled onto its top
    b.pop()
    if design != "saint":
        mid = tuple((knee_l[i] + ankle_l[i]) / 2 for i in range(3))
        b.limb(mid, (mid[0] - 0.05, mid[1] + 0.06, mid[2] - 0.08), 0.02, 0.008, _BONE, segs=4)   # shin bone
        b.sphere(mid[0] - 0.02, mid[1] + 0.02, mid[2] - 0.035, 0.03, _BLOOD_WET, rings=2, segs=5)
        _drip(b, mid[0] - 0.02, mid[1], mid[2] - 0.05, 0.25)
    # toes scraping along the floor
    for k in range(4):
        x = ankle_l[0] - 0.03 + k * 0.02
        b.limb((x, 0.03, ankle_l[2] + 0.06), (x, 0.0, ankle_l[2] + 0.14), 0.009, 0.004, (0.25, 0.18, 0.16), segs=3)

    # ---- upper body: hunched, twisted and listing, swaying with every drag
    b.push(M.translate(sway, pelvis_y, 0) @ M.rot_z(roll) @ M.rot_y(0.12) @ M.rot_x(-0.12))
    b.box(-0.15 * W, -0.08, -0.08, 0.15 * W, 0.08, 0.08, skin_dark)                          # hips
    if design == "saint":
        b.box(-0.16 * W, -0.25, -0.09, 0.16 * W, 0.02, 0.09, (0.45, 0.40, 0.33))          # bloody loincloth
        b.box(-0.10 * W, -0.22, -0.095, 0.02, -0.05, -0.09, _BLOOD)
    else:
        b.box(-0.16 * W, -0.22, -0.09, 0.16 * W, 0.03, 0.09, (0.20, 0.16, 0.12))
    belly_top = 0.32
    b.limb((0, 0.04, 0.0), (0, belly_top, -0.03), 0.10 * W, 0.115 * W, skin, segs=7)       # belly
    for k in range(3):                                                                    # wasted abdominals
        y = 0.08 + k * 0.07
        b.box(-0.055 * W, y, -0.11 * W, -0.005, y + 0.055, -0.095 * W, skin_dark)
        b.box(0.005, y, -0.11 * W, 0.055 * W, y + 0.055, -0.095 * W, skin_dark)
    cy, cz, ch, cw = 0.47, -0.04, 0.3, 0.3 * W
    sh_y = 0.66
    # back, flanks, collarbones, shoulder blades
    b.box(-0.19 * W, cy - 0.16, cz + 0.07, 0.19 * W, sh_y, cz + 0.14, skin)
    for side in (-1, 1):
        b.box(side * 0.19 * W - 0.03, cy - 0.16, cz - 0.04, side * 0.19 * W + 0.03, sh_y - 0.02, cz + 0.1, skin)
        b.limb((side * 0.03, sh_y - 0.02, cz - 0.09), (side * 0.2 * W, sh_y + 0.01, cz - 0.04), 0.014, 0.012, _BONE, segs=4)
        b.box(side * 0.14 * W - 0.06, cy + 0.02, cz + 0.135, side * 0.14 * W + 0.06, sh_y - 0.04, cz + 0.16, skin_dark)
    _ribcage(b, cy, cz, cw, ch, st)
    # whip lashes / wounds across chest, belly and back
    for k in range(7):
        y = cy - 0.2 + k * 0.06 + rng.uniform(-0.02, 0.02)
        a = rng.uniform(-0.5, 0.5)
        zf = cz + 0.145 if k % 2 else -0.115 * W
        b.push(M.translate(rng.uniform(-0.06, 0.06), y, zf) @ M.rot_z(a))
        b.box(-0.12 * W, -0.006, -0.004, 0.12 * W, 0.006, 0.004, _BLOOD)
        b.pop()
    if design == "saint":
        # the right side flayed: raw striated muscle showing
        for k in range(6):
            y = cy - 0.15 + k * 0.05
            b.box(0.17 * W, y, cz - 0.03, 0.225 * W, y + 0.035, cz + 0.1, muscle if k % 2 else (0.6, 0.12, 0.1))
    if design == "martyr":
        # chains wound around the chest and stakes driven through
        for k, y in enumerate((cy - 0.12, cy + 0.1)):
            for i in range(14):
                a0, a1 = 2 * math.pi * i / 14, 2 * math.pi * (i + 1) / 14
                rr = 0.22 * W
                b.limb((math.cos(a0) * rr, y + 0.02 * math.sin(a0 * 2 + k), math.sin(a0) * rr * 0.75 + cz + 0.03),
                       (math.cos(a1) * rr, y + 0.02 * math.sin(a1 * 2 + k), math.sin(a1) * rr * 0.75 + cz + 0.03),
                       0.014, 0.014, (0.3, 0.29, 0.29), segs=4)
        b.limb((0.18 * W, sh_y - 0.05, cz - 0.25), (0.12 * W, cy - 0.1, cz + 0.35), 0.022, 0.012, (0.32, 0.22, 0.12), segs=5)
        b.limb((-0.1 * W, cy - 0.2, cz - 0.3), (-0.05 * W, cy - 0.12, cz + 0.32), 0.02, 0.01, (0.28, 0.27, 0.27), segs=5)
        # the drag chain: from the waist to a heavy hook trailing along the floor behind
        px, py, pz = -0.12 * W, -0.05, 0.08
        links = 12
        for i in range(links):
            t = (i + 1) / links
            nx_ = -0.12 * W + math.sin(ph * 0.5 + i) * 0.02
            ny_ = max(-pelvis_y + 0.03, -0.05 - t * (pelvis_y + 0.1))
            nz_ = 0.08 + t * 1.3
            b.limb((px, py, pz), (nx_, ny_, nz_), 0.015, 0.015, (0.27, 0.26, 0.26), segs=4)
            px, py, pz = nx_, ny_, nz_
        b.limb((px, py + 0.02, pz), (px, py + 0.18, pz + 0.12), 0.02, 0.016, (0.33, 0.3, 0.3), segs=5)
        b.limb((px, py + 0.18, pz + 0.12), (px, py + 0.12, pz + 0.24), 0.016, 0.004, (0.38, 0.36, 0.35), segs=4)
    # back of the neck and the hump of the spine
    for k in range(4):
        b.sphere(0, sh_y - 0.05 - k * 0.07, cz + 0.155, 0.022, skin_dark, rings=2, segs=4)

    # ---- arms
    shoulders = {1: (0.23 * W, sh_y - 0.07, cz + 0.02), -1: (-0.23 * W, sh_y, cz + 0.02)}  # right shoulder dropped
    for side in (-1, 1):
        sh = shoulders[side]
        sw = math.sin(ph + (math.pi if side > 0 else 0)) * 0.25 * st
        if design == "saint":
            # wrists bound together in front; the lunge throws both bound hands at you
            wr = (0.0, 0.05 + reach * 0.45, -0.22 - reach * 0.55)
            el = (side * 0.2 * W, 0.28 + reach * 0.25, -0.08 - reach * 0.25)
        elif side > 0 and design == "penitent":
            # torn from its socket: hangs long and limp, swinging behind the body's lurch
            el = (sh[0] + 0.03, sh[1] - 0.42 + reach * 0.15, sh[2] + 0.04 - reach * 0.2 + sw * 0.3)
            wr = (sh[0] + 0.02, sh[1] - 0.86 + reach * 0.35, sh[2] + 0.02 - reach * 0.45 + sw * 0.5)
            b.sphere(sh[0], sh[1] - 0.02, sh[2], 0.05, _BLOOD_WET, rings=2, segs=5)
            b.limb((sh[0], sh[1] - 0.02, sh[2]), (sh[0] + 0.01, sh[1] - 0.09, sh[2]), 0.03, 0.03, muscle, segs=4)
        else:
            el = (sh[0] + side * 0.05, sh[1] - 0.36 + reach * 0.3, sh[2] - 0.06 - reach * 0.42 + sw * 0.25)
            wr = (sh[0] + side * 0.03, sh[1] - 0.7 + reach * 0.62, sh[2] - 0.08 - reach * 0.8 + sw * 0.4)
        thick = 1.35 if design == "martyr" else (0.8 if design == "saint" else 1.0)
        b.limb(sh, el, 0.055 * thick, 0.045 * thick, skin, segs=6)
        b.limb(el, wr, 0.045 * thick, 0.034 * thick, skin_dark, segs=6)
        b.sphere(el[0], el[1], el[2], 0.04 * thick, skin_dark, rings=2, segs=5)
        _drip(b, el[0], el[1] - 0.02, el[2], 0.12)
        # hand with long, broken fingers
        b.box(wr[0] - 0.035, wr[1] - 0.1, wr[2] - 0.03, wr[0] + 0.035, wr[1], wr[2] + 0.02, skin_dark)
        for k in range(4):
            sp = (k - 1.5) * 0.02
            bend = 0.04 if (k + (side > 0)) % 3 == 0 else 0.0          # some fingers snapped sideways
            f1 = (wr[0] + sp, wr[1] - 0.17 + reach * 0.05, wr[2] - 0.03 - reach * 0.08)
            f2 = (wr[0] + sp * 1.3 + bend, wr[1] - 0.27 + reach * 0.12, wr[2] - 0.02 - reach * 0.18)
            b.limb((wr[0] + sp, wr[1] - 0.09, wr[2]), f1, 0.011, 0.009, skin_dark, segs=3)
            b.limb(f1, f2, 0.009, 0.0, (0.1, 0.06, 0.05), segs=3)
        if design == "saint":
            b.prism(wr[0], wr[1] - 0.04, wr[2], 0.05, 0.05, 0.06, 7, (0.45, 0.36, 0.22))     # rope
    if design == "saint":
        b.limb((-0.03, 0.03 + reach * 0.45, -0.22 - reach * 0.55), (0.03, 0.03 + reach * 0.45, -0.22 - reach * 0.55),
               0.02, 0.02, (0.45, 0.36, 0.22), segs=4)

    # ---- neck and the hooded head, lolling to one side
    neck_top = (0.0, sh_y + 0.16, cz - 0.08)
    b.limb((0, sh_y - 0.02, cz + 0.02), neck_top, 0.055 * W, 0.048 * W, skin, segs=6)
    tilt = 0.35 + math.sin(ph) * 0.06 * st
    b.push(M.translate(*neck_top) @ M.rot_z(-tilt) @ M.rot_x(0.25 + jaw * 0.1))
    hy = 0.12
    _hood(b, hy, cloth, cloth_dark, rng, eye_side=1 if design != "saint" else -1,
          long_shroud=(design == "saint"), spikes=(design == "martyr"))
    _thorn_crown(b, hy + 0.11, 0.128, rng, wire=(design == "saint"), spikes=30 if design != "saint" else 40)
    b.pop()
    # blood running from under the hood down the chest
    for k in range(5):
        _drip(b, -0.06 + k * 0.03, sh_y + 0.02, cz - 0.12 - 0.01 * k, rng.uniform(0.12, 0.35), w=0.012)
    b.pop()
    return b.array()


def smooth_normals(arr):
    """Average the normals of vertices that share a position, for a smooth organic look."""
    v = arr.reshape(-1, 10).copy()
    key = np.round(v[:, 0:3] * 2000).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    acc = np.zeros((inv.max() + 1, 3), dtype=np.float64)
    np.add.at(acc, inv, v[:, 3:6])
    nrm = acc[inv]
    ln = np.linalg.norm(nrm, axis=1, keepdims=True)
    ok = ln[:, 0] > 1e-6
    v[ok, 3:6] = (nrm[ok] / ln[ok]).astype(np.float32)
    return v.reshape(-1)


# ================================================================== The Martyr, in detail
DETAIL = 1.0


def ellipsoid(b, c, r, col, rings=6, segs=10, keep=None, emit=0.0, rot=None):
    """Ellipsoid at c with radii r. `keep(x, y, z)` (unit-sphere coords) can cut holes (torn cloth)."""
    rx, ry, rz = r
    r0, s0 = rings, segs
    rings, segs = int(round(rings * DETAIL)), int(round(segs * DETAIL))
    m = M.translate(*c)
    if rot is not None:
        m = m @ rot
    b.push(m @ M.scale(rx, ry, rz))
    for i in range(rings):
        p0 = math.pi * i / rings - math.pi / 2
        p1 = math.pi * (i + 1) / rings - math.pi / 2
        for j in range(segs):
            a0 = 2 * math.pi * j / segs
            a1 = 2 * math.pi * (j + 1) / segs

            def pt(p, a):
                return (math.cos(p) * math.cos(a), math.sin(p), math.cos(p) * math.sin(a))
            A, B_, Cc, D = pt(p0, a0), pt(p0, a1), pt(p1, a1), pt(p1, a0)
            if keep is not None:
                mid = ((A[0] + Cc[0]) / 2, (A[1] + Cc[1]) / 2, (A[2] + Cc[2]) / 2)
                if not keep(*mid, int(i * r0 / rings), int(j * s0 / segs)):
                    continue
            if i == 0:
                b.tri(A, D, Cc, col, emit)
            elif i == rings - 1:
                b.tri(A, D, B_, col, emit)
            else:
                b.quad(A, D, Cc, B_, col, emit)
    b.pop()


def build_monster_martyr(pose):
    """The Martyr: tall, starved but broad-shouldered, a blood-black hood torn open over a rotting face
    with one wide staring eye and a gaping, lipless mouth, a crown of thorns and iron spikes through the
    hood, chains around the chest, a stake through the body, a ruined leg it drags, and a chain with a
    meat hook scraping along behind it."""
    import random as _r
    global DETAIL
    rng = _r.Random(77)
    b = MeshBuilder(jitter=0.022, seed=41)
    DETAIL = b.detail = pose.get("detail", 1.7)           # rounder, smoother, more detailed than the world
    ph = pose.get("walk", 0.0)
    st = pose.get("stride", 0.0)
    reach = pose.get("reach", 0.0)
    jaw = pose.get("jaw", 0.2)

    skin = (0.38, 0.32, 0.21)
    skin_d = (0.27, 0.21, 0.14)
    skin_l = (0.46, 0.40, 0.27)
    hood = (0.24, 0.02, 0.02)
    hood_d = (0.12, 0.0, 0.0)
    nail = (0.16, 0.12, 0.08)
    iron = (0.29, 0.28, 0.28)
    S = 8                                                  # limb roundness

    s = math.sin(ph) * st
    heave = -abs(math.sin(ph)) * 0.06 * st
    sway = math.sin(ph) * 0.06 * st
    roll = math.sin(ph) * 0.09 * st + 0.07
    pelvis_y = 1.0 + heave

    def leg(hip, knee, ankle, dragged):
        # thigh: front and back muscle masses; kneecap; shin with a calf; bony ankle
        b.limb(hip, knee, 0.078, 0.052, skin, segs=S)
        mid = tuple(hip[i] * 0.55 + knee[i] * 0.45 for i in range(3))
        ellipsoid(b, (mid[0], mid[1], mid[2] - 0.025), (0.05, 0.13, 0.05), skin_l, 5, 8)
        b.sphere(knee[0], knee[1] + 0.01, knee[2] - 0.045, 0.038, skin_l, rings=4, segs=7)
        b.limb(knee, ankle, 0.052, 0.03, skin_d, segs=S)
        calf = tuple(knee[i] * 0.7 + ankle[i] * 0.3 for i in range(3))
        ellipsoid(b, (calf[0], calf[1], calf[2] + 0.03), (0.045, 0.1, 0.045), skin, 5, 8)
        b.sphere(ankle[0] + 0.03, ankle[1] + 0.01, ankle[2], 0.02, skin_l, rings=3, segs=5)
        b.sphere(ankle[0] - 0.03, ankle[1] + 0.01, ankle[2], 0.02, skin_l, rings=3, segs=5)

    def foot(ankle, twist):
        b.push(M.translate(*ankle) @ M.rot_x(twist[0]) @ M.rot_z(twist[1]))
        ellipsoid(b, (0, -0.04, -0.07), (0.045, 0.03, 0.11), skin_d, 4, 8)
        ellipsoid(b, (0, -0.045, 0.02), (0.035, 0.035, 0.045), skin_d, 4, 6)         # heel
        for k in range(5):
            x = -0.03 + k * 0.016
            ln = 0.045 - abs(k - 1) * 0.006
            b.limb((x, -0.05, -0.16), (x, -0.06, -0.16 - ln), 0.008, 0.006, skin_d, segs=5)
            b.limb((x, -0.06, -0.16 - ln), (x, -0.068, -0.17 - ln), 0.006, 0.0, nail, segs=4)
        b.pop()

    # ---- legs: the right one carries it; the left is broken and dragged on the top of its foot
    lift = max(0.0, math.cos(ph)) * 0.15 * st
    hip_r = (0.115, pelvis_y, 0.0)
    knee_r = (0.125, 0.53 + lift * 0.6, -0.08 - s * 0.24)
    ank_r = (0.125, 0.09 + lift, 0.03 + s * 0.34)
    leg(hip_r, knee_r, ank_r, False)
    foot(ank_r, (0.0, 0.0))
    drag_z = 0.24 - s * 0.12
    hip_l = (-0.115, pelvis_y, 0.0)
    knee_l = (-0.06, 0.5, 0.03 + drag_z * 0.3)
    ank_l = (-0.14, 0.12, drag_z)
    leg(hip_l, knee_l, ank_l, True)
    foot(ank_l, (-1.05, 0.5))
    mid = tuple((knee_l[i] + ank_l[i]) / 2 for i in range(3))
    b.limb(mid, (mid[0] - 0.05, mid[1] + 0.07, mid[2] - 0.09), 0.02, 0.006, _BONE, segs=6)   # shin bone
    ellipsoid(b, (mid[0] - 0.02, mid[1] + 0.02, mid[2] - 0.04), (0.03, 0.025, 0.02), _BLOOD_WET, 3, 6)
    _drip(b, mid[0] - 0.02, mid[1], mid[2] - 0.05, 0.26, w=0.012)

    # ---- everything above the hips sways and lists with the drag
    b.push(M.translate(sway, pelvis_y, 0) @ M.rot_z(roll) @ M.rot_y(0.1) @ M.rot_x(-0.16))
    # pelvis: hip bones jutting under the skin, a filthy loincloth
    ellipsoid(b, (0, 0.0, 0.0), (0.16, 0.09, 0.1), skin_d, 5, 10)
    for side in (-1, 1):
        b.limb((side * 0.05, 0.06, -0.08), (side * 0.15, 0.08, -0.03), 0.018, 0.014, skin_l, segs=6)
    for k in range(7):
        a = -0.9 + k * 0.3
        x0 = math.sin(a) * 0.165
        z0 = -math.cos(a) * 0.105
        ln = 0.18 + rng.uniform(0, 0.1)
        b.quad_facing((x0 - 0.03, 0.03, z0), (x0 + 0.03, 0.03, z0), (x0 + 0.035, 0.03 - ln, z0 - 0.02),
                      (x0 - 0.02, 0.03 - ln, z0 - 0.02), (math.sin(a), 0, -math.cos(a)),
                      (0.22, 0.16, 0.10) if k % 2 else (0.30, 0.05, 0.04))
    # starved belly with the abdominals showing, a navel, the lower ribs flaring out
    ellipsoid(b, (0, 0.2, -0.01), (0.12, 0.16, 0.085), skin, 6, 10)
    for k in range(3):
        for side in (-1, 1):
            ellipsoid(b, (side * 0.032, 0.1 + k * 0.065, -0.085), (0.03, 0.028, 0.012), skin_l, 3, 6)
    b.sphere(0, 0.05, -0.088, 0.008, (0.08, 0.04, 0.03), rings=2, segs=4)
    # the rib cage: a barrel of chest with every rib standing out under stretched skin
    cy = 0.5
    ellipsoid(b, (0, cy, 0.0), (0.19, 0.21, 0.13), skin, 7, 12)
    for i in range(7):
        y = cy + 0.13 - i * 0.045
        for side in (-1, 1):
            pts = []
            for k in range(7):
                a = side * (0.25 + k * 0.33)
                rx, rz = 0.192 - i * 0.004, 0.133 - i * 0.003
                pts.append((math.sin(a) * rx, y - k * 0.006, -math.cos(a) * rz))
            for p0, p1 in zip(pts, pts[1:]):
                b.limb(p0, p1, 0.011, 0.011, skin_l if (i + side) % 3 else skin, segs=5)
    b.limb((0, cy + 0.17, -0.13), (0, cy - 0.1, -0.13), 0.016, 0.014, skin_l, segs=6)          # sternum
    # a torn wound on the left of the chest: wet cavity, two snapped ribs poking out
    ellipsoid(b, (-0.09, cy - 0.02, -0.1), (0.06, 0.08, 0.04), (0.20, 0.01, 0.01), 4, 8, emit=0.06)
    ellipsoid(b, (-0.085, cy - 0.03, -0.112), (0.025, 0.03, 0.02), (0.40, 0.04, 0.04), 3, 6, emit=0.12)
    for k in range(2):
        y = cy + 0.03 - k * 0.06
        b.limb((-0.13, y, -0.1), (-0.07, y - 0.01, -0.16), 0.01, 0.004, _BONE, segs=5)
    _drip(b, -0.08, cy - 0.09, -0.125, 0.22, w=0.014)
    # shoulders, collarbones, shoulder blades and the knobs of the spine
    sh_y = 0.72
    for side in (-1, 1):
        b.limb((side * 0.02, sh_y - 0.02, -0.11), (side * 0.2, sh_y + 0.01, -0.04), 0.016, 0.014, skin_l, segs=6)
        ellipsoid(b, (side * 0.12, sh_y - 0.1, 0.11), (0.08, 0.1, 0.03), skin_d, 4, 8)
    for k in range(9):
        b.sphere(0, sh_y + 0.02 - k * 0.075, 0.125 + 0.02 * math.sin(k * 0.6), 0.018, skin_l, rings=3, segs=5)
    # chains wound twice round the chest, a stake through the right shoulder
    for k, y in enumerate((cy - 0.1, cy + 0.08)):
        for i in range(16):
            a0, a1 = 2 * math.pi * i / 16, 2 * math.pi * (i + 1) / 16
            b.limb((math.cos(a0) * 0.205, y + 0.025 * math.sin(a0 * 2 + k), math.sin(a0) * 0.145),
                   (math.cos(a1) * 0.205, y + 0.025 * math.sin(a1 * 2 + k), math.sin(a1) * 0.145),
                   0.013, 0.013, iron, segs=5)
    b.limb((0.17, sh_y - 0.02, -0.3), (0.12, cy - 0.12, 0.33), 0.022, 0.014, (0.30, 0.20, 0.11), segs=6)
    _drip(b, 0.16, sh_y - 0.06, -0.1, 0.2)
    # the drag chain from the waist down to a meat hook scraping the floor behind
    px, py, pz = -0.14, -0.02, 0.07
    for i in range(14):
        t = (i + 1) / 14
        nx_ = -0.14 + math.sin(ph * 0.5 + i) * 0.02
        ny_ = max(-pelvis_y + 0.025, -0.02 - t * (pelvis_y + 0.1))
        nz_ = 0.07 + t * 1.4
        b.limb((px, py, pz), (nx_, ny_, nz_), 0.014, 0.014, iron, segs=5)
        px, py, pz = nx_, ny_, nz_
    b.limb((px, py + 0.02, pz), (px, py + 0.2, pz + 0.12), 0.022, 0.017, (0.33, 0.30, 0.30), segs=6)
    b.limb((px, py + 0.2, pz + 0.12), (px, py + 0.12, pz + 0.26), 0.017, 0.003, (0.38, 0.36, 0.35), segs=5)

    # ---- arms: long, stringy, with knotted joints and broken-nailed fingers
    shoulders = {1: (0.23, sh_y - 0.03, 0.0), -1: (-0.23, sh_y, 0.0)}
    for side in (-1, 1):
        sh = shoulders[side]
        sw = math.sin(ph + (math.pi if side > 0 else 0)) * 0.25 * st
        el = (sh[0] + side * 0.05, sh[1] - 0.38 + reach * 0.32, sh[2] - 0.04 - reach * 0.45 + sw * 0.25)
        wr = (sh[0] + side * 0.03, sh[1] - 0.74 + reach * 0.66, sh[2] - 0.06 - reach * 0.86 + sw * 0.4)
        ellipsoid(b, (sh[0], sh[1] - 0.02, sh[2]), (0.07, 0.065, 0.075), skin, 5, 8)              # deltoid
        b.limb(sh, el, 0.05, 0.038, skin, segs=S)
        up = tuple(sh[i] * 0.5 + el[i] * 0.5 for i in range(3))
        ellipsoid(b, (up[0], up[1], up[2] - 0.02), (0.038, 0.1, 0.04), skin_l, 4, 8)               # biceps
        b.sphere(el[0], el[1], el[2] + 0.02, 0.034, skin_l, rings=4, segs=7)                        # elbow knob
        b.limb(el, wr, 0.04, 0.026, skin_d, segs=S)
        fo = tuple(el[i] * 0.65 + wr[i] * 0.35 for i in range(3))
        ellipsoid(b, fo, (0.038, 0.09, 0.036), skin, 4, 8)
        # hand: palm, knuckles, three-jointed fingers with long dirty nails
        b.push(M.translate(*wr) @ M.rot_x(-0.25 - reach * 0.9))
        ellipsoid(b, (0, -0.05, 0), (0.042, 0.055, 0.018), skin_d, 4, 8)
        for k in range(4):
            x = -0.03 + k * 0.02
            b.sphere(x, -0.1, -0.005, 0.011, skin_l, rings=3, segs=5)
            curl = 0.3 + 0.4 * (1 - reach) + (0.5 if (k + side) % 4 == 0 else 0.0)
            p0 = (x, -0.1, 0.0)
            p1 = (x, -0.15, -0.015 * curl)
            p2 = (x + (0.012 if k == 3 else 0.0), -0.19, -0.04 * curl)
            p3 = (x, -0.215, -0.06 * curl - 0.01)
            b.limb(p0, p1, 0.009, 0.008, skin_d, segs=5)
            b.limb(p1, p2, 0.008, 0.007, skin_d, segs=5)
            b.limb(p2, p3, 0.007, 0.0, nail, segs=4)
        b.limb((side * -0.035, -0.04, -0.01), (side * -0.06, -0.09, -0.04), 0.01, 0.008, skin_d, segs=5)
        b.limb((side * -0.06, -0.09, -0.04), (side * -0.065, -0.12, -0.06), 0.008, 0.0, nail, segs=4)
        b.pop()

    # ---- the neck: corded muscles, the windpipe, the hump of the trapezius
    neck_base = (0.0, sh_y + 0.02, -0.02)
    neck_top = (0.0, sh_y + 0.2, -0.08)
    b.limb(neck_base, neck_top, 0.06, 0.05, skin, segs=S)
    for side in (-1, 1):
        b.limb((side * 0.045, neck_top[1] - 0.01, neck_top[2] + 0.04), (side * 0.025, sh_y - 0.0, -0.11),
               0.018, 0.016, skin_l, segs=6)                                                   # neck cords
        ellipsoid(b, (side * 0.1, sh_y + 0.05, 0.03), (0.1, 0.04, 0.065), skin, 5, 9,
                  rot=M.rot_z(-side * 0.45))                                                    # trapezius
    b.limb((0, neck_top[1] - 0.02, neck_top[2] - 0.045), (0, sh_y + 0.02, -0.1), 0.017, 0.016, skin_l, segs=6)
    b.sphere(0, neck_top[1] - 0.07, neck_top[2] - 0.06, 0.016, skin_l, rings=3, segs=5)        # Adam's apple

    # ---- the head under the torn hood
    tilt = 0.3 + math.sin(ph) * 0.05 * st + pose.get("tilt", 0.0)
    b.push(M.translate(*neck_top) @ M.rot_z(-tilt) @ M.rot_x(0.3 + jaw * 0.08) @ M.translate(0, 0.1, 0))
    face = (0.33, 0.27, 0.17)
    face_d = (0.16, 0.11, 0.07)
    bone = (0.62, 0.55, 0.38)
    # a gaunt skull with the skin drawn tight over it
    ellipsoid(b, (0, 0.02, 0.0), (0.098, 0.128, 0.112), face, 8, 14)
    ellipsoid(b, (0, 0.07, -0.09), (0.075, 0.016, 0.03), face_d, 4, 10)                       # heavy brow
    for side in (-1, 1):
        ellipsoid(b, (side * 0.058, -0.005, -0.084), (0.024, 0.012, 0.02), bone, 4, 8)       # cheekbones jut
        ellipsoid(b, (side * 0.05, -0.045, -0.08), (0.022, 0.03, 0.006), (0.17, 0.12, 0.08), 4, 8)  # hollow cheeks
    ellipsoid(b, (0.042, 0.04, -0.094), (0.022, 0.017, 0.004), (0.03, 0.01, 0.01), 4, 8)     # the other socket: empty
    # the nose has rotted away: a ragged black cavity edged with bone
    ellipsoid(b, (0, 0.0, -0.104), (0.012, 0.02, 0.004), (0.02, 0.0, 0.0), 4, 8)
    ellipsoid(b, (0, 0.024, -0.104), (0.008, 0.008, 0.008), bone, 3, 6)
    # the mouth: stretched impossibly wide, lipless, a black void ringed with long uneven teeth
    ja = 0.35 + jaw * 0.6
    ellipsoid(b, (0, -0.064, -0.074), (0.04, 0.03 + ja * 0.03, 0.016), (0.02, 0.0, 0.0), 5, 10)  # the void
    for k in range(13):
        x = -0.042 + k * 0.007
        ln = 0.02 + rng.uniform(0, 0.016) + (0.012 if k in (2, 10) else 0.0)
        col = (0.62 + rng.uniform(-0.08, 0.04), 0.54, 0.34)
        b.limb((x, -0.04, -0.097 + abs(x) * 0.35), (x + rng.uniform(-0.003, 0.003), -0.04 - ln, -0.099 + abs(x) * 0.35),
               0.0042, 0.0009, col, segs=4)
    ellipsoid(b, (0, -0.036, -0.096), (0.05, 0.007, 0.012), (0.22, 0.06, 0.05), 3, 10)       # receding gums
    b.push(M.translate(0, -0.05, -0.02) @ M.rot_x(-ja))
    ellipsoid(b, (0, -0.022, -0.055), (0.05, 0.016, 0.052), (0.30, 0.22, 0.14), 4, 10)
    ellipsoid(b, (0, -0.008, -0.06), (0.038, 0.006, 0.04), (0.20, 0.03, 0.03), 3, 8)   # raw tongue-bed                     # hanging jaw
    for k in range(12):
        x = -0.038 + k * 0.007
        b.limb((x, -0.006, -0.098 + abs(x) * 0.35), (x + rng.uniform(-0.003, 0.003), 0.014 + rng.uniform(0, 0.012),
                                                     -0.1 + abs(x) * 0.35),
               0.0042, 0.0009, (0.60, 0.52, 0.32), segs=4)
    b.pop()
    # the one eye: bloodshot and yellowed, lidless, a small red iris, sunk in a dark socket
    ex, ey, ez = -0.042, 0.04, -0.093
    ellipsoid(b, (ex, ey, ez + 0.004), (0.03, 0.024, 0.014), (0.03, 0.01, 0.01), 4, 8)
    b.sphere(ex, ey, ez - 0.006, 0.018, (0.52, 0.45, 0.30), emit=0.03, rings=5, segs=9)
    b.sphere(ex + 0.002, ey + 0.001, ez - 0.022, 0.0075, (0.95, 0.02, 0.02), emit=3.0, rings=3, segs=6)   # blood-red, glowing
    b.sphere(ex + 0.002, ey + 0.001, ez - 0.0255, 0.0032, (0.0, 0.0, 0.0), rings=2, segs=5)
    for k in range(5):                                                                        # burst blood vessels
        a = k * 1.25
        b.limb((ex + math.cos(a) * 0.016, ey + math.sin(a) * 0.016, ez - 0.012),
               (ex + math.cos(a) * 0.009, ey + math.sin(a) * 0.009, ez - 0.021), 0.0012, 0.0006, (0.5, 0.03, 0.03), segs=3)
    _drip(b, ex + 0.004, ey - 0.02, ez - 0.004, 0.09, w=0.008)
    # the hood: pulled over the skull, torn away from the mouth and the left eye, ragged at the edges
    def keep(x, y, z, i, j):
        jag = ((i * 7 + j * 13) % 5) * 0.06 - 0.12
        if z < -0.25:
            if y < -0.15 + jag:
                return False                                  # torn open over the mouth and jaw
            if y < 0.48 + jag and x < 0.12 + jag * 0.5:
                return False                                  # and over the left eye
        return True
    ellipsoid(b, (0, 0.03, 0.005), (0.112, 0.14, 0.127), hood, 9, 16, keep=keep)
    ellipsoid(b, (0, 0.03, 0.005), (0.109, 0.137, 0.124), hood_d, 9, 16, keep=keep)          # inside face
    ellipsoid(b, (0.045, 0.045, -0.105), (0.03, 0.026, 0.012), hood_d, 4, 7)                 # the covered eye
    for k in range(9):                                                                         # blood soaking through
        a = rng.uniform(-math.pi, 0.4)
        e = rng.uniform(-0.2, 0.9)
        b.sphere(math.cos(e) * math.sin(a) * 0.112, 0.03 + math.sin(e) * 0.14, -math.cos(e) * math.cos(a) * 0.127 + 0.01,
                 rng.uniform(0.02, 0.04), hood_d, rings=3, segs=5)
    # the hood falls in heavy folds around the neck and down the back
    for k in range(3):
        rr = 0.075 + k * 0.02
        y0 = -0.1 - k * 0.04
        b.push(M.translate(0.0, y0, 0.03 + k * 0.01) @ M.rot_y(k * 0.9) @ M.rot_x(0.25))
        ellipsoid(b, (0, 0, 0), (rr + 0.015, 0.03, rr * 0.95), hood if k % 2 == 0 else hood_d, 4, 10,
                  keep=lambda x, y, z, i, j: z > -0.45)
        b.pop()
    b.quad_facing((-0.09, -0.08, 0.1), (0.09, -0.08, 0.1), (0.12, -0.36, 0.16), (-0.1, -0.38, 0.15), (0, 0, 1), hood)
    b.quad_facing((-0.1, -0.38, 0.15), (0.12, -0.36, 0.16), (0.09, -0.08, 0.1), (-0.09, -0.08, 0.1), (0, 0, -1), hood_d)
    # crown of thorns, and iron spikes driven through the hood into the skull
    _thorn_crown(b, 0.12, 0.118, rng, wire=False, spikes=34)
    for (sx, sy, sz, dx, dy, dz) in ((0.07, 0.11, 0.03, 0.55, 0.55, 0.2), (-0.07, 0.1, 0.05, -0.6, 0.45, 0.25),
                                     (0.02, 0.15, 0.07, 0.1, 0.8, 0.5)):
        base = (sx, sy, sz)
        tip = (sx + dx * 0.15, sy + dy * 0.15, sz + dz * 0.15)
        b.limb(base, tip, 0.011, 0.008, iron, segs=6)
        ellipsoid(b, tip, (0.02, 0.007, 0.02), (0.26, 0.24, 0.23), 3, 6)
        _drip(b, sx, sy - 0.01, sz - 0.02, 0.09)
    b.pop()
    # blood running down from under the hood over the chest
    for x0 in (-0.05, 0.015, 0.04):
        _drip(b, x0 + rng.uniform(-0.01, 0.01), sh_y + 0.05, -0.135, rng.uniform(0.1, 0.38), w=rng.uniform(0.005, 0.009))
    b.pop()
    DETAIL = 1.0
    return smooth_normals(b.array())

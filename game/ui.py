"""2D drawing for the HUD and menus (old-style beige lettering) and the lockpicking screen."""
import math
import numpy as np
from OpenGL import GL as gl

from . import config as C
from . import shaders as SH
from .gl import Shader, Mesh, TextCache
from .mathutil import ortho, clamp

BEIGE = (0.87, 0.80, 0.66)
BEIGE_DIM = (0.66, 0.60, 0.49)
INK = (0.08, 0.06, 0.04)
BLOOD = (0.55, 0.08, 0.06)
BRASS = (0.72, 0.57, 0.30)


class UI:
    def __init__(self, w, h):
        self.w, self.h = w, h
        self.s = h / 720.0                 # scale everything with screen height
        self.sh = Shader(SH.UI_VS, SH.UI_FS)
        self.geo_sh = Shader(SH.UIGEO_VS, SH.UIGEO_FS)
        quad = np.array([0, 0, 0, 1, 1, 0, 1, 1, 1, 1, 1, 0,
                         0, 0, 0, 1, 1, 1, 1, 0, 0, 1, 0, 0], dtype=np.float32)
        self.quad = Mesh(quad, [2, 2])
        self.geo = Mesh(np.zeros(6, dtype=np.float32), [2, 4], dynamic=True)
        self.text_cache = TextCache()
        self.proj = ortho(0, w, h, 0)
        self._geo = []

    def begin(self):
        gl.glDisable(gl.GL_DEPTH_TEST)
        gl.glEnable(gl.GL_BLEND)
        gl.glBlendFunc(gl.GL_SRC_ALPHA, gl.GL_ONE_MINUS_SRC_ALPHA)
        self.sh.use()
        self.sh.mat4("u_proj", self.proj)
        self.sh.i("u_tex", 0)

    def rect(self, x, y, w, h, color, rot=0.0):
        self.sh.use()
        self.sh.v4("u_rect", (x, y, w, h))
        self.sh.f("u_rot", rot)
        self.sh.i("u_use_tex", 0)
        self.sh.v4("u_color", color if len(color) == 4 else (*color, 1.0))
        self.quad.draw()

    def line(self, x0, y0, x1, y1, width, color):
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        ln = math.hypot(x1 - x0, y1 - y0)
        self.rect(cx - ln / 2, cy - width / 2, ln, width, color, math.atan2(y1 - y0, x1 - x0))

    def text(self, s, x, y, size=20, color=BEIGE, align="left", bold=False, shadow=True, style="body",
             italic=False, alpha=1.0):
        """Draws text; `size` is in 720p pixels and scales with the window."""
        if not s:
            return 0
        size = max(8, int(size * self.s))
        tex, w, h = self.text_cache.get(s, size, (255, 255, 255), bold, style, italic)
        if align == "center":
            x -= w / 2
        elif align == "right":
            x -= w
        col = (*color[:3], (color[3] if len(color) == 4 else 1.0) * alpha)
        self.sh.use()
        gl.glActiveTexture(gl.GL_TEXTURE0)
        gl.glBindTexture(gl.GL_TEXTURE_2D, tex)
        self.sh.i("u_use_tex", 1)
        self.sh.f("u_rot", 0.0)
        if shadow:
            self.sh.v4("u_color", (0, 0, 0, col[3] * 0.75))
            o = max(1, int(2 * self.s))
            self.sh.v4("u_rect", (int(x) + o, int(y) + o, w, h))
            self.quad.draw()
        self.sh.v4("u_color", col)
        self.sh.v4("u_rect", (int(x), int(y), w, h))
        self.quad.draw()
        return w

    # ---- coloured geometry batch (circles, arcs)
    def tri(self, a, b, c, col):
        for p in (a, b, c):
            self._geo.extend((p[0], p[1], *col))

    def arc(self, cx, cy, r0, r1, a0, a1, col, segs=32):
        for i in range(segs):
            t0 = a0 + (a1 - a0) * i / segs
            t1 = a0 + (a1 - a0) * (i + 1) / segs
            p0 = (cx + math.cos(t0) * r0, cy + math.sin(t0) * r0)
            p1 = (cx + math.cos(t0) * r1, cy + math.sin(t0) * r1)
            p2 = (cx + math.cos(t1) * r1, cy + math.sin(t1) * r1)
            p3 = (cx + math.cos(t1) * r0, cy + math.sin(t1) * r0)
            self.tri(p0, p1, p2, col)
            self.tri(p0, p2, p3, col)

    def flush_geo(self):
        if not self._geo:
            return
        self.geo.update(np.array(self._geo, dtype=np.float32))
        self.geo_sh.use()
        self.geo_sh.mat4("u_proj", self.proj)
        self.geo.draw()
        self._geo = []
        self.sh.use()

    def ornate_bar(self, x, y, w, h, frac, col):
        """A thin bar with a beige hairline frame and little diamond end-caps."""
        s = self.s
        self.rect(x, y, w, h, (0.03, 0.02, 0.02, 0.55))
        self.rect(x, y, w * clamp(frac, 0, 1), h, col)
        self.rect(x, y - 1, w, max(1, s), (*BEIGE_DIM, 0.6))
        self.rect(x, y + h, w, max(1, s), (*BEIGE_DIM, 0.6))
        d = 5 * s
        for cx in (x - d * 1.2, x + w + d * 1.2):
            self.rect(cx - d / 2, y + h / 2 - d / 2, d, d, (*BEIGE_DIM, 0.8), math.pi / 4)

    def flourish(self, cx, y, half_w, alpha=1.0):
        """Horizontal rule with a diamond in the middle, for titles."""
        s = self.s
        self.rect(cx - half_w, y, half_w * 2, max(1, s), (*BEIGE_DIM, 0.7 * alpha))
        d = 7 * s
        self.rect(cx - d / 2, y - d / 2 + s / 2, d, d, (*BEIGE, 0.9 * alpha), math.pi / 4)

    def vignette_panel(self, alpha=0.6):
        """Darkens the screen softly toward the edges (behind menus / the lockpicking view)."""
        self.rect(0, 0, self.w, self.h, (0, 0, 0, alpha * 0.55))


# ====================================================================== lockpicking
class LockpickUI:
    """Move the mouse to sweep the pick around the top of the lock. Hold D / left mouse to turn the
    lock. In the sweet spot it turns all the way; the further off, the less it turns. Forcing a stuck
    lock wears the pick until it snaps."""

    def __init__(self, door, player, sector):
        self.door = door
        self.player = player
        self.pick = 0.0
        self.rot = 0.0
        self.health = C.PICK_HEALTH
        self.sweet = door.pick_sweet
        self.width = math.radians(C.PICK_SWEET_WIDTH_DEG[0 if sector < 3 else 1])
        self.falloff = math.radians(50)
        self.jitter = 0.0

    def max_rot(self):
        d = abs(self.pick - self.sweet)
        if d <= self.width:
            return math.pi / 2
        return math.pi / 2 * clamp(1 - (d - self.width) / self.falloff, 0.0, 1.0) * 0.9

    def update(self, dt, mdx, tension):
        """Returns 'open', 'snap', 'scrape' or None."""
        ev = None
        if not tension:
            self.pick = clamp(self.pick + mdx * 0.004, -math.pi / 2, math.pi / 2)
            self.rot = max(0.0, self.rot - dt * 4)
            self.jitter = 0.0
            return None
        m = self.max_rot()
        if self.rot < m:
            self.rot = min(m, self.rot + dt * 2.2)
            self.jitter = 0.0
        else:
            self.health -= C.PICK_WEAR_RATE * dt
            self.jitter = 0.03
            ev = "scrape"
            if self.health <= 0:
                self.health = C.PICK_HEALTH
                self.rot = 0.0
                return "snap"
        if self.rot >= math.pi / 2 - 0.02:
            return "open"
        return ev

    def draw(self, ui, t):
        """The lock itself is drawn in 3D in front of you; here only the words and the pick's wear."""
        s = ui.s
        cx, cy = ui.w / 2, ui.h / 2 + 20 * s
        R = 150 * s
        wear = self.health / C.PICK_HEALTH
        ui.text("The Old Lock", cx, 40 * s, 30, BEIGE, "center", style="title")
        ui.flourish(cx, 84 * s, 120 * s)
        ui.text("lockpicks left: %d" % self.player.lockpicks, cx, 92 * s, 16, BEIGE_DIM, "center", italic=True)
        ui.text("pick", cx - 230 * s, ui.h - 74 * s, 14, BEIGE_DIM, "center", italic=True)
        ui.ornate_bar(cx - 200 * s, ui.h - 80 * s, 160 * s, 5 * s, wear, (*BRASS, 0.9))
        ui.text("mouse  -  feel for the pin        hold D or left mouse  -  turn        Esc  -  stop",
                cx, ui.h - 52 * s, 15, BEIGE_DIM, "center", italic=True)

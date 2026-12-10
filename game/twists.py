"""What makes each depth play differently.

  The Catacombs  - drifts of bones across the halls: they crunch loudly underfoot unless you crouch.
  The Undercroft - flooded halls: wading slows you, and every step splashes (the monster's too).
  The Keep       - partway through, a cold wind tears through and snuffs every torch.
"""
import math
import numpy as np

from . import config as C
from . import meshes as MS
from . import mathutil as M
from . import themes as TH
from .gl import Mesh


class Twists:
    def __init__(self, game):
        self.g = game
        lv = game.level
        self.bones = list(getattr(lv, "bone_piles", []))
        self.flooded = getattr(lv, "flooded", {})
        self.bone_acc = 0.0
        self.wade_acc = 0.0
        self.bone_i = 0
        self.wade_i = 0
        self.keep_t = 0.0
        self.keep_out = False
        self.keep_out_t = -1.0
        self.water = {}
        for s in self.flooded:
            data = TH.water_mesh_data(lv, s)
            if data is not None:
                self.water[s] = Mesh(data, MS.LAYOUT)
        self.flame_mesh = None
        self.blood = []                  # (x, z, sector, yaw, time): it bleeds as it walks
        self.blood_mesh = None
        self._bstep = 0
        self.keep_torches = [t for t in lv.torches if t.sector == C.NUM_SECTORS - 1]
        for t in self.keep_torches:
            t.out = False
            t.out_at = 0.0

    def in_water(self, s, x, z):
        cells = self.flooded.get(s)
        return bool(cells) and (int(math.floor(x)), int(math.floor(z))) in cells

    def update(self, dt, moved):
        g = self.g
        p = g.player
        s = g.sector
        # ---- wading
        wet = self.in_water(s, p.x, p.z) and p.hidden is None
        p.speed_mul = 0.68 if wet else 1.0
        if wet and p.moving:
            self.wade_acc += moved
            if self.wade_acc > (0.75 if not p.sprinting else 0.95):
                self.wade_acc = 0.0
                self.wade_i = (self.wade_i + 1) % 4
                vol = 0.25 if p.crouch else 0.7 if p.sprinting else 0.5
                g.audio.play("wade_%d" % (self.wade_i + 1), vol)
                g.player_noise(p.x, p.z, 2.5 if p.crouch else 12.0 if p.sprinting else 6.0)
        # ---- bones
        if s == 1 and p.moving and p.hidden is None and any((p.x - x) ** 2 + (p.z - z) ** 2 < 0.62 ** 2
                                                             for x, z in self.bones):
            self.bone_acc += moved
            if self.bone_acc > 0.45:
                self.bone_acc = 0.0
                self.bone_i = (self.bone_i + 1) % 3
                vol = 0.2 if p.crouch else 0.8 if p.sprinting else 0.6
                g.audio.play("bones_%d" % (self.bone_i + 1), vol)
                g.player_noise(p.x, p.z, 1.5 if p.crouch else 11.0 if p.sprinting else 7.0)
        else:
            self.bone_acc = 0.3
        # ---- the Keep goes dark
        if s == C.NUM_SECTORS - 1 and not self.keep_out:
            self.keep_t += dt
            door = g.level.doors[s]
            if self.keep_t > 80.0 or len(door.solved) >= 1:
                self.keep_out = True
                self.keep_out_t = 0.0
                g.audio.play("torches_out", 0.9)
                g.flicker_t = max(g.flicker_t, 2.5)
                g.msg("A cold wind tears through the Keep... and the torches die.", 5)
                for t in self.keep_torches:
                    t.out_at = 0.6 + np.random.uniform(0, 2.2)
        if self.keep_out:
            self.keep_out_t += dt
            for t in self.keep_torches:
                if not t.out and self.keep_out_t >= t.out_at:
                    t.out = True

    def monster_step(self, m):
        """Called on each of the monster's footsteps: in water you hear it splash; elsewhere it leaves blood."""
        self._bstep += 1
        if self._bstep % 2 == 0 and not self.in_water(m.sector, m.x, m.z):
            self.blood.append((m.x + np.random.uniform(-0.15, 0.15), m.z + np.random.uniform(-0.15, 0.15), m.sector,
                               np.random.uniform(0, 6.28), self.g.t))
            if len(self.blood) > 160:
                self.blood.pop(0)
        # in the Keep it tears the torches from the walls as it charges past
        if m.sector == C.NUM_SECTORS - 1 and m.state in ("chase", "room_hunt"):
            for t in self.keep_torches:
                if not t.out and (t.lx - m.x) ** 2 + (t.lz - m.z) ** 2 < 1.5 ** 2 and np.random.random() < 0.5:
                    t.out = True
                    self.g.sound_at("metal_fall", t.lx, t.lz, 26, 0.8)
        if self.in_water(m.sector, m.x, m.z):
            self.wade_i = (self.wade_i + 1) % 4
            self.g.sound_at("wade_%d" % (self.wade_i + 1), m.x, m.z, 30, 0.9)

    def draw(self, near):
        g = self.g
        s = g.sector
        if self.flame_mesh is None:
            b = MS.MeshBuilder(jitter=0.0, seed=2)
            MS.build_torch_flame(b)
            self.flame_mesh = Mesh(b.array(), MS.LAYOUT)
        # its blood trail (old blood fades after a couple of minutes)
        if self.blood:
            if self.blood_mesh is None:
                b = MS.MeshBuilder(jitter=0.0, seed=3)
                rng = np.random.default_rng(8)
                for i in range(4):
                    a, r = rng.uniform(0, 6.28), rng.uniform(0, 0.12)
                    rad = rng.uniform(0.03, 0.09)
                    b.prism(math.cos(a) * r, 0.004 + i * 0.0005, math.sin(a) * r, rad, rad, 0.002, 7,
                            (0.20, 0.008, 0.008), emit=0.04)
                self.blood_mesh = Mesh(b.array(), MS.LAYOUT)
            self.blood = [bd for bd in self.blood if g.t - bd[4] < 150]
            for x, z, bs, yaw, born in self.blood:
                if abs(bs - s) <= 1 and near(x, z, 22):
                    g.draw_obj(self.blood_mesh, M.translate(x, g.level.base(bs), z) @ M.rot_y(yaw))
        # black water, drawn see-through over the flooded floor
        from OpenGL import GL as gl
        for ws, mesh in self.water.items():
            if abs(ws - s) > 1:
                continue
            gl.glEnable(gl.GL_BLEND)
            gl.glBlendColor(0, 0, 0, 0.88)
            gl.glBlendFunc(gl.GL_CONSTANT_ALPHA, gl.GL_ONE_MINUS_CONSTANT_ALPHA)
            gl.glDepthMask(gl.GL_FALSE)
            bob = 0.006 * math.sin(g.t * 1.3)
            g.world.i("u_skin", 3)
            g.world.f("u_time", g.t)
            g.draw_obj(mesh, M.translate(0, bob, 0), (1, 1, 1), emit=1.0)
            g.world.i("u_skin", 0)
            gl.glDepthMask(gl.GL_TRUE)
            gl.glDisable(gl.GL_BLEND)

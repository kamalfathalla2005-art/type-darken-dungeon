"""Game state, update loop, door/lock animations and rendering."""
import math
import os
import random

import numpy as np
import pygame
from OpenGL import GL as gl

from . import config as C
from . import shaders as SH
from . import meshes as MS
from . import mathutil as M
from .gl import Shader, Mesh, Framebuffer, texture_from_surface
from .level import Level
from .physics import Physics
from .props import PropSystem
from . import themes as TH
from . import menus as MN
from . import audio as AUD
from .twists import Twists
from .scares import Scares
from . import lore as LO
from collections import deque
from .player import Player
from .monster import Monster
from .audio import Audio
from .ui import UI, LockpickUI, BEIGE, BEIGE_DIM, BLOOD
from .entities import LOCK_NAMES

ROMAN = ["I", "II", "III", "IV"]
LOADING_LINES = [
    "It hears you run. It does not hear you creep.",
    "Hide before it sees. Never let it see you hide.",
    "It breathed like a man drowning.",
    "He tore out his own eye so that he would only have to see half of it.",
    "Go low. Go slow. It is never far, and it is always listening.",
    "We walled him in alive, in the deepest place, with the water rising.",
    "I do not go down there with a lamp any more.",
]
ORDINAL = ["the First", "the Second", "the Third", "the Fourth"]


def _mesh(builder_fn, *args):
    b = MS.MeshBuilder(jitter=0.05, seed=3)
    builder_fn(b, *args)
    return Mesh(b.array(), MS.LAYOUT)


def ease(t):
    t = max(0.0, min(1.0, t))
    return t * t * (3 - 2 * t)


class Game:
    def __init__(self, w, h, seed=None, no_monster=False, arena=False, chapters=False):
        self.w, self.h = w, h
        self.no_monster = no_monster
        self.arena = arena
        self.test_chapters = chapters
        self.chapter = None
        self.world = Shader(SH.WORLD_VS, SH.WORLD_FS)
        self.decal = Shader(SH.DECAL_VS, SH.DECAL_FS)
        self.post = Shader(SH.POST_VS, SH.POST_FS)
        self.fbo = Framebuffer(w, h, hdr=True)
        self.bright_sh = Shader(SH.POST_VS, SH.BRIGHT_FS)
        self.blur_sh = Shader(SH.POST_VS, SH.BLUR_FS)
        self._make_bloom(w, h)
        self.look = None                    # this depth's look, blended smoothly between depths
        self.amb_vol = {}
        self.settings = MN.load_settings()
        # presentation keys: F1 wireframe, F2 bloom, F3 procedural materials, F4 FPS + technique overlay
        self.show = {"wire": False, "bloom": True, "plain": False, "fps": False}
        self._fps = 60.0
        self._load_quote = random.choice(LOADING_LINES)
        self.menu = MN.Menu(self)
        self.stats = {}
        self.intro_t = 0.0
        self.phantom = None                 # a scripted glimpse of the Martyr (title screen, set pieces)
        self.gamma = 1.0
        MN.apply_difficulty(self.settings["difficulty"])
        self.screen_quad = Mesh(np.array([-1, -1, 1, -1, 1, 1, -1, -1, 1, 1, -1, 1], dtype=np.float32), [2])
        self.ui = UI(w, h)
        self.loading(0.02, "Lighting the torches")
        self.audio = Audio()
        self.loading(0.10, "Carving the dungeon")
        self.proj = M.perspective(C.FOV, w / h, C.NEAR, C.FAR)
        self.proj_vm = M.perspective(C.FOV, w / h, 0.01, 10.0)
        self._build_shared_meshes()
        self.apply_settings()
        self.loading(0.92, "Sealing the doors")
        self.new_game(seed)
        self.loading(1.0, "Descending")
        self.state = "menu"
        if chapters:
            self.menu.open("chapters")
        self.quit_requested = False

    # ================================================================ setup
    def loading(self, frac, line):
        """Loading screen, drawn straight to the window while the meshes are built."""
        try:
            pygame.event.pump()
            gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, 0)
            gl.glViewport(0, 0, self.w, self.h)
            gl.glClearColor(0.0, 0.0, 0.0, 1)
            gl.glClear(gl.GL_COLOR_BUFFER_BIT | gl.GL_DEPTH_BUFFER_BIT)
            ui = self.ui
            ui.begin()
            W, H, S = self.w, self.h, ui.s
            ui.text("Darken Dungeon", W / 2, H * 0.30, 72, BEIGE, "center", style="title")
            ui.flourish(W / 2, H * 0.30 + 98 * S, 200 * S)
            ui.text(self._load_quote, W / 2, H * 0.54, 19, BEIGE_DIM, "center", italic=True)
            bw = 360 * S
            ui.rect(W / 2 - bw / 2, H * 0.72, bw, max(2, 3 * S), (*BEIGE_DIM, 0.18))
            ui.rect(W / 2 - bw / 2, H * 0.72, bw * max(0.0, min(1.0, frac)), max(2, 3 * S), (0.75, 0.12, 0.08, 0.95))
            ui.text(line + "...", W / 2, H * 0.72 + 14 * S, 15, (*BEIGE_DIM, 0.7), "center", italic=True)
            pygame.display.flip()
        except Exception:
            pass

    def monster_detail(self):
        return 1.7 if self.settings.get("quality", "High") == "High" else 1.0

    def set_quality(self):
        """Graphics quality changed in the settings: rebuild the monster at the new detail."""
        if getattr(self, "_built_detail", None) != self.monster_detail():
            self.build_monster_meshes(C.MONSTER_DESIGN)

    # ================================================================ setup
    def _build_shared_meshes(self):
        self.m_chandelier = _mesh(MS.build_chandelier)
        self.m_chandelier_broken = _mesh(MS.build_chandelier_broken)
        self.m_flame = []
        for layer in range(3):
            fb = MS.MeshBuilder(jitter=0.0, seed=1)
            MS.build_flame(fb, layer)
            self.m_flame.append(Mesh(fb.array(), MS.LAYOUT))
        self.m_key = _mesh(MS.build_key)
        self.m_pick = _mesh(MS.build_lockpick)
        self.m_med = _mesh(MS.build_medicine)
        self.m_flask = _mesh(MS.build_oil_flask)
        self.m_cross = _mesh(MS.build_cross)
        self.m_lighter = {True: Mesh(MS.build_lighter(True), MS.LAYOUT), False: Mesh(MS.build_lighter(False), MS.LAYOUT)}
        self.m_gem = _mesh(MS.build_gem, (0.75, 0.12, 0.18), 0.35)
        self.m_drawers = {}
        self.m_room_door = _mesh(MS.build_room_door_leaf)
        self.m_leaf = _mesh(MS.build_exit_door_leaf, 1.3)
        self.m_padlock_hung = _mesh(MS.build_hasp_and_padlock)
        self.m_pl_body = _mesh(MS.build_padlock_body, 0.0)
        self.m_pl_body_open = _mesh(MS.build_padlock_body, 0.05)
        self.m_wheel = _mesh(MS.build_dial_wheel)
        self.m_keyplate = _mesh(MS.build_keyplate)
        self.m_oldlock = _mesh(MS.build_old_lock)
        self.m_point_r = Mesh(MS.build_hand_point(True), MS.LAYOUT)
        self.m_pinch_r = Mesh(MS.build_hand_pinch(True), MS.LAYOUT)
        self.m_runes = _mesh(MS.build_runes)
        self.m_lp_housing = _mesh(MS.build_lp_housing)
        self.m_lp_plug = _mesh(MS.build_lp_plug)
        self.m_lp_pick = _mesh(MS.build_lp_pick)
        self.m_lp_driver = _mesh(MS.build_lp_driver)
        self.m_arm_l = Mesh(MS.build_arm(right=False), MS.LAYOUT)
        self.m_arm_r = Mesh(MS.build_arm(right=True), MS.LAYOUT)
        self.m_lantern = {True: Mesh(MS.build_lantern(True), MS.LAYOUT), False: Mesh(MS.build_lantern(False), MS.LAYOUT)}
        self.m_mask = Mesh(MS.build_mask(), MS.LAYOUT)
        self.m_legs = {"stand": [], "crouch": []}
        for i in range(16):
            ph = i / 16 * 2 * math.pi
            self.m_legs["stand"].append(Mesh(MS.build_player_legs(ph, 1.0, False), MS.LAYOUT))
            self.m_legs["crouch"].append(Mesh(MS.build_player_legs(ph, 1.0, True), MS.LAYOUT))
        self.m_legs["idle"] = Mesh(MS.build_player_legs(0, 0.0, False), MS.LAYOUT)
        self.m_legs["idle_c"] = Mesh(MS.build_player_legs(0, 0.0, True), MS.LAYOUT)
        gb = MS.MeshBuilder()
        gb.sphere(0, 0, 0, 1.0, (1.0, 0.03, 0.02), emit=1.0, rings=4, segs=8)
        self.m_glint = Mesh(gb.array(), MS.LAYOUT)        # the eye-shine you catch in the dark
        self.build_monster_meshes(C.MONSTER_DESIGN)
        # textured quad (local XY plane, front faces -Z; u runs towards -X so text reads correctly)
        q = np.array([
            0.3, -0.3, 0, 0, 0, -0.3, -0.3, 0, 1, 0, -0.3, 0.3, 0, 1, 1,
            0.3, -0.3, 0, 0, 0, -0.3, 0.3, 0, 1, 1, 0.3, 0.3, 0, 0, 1], dtype=np.float32)
        self.m_decal = Mesh(q, [3, 2])
        self.clue_tex = {}
        tc = self.ui.text_cache
        font_big = tc.font(120, True)
        font_small = tc.font(44, True)
        for i in range(4):
            for dgt in range(10):
                surf = pygame.Surface((160, 200), pygame.SRCALPHA)
                rn = font_small.render(ROMAN[i], True, (255, 255, 255))
                dg = font_big.render(str(dgt), True, (255, 255, 255))
                surf.blit(rn, (80 - rn.get_width() // 2, 0))
                surf.blit(dg, (80 - dg.get_width() // 2, 50))
                pygame.draw.line(surf, (255, 255, 255), (30, 48), (130, 48), 3)
                self.clue_tex[(i, str(dgt))] = texture_from_surface(surf)[0]
        # digits engraved on the padlock wheels
        self.digit_tex = []
        fd = tc.font(90, True)
        for dgt in range(10):
            surf = pygame.Surface((96, 96), pygame.SRCALPHA)
            g = fd.render(str(dgt), True, (255, 255, 255))
            surf.blit(g, (48 - g.get_width() // 2, 48 - g.get_height() // 2))
            self.digit_tex.append(texture_from_surface(surf)[0])

    def build_monster_meshes(self, design):
        """Pre-bake the monster's animation frames for the chosen design."""
        n_walk, n_reach = 16, 8
        if design == "martyr":
            build = MS.build_monster_martyr      # the detailed one: fewer, heavier frames
            n_walk, n_reach = 12, 6
        elif design == "original":
            build = MS.build_monster
        elif design in MS.HOODED_DESIGNS:
            build = lambda pose: MS.build_monster_hooded(pose, design)
        else:
            build = lambda pose: MS.build_monster_human(pose, design)
        det = self.monster_detail()
        self._built_detail = det
        total = 2 * n_walk + n_reach + 6
        done = [0]

        def mk(pose):
            pose["detail"] = det
            done[0] += 1
            if done[0] % 3 == 0:
                self.loading(0.12 + 0.78 * done[0] / total, "Waking the Martyr")
            return Mesh(build(pose), MS.LAYOUT)
        self.m_monster = {"walk": [], "slow": [], "reach": []}
        for i in range(n_walk):
            ph = i / n_walk * 2 * math.pi
            self.m_monster["walk"].append(mk({"walk": ph, "stride": 1.0, "jaw": 0.4}))
            self.m_monster["slow"].append(mk({"walk": ph, "stride": 0.55, "jaw": 0.15}))
        for i in range(n_reach):
            ph = i / n_reach * 2 * math.pi
            self.m_monster["reach"].append(mk({"walk": ph, "stride": 0.6, "reach": 1.0, "jaw": 1.0}))
        self.m_monster["idle"] = mk({"walk": 0, "stride": 0, "jaw": 0.25})
        # the kill: its jaw opens wider and its head twists as it pulls you in
        self.m_monster["kill"] = [mk({"walk": 0.4, "stride": 0.3, "reach": 1.0, "jaw": j, "tilt": tl})
                                  for j, tl in ((0.6, 0.03), (0.85, 0.12), (1.1, 0.22), (1.3, 0.3), (1.45, 0.36))]
        self.monster_verts = self.m_monster["walk"][0].count if hasattr(self.m_monster["walk"][0], "count") else 0

    def drawer_mesh(self, w, h):
        k = (round(w, 2), round(h, 2))
        if k not in self.m_drawers:
            self.m_drawers[k] = _mesh(MS.build_drawer, w, h)
        return self.m_drawers[k]

    @staticmethod
    def _layout_ok(lv):
        """Reject the rare layout that can't be finished."""
        for s in range(C.NUM_SECTORS):
            if sum(1 for r in lv.rooms if r.sector == s) < 6:
                return False
            if sum(1 for h in lv.hides if h.sector == s) < 3:
                return False
            if sum(1 for c in lv.clues if c.sector == s) < 4:
                return False
            locks = lv.doors[s].locks
            if "key" in locks and not any(d.content == "key" for d in lv.drawers if d.sector == s):
                return False
            if "lockpick" in locks:
                n = sum(1 for d in lv.drawers if d.sector == s and d.content == "lockpick")
                n += sum(1 for pk in lv.pickups if pk.sector == s)
                if n < 2:
                    return False
            if "gem" in locks and not any(g.real for g in lv.gems):
                return False
        return True

    def new_game(self, seed=None):
        for attempt in range(12):
            self.level = Level(None if seed is None else seed + attempt * 1000, arena=self.arena)
            if self.arena or self._layout_ok(self.level):
                break
        self.hide_ui = os.environ.get("DD_HIDE_UI") == "1"
        self.phys = Physics(self.level)
        self.props = PropSystem(self.level, self.phys, random.Random(self.level.seed if hasattr(self.level, "seed") else 1))
        self.phys.dynamic = self.props.items
        self.twists = Twists(self)
        self.scares = Scares(self)
        self.level.notes = LO.place_notes(self.level, self.props, random.Random((self.level.seed or 0) + 99))
        self.reading = None
        self.pending_steps = []
        self.trail = deque(maxlen=90)       # where you've been, one sample a second (the prowl follows it)
        self.trail_t = 0.0
        self.last_noise = None              # (x, z, time) of the last noise YOU made
        self.flicker_t = 0.0
        self.throw_anim = 0.0
        self.sector_meshes = [Mesh(d, MS.LAYOUT) for d in self.level.static_data]
        sx, sz = self.level.start
        self.player = Player(sx, sz)
        self.player.yaw = self.level.start_yaw
        self.monster = Monster(self.level, self.phys)
        self.monster.disabled = self.no_monster
        self.sector = 0
        self.checkpoint = (sx, sz, self.level.start_yaw)
        self.monster.spawn(0, sx, sz, delay=C.MONSTER_SPAWN_DELAY[0])
        if self.arena:
            self._arena_monster()
        self.t = 0.0
        self.play_time = 0.0
        self.dread = 0.0
        self.shake = 0.0
        self.damage_flash = 0.0
        self.fade = 1.0
        self.white = 0.0
        self.escaping = False
        self.cross_flash = 0.0
        self.death_t = 0.0
        self.lockpick = None
        self.action = None
        self.messages = []
        self.prompt = None
        self.target = None
        self.mouse_dx = 0.0
        self.step_acc = 0.0
        self.cam_floor = 0.0
        self.last_health = self.player.health
        self.title_t = 7.0
        self.msg("Find the four marks with the mask, and open the sealed door.", 7)
        if self.arena:
            self.title_t = 0.0
            self.messages = []
            self.msg("TEST ARENA: it stands still at the far end. Walk up and touch it to die, or take the", 9)
            self.msg("crucifix from the table, hold it out with G, then touch it.", 9)

    def _arena_monster(self):
        """Arena: the monster appears at the far end of the hall after a short pause."""
        m = self.monster
        r = self.level.rooms[0]
        m.x, m.z = r.to_world(r.preset["W"] / 2.0, r.preset["D"] - 1.0)
        m.home = (m.x, m.z)
        m.stationary = True
        m.state = "dormant"
        m.dormant_t = float("inf") if self.no_monster else 3.0
        m.path = []
        m.returning = False

    def base(self, s):
        return self.level.base(s)

    # ================================================================ messages
    def msg(self, text, dur=3.5):
        self.messages.append([text, dur])
        self.messages = self.messages[-4:]

    # ================================================================ input
    def grab(self, on):
        pygame.event.set_grab(on)
        pygame.mouse.set_visible(not on)
        pygame.mouse.get_rel()

    def handle_event(self, e):
        if (e.type == pygame.KEYDOWN and self.chapter == "showcase" and self.state == "play"
                and e.key in (pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4) and self.action is None):
            self.showcase_jump(e.key - pygame.K_1)
            return
        if e.type == pygame.KEYDOWN and e.key in (pygame.K_F1, pygame.K_F2, pygame.K_F3, pygame.K_F4):
            key = {pygame.K_F1: "wire", pygame.K_F2: "bloom", pygame.K_F3: "plain", pygame.K_F4: "fps"}[e.key]
            self.show[key] = not self.show[key]
            return
        if e.type == pygame.MOUSEMOTION:
            if self.state == "play":
                if self.lockpick is not None:
                    self.mouse_dx += e.rel[0]
                elif self.action is None and self.death_t <= 0:
                    self.player.look(e.rel[0], e.rel[1])
            return
        if self.state in ("dead", "win") and e.type == pygame.KEYDOWN and e.key == pygame.K_x:
            self.quit_requested = True
            return
        if self.state == "menu":
            self.menu.event(e)
            return
        if self.state == "read":
            if e.type == pygame.MOUSEBUTTONDOWN or (e.type == pygame.KEYDOWN and e.key in (pygame.K_e, pygame.K_ESCAPE, pygame.K_SPACE, pygame.K_RETURN)):
                self.state = "play"
                self.reading = None
            return
        if self.state == "intro":
            if e.type == pygame.MOUSEBUTTONDOWN or (e.type == pygame.KEYDOWN and e.key in (pygame.K_RETURN, pygame.K_SPACE, pygame.K_ESCAPE)):
                self.state = "play"
                self.fade = 1.0
                self.grab(True)
            return
        if self.state in ("dead", "win"):
            if (e.type == pygame.KEYDOWN and e.key in (pygame.K_r, pygame.K_RETURN, pygame.K_SPACE)) or e.type == pygame.MOUSEBUTTONDOWN:
                if self.state == "dead":
                    self.respawn()
                else:
                    self.new_game()
                    self.to_title()
            return
        if e.type in (pygame.WINDOWFOCUSLOST, pygame.WINDOWMINIMIZED) and self.state == "play":
            self.state = "pause"            # don't let it get you while you're tabbed out or the screen blinks
            self.menu.open("pause")
            self.grab(False)
            return
        if self.state == "pause":
            self.menu.event(e)
            return
        # ---- playing
        if self.death_t > 0 or self.escaping:
            return
        if self.action is not None:
            self._action_event(e)
            return
        if e.type == pygame.KEYDOWN:
            k = e.key
            if k == pygame.K_ESCAPE:
                self.state = "pause"
                self.menu.open("pause")
                self.grab(False)
            elif k == pygame.K_e:
                self.interact()
            elif k == pygame.K_f:
                self.toggle_mask()
            elif k in (pygame.K_l, pygame.K_q):
                self.toggle_lantern()
            elif k == pygame.K_g:
                self.toggle_cross()
            elif k == pygame.K_SPACE:
                self.slam_door()
            elif k == pygame.K_t:
                self.props.throw(self)
        elif e.type == pygame.MOUSEBUTTONDOWN:
            if e.button == 3:
                self.toggle_mask()
            elif e.button == 1:
                self.interact()
            elif e.button == 2:
                self.toggle_cross()

    def toggle_mask(self):
        p = self.player
        if p.hidden or not p.alive or self.action is not None or p.lantern_anim is not None:
            return
        p.cross_out = False                  # the right hand can't hold both
        r = p.mask_toggle()
        if r == "raise":
            self.audio.play("mask", 0.8)
        elif r == "lower":
            self.audio.play("click", 0.3)

    def toggle_lantern(self):
        """Shut the lantern by hand, or light it with your lighter (it needs oil)."""
        p = self.player
        if not p.alive or self.action is not None or p.lantern_anim is not None or p.mask_state != "off":
            return
        if p.hidden:
            # no room to move in here: just pinch the wick / strike the lighter
            if p.lantern:
                p.lantern = False
                self.audio.play("click", 0.3)
            elif p.fuel > 0:
                p.lantern = True
                self.audio.play("click", 0.3)
            return
        p.cross_out = False
        if p.lantern:
            p.lantern_anim = {"kind": "off", "t": 0.0, "done": False}
        else:
            p.lantern_anim = {"kind": "light" if p.fuel > 0 else "dry", "t": 0.0, "flick": False, "done": False}

    def toggle_cross(self):
        p = self.player
        if not p.has_cross:
            if p.alive and not p.hidden:
                self.msg("You have nothing to ward it off.", 1.5)
            return
        if p.hidden or not p.alive or self.action is not None or p.lantern_anim is not None:
            return
        if p.mask_state != "off":
            return
        p.cross_out = not p.cross_out
        self.audio.play("click", 0.2)

    def update_lantern(self, dt):
        p = self.player
        # raising / lowering the crucifix (eased in game time)
        want = 1.0 if (self.action is None and p.cross_out and p.lantern_anim is None and p.mask_state == "off") else 0.0
        self._cross_k = getattr(self, "_cross_k", 0.0)
        self._cross_k += (want - self._cross_k) * min(1.0, dt * 9)
        la = p.lantern_anim
        if la is not None:
            la["t"] += dt
            t = la["t"]
            if la["kind"] == "off":
                if t >= 0.28 and not la["done"]:
                    la["done"] = True
                    p.lantern = False
                    self.audio.play("lantern_off", 0.6)
                if t >= C.LANTERN_OFF_TIME:
                    p.lantern_anim = None
            else:
                if t >= 0.12 and not la.get("opened"):
                    la["opened"] = True
                    self.audio.play("lighter_open", 0.55)  # the lid flips open with a clink
                if t >= 0.35 and not la["flick"]:
                    la["flick"] = True
                    self.audio.play("lighter_strike", 0.65)   # the flint wheel rasps and the flame catches
                if t >= 0.95 and not la.get("closed"):
                    la["closed"] = True
                    self.audio.play("lighter_close", 0.5)
                if t >= 0.8 and not la["done"]:
                    la["done"] = True
                    if la["kind"] == "light":
                        p.lantern = True
                        self.audio.play("lantern_light", 0.6)     # the wick catches inside the glass
                    else:
                        self.msg("The wick won't catch. Your lantern is dry; find lamp oil.", 3)
                if t >= C.LANTERN_LIGHT_TIME:
                    p.lantern_anim = None
        if p.lantern and self.chapter != "showcase":
            p.fuel = max(0.0, p.fuel - C.LANTERN_BURN * dt)
            if p.fuel <= 0.0:
                p.lantern = False
                self.audio.play("click", 0.3)
                self.msg("Your lantern gutters and dies. You need lamp oil.", 4)

    # ================================================================ interaction
    def _candidates(self):
        lv, p, s = self.level, self.player, self.sector
        if p.hidden:
            return []
        out = []
        for d in lv.drawers:
            if d.sector != s:
                continue
            if d.open > 0.6 and d.content:
                name = {"key": "Take the key", "lockpick": "Take the lockpick", "medicine": "Take the tonic",
                        "fuel": "Take the lamp oil", "cross": "Take the crucifix"}[d.content]
                out.append((d.front(), name, ("take_drawer", d)))
            else:
                out.append((d.front(), "Close the drawer" if d.target > 0.5 else "Open the drawer", ("drawer", d)))
        for d in lv.room_doors:
            if d.sector == s and not d.broken:
                out.append(((d.x, 1.1, d.z), "Close the door" if d.target > 0.5 else "Open the door", ("roomdoor", d)))
        for h in lv.hides:
            if h.sector == s:
                label = {"closet": "Hide in the wardrobe", "bed": "Hide under the bed", "table": "Hide under the table"}[h.kind]
                out.append((h.interact_point(), label, ("hide", h)))
        for it in lv.pickups:
            if it.sector == s and not it.taken:
                label = {"lockpick": "Take the lockpick", "fuel": "Take the lamp oil",
                         "cross": "Take the crucifix"}[it.kind]
                out.append(((it.x, it.y + 0.06, it.z), label, ("pickup", it)))
        out.extend(self.props.candidates(self))
        for n in getattr(lv, "notes", []):
            if n.sector == s:
                out.append(((n.x, n.y + 0.02, n.z), "Read the page" if not n.read else "Read the page again",
                            ("note", n)))
        for g in lv.gems:
            if g.sector == s and not g.taken and not g.shattered:
                out.append(((g.x, g.y + 0.08, g.z), "Take the gem" if not p.gem else "Swap the gems", ("gem", g)))
        d = lv.doors[s]
        if not d.unlocked:
            for lk in d.locks:
                if lk in d.solved:
                    continue
                if lk == "padlock":
                    label = "Take hold of the padlock"
                elif lk == "key":
                    label = "Turn the key in the lock" if s in p.keys else "A keyhole... you have no key"
                elif lk == "lockpick":
                    label = "Pick the old lock" if p.lockpicks else "An old lock... you need a lockpick"
                else:
                    label = "Set the gem in the socket" if p.gem else "An empty socket... a gem belongs here"
                out.append((d.fitting(lk), label, ("lock", (d, lk))))
        return out

    def update_target(self):
        p = self.player
        if p.hidden:
            self.target = ("unhide", None)
            self.prompt = "Leave your hiding place"
            return
        ex, ey, ez = p.x, p.eye, p.z
        lx, ly, lz = p.look_vector()
        best, best_score = None, 1e9
        for (px, py, pz), label, act in self._candidates():
            dx, dy, dz = px - ex, py - ey, pz - ez
            d = math.sqrt(dx * dx + dy * dy + dz * dz)
            if d > 2.1 or d < 1e-3:
                continue
            cosang = (dx * lx + dy * ly + dz * lz) / d
            if cosang < 0.92:
                continue
            score = (1 - cosang) * 10 + d * 0.15
            if act[0] in ("pickup", "gem", "take_drawer"):
                score -= 0.12                    # loose items win over the furniture they sit on
            if score < best_score:
                back = 0.6 if act[0] == "roomdoor" else (0.5 if act[0] == "lock" else 0.15)
                if self.phys.wall_between(ex, ez, px - dx / d * back, pz - dz / d * back):
                    continue
                best, best_score = (label, act), score
        if best:
            self.prompt = best[0]
            self.target = best[1]
        else:
            self.prompt = None
            self.target = None

    def interact(self):
        if not self.target:
            return
        kind, obj = self.target
        p = self.player
        if kind == "unhide":
            hk = p.hidden.kind if p.hidden else "table"
            p.exit_hide()
            self.audio.play({"closet": "wardrobe_out", "bed": "bed_out"}.get(hk, "bed_out"), 0.55)
        elif kind == "drawer":
            obj.target = 0.0 if obj.target > 0.5 else 1.0
            self.audio.play(random.choice(("drawer_open_1", "drawer_open_2") if obj.target > 0.5
                                          else ("drawer_close_1", "drawer_close_2")), 0.6)
        elif kind == "take_drawer":
            self.take_item(obj.content, obj.sector)
            obj.content = None
        elif kind == "roomdoor":
            if obj.target > 0.5:
                r = C.PLAYER_RADIUS + 0.5
                m = self.monster
                if abs(p.x - obj.x) < r and abs(p.z - obj.z) < r:
                    self.msg("Step out of the doorway first.", 1.5)
                    return
                if m.active and abs(m.x - obj.x) < 0.8 and abs(m.z - obj.z) < 0.8:
                    return
                obj.target = 0.0
            else:
                obj.target = 1.0
            obj.slam = False
            self.audio.play(random.choice(("door_open_1", "door_open_2") if obj.target > 0.5
                                          else ("door_close_1", "door_close_2")), 0.6)
        elif kind == "prop":
            self.props.take(obj, self)
        elif kind == "note":
            if not obj.read:
                obj.read = True
                self.stats["notes"] = self.stats.get("notes", 0) + 1
            self.reading = obj
            self.state = "read"
            self.audio.play("drawer", 0.35)
        elif kind == "hide":
            self.stats['hid'] = self.stats.get('hid', 0) + 1
            self.monster.on_player_hides(p, obj)   # checked before you vanish inside
            p.enter_hide(obj)
            self.audio.play({"closet": "wardrobe_in", "bed": "bed_in"}.get(obj.kind, "bed_in"), 0.5)
        elif kind == "pickup":
            obj.taken = True
            self.take_item(obj.kind, obj.sector)
        elif kind == "gem":
            if p.gem:
                old = p.gem
                old.taken = False
                old.x, old.z = obj.x, obj.z
                p.gem = obj
                obj.taken = True
                self.msg("You set down one gem and take the other.")
            else:
                p.gem = obj
                obj.taken = True
                self.msg("You take the gem. Is it the true one?")
            self.audio.play("pickup", 0.6)
        elif kind == "lock":
            self.begin_lock(*obj)

    def take_item(self, kind, sector):
        p = self.player
        self.audio.play("pickup", 0.7)
        if kind == "key":
            p.keys.add(sector)
            self.msg("A heavy brass key. It must fit the sealed door.")
        elif kind == "lockpick":
            p.lockpicks += 1
            self.msg("A lockpick (%d carried)" % p.lockpicks)
        elif kind == "medicine":
            p.health = min(C.MAX_HEALTH, p.health + C.MEDICINE_HEAL)
            self.msg("You drink the bitter tonic. Your wounds ease.")
        elif kind == "fuel":
            p.fuel = min(C.LANTERN_FUEL_MAX, p.fuel + C.FUEL_PICKUP)
            self.msg("You pour the lamp oil into your lantern.")
        elif kind == "cross":
            p.has_cross = True
            # there is only ever one: the crucifixes waiting in the other sectors vanish
            for it in self.level.pickups:
                if it.kind == "cross":
                    it.taken = True
            for d in self.level.drawers:
                if d.content == "cross":
                    d.content = None
            self.msg("An old iron crucifix. Hold it out with G when the thing comes for you.", 6)

    # ================================================================ the sealed door: lock actions
    def begin_lock(self, door, lock):
        p = self.player
        if p.mask_state != "off":
            p.mask_off_now()
        if lock == "key" and door.sector not in p.keys:
            self.msg("It wants a key. Search the drawers of cabinets, dressers and nightstands.")
            return
        if lock == "lockpick" and p.lockpicks <= 0:
            self.msg("You have nothing to pick it with. Look for lockpicks.")
            return
        if lock == "gem" and not p.gem:
            self.msg("An empty socket. One of the gems in this place belongs here.")
            return
        fx, fy, fz = door.fitting(lock)
        a = {"kind": lock, "door": door, "t": 0.0, "phase": "reach", "fit": (fx, fy, fz),
             "start": (p.x, p.z), "stand": (fx - {"gem": 0.55, "key": 0.46}.get(lock, 0.62), fz)}
        if lock == "padlock":
            a["digits"] = [random.randint(0, 9) for _ in range(4)]
            a["anim"] = [0.0] * 4
            a["sel"] = 0
            a["shake"] = 0.0
            self.audio.play("click", 0.5)
        elif lock == "lockpick":
            a["phase"] = "crouch"
        self.action = a

    def _action_event(self, e):
        a = self.action
        if a["kind"] == "padlock" and a["phase"] == "hold":
            if e.type == pygame.KEYDOWN:
                k = e.key
                if k in (pygame.K_a, pygame.K_LEFT):
                    a["sel"] = (a["sel"] - 1) % 4
                    self.audio.play("click", 0.15)
                elif k in (pygame.K_d, pygame.K_RIGHT):
                    a["sel"] = (a["sel"] + 1) % 4
                    self.audio.play("click", 0.15)
                elif k in (pygame.K_w, pygame.K_UP):
                    self._spin_dial(a, 1)
                elif k in (pygame.K_s, pygame.K_DOWN):
                    self._spin_dial(a, -1)
                elif k in (pygame.K_e, pygame.K_RETURN, pygame.K_SPACE):
                    a["phase"], a["t"] = "pull", 0.0
                    a["correct"] = "".join(map(str, a["digits"])) == a["door"].code
                elif k in (pygame.K_ESCAPE, pygame.K_q):
                    a["phase"], a["t"] = "release", 0.0
            elif e.type == pygame.MOUSEWHEEL:
                self._spin_dial(a, 1 if e.y > 0 else -1)
            elif e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
                a["phase"], a["t"] = "pull", 0.0
                a["correct"] = "".join(map(str, a["digits"])) == a["door"].code
        elif a["kind"] == "lockpick" and a["phase"] == "picking":
            if e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE:
                self._end_lockpick()

    def _spin_dial(self, a, d):
        i = a["sel"]
        if abs(a["anim"][i]) > 0.35:
            return                           # still turning; one click at a time
        a["digits"][i] = (a["digits"][i] + d) % 10
        a["anim"][i] = -float(d)
        self.audio.play("click", 0.35)

    def _end_lockpick(self):
        self.lockpick = None
        a = self.action
        a["phase"], a["t"] = "getup", 0.0

    def update_action(self, dt):
        a = self.action
        p = self.player
        a["t"] += dt
        t = a["t"]
        door = a["door"]
        # walk the player into position and aim the camera at the fitting
        sx, sz = a["start"]
        tx, tz = a["stand"]
        k = ease(min(1.0, t / 0.45)) if a["phase"] in ("reach", "crouch") else 1.0
        if a["phase"] in ("reach", "crouch"):
            p.x, p.z = M.lerp(sx, tx, k), M.lerp(sz, tz, k)
        fx, fy, fz = a["fit"]
        want_yaw = math.atan2(fx - p.x, -(fz - p.z))
        eye = p.eye
        want_pitch = math.atan2(fy - eye, max(0.05, math.hypot(fx - p.x, fz - p.z)))
        if a["kind"] == "padlock" and a["phase"] in ("hold", "pull", "open", "drop", "release"):
            want_pitch = -0.12                 # look down at the lock in your hands
        p.yaw += M.angle_diff(want_yaw, p.yaw) * min(1.0, dt * 7)
        p.pitch += (want_pitch - p.pitch) * min(1.0, dt * 7)

        kind, ph = a["kind"], a["phase"]
        if kind == "padlock":
            for i in range(4):
                v = a["anim"][i]
                step = dt / C.DIAL_TURN_TIME
                a["anim"][i] = 0.0 if abs(v) <= step else v - math.copysign(step, v)
            a["shake"] = max(0.0, a["shake"] - dt)
            if ph == "reach" and t > 0.5:
                a["phase"], a["t"] = "hold", 0.0
            elif ph == "pull" and t > 0.3:
                if a["correct"]:
                    a["phase"], a["t"] = "open", 0.0
                    self.audio.play("click", 1.0)
                else:
                    a["phase"], a["t"] = "hold", 0.0
                    a["shake"] = 0.35
                    self.audio.play("click", 0.9)
                    self.audio.play("scrape", 0.5)
                    self.msg("The shackle holds fast.", 1.5)
            elif ph == "open" and t > 0.45:
                a["phase"], a["t"] = "drop", 0.0
            elif ph == "drop" and t > 0.55:
                self.audio.play("crash", 0.25)
                self.action = None
                self.solve_lock(door, "padlock")
            elif ph == "release" and t > 0.35:
                self.action = None
        elif kind == "key":
            if ph == "reach" and t > 0.7:
                a["phase"], a["t"] = "insert", 0.0
                self.audio.play("scrape", 0.6)
            elif ph == "insert" and t > 0.8:
                a["phase"], a["t"] = "turn", 0.0
                a["ticks"] = 0
            elif ph == "turn":
                u = t / C.KEY_TURN_TIME
                stage = 0 if u < 0.3 else (1 if u < 0.72 else 2)
                if stage > a["ticks"]:
                    a["ticks"] = stage
                    if stage == 1:
                        self.audio.play("scrape", 0.4)     # it catches
                    else:
                        self.audio.play("drawer_close_1", 0.7)   # the bolt shoots back with a clunk
                        self.shake = max(self.shake, 0.25)
                if t > C.KEY_TURN_TIME:
                    a["phase"], a["t"] = "done", 0.0
                    self.audio.play("click", 1.0)
                    door.key_in = 1.0
            elif ph == "done" and t > 0.35:
                self.action = None
                self.solve_lock(door, "key")
        elif kind == "lockpick":
            if ph == "crouch" and t > 0.6:
                a["phase"], a["t"] = "hands", 0.0
            elif ph == "hands" and t > 0.75:
                a["phase"], a["t"] = "picking", 0.0
                self.lockpick = LockpickUI(door, p, door.sector)
                self.mouse_dx = 0.0
            elif ph == "picking":
                keys = pygame.key.get_pressed()
                tension = keys[pygame.K_d] or keys[pygame.K_RIGHT] or pygame.mouse.get_pressed()[0]
                ev = self.lockpick.update(dt, self.mouse_dx, tension)
                self.mouse_dx = 0.0
                if ev == "scrape" and random.random() < dt * 8:
                    self.audio.play("scrape", 0.4)
                elif ev == "snap":
                    p.lockpicks -= 1
                    self.audio.play("snap", 0.9)
                    self.msg("The pick snaps! (%d left)" % p.lockpicks)
                    if p.lockpicks <= 0:
                        self._end_lockpick()
                elif ev == "open":
                    self.audio.play("click", 1.0)
                    a["solved"] = True
                    self._end_lockpick()
            elif ph == "getup" and t > 0.5:
                self.action = None
                if a.get("solved"):
                    self.solve_lock(door, "lockpick")
        elif kind == "gem":
            if ph == "reach" and t > 0.65:
                a["phase"], a["t"] = "press", 0.0
            elif ph == "press" and t > 0.45:
                self.action = None
                g = p.gem
                p.gem = None
                if g.real:
                    door.gem_set = True
                    door.gem_flash = 1.0
                    self.audio.play("pickup", 1.0)
                    self.solve_lock(door, "gem")
                else:
                    g.shattered = True
                    p.damage(C.FAKE_GEM_DAMAGE)
                    self.damage_flash = 1.0
                    self.shake = 0.6
                    self.audio.play("shatter", 1.0)
                    self.monster.hear(p.x, p.z, C.FAKE_GEM_NOISE)
                    self.msg("The false gem bursts into shards!")

    def solve_lock(self, door, lock):
        door.solved.add(lock)
        self.audio.play("click", 1.0)
        left = len(door.locks) - len(door.solved)
        if door.unlocked:
            door.opening = True
            if door.sector == C.NUM_SECTORS - 1:
                self.scares.finale()
            self.audio.play("door", 1.0)
            self.monster.hear(door.x, door.z, 14)
            self.msg("The great doors grind open. Stairs lead upward...", 5)
        else:
            self.msg("%s undone. %d lock%s remain%s." % (LOCK_NAMES[lock], left, "s" if left > 1 else "",
                                                       "" if left > 1 else "s"))

    # ================================================================ death / respawn
    def kill_player(self, monster):
        p = self.player
        if not p.alive:
            return
        if p.has_cross and p.cross_out and not p.hidden:
            # it seizes you... and the crucifix burns it
            p.has_cross = False
            p.cross_out = False
            self.cross_used = True
            monster.flee(p)
            self.audio.solo("crossscream", 0.85)        # it screams in agony and scrambles away
            self.hush_t = 2.5                            # let the scream play on its own
            self.shake = 1.0
            self.white = 0.0
            self.cross_flash = 1.0
            self.dread = 1.0
            self.msg("The crucifix sears its claws! It shrieks and flees. The crucifix crumbles to rust.", 5)
            return
        p.alive = False
        p.mask_off_now()
        self.death_t = 3.2
        self.kill_cut = False
        self.action = None
        self.lockpick = None
        self.stats['deaths'] = self.stats.get('deaths', 0) + 1
        self.audio.solo("kill", 0.8)                    # it screams in your face, and nothing else
        self.hush_t = 3.0
        self.shake = 1.0
        if p.hidden:
            p.exit_hide()

    KILL_TIME = 3.2

    def update_kill(self, dt):
        """It seizes you, lifts you off your feet, twists its head and drags your face into its mouth.
        Then nothing but the sound."""
        p, m = self.player, self.monster
        e = self.KILL_TIME - max(0.0, self.death_t)            # seconds since it caught you
        dx, dz = m.x - p.x, m.z - p.z
        dist = math.hypot(dx, dz) or 1.0
        want_d = 1.0 if e < 0.35 else 1.0 - 0.12 * min(1.0, (e - 0.35) / 1.0)
        k = min(1.0, dt * (9 if e < 0.35 else 4))
        m.x -= dx / dist * (dist - want_d) * k
        m.z -= dz / dist * (dist - want_d) * k
        m.yaw = math.atan2(p.x - m.x, -(p.z - m.z))
        m.reach = 1.0
        want_yaw = math.atan2(m.x - p.x, -(m.z - p.z))
        p.yaw += M.angle_diff(want_yaw, p.yaw) * min(1.0, dt * 14)
        lift = 0.0 if e < 0.35 else min(1.0, (e - 0.35) / 0.6)
        self.cam_lift = 0.26 * (lift * lift * (3 - 2 * lift))             # your feet leave the floor
        pull = 0.0 if e < 1.35 else min(1.0, (e - 1.35) / 0.45)
        self.cam_push = 0.36 * pull * pull                                  # ...towards its mouth
        mouth_y, mouth_fwd = 1.96, 0.29                                     # where its mouth is (measured from the model)
        eye_y = p.eye + self.cam_lift
        want_pitch = 0.3 if e < 0.35 else math.atan2(mouth_y - eye_y, max(0.15, dist - mouth_fwd - self.cam_push))
        p.pitch += (want_pitch - p.pitch) * min(1.0, dt * 6)
        self.cam_roll = 0.0 if e < 0.6 else 0.1 * min(1.0, (e - 0.6) / 0.8)
        z = min(1.0, e / 1.8)
        self.proj = M.perspective(C.FOV - 26.0 * z, self.w / self.h, C.NEAR, C.FAR)
        self.shake = max(self.shake, 0.25 + 0.5 * pull)
        if e >= 1.8 and not self.kill_cut:
            self.kill_cut = True                                            # hard cut to black
            self.audio.solo("kill_crunch", 1.0)
            self.hush_t = 2.0
        self._kill_e = e

    def respawn(self):
        self.player.held = None
        self.cam_lift = self.cam_push = self.cam_roll = 0.0
        self.kill_cut = False
        self.apply_settings()
        p = self.player
        x, z, yaw = self.checkpoint
        p.x, p.z = x, z
        p.health = C.MAX_HEALTH
        p.alive = True
        p.hidden = None
        p.mask_off_now()
        p.mask_worn = 0.0
        p.stamina = C.STAMINA_MAX
        p.yaw, p.pitch = yaw, 0.0
        self.cam_floor = self.level.floor_at(x, z)
        self.monster.spawn(self.sector, p.x, p.z, delay=C.MONSTER_SPAWN_DELAY[self.sector])
        if self.arena:
            self._arena_monster()
            for it in self.level.pickups:
                if it.kind == "cross":
                    it.taken = False          # a fresh crucifix on the table each time you die
            p.has_cross = False
            p.cross_out = False
        self.state = "play"
        self.fade = 1.0
        self.dread = 0.0
        self.death_t = 0.0
        self.action = None
        self.lockpick = None
        self.grab(True)
        self.msg("You wake where you last felt safe...", 4)

    # ================================================================ update
    def update(self, dt):
        self.t += dt
        self._last_dt = dt
        if dt > 0:
            self._fps += (1.0 / dt - self._fps) * min(1.0, dt * 3.0)
        if self.state != "play":
            self.audio.stop_all_loops()
            self.flicker_t = max(0.0, getattr(self, "flicker_t", 0.0) - dt)
            if self.state == "menu":
                self.update_title(dt)
            elif self.state == "intro":
                self.intro_t += dt
            self.update_look(dt)
            return
        p = self.player
        self.audio.set_loop("ambient", 0.0)          # the depth's own background sound plays instead
        self.update_look(dt)
        self.play_time += dt
        self.fade = max(0.0, self.fade - dt * 0.8)
        self.damage_flash = max(0.0, self.damage_flash - dt * 1.5)
        self.shake = max(0.0, self.shake - dt * 1.5)
        self.title_t = max(0.0, self.title_t - dt)
        for m in self.messages:
            m[1] -= dt
        self.messages = [m for m in self.messages if m[1] > 0]

        # floor height (stairs) - the camera eases up each step
        floor = self.level.floor_at(p.x, p.z)
        self.cam_floor += (floor - self.cam_floor) * min(1.0, dt * 12)
        p.eye_abs = self.cam_floor + p.eye

        # --- dying: the monster's face fills the screen
        if self.death_t > 0:
            self.death_t -= dt
            self.update_kill(dt)
            if self.death_t <= 0:
                self.state = "dead"
                self.grab(False)
                self.apply_settings()
                self.cam_lift = self.cam_push = self.cam_roll = 0.0
            return

        keys = pygame.key.get_pressed()
        inputs = {
            "forward": keys[pygame.K_w] or keys[pygame.K_UP],
            "back": keys[pygame.K_s] or keys[pygame.K_DOWN],
            "left": keys[pygame.K_a] or keys[pygame.K_LEFT],
            "right": keys[pygame.K_d] or keys[pygame.K_RIGHT],
            "sprint": keys[pygame.K_LSHIFT] or keys[pygame.K_RSHIFT],
            "crouch": keys[pygame.K_LCTRL] or keys[pygame.K_c],
        }
        if self.action is not None:
            for k in inputs:
                inputs[k] = False
            if self.action["kind"] == "lockpick" and self.action["phase"] != "getup":
                inputs["crouch"] = True
            if self.action["kind"] == "key" and self.action["phase"] != "done":
                inputs["stoop"] = True                   # you stoop to look at the keyhole
        hp_before = p.health
        moved = p.update(dt, inputs, self.phys)
        self.update_lantern(dt)
        self.cross_flash = max(0.0, self.cross_flash - dt * 1.2)
        if self.action is not None:
            self.update_action(dt)

        self.step_acc += moved
        stride = 1.6 if p.sprinting else 1.2
        if self.step_acc > stride:
            self.step_acc = 0.0
            if not p.crouch:
                self.audio.play("step", 0.8 if p.sprinting else 0.4)
                self.player_noise(p.x, p.z, C.SPRINT_NOISE if p.sprinting else C.WALK_NOISE)
        self.props.update(dt, self, moved)
        self.twists.update(dt, moved)
        if self.chapter != "showcase":
            self.scares.update(dt)
        if self.pending_steps:                   # footsteps running past behind you (a scare)
            left = []
            for (t, x, z) in self.pending_steps:
                if t <= 0:
                    self.audio.play3d("step", x - p.x, z - p.z, p.yaw, 20, 1.0, 0.0)
                else:
                    left.append((t - dt, x, z))
            self.pending_steps = left
        self.throw_anim = max(0.0, self.throw_anim - dt)
        self.flicker_t = max(0.0, self.flicker_t - dt)
        self.trail_t -= dt
        if self.trail_t <= 0 and p.alive:
            self.trail_t = 1.0
            self.trail.append((self.t, p.x, p.z))

        if p.mask_vis > 0.6:
            lx, ly, lz = p.look_vector()
            for c in self.level.clues:
                if c.sector != self.sector:
                    continue
                found = p.found_digits.setdefault(c.sector, {})
                if c.index in found:
                    continue
                dx, dy, dz = c.x - p.x, c.y - p.eye, c.z - p.z
                d = math.sqrt(dx * dx + dy * dy + dz * dz)
                if d < 7 and (dx * lx + dy * ly + dz * lz) / d > 0.75 and \
                        not self.phys.wall_between(p.x, p.z, c.x + c.nx * 0.3, c.z + c.nz * 0.3):
                    found[c.index] = c.digit
                    self.msg("A mark burns upon the wall:  %s  =  %s" % (ROMAN[c.index], c.digit), 4)
                    self.audio.play("pickup", 0.4)
        if p.mask_on and p.mask_worn > C.MASK_SAFE_TIME and int((p.mask_worn - dt) * 2) != int(p.mask_worn * 2):
            self.audio.play("hurt", 0.5)

        self.update_chandeliers(dt)
        self.update_doors(dt)
        for d in self.level.drawers:
            if d.sector == self.sector and d.open != d.target:
                d.open += (d.target - d.open) * min(1.0, dt * 8)
                if abs(d.open - d.target) < 0.01:
                    d.open = d.target

        self.monster.update(dt, p, self)
        m = self.monster
        self.props.monster_contacts(m, self, dt)
        if m.step_flag:
            self._mstep = getattr(self, "_mstep", 0) + 1
            loud = 0.6 if m.state in ("chase", "room_hunt", "flee") else 0.45
            self.sound_at("mstep", m.x, m.z, 28, loud)
            self.twists.monster_step(m)
            self._drag_t = 0.4                              # then the dragged leg and chain follow
        if getattr(self, "_drag_t", 0) > 0:
            self._drag_t -= dt
            if self._drag_t <= 0:
                self.sound_at("drag", m.x, m.z, 22, 0.45)

        # ---- up the stairs into the next sector (each sealed door is a checkpoint)
        s = self.level.sector_at(p.x)
        if s > self.sector:
            self.sector = s
            ey = self.level.doors[s - 1].z
            self.checkpoint = (self.level.ox(s) + 1.5, ey, math.pi / 2)
            self.monster.spawn(s, p.x, p.z, delay=C.MONSTER_SPAWN_DELAY[s])
            self.title_t = 7.0
            n = len(self.level.doors[s].locks)
            extra = {2: "This door also wants a key. Search the drawers.",
                     3: "An old lock bars this door too. Find lockpicks.",
                     4: "The last door wants a gem. Only one is true; the mask will tell."}[n]
            self.msg(extra, 7)
            if s == 2:
                self.msg("Scratches on every closet door here. It has learned to look inside. Don't hide where it lost you.", 9)
            elif s == 1:
                self.msg("Bones carpet these halls. They crack underfoot. Crouch to cross them quietly.", 9)
            elif s == 3:
                self.msg("The Keep. Its torches still burn... for now.", 8)
            self.scares.new_sector()
            self.checkpoint_save()
        # ---- the last stairs: climbing into the light
        if self.sector == C.NUM_SECTORS - 1 and self.level.on_stairs(p.x, p.z) and \
                p.x > self.level.stair_x0(self.sector) + 6.0 and not self.escaping:
            self.escaping = True
            self.monster.state = "dormant"
            self.monster.dormant_t = 1e9
            self.audio.stop_all_loops()
        if self.escaping:
            self.white = min(1.0, self.white + dt / 3.0)
            p.update(dt, {"forward": True, "back": False, "left": False, "right": False, "sprint": False,
                          "crouch": False}, self.phys)
            p.pitch += (0.2 - p.pitch) * min(1.0, dt * 2)
            if self.white >= 1.0:
                self.state = "win"
                self.grab(False)
                MN.clear_save()
                best = self.settings.get("best_time")
                self.stats["new_best"] = best is None or self.play_time < best
                if self.stats["new_best"]:
                    self.settings["best_time"] = self.play_time
                    MN.save_settings(self.settings)
            return

        if p.health < hp_before - 0.5 and p.health < self.last_health:
            self.damage_flash = min(1.0, self.damage_flash + (hp_before - p.health) / 30)
        self.last_health = p.health
        if p.health <= 0 and p.alive:
            p.alive = False
            self.death_t = 1.5
            self.action = None
            self.lockpick = None
            self.audio.play("hurt", 1.0)
            if p.hidden:
                p.exit_hide()

        self.update_dread(dt)
        self.update_mask_sight(dt)
        if self.action is None:
            self.update_target()
        else:
            self.prompt = None

    def update_dread(self, dt):
        p, m = self.player, self.monster
        target = 0.0
        growl = 0.0
        if m.active:
            d = math.hypot(m.x - p.x, m.z - p.z)
            room_p = self.level.room_at(p.x, p.z)
            same_room = room_p is not None and room_p is self.level.room_at(m.x, m.z)
            if m.state == "flee":
                pass
            elif same_room or m.state == "stare":
                target = 1.0
            elif d < C.DREAD_DIST:
                visible = not self.phys.wall_between(p.x, p.z, m.x, m.z)
                target = (1 - d / C.DREAD_DIST) * (1.0 if visible else 0.55)
            if m.state in ("chase", "room_hunt"):
                target = max(target, 0.6)
            growl = max(0.0, 1 - d / 14) * (0.6 if m.hunting else 0.25)
        rate = C.DREAD_FADE_IN if target > self.dread else C.DREAD_FADE_OUT
        self.dread += (target - self.dread) * min(1.0, dt * rate)
        lowhp = max(0.0, 1 - p.health / 35)
        # your own breathing, through the nose, too scared to open your mouth. Only ONE plays at a time:
        #   near -> shaky breaths (a); very near -> quick shallow breaths (c); hiding while it's near -> held breath (b)
        if not hasattr(self, "_bv"):
            self._bv = {"breath_a": 0.0, "breath_b": 0.0, "breath_c": 0.0}
            self._bstate, self._bpend, self._bpend_t = None, None, 0.0
        dr = self.dread if p.alive else 0.0
        if dr < 0.08:
            want = None
        elif p.hidden is not None:
            want = "breath_b"
        elif dr > (0.65 if self._bstate == "breath_c" else 0.75):     # hysteresis: no flicker at the edge
            want = "breath_c"
        else:
            want = "breath_a"
        if want != self._bstate:                       # must hold for a moment before switching
            if want != self._bpend:
                self._bpend, self._bpend_t = want, 0.0
            self._bpend_t += dt
            if self._bpend_t > (0.15 if want == "breath_b" else 0.5):
                self._bstate = want
        else:
            self._bpend = None
        cur = self._bstate
        others_quiet = all(v < 0.03 for k, v in self._bv.items() if k != cur)
        for nm in self._bv:
            if nm == cur and others_quiet:             # fade the old one out first, then this one in
                level = {"breath_a": 0.42, "breath_b": 0.38, "breath_c": 0.45}[nm] * min(1.0, 0.35 + dr)
                self._bv[nm] += (level - self._bv[nm]) * min(1.0, dt * 2.0)
            elif nm != cur:
                self._bv[nm] = max(0.0, self._bv[nm] - dt * 1.6)
            self.audio.set_loop(nm, self._bv[nm])
        self.audio.set_loop("heart", max(min(1.0, self.dread * 0.85), lowhp * 0.4))
        if getattr(self, "hush_t", 0.0) > 0:
            self.hush_t -= dt
            for nm in ("breath_a", "breath_b", "breath_c", "heart", "wheeze", "groanl", "growl"):
                self.audio.loop3d(nm, 99, 0, 0, 1, 0, 0) if nm in ("wheeze", "groanl", "growl") else self.audio.set_loop(nm, 0.0)
            for k in self._bv:
                self._bv[k] = 0.0
            return
        # the monster is never silent: you can always hear roughly where it is
        if m.active and m.sector == self.sector:
            occ = self.occlusion(m.x, m.z)
            dx, dz = m.x - p.x, m.z - p.z
            hunting = m.state in ("chase", "room_hunt")
            wheeze = 0.6 if m.state == "stare" else (0.55 if hunting else 0.45)
            self.audio.loop3d("wheeze", dx, dz, p.yaw, 26, wheeze, occ)
            self.audio.loop3d("groanl", dx, dz, p.yaw, 30, 0.0, occ)
            self.audio.loop3d("growl", dx, dz, p.yaw, 22, 0.0, occ)   # growls are one-shots now
        else:
            for nm in ("wheeze", "groanl", "growl"):
                self.audio.loop3d(nm, 99, 0, 0, 1, 0, 0)

    def update_mask_sight(self, dt):
        """Through the mask you can faintly make out the monster through walls when it is close.
        Look straight at it for too long and it senses you looking and comes for you."""
        p, m = self.player, self.monster
        if not hasattr(self, "ghost_k"):
            self.ghost_k, self.gaze_t, self.sensed = 0.0, 0.0, False
            self.ghost_pos = (m.x, m.z)
        on = p.mask_state == "on" and p.alive and self.state == "play"
        d = math.hypot(m.x - p.x, m.z - p.z)
        can = on and m.active and m.sector == self.sector and m.state != "flee" and d < C.MASK_SIGHT_RANGE
        target = (1 - d / C.MASK_SIGHT_RANGE) ** 0.8 * 0.21 if can else 0.0
        self.ghost_k += (target - self.ghost_k) * min(1.0, dt * (3.0 if target > self.ghost_k else 6.0))
        # the outline lags a little behind where it really is: you see roughly, not exactly
        gx, gz = self.ghost_pos
        k = min(1.0, dt * 2.5)
        self.ghost_pos = (gx + (m.x - gx) * k, gz + (m.z - gz) * k)
        if abs(gx - m.x) + abs(gz - m.z) > 4:
            self.ghost_pos = (m.x, m.z)
        if not on:
            self.gaze_t, self.sensed = 0.0, False
            return
        looking = False
        if can and d > 0.1:
            want = math.atan2(m.x - p.x, -(m.z - p.z))
            looking = abs(M.angle_diff(want, p.yaw)) < C.MASK_SIGHT_CONE
        if looking:
            self.gaze_t += dt
        else:
            self.gaze_t = max(0.0, self.gaze_t - dt * 1.5)
        if self.gaze_t >= C.MASK_SIGHT_GAZE and not self.sensed:
            self.sensed = True
            m.hear(p.x, p.z, 999.0)                      # it knows where you are and comes to look
            self.sound_at("growl", m.x, m.z, 30, 0.7)
            self.msg("It felt you watching.", 3.0)

    def slam_candidate(self):
        """The open door you could slam shut right now without turning round (you just ran through it)."""
        p, m = self.player, self.monster
        if not p.alive or p.hidden or self.action is not None:
            return None
        best, bd = None, C.DOOR_SLAM_RANGE
        r = C.PLAYER_RADIUS + 0.5
        for d in self.level.room_doors:
            if d.sector != self.sector or d.broken or d.target < 0.5:
                continue
            if abs(p.x - d.x) < r and abs(p.z - d.z) < r:
                continue                                   # you're standing in the doorway
            if m.active and abs(m.x - d.x) < 0.8 and abs(m.z - d.z) < 0.8:
                continue                                   # it's already in the doorway
            dist = math.hypot(p.x - d.x, p.z - d.z)
            if dist < bd and not self.phys.wall_between(p.x, p.z, d.x, d.z):
                best, bd = d, dist
        return best

    def slam_door(self):
        d = self.slam_candidate()
        if d is None:
            return
        d.target = 0.0
        d.slam = True
        self.stats['slams'] = self.stats.get('slams', 0) + 1
        self.sound_at("door_slam", d.x, d.z, 30, 0.9)
        self.shake = max(self.shake, 0.25)
        self.player_noise(d.x, d.z, 16.0)                # a slammed door is loud: it may come to look

    # ---------------------------------------------------------------- settings / flow
    def apply_settings(self):
        st = self.settings
        AUD.MASTER = 0.65 * st["volume"]
        C.MOUSE_SENS = 0.0022 * st["sensitivity"]
        self.gamma = st["brightness"]
        C.FOV = float(st["fov"])
        self.proj = M.perspective(C.FOV, self.w / self.h, C.NEAR, C.FAR)
        self.proj_vm = M.perspective(min(C.FOV, 80.0), self.w / self.h, 0.01, 10.0)

    def _apply_cross_rule(self):
        if not getattr(C, "CROSS_ENABLED", True):
            lv = self.level
            lv.pickups = [p for p in lv.pickups if p.kind != "cross"]
            for d in lv.drawers:
                if d.content == "cross":
                    d.content = None

    def start_new_descent(self):
        MN.apply_difficulty(self.settings["difficulty"])
        MN.clear_save()
        self.new_game()
        self._apply_cross_rule()
        self.stats = {"deaths": 0, "hid": 0, "glass": 0, "slams": 0, "notes": 0,
                      "notes_total": len(getattr(self.level, "notes", []))}
        self.intro_t = 0.0
        self.state = "intro"
        self.phantom = None
        self.grab(False)

    # ================================================================ test chapters
    CHAPTERS = {
        "monster": "The Monster",
        "doors": "Doors, Marks & Gems",
        "hazards": "Hazards & Objects",
        "showcase": "Showcase",
    }

    def showcase_jump(self, s):
        """Showcase: jump straight to the entrance of depth s."""
        lv, p = self.level, self.player
        s = max(0, min(C.NUM_SECTORS - 1, s))
        if s == 0:
            p.x, p.z = lv.start
            p.yaw = lv.start_yaw
        else:
            p.x, p.z, p.yaw = lv.ox(s) + 1.5, lv.doors[s - 1].z, math.pi / 2
        p.pitch = 0.0
        p.hidden = None
        self.sector = s
        self.checkpoint = (p.x, p.z, p.yaw)
        self.cam_floor = lv.floor_at(p.x, p.z)
        self.title_t = 7.0
        self.fade = 1.0

    def start_chapter(self, which):
        """Jump straight to one part of the game to test it."""
        MN.apply_difficulty("Normal")
        self.chapter = which
        self.arena = which == "monster"
        self.no_monster = which != "monster"
        self.new_game(3)
        self._apply_cross_rule()
        self.stats = {"deaths": 0, "hid": 0, "glass": 0, "slams": 0, "notes": 0,
                      "notes_total": len(getattr(self.level, "notes", []))}
        lv, p = self.level, self.player
        self.messages = []
        self.title_t = 0.0
        if which == "monster":
            self.msg("THE MONSTER: it stands still at the far end. Walk up and touch it to die, or take the", 12)
            self.msg("crucifix from the table, hold it out with G, then touch it.", 12)
        elif which == "doors":
            s = C.NUM_SECTORS - 1
            for i in range(s):
                d = lv.doors[i]
                d.solved = set(d.locks)
                d.open, d.opening = 1.0, True
            self.sector = s
            d = lv.doors[s]
            p.x, p.z, p.yaw = d.face_x - 2.4, d.z, math.pi / 2
            self.checkpoint = (p.x, p.z, p.yaw)
            self.cam_floor = lv.floor_at(p.x, p.z)
            p.keys.add(s)
            p.lockpicks = 3
            p.fuel = C.LANTERN_FUEL_MAX
            self.msg("DOORS: this door has all four locks. You carry its key and three lockpicks.", 16)
            self.msg("Padlock code: %s  (its marks are on the walls of this depth: wear the mask, F)" % d.code, 16)
            self.msg("Gems: on pedestals in this depth. One is true, the other bursts in your hand.", 16)
        elif which == "showcase":
            for d in lv.doors:                    # no exit doors at all: the stairs are open all the way up
                d.solved = set(d.locks)
                d.open, d.opening = 1.0, True
            for c in lv.chandeliers:
                c.state = "idle"
            p.fuel = C.LANTERN_FUEL_MAX
            self.msg("SHOWCASE: no monster, no doors. Walk the whole dungeon, or press 1, 2, 3 or 4 to jump to a depth.", 16)
            self.msg("F1 wireframe   F2 bloom   F3 materials   F4 frame rate and GPU", 16)
        elif which == "hazards":
            sx, sz = lv.start
            chs = [c for c in lv.chandeliers if c.sector == 0]
            if chs:
                c = min(chs, key=lambda c: math.hypot(c.x - sx, c.z - sz))
                for k in range(16):
                    a = k * math.pi / 8
                    x, z = c.x + math.cos(a) * 3.2, c.z + math.sin(a) * 3.2
                    cx, cy = lv.cell_of(x, z)
                    if lv.is_floor(cx, cy) and not lv.blocked(cx, cy):
                        p.x, p.z = x, z
                        p.yaw = math.atan2(c.x - p.x, -(c.z - p.z))
                        break
            self.checkpoint = (p.x, p.z, p.yaw)
            self.cam_floor = lv.floor_at(p.x, p.z)
            self.msg("HAZARDS: walk under the chandelier ahead. It creaks, then falls and shatters.", 16)
            self.msg("Shove barrels and tables, sprint into them, knock glass off, pick up a bottle (E), throw it (T).", 16)
            self.msg("Hide in wardrobes and beds, open drawers and doors. Wear the mask (F) too long and it burns.", 16)
        self.state = "play"
        self.fade = 1.0
        self.phantom = None
        self.grab(True)

    def continue_game(self):
        sv = MN.load_save()
        if sv is None:
            return self.start_new_descent()
        self.settings["difficulty"] = sv.get("difficulty", "Normal")
        MN.apply_difficulty(self.settings["difficulty"])
        self.new_game(sv["seed"])
        self._apply_cross_rule()
        s = sv["sector"]
        lv, p = self.level, self.player
        for i in range(s):                      # the doors you already opened stay open
            d = lv.doors[i]
            d.solved = set(d.locks)
            d.open, d.opening = 1.0, True
        self.sector = s
        if s > 0:
            ey = lv.doors[s - 1].z
            self.checkpoint = (lv.ox(s) + 1.5, ey, math.pi / 2)
            p.x, p.z = self.checkpoint[0], self.checkpoint[1]
            p.yaw = self.checkpoint[2]
            self.cam_floor = lv.floor_at(p.x, p.z)
        p.health = sv.get("health", C.MAX_HEALTH)
        p.fuel = sv.get("fuel", p.fuel)
        p.has_cross = sv.get("cross", False)
        for it in lv.pickups:
            if it.kind == "cross" and (p.has_cross or sv.get("cross_used")):
                it.taken = True
        self.stats = sv.get("stats", {})
        self.play_time = sv.get("time", 0.0)
        self.monster.spawn(s, p.x, p.z, delay=C.MONSTER_SPAWN_DELAY[s])
        self.title_t = 7.0
        self.phantom = None
        self.state = "play"
        self.fade = 1.0
        self.grab(True)

    def checkpoint_save(self):
        p = self.player
        MN.write_save({"seed": self.level.seed, "sector": self.sector, "difficulty": self.settings["difficulty"],
                       "health": p.health, "fuel": p.fuel, "cross": p.has_cross,
                       "cross_used": getattr(self, "cross_used", False),
                       "stats": self.stats, "time": self.play_time})

    def to_title(self):
        self.state = "menu"
        self.menu.open("chapters" if self.test_chapters else "title")
        if self.test_chapters:
            self.chapter = None
            if self.arena:                       # the title drift needs a real dungeon behind it
                self.arena = False
                self.new_game(3)
        self.phantom = None
        self.grab(False)

    def update_title(self, dt):
        """The title screen: a slow drift down a torch-lit hallway in the first depth. Sometimes it is there."""
        lv, p = self.level, self.player
        if getattr(self, "_title_path", None) is None or self._title_path[2] is not lv:
            best = None
            for c in lv.floor_cells(0):
                if not lv.is_hall[c]:
                    continue
                for d in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    n = 0
                    while lv.is_floor(c[0] + d[0] * (n + 1), c[1] + d[1] * (n + 1)) and \
                            lv.is_hall[c[0] + d[0] * (n + 1), c[1] + d[1] * (n + 1)] and n < 20:
                        n += 1
                    if best is None or n > best[2]:
                        best = (c, d, n)
            self._title_path = (best[0], best[1], lv, best[2])
            self._title_ph = 6.0
        c, d, _, n = self._title_path
        u = (0.5 - 0.5 * math.cos(self.t * 0.045)) * max(1.0, n - 9)
        p.x, p.z = c[0] + 0.5 + d[0] * u, c[1] + 0.5 + d[1] * u
        p.yaw = math.atan2(d[0], -d[1]) + 0.06 * math.sin(self.t * 0.21)
        p.pitch = -0.04 + 0.03 * math.sin(self.t * 0.17)
        self.sector = 0
        self.cam_floor = lv.floor_at(p.x, p.z)
        p.eye_abs = self.cam_floor + p.eye
        p.lantern = True
        # the glimpse: it stands far down the hall, takes a few steps towards you, the flames gutter, it's gone
        self._title_ph -= dt
        if self.phantom is None and self._title_ph <= 0:
            fx, fz = p.x + d[0] * 6.5, p.z + d[1] * 6.5
            if lv.is_floor(int(fx), int(fz)):
                self.phantom = {"x": fx, "z": fz, "yaw": math.atan2(-d[0], d[1]), "sector": 0, "t": 0.0,
                                "dir": (-d[0], -d[1]), "life": 4.5, "speed": 0.5}
            self._title_ph = 16.0
        self.update_phantom(dt)

    def update_phantom(self, dt):
        ph = self.phantom
        if ph is None:
            return
        ph["t"] += dt
        ph["x"] += ph["dir"][0] * ph["speed"] * dt
        ph["z"] += ph["dir"][1] * ph["speed"] * dt
        if ph["t"] >= ph["life"]:
            self.flicker_t = max(getattr(self, "flicker_t", 0.0), 0.9)
            self.phantom = None

    def _make_bloom(self, w, h):
        self.bloom = [Framebuffer(max(1, w // 4), max(1, h // 4), hdr=True) for _ in range(2)]

    def update_look(self, dt):
        """Blend toward the current depth's colours, fog and light, and its background sound."""
        t = TH.theme(self.sector)
        keys = ("fog_col", "ambient", "torch", "grade")
        if self.look is None:
            self.look = {k: np.array(t[k], dtype=np.float32) for k in keys}
            self.look["fog_mul"], self.look["sat"] = t["fog_mul"], t["sat"]
        k = min(1.0, dt * 0.8)
        for key in keys:
            self.look[key] += (np.array(t[key], dtype=np.float32) - self.look[key]) * k
        for key in ("fog_mul", "sat"):
            self.look[key] += (t[key] - self.look[key]) * k
        loud = 0.85 if getattr(self, "flicker_t", 0) > 0 else 0.55
        for i, th in enumerate(TH.THEMES):
            name = th["ambient_snd"]
            want = loud if i == self.sector and self.state in ("play", "pause", "menu") else 0.0
            v = self.amb_vol.get(name, 0.0)
            v += (want - v) * min(1.0, dt * 0.6)
            self.amb_vol[name] = v
            self.audio.set_loop(name, v)

    def resize(self, w, h):
        """The window changed size (display settings changed, e.g. plugging in a laptop charger)."""
        if w < 64 or h < 64 or (w, h) == (self.w, self.h):     # ignore the in-between sizes of a display change
            return
        old = self.fbo
        try:
            gl.glDeleteFramebuffers(1, [old.fbo])
            gl.glDeleteTextures([old.tex])
            gl.glDeleteRenderbuffers(1, [old.rbo])
        except Exception:
            pass
        self.w, self.h = w, h
        self.fbo = Framebuffer(w, h, hdr=True)
        self._make_bloom(w, h)
        self.ui.w, self.ui.h, self.ui.s = w, h, h / 720.0
        self.ui.proj = M.ortho(0, w, h, 0)
        self.proj = M.perspective(C.FOV, w / h, C.NEAR, C.FAR)
        self.proj_vm = M.perspective(C.FOV, w / h, 0.01, 10.0)

    def player_noise(self, x, z, radius):
        """A noise YOU made: the monster may hear it, it hurries its next prowl, and the prowl remembers it."""
        self.monster.hear(x, z, radius)
        self.last_noise = (x, z, self.t)
        m = self.monster
        if m.state == "wander":
            m.prowl_t -= radius * 0.12

    def prowl_target(self):
        """Where the prowling monster goes: the last noise you made if it's recent, otherwise where you were
        about 20 seconds ago. Never your exact position right now."""
        p, m = self.player, self.monster
        if self.last_noise is not None and self.t - self.last_noise[2] < C.PROWL_NOISE_MEMORY:
            x, z = self.last_noise[0], self.last_noise[1]
        else:
            want = self.t - C.PROWL_TRAIL_AGE
            old = [e for e in self.trail if e[0] <= want]
            e = old[-1] if old else (self.trail[0] if self.trail else (self.t, p.x, p.z))
            x, z = e[1], e[2]
        if self.level.sector_at(x) != m.sector:
            x, z = p.x, p.z
        return x, z

    def prowl_warning(self, m):
        """Five seconds before it comes looking: a distant howl, the flames gutter."""
        p = self.player
        self.audio.play3d("prowl_warning", m.x - p.x, m.z - p.z, p.yaw, 140, 0.9, 0.0)
        self.flicker_t = C.PROWL_WARNING + 0.5
        self.msg("Somewhere in the dark, it stirs...", 3.5)

    def door_impact(self, d, k):
        """The monster rams a door: it shakes in its frame, and so does your view if you're close."""
        p = self.player
        dist = math.hypot(p.x - d.x, p.z - d.z)
        if dist < 9:
            self.shake = max(self.shake, k * (1 - dist / 9))

    def update_chandeliers(self, dt):
        p = self.player
        for c in self.level.chandeliers:
            if c.sector != self.sector:
                continue
            d = math.hypot(c.x - p.x, c.z - p.z)
            if c.state == "idle":
                c.sway = math.sin(self.t * 0.7 + c.x) * 0.03
                if d < C.CHANDELIER_TRIGGER_R and not p.hidden and p.alive and self.chapter != "showcase":
                    c.state = "warn"
                    c.t = 0.0
                    self.sound_at("chandelier_creak", c.x, c.z, 20, 1.0)
            elif c.state == "warn":
                c.t += dt
                c.sway = math.sin(c.t * 50) * 0.08
                if c.t >= C.CHANDELIER_WARN_TIME:
                    c.state = "fall"
                    c.t = 0.0
            elif c.state == "fall":
                c.t += dt
                k = min(1.0, c.t / C.CHANDELIER_FALL_TIME)
                c.y = c.hang_y * (1 - k * k)
                if k >= 1.0:
                    c.state = "down"
                    c.y = 0.0
                    self.sound_at("chandelier_crash", c.x, c.z, 36, 1.0)
                    # glass from the drops sprays across the floor (and crunches underfoot from now on)
                    rr = random.Random(int(c.x * 31 + c.z * 7))
                    for k in range(14):
                        a = rr.uniform(0, 6.283)
                        r = rr.uniform(0.25, 1.9) ** 0.9
                        self.props.shards.append((c.x + math.cos(a) * r, c.z + math.sin(a) * r, c.sector, rr.uniform(0, 6.28)))
                    self.monster.hear(c.x, c.z, C.CHANDELIER_NOISE)
                    self.shake = max(self.shake, 0.5 * max(0.0, 1 - d / 8))
                    if d < C.CHANDELIER_HIT_R and p.alive and not p.hidden:
                        p.damage(C.CHANDELIER_DAMAGE)
                        self.damage_flash = 1.0
                        self.shake = 1.0
                        self.audio.play("hurt", 1.0)
                        self.msg("The chandelier crashes down upon you!")

    def update_doors(self, dt):
        for d in self.level.doors:
            if getattr(d, "gem_flash", 0.0) > 0:
                d.gem_flash = max(0.0, d.gem_flash - dt * 0.8)
            if d.opening and d.open < 1.0:
                d.open = min(1.0, d.open + dt * 0.4)
        for d in self.level.room_doors:
            if d.shake > 0:
                d.shake = max(0.0, d.shake - dt * 2.5)
            if abs(d.sector - self.sector) > 1 or d.open == d.target:
                continue
            speed = 7.0 if getattr(d, "slam", False) else 2.4
            if d.open < d.target:
                d.open = min(d.target, d.open + dt * speed)
            else:
                d.open = max(d.target, d.open - dt * speed)

    # ================================================================ rendering
    def camera(self):
        p = self.player
        bx, by = p.head_bob()
        if self.action is not None:
            bx, by = 0.0, 0.0
        sh = self.dread * 0.6 + self.shake
        t = self.t
        jx = (math.sin(t * 37.0) + math.sin(t * 23.0 + 1.3)) * 0.5
        jy = (math.sin(t * 31.0 + 2.1) + math.sin(t * 19.0)) * 0.5
        yaw = p.yaw + jx * 0.012 * sh
        pitch = p.pitch + jy * 0.012 * sh + by * 0.3
        roll = math.sin(t * 1.3) * 0.03 * self.dread + jx * 0.01 * sh + getattr(self, "cam_roll", 0.0)
        if p.hidden and self.dread > 0.25:
            # hiding while it's close: you tremble, and every held breath shudders
            k = (self.dread - 0.25) / 0.75
            pitch += (math.sin(t * 2.2) * 0.010 + math.sin(t * 47.0) * 0.004) * k
            yaw += math.sin(t * 41.0 + 0.7) * 0.004 * k
            roll += math.sin(t * 1.7) * 0.012 * k
        rx, rz = math.cos(p.yaw), math.sin(p.yaw)
        fx, fz = p.forward()
        push = getattr(self, "cam_push", 0.0)
        eye = np.array([p.x + rx * bx + jx * 0.02 * sh + fx * push,
                        self.cam_floor + p.eye + by + getattr(self, "cam_lift", 0.0),
                        p.z + rz * bx + jy * 0.02 * sh + fz * push], dtype=np.float32)
        return eye, M.look_dir(eye, yaw, pitch, roll)

    def gather_lights(self, eye):
        lights = []
        t = self.t
        lv = self.level
        ph = getattr(self, "phantom", None)
        if ph is not None:
            # the torches near it flare as it appears, so you catch it for a moment
            k = min(1.0, ph["t"] / 0.4) * max(0.0, min(1.0, (ph["life"] - ph["t"]) / 0.5))
            fl = k * (0.8 + 0.2 * math.sin(t * 31))
            lights.append((0.0, (ph["x"] - ph["dir"][0] * 0.8, lv.base(ph["sector"]) + 1.9, ph["z"] - ph["dir"][1] * 0.8),
                           (1.4 * fl, 0.7 * fl, 0.35 * fl)))
        for tr in lv.torches:
            if abs(tr.sector - self.sector) > 1 or getattr(tr, "out", False):
                continue
            ly = tr.ly + lv.base(tr.sector)
            d2 = (tr.lx - eye[0]) ** 2 + (tr.lz - eye[2]) ** 2 + (ly - eye[1]) ** 2
            if d2 > 22 * 22:
                continue
            fl = 0.8 + 0.12 * math.sin(t * 11 + tr.phase) + 0.08 * math.sin(t * 23.7 + tr.phase * 2)
            if self.flicker_t > 0:
                fl *= 0.35 + 0.65 * abs(math.sin(t * 17 + tr.phase * 3) * math.sin(t * 5.3 + tr.phase))
            tc = self.look["torch"] if self.look is not None else (1.0, 0.53, 0.22)
            # the light source dances with the flame, so the light on the walls shifts and breathes
            jx = 0.04 * math.sin(t * 7.3 + tr.phase) + 0.02 * math.sin(t * 17.1 + tr.phase * 2)
            jy = 0.05 * math.sin(t * 9.1 + tr.phase * 1.3)
            lights.append((d2, (tr.lx + jx, ly + jy, tr.lz - jx), (1.6 * fl * tc[0], 1.6 * fl * tc[1], 1.6 * fl * tc[2])))
        for c in lv.chandeliers:
            if c.state == "down" or abs(c.sector - self.sector) > 1:
                continue
            cy = c.y + 0.1 + lv.base(c.sector)
            dim_keep = 0.35 if (c.sector == C.NUM_SECTORS - 1 and self.twists.keep_out) else 1.0
            d2 = (c.x - eye[0]) ** 2 + (c.z - eye[2]) ** 2 + (cy - eye[1]) ** 2
            if d2 > 20 * 20:
                continue
            fl = 0.85 + 0.15 * math.sin(t * 9 + c.x)
            if self.flicker_t > 0:
                fl *= 0.35 + 0.65 * abs(math.sin(t * 15 + c.x * 3) * math.sin(t * 4.1 + c.z))
            tc = self.look["torch"] if self.look is not None else (1.0, 0.6, 0.25)
            fl *= dim_keep
            lights.append((d2, (c.x, cy, c.z), (1.0 * fl * tc[0], 1.0 * fl * tc[1], 1.0 * fl * tc[2])))
        for d in lv.doors:
            if d.gem_set and abs(d.sector - self.sector) <= 1:
                gx, gy, gz = d.fitting("gem")
                pulse = 0.75 + 0.25 * math.sin(t * 2.4) + 2.0 * getattr(d, "gem_flash", 0.0)
                gp = (gx - 0.25, gy + lv.base(d.sector), gz)
                d2 = (gp[0] - eye[0]) ** 2 + (gp[1] - eye[1]) ** 2 + (gp[2] - eye[2]) ** 2
                lights.append((d2 * 0.5, gp, (0.8 * pulse, 0.11 * pulse, 0.07 * pulse)))
        if self.sector == C.NUM_SECTORS - 1:
            # daylight pouring down the final stairwell
            d = lv.doors[-1]
            sx = lv.stair_x0(self.sector) + C.STAIR_STEPS * C.STAIR_RUN + C.STAIR_LANDING - 0.6
            sy = lv.base(self.sector) + C.STAIR_STEPS * C.STAIR_RISE + 2.0
            lights.append((0.0, (sx, sy, d.z), (3.6, 3.3, 2.7)))
        lights.sort(key=lambda l: l[0])
        lights = lights[:16]
        return [l[1] for l in lights], [l[2] for l in lights]

    def occlusion(self, x, z):
        p = self.player
        return float(self.phys.walls_between(p.x, p.z, x, z))

    def sound_at(self, name, x, z, maxd=26.0, vol=1.0):
        """A sound from a place in the world: panned, distance-faded and muffled by walls."""
        if getattr(self, "hush_t", 0.0) > 0:            # a scream is playing on its own
            return
        p = self.player
        self.audio.play3d(name, x - p.x, z - p.z, p.yaw, maxd, vol, self.occlusion(x, z))

    def _flame_k(self, phase):
        t = self.t
        fl = 0.8 + 0.12 * math.sin(t * 11 + phase) + 0.08 * math.sin(t * 23.7 + phase * 2)
        if self.flicker_t > 0:
            fl *= 0.35 + 0.65 * abs(math.sin(t * 17 + phase * 3) * math.sin(t * 5.3 + phase))
        return fl

    def draw_flames(self, near):
        """Live flames: three additive layers per flame, each licking, leaning and flickering on its own."""
        lv, t, s = self.level, self.t, self.sector
        B = lv.base
        jobs = []
        for tr in lv.torches:
            if abs(tr.sector - s) > 1 or getattr(tr, "out", False) or not near(tr.x, tr.z, 24):
                continue
            base = M.translate(tr.x, tr.y + B(tr.sector), tr.z) @ M.rot_y(tr.yaw) @ M.translate(*MS.FLAME_TIP)
            jobs.append((base, tr.phase, self._flame_k(tr.phase), 1.0))
        for c in lv.chandeliers:
            if c.state == "down" or abs(c.sector - s) > 1 or not near(c.x, c.z, 24):
                continue
            dim = 0.35 if (c.sector == C.NUM_SECTORS - 1 and self.twists.keep_out) else 1.0
            cm = M.translate(c.x, c.y + B(c.sector), c.z) @ M.rot_x(c.sway) @ M.rot_z(c.sway * 0.7)
            for k, (x, y, z) in enumerate(MS.CANDLE_TOPS):
                ph = c.x + k * 1.7
                jobs.append((cm @ M.translate(x, y, z), ph, self._flame_k(ph) * dim, 0.3))
        if not jobs:
            return
        gl.glEnable(gl.GL_BLEND)
        gl.glBlendFunc(gl.GL_ONE, gl.GL_ONE)
        gl.glDepthMask(gl.GL_FALSE)
        for base, ph, fl, size in jobs:
            for layer, mesh in enumerate(self.m_flame):
                sp = t * (2.0 + layer * 0.9) + ph * (layer + 1)
                sx = size * (1.0 + 0.1 * math.sin(t * 13 + ph + layer))
                sy = size * fl * (1.0 + 0.18 * math.sin(t * 9.3 + ph * 2 + layer) + 0.08 * math.sin(t * 27 + ph))
                lean = 0.12 * math.sin(t * 3.1 + ph) + 0.05 * math.sin(t * 7.7 + ph * 3)
                model = base @ M.rot_x(lean) @ M.rot_z(0.6 * lean) @ M.rot_y(sp) @ M.scale(sx, sy, sx)
                k = (0.55, 0.7, 0.9)[layer] * min(1.0, fl)
                self.draw_obj(mesh, model, (0.0, 0.0, 0.0), k * 1.3)
        gl.glDepthMask(gl.GL_TRUE)
        gl.glDisable(gl.GL_BLEND)

    def draw_obj(self, mesh, model, tint=(1, 1, 1), emit=1.0):
        w = self.world
        w.mat4("u_model", model)
        w.v3("u_tint", tint)
        w.f("u_emit_boost", emit)
        mesh.draw()

    # ---------------------------------------------------------------- first-person hands
    def viewmodel(self, cam2world):
        """Returns (draws, lantern_light_cam, digit_quads). Draw transforms are in camera space unless
        flagged 'world'."""
        p = self.player
        if not p.alive:
            return None
        t = self.t
        b = p.bob
        moving = 1.0 if p.moving else 0.0
        sway_x = math.sin(b) * 0.018 * moving + math.sin(t * 1.1) * 0.003
        sway_y = -abs(math.cos(b)) * 0.014 * moving + math.sin(t * 1.7) * 0.003
        yaw_vel = M.angle_diff(p.yaw, getattr(self, "_last_yaw", p.yaw)) / max(1e-3, getattr(self, "_last_dt", 1 / 60))
        self._last_yaw = p.yaw
        self._swing = getattr(self, "_swing", 0.0)
        self._swing += (max(-0.6, min(0.6, yaw_vel * 0.12)) - self._swing) * 0.15
        draws, digits = [], []
        lighter = None
        a = self.action
        busy = 0.0
        if a is not None:
            busy = 1.0 if a["phase"] not in ("release", "getup") else max(0.0, 1 - a["t"] / 0.35)
            if a["phase"] in ("reach", "crouch"):
                busy = ease(a["t"] / 0.45)
        # lantern hand: lowered out of the way while both hands are busy
        lower = 0.12 * p.mask_anim + 0.35 * busy
        hx, hy, hz = -0.26 + sway_x - 0.1 * busy, -0.07 + sway_y - lower, -0.56
        if busy < 0.95 or (a is not None and a["kind"] in ("key", "gem")):
            arm = M.translate(hx, hy, hz) @ M.rot_x(-0.25) @ M.rot_z(0.15)
            draws.append((self.m_arm_l, arm, (1, 1, 1), 1.0, False))
            lant = M.translate(hx, hy - 0.01, hz - 0.02) @ M.rot_z(self._swing + math.sin(b * 2) * 0.05 * moving) @ \
                M.rot_x(math.sin(b) * 0.05 * moving)
            draws.append((self.m_lantern[p.lantern], lant, (1, 1, 1), 1.0, False))
            light = (lant @ np.array([0, -0.22, 0, 1], dtype=np.float32))[:3]
        else:
            light = np.array([-0.3, -0.35, -0.3], dtype=np.float32)   # lantern set down at your feet
        # mask rising to your face
        ma = p.mask_anim
        if a is None and (0.0 < ma < 1.0 or p.mask_state in ("raising", "lowering")):
            e = ease(ma)
            mask = M.translate(M.lerp(0.20, 0.0, e), M.lerp(-0.40, 0.0, e ** 0.8), M.lerp(-0.42, -0.085, e * e)) @ \
                M.rot_x(-0.9 * (1 - e)) @ M.rot_y(0.6 * (1 - e)) @ M.rot_z(-0.3 * (1 - e))
            draws.append((self.m_mask, mask, (1.15, 1.15, 1.15), 1.0, False))
            draws.append((self.m_arm_r, mask @ M.translate(0.085, -0.09, 0.03) @ M.rot_y(-0.4) @ M.rot_x(0.5),
                          (1, 1, 1), 1.0, False))
        # right hand: shutting the lantern, lighting it, or holding out the crucifix
        la = p.lantern_anim
        if a is None and la is not None:
            t = la["t"]
            rest = np.array([0.24, -0.52, -0.40])
            if la["kind"] == "off":
                k = ease(t / 0.25) if t < 0.25 else (1.0 if t < 0.32 else 1 - ease((t - 0.32) / 0.13))
                target = np.array([hx + 0.06, hy - 0.02, hz + 0.03])
                pos = rest * (1 - k) + target * k
                draws.append((self.m_arm_r, M.translate(*pos) @ M.rot_y(0.9) @ M.rot_x(0.4 * k), (1, 1, 1), 1.0, False))
            else:
                flick_pos = np.array([0.09, -0.15, -0.42])
                wick = np.array([hx + 0.07, hy - 0.2, hz + 0.02])
                if t < 0.35:
                    pos = rest * (1 - ease(t / 0.35)) + flick_pos * ease(t / 0.35)
                elif t < 0.8:
                    k = ease((t - 0.35) / 0.45) if la["kind"] == "light" else 0.25 * math.sin((t - 0.35) * 9)
                    pos = flick_pos * (1 - k) + wick * k
                else:
                    k = ease((t - 0.8) / (C.LANTERN_LIGHT_TIME - 0.8))
                    src = wick if la["kind"] == "light" else flick_pos
                    pos = src * (1 - k) + rest * k
                flame = la["flick"] and t < 0.92
                L = M.translate(*pos) @ M.rot_z(0.25) @ M.scale(1.8)
                draws.append((self.m_lighter[flame], L, (1.2, 1.2, 1.2), 1.0, False))
                draws.append((self.m_arm_r, M.translate(*(pos + np.array([0.02, -0.03, 0.075]))) @ M.rot_y(-0.2) @
                              M.rot_x(0.3), (1, 1, 1), 1.0, False))
                if flame:
                    lighter = (L @ np.array([-0.004, 0.09, 0, 1], dtype=np.float32))[:3]
        if getattr(self, "_cross_k", 0.0) > 0.02:
            k = self._cross_k
            tremble = (math.sin(t * 31) * 0.003 + math.sin(t * 17) * 0.002) * (0.4 + self.dread)
            pos = np.array([M.lerp(0.26, 0.11, k) + tremble, M.lerp(-0.55, -0.16, k), M.lerp(-0.35, -0.40, k)])
            C_ = M.translate(*pos) @ M.rot_z(0.08) @ M.rot_y(math.pi) @ M.scale(1.25)
            glow = 1.0 + 1.5 * self.dread
            draws.append((self.m_cross, C_, (1.3, 1.3, 1.3), glow, False))
            draws.append((self.m_arm_r, M.translate(*(pos + np.array([0.0, 0.0, 0.05]))) @ M.rot_y(-0.3) @ M.rot_x(0.5),
                          (1, 1, 1), 1.0, False))
        if a is None and la is None and getattr(self, "_cross_k", 0.0) <= 0.02 and \
                (p.held is not None or self.throw_anim > 0):
            if p.held is not None:
                k = 0.0
                pos = np.array([0.24 + sway_x, -0.33 + sway_y - 0.1 * p.mask_anim, -0.58])
                B_ = M.translate(*pos) @ M.rot_z(-0.25) @ M.rot_x(0.15) @ M.scale(0.6)
                draws.append((self.props.meshes[p.held] if self.props.meshes else self.m_flask,
                              B_ @ M.translate(0, -0.05, 0), (1.3, 1.3, 1.3), 1.0, False))
            else:
                k = self.throw_anim / 0.35          # arm follows through after the throw
                pos = np.array([0.12, -0.25 - 0.2 * (1 - k), -0.62 + 0.15 * k])
            draws.append((self.m_arm_r, M.translate(*(pos + np.array([0.02, -0.06, 0.07]))) @ M.rot_y(-0.2) @
                          M.rot_x(0.35 + 0.6 * (1 - k) * (self.throw_anim > 0)), (1, 1, 1), 1.0, False))
        if a is not None:
            self._action_viewmodel(a, cam2world, draws, digits)
        return draws, light, digits, lighter

    def _action_viewmodel(self, a, cam2world, draws, digits):
        kind, ph, t = a["kind"], a["phase"], a["t"]
        door = a["door"]
        base = self.base(door.sector)
        R = cam2world.copy()
        R[:3, 3] = 0.0
        if kind == "padlock":
            # both hands lift the padlock (on its chain) up in front of your face
            if ph == "reach":
                k = ease(t / 0.5)
            elif ph == "release":
                k = 1 - ease(t / 0.35)
            else:
                k = 1.0
            y = M.lerp(-0.45, -0.065, k)
            z = M.lerp(-0.55, -0.3, k)
            shake = math.sin(t * 70) * 0.006 * (a["shake"] / 0.35) if a["shake"] > 0 else 0.0
            drop = 0.0
            if ph == "drop":
                drop = ease(t / 0.55)
            P = M.translate(shake, y - drop * 0.5, z + drop * 0.1) @ M.rot_x(0.22 + drop * 0.8)
            body = self.m_pl_body_open if ph in ("open", "drop") else self.m_pl_body
            if ph == "pull":
                P = P @ M.translate(0, -0.012 * math.sin(min(1.0, t / 0.3) * math.pi), 0)
            draws.append((body, P, (1.1, 1.1, 1.1), 1.0, False))
            al = 2 * math.pi / 10
            ap = MS.WHEEL_R * math.cos(al / 2)
            for i in range(4):
                W = P @ M.translate(MS.PL_WHEEL_X[i], 0.0, 0.0)
                shown = a["digits"][i] + a["anim"][i]
                Wr = W @ M.rot_x(-shown * al)
                sel = i == a["sel"] and ph == "hold"
                draws.append((self.m_wheel, Wr, (1.3, 1.25, 1.15) if sel else (0.95, 0.95, 0.95), 1.0, False))
                for kk in range(10):
                    rel = ((kk - shown + 5) % 10) - 5
                    facing = math.cos(rel * al)
                    if facing < 0.3:
                        continue
                    Q = Wr @ M.rot_x(kk * al) @ M.translate(0, 0, ap + 0.0011) @ M.rot_y(math.pi) @ \
                        M.scale(0.028, 0.028, 1.0)
                    digits.append((kk, Q, facing))
            self._dbg_digits = len(digits)
            # your right index finger rests on the chosen wheel and rolls it up or down
            if ph in ("hold", "pull", "reach"):
                tx = MS.PL_WHEEL_X[a["sel"]]
                a["finger_x"] = a.get("finger_x", tx) + (tx - a.get("finger_x", tx)) * 0.35
                v = a["anim"][a["sel"]]
                phi = 0.85 - v * 0.45
                rr = MS.WHEEL_R + 0.0065
                tip = (a["finger_x"], -rr * math.sin(phi), rr * math.cos(phi))
                lift = 0.0 if ph != "reach" else (1 - k) * 0.25
                F = P @ M.translate(tip[0] + lift * 0.4, tip[1] - lift, tip[2] + lift * 0.6) @ M.rot_x(0.6) @ \
                    M.rot_y(-0.2)
                draws.append((self.m_point_r, F, (1.3, 1.3, 1.3), 1.0, False))
            if (ph != "drop" or t < 0.3) and ph not in ("hold", "pull", "reach"):
                hand_y = -0.035
                draws.append((self.m_arm_l, P @ M.translate(-0.105, hand_y, 0.02) @ M.rot_z(-0.6) @ M.rot_y(0.5),
                              (1, 1, 1), 1.0, False))
                if ph not in ("hold", "pull", "reach"):
                    draws.append((self.m_arm_r, P @ M.translate(0.105, hand_y, 0.02) @ M.rot_z(0.6) @ M.rot_y(-0.5),
                                  (1, 1, 1), 1.0, False))
        elif kind == "key":
            fx, fy, fz = a["fit"]
            face = door.face_x
            inserted = np.array([face - 0.013, fy + base, fz])
            approach = inserted - np.array([0.17, 0.0, 0.0])
            hand_world = (cam2world @ np.array([0.16, -0.22, -0.38, 1.0], dtype=np.float32))[:3]
            yaw = 0.0
            if ph == "reach":
                k = ease(t / 0.7)
                pos = hand_world * (1 - k) + approach * k
                turn = -1.3 * (1 - k)                       # held flat in your fingers, then lined up
                yaw = 0.7 * (1 - k)
            elif ph == "insert":
                u = min(1.0, t / 0.8)
                # in, catch on a ward, wiggle, then home
                s_ = ease(min(1.0, u / 0.45)) * 0.7 + (ease(max(0.0, (u - 0.6) / 0.4)) * 0.3)
                wig = math.sin(t * 38) * 0.06 * (1.0 if 0.45 < u < 0.65 else 0.0)
                pos = approach * (1 - s_) + inserted * s_
                turn = wig
            else:
                pos = inserted
                if ph == "turn":
                    u = t / C.KEY_TURN_TIME
                    if u < 0.3:
                        turn = 0.45 * ease(u / 0.3)
                    elif u < 0.72:                         # stuck: you lean on it, it trembles
                        turn = 0.45 + 0.05 * ease((u - 0.3) / 0.42) + math.sin(t * 55) * 0.012
                    else:                                   # and the bolt gives all at once
                        turn = 0.5 + (math.pi / 2 - 0.5) * ease(min(1.0, (u - 0.72) / 0.12))
                else:
                    turn = math.pi / 2
            K = M.translate(*pos) @ M.rot_y(yaw) @ M.rot_x(turn)
            draws.append((self.m_key, K @ M.scale(1.5), (1.4, 1.4, 1.4), 1.0, True))
            # fingers pinch the bow; the wrist rolls with the key, the forearm hangs below it
            draws.append((self.m_pinch_r, K @ M.translate(-0.06 * 1.5, 0.0, 0.016) @ M.rot_y(0.35),
                          (1.2, 1.2, 1.2), 1.0, True))
        elif kind == "lockpick":
            if ph == "crouch":
                k = 0.0
            elif ph == "hands":
                k = ease(t / 0.75)
            elif ph == "getup":
                k = 1 - ease(t / 0.5)
            else:
                k = 1.0
            lp = self.lockpick
            rot = lp.rot if lp is not None else 0.0
            pick = lp.pick if lp is not None else 0.0
            jit = lp.jitter if lp is not None else 0.0
            tt = self.t
            rv = rot + math.sin(tt * 85) * jit * 0.4
            # the lock fills your view, as close as your face is to it
            L = M.translate(0.0, M.lerp(-0.32, -0.01, k), M.lerp(-0.4, -0.23, k))
            draws.append((self.m_lp_housing, L, (1.25, 1.25, 1.25), 1.0, False))
            PL = L @ M.rot_z(-rv)
            draws.append((self.m_lp_plug, PL, (1.35, 1.35, 1.35), 1.0, False))
            PF = L @ M.rot_z(-pick + math.sin(tt * 97) * jit * 0.5) @ M.translate(0.0, 0.004, 0.0)
            draws.append((self.m_lp_pick, PF, (1.3, 1.3, 1.3), 1.0, False))
            DF = PL @ M.translate(0.0, -0.016, 0.0)
            draws.append((self.m_lp_driver, DF, (1.3, 1.3, 1.3), 1.0, False))
        elif kind == "gem":
            fx, fy, fz = a["fit"]
            socket = np.array([fx - 0.012, fy + base, fz])
            approach = socket - np.array([0.2, 0.05, 0.0])
            hand_world = (cam2world @ np.array([0.15, -0.2, -0.38, 1.0], dtype=np.float32))[:3]
            if ph == "reach":
                k = ease(t / 0.65)
                pos = hand_world * (1 - k) + approach * k
            else:
                k = ease(t / 0.45)
                pos = approach * (1 - k) + socket * k
            g = self.player.gem
            glow = 1.0 + (2.5 * k if (ph == "press" and g is not None and g.real) else 0.0)
            draws.append((self.m_gem, M.translate(*pos) @ M.rot_z(math.pi / 2), (1.2, 1.2, 1.2), glow, True))
            draws.append((self.m_arm_r, M.translate(*pos) @ R @ M.translate(0.0, -0.05, 0.05), (1, 1, 1), 1.0, True))

    # ---------------------------------------------------------------- the frame
    def render(self):
        p = self.player
        lv = self.level
        self.fbo.bind()
        gl.glClearColor(0.008, 0.006, 0.01, 1)
        gl.glClear(gl.GL_COLOR_BUFFER_BIT | gl.GL_DEPTH_BUFFER_BIT)
        gl.glEnable(gl.GL_DEPTH_TEST)
        gl.glDisable(gl.GL_BLEND)
        gl.glDisable(gl.GL_CULL_FACE)
        if self.show["wire"]:
            gl.glPolygonMode(gl.GL_FRONT_AND_BACK, gl.GL_LINE)

        eye, view = self.camera()
        cam2world = np.linalg.inv(view)
        vm = self.viewmodel(cam2world)
        lpos, lcol = self.gather_lights(eye)
        w = self.world
        w.use()
        w.mat4("u_proj", self.proj)
        w.mat4("u_view", view)
        w.i("u_nlights", len(lpos))
        self._nlights = len(lpos)
        if lpos:
            w.v3array("u_lpos[0]", lpos)
            w.v3array("u_lcol[0]", lcol)
        fx, fz = p.forward()
        flick = 0.92 + 0.08 * math.sin(self.t * 13) * math.sin(self.t * 7.3)
        if vm is not None and not p.hidden:
            lw = cam2world @ np.array([*vm[1], 1.0], dtype=np.float32)
            self._lantern_world = lw[:3]
        else:
            self._lantern_world = (p.x + fx * 0.25, self.cam_floor + p.eye - 0.35, p.z + fz * 0.25)
        w.v3("u_lantern_pos", self._lantern_world)
        dim = (0.32 if p.hidden.kind == "closet" else 0.5) if p.hidden else 1.0
        if p.fuel < C.LANTERN_LOW:
            gutter = 0.35 + 0.65 * p.fuel / C.LANTERN_LOW
            flick *= gutter * (0.75 + 0.25 * math.sin(self.t * 23) * math.sin(self.t * 9.1))
        strength = (1.0 if p.lantern else 0.0) * flick * dim
        w.f("u_lantern_yaw", p.yaw + getattr(self, "_swing", 0.0))
        w.f("u_lantern_cage", 1.0)
        if not p.lantern and vm is not None and vm[3] is not None:
            lw = cam2world @ np.array([*vm[3], 1.0], dtype=np.float32)
            w.v3("u_lantern_pos", lw[:3])
            w.f("u_lantern_cage", 0.0)
            strength = 0.28 * (0.85 + 0.15 * math.sin(self.t * 40))
        w.f("u_lantern", strength)
        self._lantern_strength = strength
        if self.look is None:
            self.update_look(0.0)
        w.v3("u_ambient", self.look["ambient"])
        w.f("u_fog", C.FOG_DENSITY * self.look["fog_mul"])
        w.v3("u_fog_col", self.look["fog_col"])
        w.f("u_wet", TH.theme(self.sector).get("wet", 0.0))
        w.f("u_time", self.t)
        w.i("u_plain", 1 if (self.show["plain"] or self.settings.get("quality", "High") == "Low") else 0)
        w.f("u_mask", p.mask_vis)
        w.i("u_skin", 0)
        w.v3("u_eye", eye)
        ident = np.identity(4, dtype=np.float32)

        s = self.sector
        for i in range(max(0, s - 1), min(C.NUM_SECTORS, s + 2)):
            self.draw_obj(self.sector_meshes[i], ident)

        B = lv.base
        near = lambda x, z, r=24: (x - p.x) ** 2 + (z - p.z) ** 2 < r * r
        for d in lv.drawers:
            if abs(d.sector - s) > 1 or not near(d.x, d.z):
                continue
            model = M.translate(d.x, d.y + B(d.sector), d.z) @ M.rot_y(d.yaw) @ M.translate(0, 0, -d.open * 0.32)
            self.draw_obj(self.drawer_mesh(d.w, d.h), model)
            if d.content and d.open > 0.05:
                im = model @ M.translate(0, -d.h / 2 + 0.06, 0.18) @ M.rot_y(0.6) @ M.scale(1.4)
                mesh = {"key": self.m_key, "lockpick": self.m_pick, "medicine": self.m_med,
                        "fuel": self.m_flask, "cross": self.m_cross}[d.content]
                self.draw_obj(mesh, im, (2.2, 2.2, 2.2))
        for it in lv.pickups:
            if not it.taken and near(it.x, it.z):
                at = M.translate(it.x, it.y + B(it.sector), it.z) @ M.rot_y(it.yaw)
                if it.kind == "lockpick":
                    self.draw_obj(self.m_pick, at @ M.scale(1.5), (2.5, 2.5, 2.5))
                elif it.kind == "fuel":
                    self.draw_obj(self.m_flask, at, (1.6, 1.6, 1.6))
                else:   # the crucifix lies flat on the table
                    self.draw_obj(self.m_cross, at @ M.rot_x(-math.pi / 2) @ M.translate(0, -0.08, 0.01),
                                  (1.8, 1.8, 1.8), 1.5)
        if not hasattr(self, "m_note"):
            self.m_note = LO.build_mesh()
        for n in getattr(lv, "notes", []):
            if abs(n.sector - s) <= 1 and near(n.x, n.z):
                self.draw_obj(self.m_note, M.translate(n.x, n.y + B(n.sector), n.z) @ M.rot_y(n.yaw), (1.3, 1.3, 1.3))
        for g in lv.gems:
            if g.taken or g.shattered or not near(g.x, g.z):
                continue
            model = M.translate(g.x, g.y + B(g.sector), g.z) @ M.rot_y(self.t * 0.8 + g.x)
            if p.mask_vis > 0.05:
                if g.real:
                    tint, emit = (1 + p.mask_vis, 1 + p.mask_vis * 2, 1 + p.mask_vis), 1 + p.mask_vis * 8
                else:
                    tint, emit = (1 - p.mask_vis * 0.7,) * 3, 1 - p.mask_vis
            else:
                tint, emit = (1.4, 1.4, 1.4), 1.0
            self.draw_obj(self.m_gem, model, tint, emit)
        for c in lv.chandeliers:
            if abs(c.sector - s) > 1 or not near(c.x, c.z, 26):
                continue
            if c.state == "down":
                model = M.translate(c.x, B(c.sector), c.z) @ M.rot_y(c.x * 2.1)
                self.draw_obj(self.m_chandelier_broken, model, emit=0.0)
            else:
                model = M.translate(c.x, c.y + B(c.sector), c.z) @ M.rot_x(c.sway) @ M.rot_z(c.sway * 0.7)
                self.draw_obj(self.m_chandelier, model)
        self._draw_sealed_doors()
        self.props.draw(self, near)
        # dust drifting through the lantern light
        torch_near = [(lp, lc) for lp, lc in zip(lpos, lcol) if (lp[0] - p.x) ** 2 + (lp[2] - p.z) ** 2 < 16]
        if (getattr(self, "_lantern_strength", 0) > 0.05 or torch_near) and not p.hidden:
            if not hasattr(self, "dust"):
                from .props import Dust
                self.dust = Dust()
            dm = self.dust.draw(self, cam2world[:3, 0], cam2world[:3, 1], self._lantern_world, self._lantern_strength,
                                torch_near)
            gl.glEnable(gl.GL_BLEND)
            gl.glBlendFunc(gl.GL_ONE, gl.GL_ONE)
            gl.glDepthMask(gl.GL_FALSE)
            self.draw_obj(dm, np.identity(4, dtype=np.float32), emit=1.0)
            gl.glDepthMask(gl.GL_TRUE)
            gl.glDisable(gl.GL_BLEND)
        for d in lv.room_doors:
            if abs(d.sector - s) > 1 or not near(d.x, d.z, 30):
                continue
            hx, hz, a0, a1 = d.hinge_and_angles()
            if d.broken:
                # torn off its hinges and lying in the room
                tx, tz = abs(d.dy), abs(d.dx)
                fx, fz = hx + d.dx * 1.15 + tx * 0.1, hz + d.dy * 1.15 + tz * 0.1
                self.draw_obj(self.m_room_door, M.translate(fx, B(d.sector) + 0.05, fz) @ M.rot_y(a0 + 0.35)
                              @ M.rot_x(-math.pi / 2))
                continue
            a = a0 + M.angle_diff(a1, a0) * d.open
            if d.shake > 0:
                a += math.sin(self.t * 55.0) * 0.05 * d.shake      # rattling in its frame after a ram
            self.draw_obj(self.m_room_door, M.translate(hx, B(d.sector), hz) @ M.rot_y(a))
        if p.alive and not p.hidden and self.action is None:
            if p.moving:
                frames = self.m_legs["crouch" if p.crouch else "stand"]
                mesh = frames[int((p.bob % (2 * math.pi)) / (2 * math.pi) * 16) % 16]
            else:
                mesh = self.m_legs["idle_c" if p.crouch else "idle"]
            self.draw_obj(mesh, M.translate(p.x - fx * 0.28, self.cam_floor, p.z - fz * 0.28) @ M.rot_y(-p.yaw))
        m = self.monster
        if m.active and abs(m.sector - s) <= 1:
            if self.death_t > 0 and not p.alive and hasattr(self, "_kill_e"):
                frames = self.m_monster["kill"]
                mesh = frames[min(len(frames) - 1, int(max(0.0, self._kill_e - 0.3) / 1.4 * len(frames)))]
            elif m.reach > 0.5:
                frames = self.m_monster["reach"]
                mesh = frames[int(m.walk_phase / (2 * math.pi) * len(frames)) % len(frames)]
            elif m.stride > 0.8:
                frames = self.m_monster["walk"]
                mesh = frames[int(m.walk_phase / (2 * math.pi) * len(frames)) % len(frames)]
            elif m.stride > 0.15:
                frames = self.m_monster["slow"]
                mesh = frames[int(m.walk_phase / (2 * math.pi) * len(frames)) % len(frames)]
            else:
                mesh = self.m_monster["idle"]
            twitch = math.sin(self.t * 23) * 0.02 * (1 if m.state == "chase" else 0.3)
            lean = getattr(self, "_mon_lean", 0.0)
            want = 0.38 if (m.state == "stare" and m.known_hide is not None and m.known_hide.kind == "closet") else 0.0
            self._mon_lean = lean + (want - lean) * 0.05
            model = M.translate(m.x, B(m.sector), m.z) @ M.rot_y(-m.yaw + twitch) @ M.rot_x(-self._mon_lean)
            w.i("u_skin", 1 if C.MONSTER_DESIGN != "original" else 0)
            self.draw_obj(mesh, model, emit=1.0)
            w.i("u_skin", 0)
            # eye-shine: from a distance, in the dark, the first thing you see is its one eye catching the light
            dd = math.hypot(m.x - p.x, m.z - p.z)
            facing = (math.sin(m.yaw) * (p.x - m.x) - math.cos(m.yaw) * (p.z - m.z)) / max(dd, 0.01)
            # its eye glows blood red: you can always find it in the dark, at any distance, through any fog
            gk = max(0.0, min(1.0, (dd - 2.8) / 1.6)) * max(0.0, min(1.0, (facing + 0.3) / 0.5))
            if gk > 0.01 and p.alive and not self.show["wire"]:
                blink = 0.0 if (self.t * 0.37) % 1.0 < 0.04 else 1.0
                gm = model @ M.translate(-0.042, 2.0 + 0.015 * math.sin(m.walk_phase * 2), -0.31) @ \
                    M.scale(0.018 + dd * 0.0042)
                gl.glEnable(gl.GL_BLEND)
                gl.glBlendFunc(gl.GL_ONE, gl.GL_ONE)
                gl.glDepthMask(gl.GL_FALSE)
                self.draw_obj(self.m_glint, gm, (0.0, 0.0, 0.0), 6.0 * gk * blink)
                gl.glDepthMask(gl.GL_TRUE)
                gl.glDisable(gl.GL_BLEND)
        ph = self.phantom
        if ph is not None:
            frames = self.m_monster["slow"]
            mesh = frames[int(ph["t"] * 2.2 * len(frames)) % len(frames)]
            w.i("u_skin", 1)
            self.draw_obj(mesh, M.translate(ph["x"], B(ph["sector"]), ph["z"]) @ M.rot_y(-ph["yaw"]), emit=1.0)
            w.i("u_skin", 0)
        if m.active and abs(m.sector - s) <= 1:
            # through the mask: a faint flickering outline, drawn over the walls, at a slightly lagging position
            gk = getattr(self, "ghost_k", 0.0)
            if gk > 0.01 and m.sector == s:
                flick = max(0.0, 0.55 + 0.45 * math.sin(self.t * 11.0) * math.sin(self.t * 4.3 + 1.0))
                gx, gz = self.ghost_pos
                gmodel = M.translate(gx, B(m.sector), gz) @ M.rot_y(-m.yaw)
                gl.glDisable(gl.GL_DEPTH_TEST)
                gl.glDepthMask(gl.GL_FALSE)
                gl.glEnable(gl.GL_BLEND)
                gl.glBlendFunc(gl.GL_ONE, gl.GL_ONE)
                w.i("u_skin", 2)
                w.f("u_ghost", gk * flick)
                self.draw_obj(mesh, gmodel, emit=0.0)
                w.i("u_skin", 0)
                gl.glDisable(gl.GL_BLEND)
                gl.glDepthMask(gl.GL_TRUE)
                gl.glEnable(gl.GL_DEPTH_TEST)
        # world-space parts of the hands (key / gem reaching the door)
        if vm is not None:
            for mesh, local, tint, emit, world in vm[0]:
                if world:
                    self.draw_obj(mesh, local, tint, emit)

        # mask-only wall marks
        if p.mask_vis > 0.01:
            gl.glEnable(gl.GL_BLEND)
            gl.glBlendFunc(gl.GL_SRC_ALPHA, gl.GL_ONE)
            gl.glDepthMask(gl.GL_FALSE)
            dc = self.decal
            dc.use()
            dc.mat4("u_proj", self.proj)
            dc.mat4("u_view", view)
            dc.f("u_time", self.t)
            dc.i("u_tex", 0)
            dc.v3("u_color", (0.55, 0.9, 1.0))
            dc.f("u_alpha", p.mask_vis)
            gl.glActiveTexture(gl.GL_TEXTURE0)
            for c in lv.clues:
                if c.sector != s:
                    continue
                gl.glBindTexture(gl.GL_TEXTURE_2D, self.clue_tex[(c.index, c.digit)])
                yaw = math.atan2(-c.nx, -c.nz)
                dc.mat4("u_model", M.translate(c.x, c.y + B(c.sector), c.z) @ M.rot_y(yaw) @ M.scale(1.0, 1.25, 1.0))
                self.m_decal.draw()
            gl.glDepthMask(gl.GL_TRUE)
            gl.glDisable(gl.GL_BLEND)

        # flooded water + blood trail
        w.use()
        self.twists.draw(near)
        self.draw_flames(near)

        # first-person hands (drawn last, on top, so they never clip into walls)
        if vm is not None and p.alive and not p.hidden:
            gl.glClear(gl.GL_DEPTH_BUFFER_BIT)
            w.use()
            w.mat4("u_proj", self.proj_vm)
            close_up = self.action is not None and self.action["kind"] == "lockpick"
            if close_up:
                w.v3("u_ambient", (0.42, 0.36, 0.30))       # your face is right up against it: you can see it
            for mesh, local, tint, emit, world in vm[0]:
                if not world:
                    self.draw_obj(mesh, cam2world @ local, tint, emit)
            if close_up:
                w.v3("u_ambient", self.look["ambient"])
            w.mat4("u_proj", self.proj)
            if vm[2]:
                # numbers engraved on the padlock wheels
                gl.glEnable(gl.GL_BLEND)
                gl.glBlendFunc(gl.GL_SRC_ALPHA, gl.GL_ONE_MINUS_SRC_ALPHA)
                dc = self.decal
                dc.use()
                dc.mat4("u_proj", self.proj_vm)
                dc.mat4("u_view", np.identity(4, dtype=np.float32))
                dc.f("u_time", 0.0)
                dc.i("u_tex", 0)
                dc.v3("u_color", (0.80, 0.74, 0.60))
                gl.glActiveTexture(gl.GL_TEXTURE0)
                for dgt, Q, facing in vm[2]:
                    dc.f("u_alpha", min(1.0, facing * 1.4))
                    gl.glBindTexture(gl.GL_TEXTURE_2D, self.digit_tex[dgt])
                    dc.mat4("u_model", Q @ M.translate(0, 0, 0.0005))
                    self.m_decal.draw()
                gl.glDisable(gl.GL_BLEND)

        gl.glPolygonMode(gl.GL_FRONT_AND_BACK, gl.GL_FILL)
        # ---- bloom: bright parts -> quarter size -> blur across, then down
        gl.glDisable(gl.GL_DEPTH_TEST)
        gl.glDisable(gl.GL_BLEND)
        A, Bb = self.bloom
        bloom_on = self.show["bloom"] and self.settings.get("quality", "High") == "High"
        A.bind()
        if not bloom_on:
            gl.glClearColor(0, 0, 0, 1)
            gl.glClear(gl.GL_COLOR_BUFFER_BIT)
        self.bright_sh.use()
        gl.glActiveTexture(gl.GL_TEXTURE0)
        gl.glBindTexture(gl.GL_TEXTURE_2D, self.fbo.tex)
        self.bright_sh.i("u_scene", 0)
        if bloom_on:
            self.screen_quad.draw()
        self.blur_sh.use()
        self.blur_sh.i("u_src", 0)
        for _ in range(2 if bloom_on else 0):
            Bb.bind()
            gl.glBindTexture(gl.GL_TEXTURE_2D, A.tex)
            self.blur_sh.v2("u_dir", (1.0 / A.w, 0.0))
            self.screen_quad.draw()
            A.bind()
            gl.glBindTexture(gl.GL_TEXTURE_2D, Bb.tex)
            self.blur_sh.v2("u_dir", (0.0, 1.0 / A.h))
            self.screen_quad.draw()

        # ---- post-process to the screen
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, 0)
        gl.glViewport(0, 0, self.w, self.h)
        gl.glDisable(gl.GL_DEPTH_TEST)
        po = self.post
        po.use()
        gl.glActiveTexture(gl.GL_TEXTURE0)
        gl.glBindTexture(gl.GL_TEXTURE_2D, self.fbo.tex)
        po.i("u_scene", 0)
        gl.glActiveTexture(gl.GL_TEXTURE1)
        gl.glBindTexture(gl.GL_TEXTURE_2D, self.bloom[0].tex)
        po.i("u_bloom", 1)
        gl.glActiveTexture(gl.GL_TEXTURE0)
        po.f("u_bloom_k", 1.1 if bloom_on else 0.0)
        po.f("u_exposure", 0.72)
        po.v3("u_grade", self.look["grade"])
        po.f("u_sat", self.look["sat"])
        po.f("u_gamma", getattr(self, "gamma", 1.0))
        po.v2("u_res", (self.w, self.h))
        po.f("u_time", self.t)
        po.f("u_dread", (min(self.dread, 0.55) if p.hidden else self.dread) if self.state == "play" else 0.0)
        po.f("u_mask", p.mask_vis)
        po.f("u_mask_pain", min(1.0, max(0.0, p.mask_worn - C.MASK_SAFE_TIME)) if p.mask_on else 0.0)
        po.f("u_damage", max(self.damage_flash, self.cross_flash * 0.6))
        po.f("u_lowhp", max(0.0, 1 - p.health / 35))
        death = 0.0
        if not p.alive:
            death = (1.0 if getattr(self, "kill_cut", False) else 0.0) if self.death_t > 0 else 1.0
        po.f("u_death", min(1.0, death))
        fade = self.fade
        if self.state == "menu":
            fade = 0.42
        elif self.state == "intro":
            fade = 0.97
        elif self.state == "read":
            fade = 0.3
        elif self.state == "dead":
            fade = 0.85
        elif self.state == "pause":
            fade = 0.6
        elif p.hidden and p.hidden.kind == "bed":
            fade = max(fade, 0.25)
        if self.state == "win":
            fade = 0.0
        po.f("u_fade", fade)
        self.screen_quad.draw()

        if not getattr(self, "hide_ui", False):      # screenshots for showing off (DD_HIDE_UI=1)
            self.draw_ui()
        if self.show["fps"] or self.show["wire"] or not self.show["bloom"] or self.show["plain"]:
            self.draw_tech_overlay()

    def draw_tech_overlay(self):
        """Presentation overlay: frame rate and which rendering techniques are switched on."""
        ui = self.ui
        ui.begin()
        S = ui.s
        on = lambda b: "on" if b else "off"
        lo = self.settings.get("quality", "High") == "Low"
        if not hasattr(self, "_gpu_name"):
            try:
                self._gpu_name = gl.glGetString(gl.GL_RENDERER).decode(errors="replace")[:44]
            except Exception:
                self._gpu_name = "unknown"
        rows = ["%d FPS   (%.1f ms)" % (round(self._fps), 1000.0 / max(1.0, self._fps)),
                "GPU: %s" % self._gpu_name,
                "F1  wireframe: %s" % on(self.show["wire"]),
                "F2  bloom: %s" % ("off (Low quality)" if lo else on(self.show["bloom"])),
                "F3  procedural materials: %s" % ("off (Low quality)" if lo else on(not self.show["plain"])),
                "F4  this overlay",
                "monster: %s vertices per frame" % format(getattr(self, "monster_verts", 0), ","),
                "lights this frame: %d" % getattr(self, "_nlights", 0)]
        x0 = self.w - 320 * S
        ui.rect(x0 - 60 * S, 10 * S, 370 * S, (len(rows) * 20 + 14) * S, (0, 0, 0, 0.6))
        for i, r in enumerate(rows):
            ui.text(r, x0 - 50 * S, (16 + i * 20) * S, 14, BEIGE if i == 0 else BEIGE_DIM, shadow=False)

    def _draw_sealed_doors(self):
        lv, s = self.level, self.sector
        a = self.action
        for d in lv.doors:
            if abs(d.sector - s) > 1 or self.chapter == "showcase":
                continue
            b = lv.base(d.sector)
            hx = d.face_x + 0.06
            swing = ease(d.open) * math.pi / 2 * 0.92
            self.draw_obj(self.m_leaf, M.translate(hx, b, d.z - d.width / 2) @ M.rot_y(-math.pi / 2 + swing))
            self.draw_obj(self.m_leaf, M.translate(hx, b, d.z + d.width / 2) @ M.rot_y(math.pi / 2 - swing))
            if d.open > 0.02:
                continue
            face = M.rot_y(math.pi / 2)
            for lk in d.locks:
                fx, fy, fz = d.fitting(lk)
                at = M.translate(fx, fy + b, fz) @ face
                if lk == "padlock":
                    held = a is not None and a["kind"] == "padlock" and a["door"] is d
                    if "padlock" not in d.solved and not held:
                        self.draw_obj(self.m_padlock_hung, at, (1.15, 1.15, 1.15))
                elif lk == "key":
                    self.draw_obj(self.m_keyplate, M.translate(d.face_x, fy + b, fz) @ face)
                    turning = a is not None and a["kind"] == "key" and a["door"] is d
                    if d.key_in > 0 and not turning:
                        self.draw_obj(self.m_key, M.translate(d.face_x - 0.013, fy + b, fz) @ M.rot_x(math.pi / 2) @
                                      M.scale(1.5), (1.3, 1.3, 1.3))
                elif lk == "lockpick":
                    self.draw_obj(self.m_oldlock, M.translate(d.face_x, fy + b, fz) @ face)
                elif lk == "gem":
                    pulse = 0.5 + 0.5 * math.sin(self.t * 2.4)
                    fl = getattr(d, "gem_flash", 0.0)
                    if d.gem_set:
                        self.draw_obj(self.m_gem, M.translate(fx, fy + b, fz) @ M.rot_z(math.pi / 2) @
                                      M.translate(0, -0.012, 0), (1.2, 1.2, 1.2), 2.2 + 1.3 * pulse + 4.0 * fl)
                    rk = (1.6 + 1.2 * pulse + 3.0 * fl) if d.gem_set else 0.05
                    self.draw_obj(self.m_runes, M.translate(d.face_x + 0.08, b, d.z) @ M.rot_y(math.pi / 2),
                                  (0.25, 0.2, 0.18) if not d.gem_set else (0.0, 0.0, 0.0), rk)

    # ================================================================ HUD
    def draw_ui(self):
        ui, p = self.ui, self.player
        ui.begin()
        W, H, S = self.w, self.h, ui.s
        if self.white > 0:
            ui.rect(0, 0, W, H, (1.0, 0.97, 0.9, self.white))
        if self.state == "menu":
            self.menu.draw(ui, W, H, S, self.t)
            return
        if self.state == "intro":
            MN.draw_intro(ui, W, H, S, self.intro_t)
            return
        if self.state == "read" and self.reading is not None:
            LO.draw_page(ui, W, H, S, self.reading.idx, self.stats.get("notes", 0))
            return
        if False:
            ui.text("Darken Dungeon", W / 2, H * 0.17, 84, BEIGE, "center", style="title")
            ui.flourish(W / 2, H * 0.17 + 112 * S, 230 * S)
            ui.text("Four sealed depths. One thing that hunts you. Climb toward the light.", W / 2,
                    H * 0.17 + 126 * S, 19, BEIGE_DIM, "center", italic=True)
            lines = ["W A S D  -  walk          Shift  -  run (it hears you)          Ctrl or C  -  crouch",
                     "E or left click  -  open drawers and doors, hide, work the locks",
                     "F or right click  -  the mask: reveals hidden marks, burns after five seconds",
                     "L  -  put out or light your lantern (its oil runs out: find more)",
                     "G or middle click  -  hold out the crucifix, if you have found it",
                     "Shut a door behind you to break its sight. Hide before it finds you.",
                     "Pass quickly beneath the chandeliers."]
            for i, l in enumerate(lines):
                ui.text(l, W / 2, H * 0.47 + i * 30 * S, 17, BEIGE_DIM, "center")
            a = 0.5 + 0.5 * math.sin(self.t * 2.5)
            ui.text("Click to descend", W / 2, H * 0.84, 28, BEIGE, "center", style="title", alpha=a)
            ui.text("X to leave", W / 2, H * 0.84 + 44 * S, 15, BEIGE_DIM, "center", italic=True)
            return
        if self.state == "dead":
            ui.text("You Have Perished", W / 2, H * 0.34, 72, (0.72, 0.12, 0.08), "center", style="title")
            ui.flourish(W / 2, H * 0.34 + 100 * S, 200 * S)
            ui.text("Click or press R to rise again at the foot of this place     X to leave", W / 2, H * 0.55,
                    19, BEIGE_DIM, "center", italic=True)
            return
        if self.state == "win":
            MN.draw_ending(ui, W, H, S, self)
            return
        if False:
            ui.text("You Have Escaped", W / 2, H * 0.32, 76, (0.30, 0.24, 0.16), "center", style="title", shadow=False)
            mins, secs = divmod(int(self.play_time), 60)
            ui.text("The daylight finds you after %d minutes and %d seconds in the dark." % (mins, secs), W / 2,
                    H * 0.5, 21, (0.38, 0.30, 0.20), "center", italic=True, shadow=False)
            ui.text("Click to descend into a new dungeon     X to leave", W / 2, H * 0.6, 17,
                    (0.42, 0.34, 0.24), "center", italic=True, shadow=False)
            return
        if self.state == "pause":
            self.menu.draw(ui, W, H, S, self.t, title=False)
            return
        if False:
            ui.text("Paused", W / 2, H * 0.38, 64, BEIGE, "center", style="title")
            ui.flourish(W / 2, H * 0.38 + 88 * S, 160 * S)
            ui.text("Esc or click to return     X to leave the dungeon", W / 2, H * 0.52, 19, BEIGE_DIM, "center",
                    italic=True)
            return
        if not p.alive or self.escaping:
            return

        s = self.sector
        door = self.level.doors[s]
        # sector title card
        if self.title_t > 0:
            a = min(1.0, (7.0 - self.title_t) / 1.2, self.title_t / 1.5)
            ui.text(C.SECTOR_NAMES[s], W / 2, H * 0.16, 54, BEIGE, "center", style="title", alpha=a)
            ui.flourish(W / 2, H * 0.16 + 74 * S, 170 * S, alpha=a)
            ui.text("the %s depth" % ["first", "second", "third", "fourth"][s], W / 2, H * 0.16 + 82 * S, 18,
                    BEIGE_DIM, "center", italic=True, alpha=a)
        # what you carry (top left)
        x, y = 28 * S, 22 * S
        ui.text(C.SECTOR_NAMES[s], x, y, 22, BEIGE, style="title")
        y += 34 * S
        ui.rect(x, y, 150 * S, max(1, S), (*BEIGE_DIM, 0.6))
        y += 8 * S
        found = p.found_digits.get(s, {})
        marks = "   ".join(found.get(i, "-") for i in range(4))
        ui.text("Marks   %s" % marks, x, y, 16, BEIGE_DIM)
        y += 22 * S
        if "key" in door.locks:
            ui.text("The brass key" if s in p.keys else "No key", x, y, 16, BEIGE_DIM if s in p.keys else (*BEIGE_DIM, 0.55),
                    italic=s not in p.keys)
            y += 22 * S
        if "lockpick" in door.locks or p.lockpicks:
            ui.text("Lockpicks   %d" % p.lockpicks, x, y, 16, BEIGE_DIM)
            y += 22 * S
        if "gem" in door.locks:
            ui.text("A gem, unproven" if p.gem else "No gem", x, y, 16, BEIGE_DIM, italic=not p.gem)
            y += 22 * S
        if p.has_cross:
            ui.text("An iron crucifix  (G)", x, y, 16, (0.86, 0.74, 0.5))
            y += 22 * S
        ui.text("%d of %d locks undone" % (len(door.solved), len(door.locks)), x, y, 15, (*BEIGE_DIM, 0.7), italic=True)

        # health and stamina (bottom left)
        bx, by = 34 * S, H - 54 * S
        ui.ornate_bar(bx, by, 200 * S, 7 * S, p.health / C.MAX_HEALTH, (*BLOOD, 0.95))
        ui.ornate_bar(bx, by + 22 * S, 200 * S, 3 * S, p.stamina / C.STAMINA_MAX, (*BEIGE_DIM, 0.75))
        # lantern oil: a small amber gauge above the health bar
        ui.text("oil", bx, by - 30 * S, 14, (*BEIGE_DIM, 0.8), italic=True)
        ui.ornate_bar(bx + 30 * S, by - 21 * S, 90 * S, 4 * S, p.fuel / C.LANTERN_FUEL_MAX, (0.85, 0.55, 0.18, 0.9))
        # mask (bottom right)
        left = C.MASK_SAFE_TIME - p.mask_worn
        if p.mask_state == "on":
            txt = "the mask  -  %.1f" % left if left > 0 else "the mask burns you  -  take it off"
            col = (0.62, 0.82, 0.86) if left > 0 else (0.85, 0.3, 0.2)
        elif p.mask_state == "raising":
            txt, col = "you raise the mask...", (0.62, 0.78, 0.82)
        elif p.mask_state == "lowering":
            txt, col = "you lower the mask...", BEIGE_DIM
        elif left <= 0:
            txt, col = "your face still burns  -  safe again in %.1f" % (-left + 0.05), (0.85, 0.45, 0.3, 0.85)
        elif p.mask_worn > 0.05:
            txt, col = "the mask  -  %.1f before it burns" % left, (*BEIGE_DIM, 0.75)
        else:
            txt, col = "the mask is ready", BEIGE_DIM
        ui.text(txt, W - 30 * S, H - 52 * S, 17, col, "right", italic=True)
        if p.lantern and p.fuel < C.LANTERN_LOW:
            ui.text("your lantern gutters, low on oil", W - 30 * S, H - 76 * S, 15, (0.9, 0.6, 0.3, 0.85), "right",
                    italic=True)
        elif not p.lantern:
            ui.text("your lantern is dark" if p.fuel > 0 else "your lantern is dry", W - 30 * S, H - 76 * S, 15,
                    (*BEIGE_DIM, 0.6), "right", italic=True)
        if p.cross_out:
            ui.text("you hold the crucifix out before you", W / 2, H - 40 * S, 16, (0.9, 0.8, 0.55, 0.9), "center",
                    italic=True)

        if self.chapter:
            ui.text("TEST CHAPTER  -  %s" % self.CHAPTERS[self.chapter], W - 30 * S, 24 * S, 18, (0.5, 0.85, 0.5), "right")
        elif self.arena:
            ui.text("TEST ARENA", W - 30 * S, 24 * S, 18, (0.5, 0.85, 0.5), "right")
        elif self.no_monster:
            ui.text("TEST MODE - no monster", W - 30 * S, 24 * S, 18, (0.5, 0.85, 0.5), "right")
        if p.hidden:
            ui.text("hidden", W / 2, 30 * S, 18, (*BEIGE_DIM, 0.8), "center", italic=True)
        if self.prompt and self.action is None:
            ui.text("E", W / 2 - 4 * S, H * 0.61, 20, BEIGE, "right", bold=True)
            ui.rect(W / 2 + 4 * S, H * 0.61 + 13 * S, 10 * S, max(1, S), (*BEIGE_DIM, 0.8))
            ui.text(self.prompt, W / 2 + 20 * S, H * 0.61, 20, BEIGE)
        elif self.action is None and self.lockpick is None:
            ui.rect(W / 2 - 1.5 * S, H / 2 - 1.5 * S, 3 * S, 3 * S, (*BEIGE, 0.35))
        if self.action is None and self.state == "play" and p.held is not None:
            ui.text("T", W / 2 - 4 * S, H * 0.69, 16, BEIGE_DIM, "right", bold=True)
            ui.text("Throw the " + p.held, W / 2 + 20 * S, H * 0.69, 16, BEIGE_DIM)
        if self.action is None and self.state == "play" and self.slam_candidate() is not None:
            ui.text("SPACE", W / 2 - 4 * S, H * 0.655, 16, BEIGE_DIM, "right", bold=True)
            ui.text("Slam the door", W / 2 + 20 * S, H * 0.655, 16, BEIGE_DIM)
        a = self.action
        if a is not None and a["kind"] == "padlock" and a["phase"] == "hold":
            ui.text("W / S or the mouse wheel  -  turn the wheel        A / D  -  choose a wheel", W / 2, H * 0.82, 16,
                    BEIGE_DIM, "center", italic=True)
            ui.text("E or click  -  pull the shackle        Esc  -  let go", W / 2, H * 0.82 + 24 * S, 16, BEIGE_DIM,
                    "center", italic=True)
            hint = "   ".join(found.get(i, "-") for i in range(4))
            ui.text("the marks you found:   %s" % hint, W / 2, H * 0.12, 18, BEIGE, "center", italic=True)
        for i, (m, tleft) in enumerate(self.messages):
            ui.text(m, W / 2, H * 0.70 + i * 26 * S, 18, BEIGE, "center", italic=True, alpha=min(1.0, tleft))
        if self.lockpick is not None:
            self.lockpick.draw(ui, self.t)
            ui.flush_geo()

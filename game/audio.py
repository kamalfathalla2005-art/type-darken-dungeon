"""Sounds are synthesised with numpy at start-up; the monster uses recorded CC0 sounds from sounds/ when present."""
import os
import math
import numpy as np
import pygame

SR = 44100
# recorded furniture sounds (CC0, see sounds/CREDITS.txt)
FURNITURE_SOUNDS = ["door_open_1", "door_open_2", "door_close_1", "door_close_2", "drawer_open_1", "drawer_open_2",
                    "drawer_close_1", "drawer_close_2", "wardrobe_in", "wardrobe_out", "wardrobe_creak",
                    "bed_in", "bed_out", "chandelier_creak", "chandelier_crash",
                    "lighter_open", "lighter_strike", "lighter_close", "lantern_light", "lantern_off"]
MASTER = 0.65   # headroom: lots of sounds at once must never add up past full scale (that crackles)


def _env(n, attack, release):
    e = np.ones(n, dtype=np.float32)
    a = max(1, int(attack * SR))
    r = max(1, int(release * SR))
    e[:a] = np.linspace(0, 1, a)
    e[-r:] *= np.linspace(1, 0, r)
    return e


def _noise(n, rng):
    return rng.uniform(-1, 1, n).astype(np.float32)


def _lowpass(x, k):
    """One-pole low-pass; k in (0,1], smaller = darker."""
    y = np.empty_like(x)
    acc = 0.0
    for i in range(len(x)):
        acc += k * (x[i] - acc)
        y[i] = acc
    return y


def _lp_fast(x, width):
    """Moving-average low-pass (vectorised)."""
    if width <= 1:
        return x
    c = np.cumsum(np.concatenate([[0.0], x]))
    y = (c[width:] - c[:-width]) / width
    return np.concatenate([y, np.zeros(width - 1)]).astype(np.float32)


def _to_sound(mono, vol=0.8):
    mono = np.clip(mono, -1, 1) * vol
    stereo = np.repeat((mono * 32767).astype(np.int16)[:, None], 2, axis=1)
    return pygame.sndarray.make_sound(np.ascontiguousarray(stereo))


class Audio:
    def __init__(self):
        self.ok = False
        try:
            pygame.mixer.init(SR, -16, 2, 512)
            pygame.mixer.set_num_channels(40)
            self.ok = True
        except Exception as e:  # no audio device: game still runs silently
            print("Audio disabled:", e)
            return
        rng = np.random.default_rng(1)
        t = lambda d: np.arange(int(d * SR), dtype=np.float32) / SR
        s = {}

        # heavy breathing: band-limited noise shaped into gasping in/out cycles
        d = 2.4
        tt = t(d)
        n = _noise(len(tt), rng)
        breath = _lp_fast(n, 6) - _lp_fast(n, 40) * 0.8
        cyc = np.sin(tt * 2 * math.pi / 0.6)
        envb = np.clip(cyc, 0, 1) ** 1.5 * 0.9 + np.clip(-cyc, 0, 1) ** 2 * 0.6
        s["breath"] = _to_sound(breath * envb * 2.2, 0.9)

        # heartbeat: two low thumps
        d = 0.8
        tt = t(d)
        hb = np.zeros_like(tt)
        for start, amp in ((0.0, 1.0), (0.22, 0.7)):
            m = tt >= start
            k = tt[m] - start
            hb[m] += amp * np.sin(2 * math.pi * 48 * k) * np.exp(-k * 18)
        s["heart"] = _to_sound(hb, 1.0)

        # monster growl: detuned saws + noise, slow wobble
        d = 2.0
        tt = t(d)
        f = 55 + 8 * np.sin(tt * 3.0)
        ph = np.cumsum(f) / SR
        saw = (ph % 1.0) * 2 - 1 + ((ph * 1.03) % 1.0) * 2 - 1
        g = _lp_fast(saw * 0.5 + _noise(len(tt), rng) * 0.5, 12) * (0.6 + 0.4 * np.sin(tt * 17))
        s["growl"] = _to_sound(g * _env(len(tt), 0.2, 0.6) * 1.8, 0.9)

        # monster scream for the kill
        d = 1.3
        tt = t(d)
        f = 300 + 500 * np.exp(-tt * 2) + 40 * np.sin(tt * 60)
        ph = np.cumsum(f) / SR
        sc = np.sign(np.sin(2 * math.pi * ph)) * 0.4 + _noise(len(tt), rng) * 0.6
        s["scream"] = _to_sound(_lp_fast(sc, 3) * _env(len(tt), 0.01, 0.5), 1.0)

        # monster footstep (heavy thud) and player footstep (scuff)
        tt = t(0.25)
        s["mstep"] = _to_sound((np.sin(2 * math.pi * 60 * tt) * 0.8 + _lp_fast(_noise(len(tt), rng), 20) * 2) *
                               np.exp(-tt * 22), 0.9)
        tt = t(0.12)
        s["step"] = _to_sound(_lp_fast(_noise(len(tt), rng), 8) * np.exp(-tt * 40) * 1.6, 0.5)

        # chandelier creak (squeaky frequency sweep) and crash (glass + metal)
        tt = t(0.6)
        f = 420 + 200 * np.sin(tt * 9)
        ph = np.cumsum(f) / SR
        cr = np.sign(np.sin(2 * math.pi * ph)) * 0.25 * (0.5 + 0.5 * np.sin(tt * 40))
        s["creak"] = _to_sound(_lp_fast(cr, 5) * _env(len(tt), 0.05, 0.2), 0.8)
        tt = t(1.4)
        crash = _noise(len(tt), rng) * np.exp(-tt * 4)
        for fr in (1800, 2600, 3500, 900):
            crash += np.sin(2 * math.pi * fr * tt) * np.exp(-tt * 3) * 0.2
        crash += np.sin(2 * math.pi * 70 * tt) * np.exp(-tt * 10)
        s["crash"] = _to_sound(crash, 0.9)

        # drawer slide, lock click, lock pick scrape, pick snap, door rumble, pickup chime, mask whisper
        tt = t(0.35)
        s["drawer"] = _to_sound(_lp_fast(_noise(len(tt), rng), 15) * _env(len(tt), 0.03, 0.1) * 2.5, 0.6)
        tt = t(0.12)
        s["click"] = _to_sound((np.sin(2 * math.pi * 2200 * tt) + _noise(len(tt), rng)) * np.exp(-tt * 60), 0.6)
        tt = t(0.3)
        s["scrape"] = _to_sound(_noise(len(tt), rng) * (0.4 + 0.6 * np.sin(tt * 90) ** 2) * _env(len(tt), 0.02, 0.1) * 0.5, 0.5)
        tt = t(0.25)
        s["snap"] = _to_sound((_noise(len(tt), rng) + np.sin(2 * math.pi * 3000 * tt)) * np.exp(-tt * 35), 0.8)
        tt = t(2.2)
        rum = _lp_fast(_noise(len(tt), rng), 60) * 6 + np.sin(2 * math.pi * 40 * tt) * 0.4
        s["door"] = _to_sound(rum * _env(len(tt), 0.3, 0.8), 0.9)
        tt = t(0.6)
        s["pickup"] = _to_sound((np.sin(2 * math.pi * 880 * tt) + 0.5 * np.sin(2 * math.pi * 1320 * tt)) *
                                np.exp(-tt * 6) * 0.5, 0.6)
        tt = t(1.0)
        wh = _lp_fast(_noise(len(tt), rng), 3) * (0.5 + 0.5 * np.sin(tt * 23)) * _env(len(tt), 0.3, 0.4)
        wh += np.sin(2 * math.pi * 220 * tt + 3 * np.sin(tt * 5)) * 0.15 * _env(len(tt), 0.3, 0.4)
        s["mask"] = _to_sound(wh, 0.6)
        tt = t(0.9)
        sh = _noise(len(tt), rng) * np.exp(-tt * 7)
        for fr in (2400, 3100, 4700):
            sh += np.sin(2 * math.pi * fr * tt) * np.exp(-tt * 5) * 0.3
        s["shatter"] = _to_sound(sh, 0.8)
        tt = t(0.4)
        s["hurt"] = _to_sound(_lp_fast(_noise(len(tt), rng), 10) * np.sin(tt * 40) * _env(len(tt), 0.01, 0.2) * 3, 0.7)

        # door slammed open by the monster: heavy wooden thud + crack
        tt = t(0.7)
        bang = np.sin(2 * math.pi * 55 * tt) * np.exp(-tt * 9) + _lp_fast(_noise(len(tt), rng), 6) * np.exp(-tt * 18) * 2
        bang += _noise(len(tt), rng) * np.exp(-tt * 40) * 0.6
        s["bang"] = _to_sound(bang, 1.0)
        # ordinary door creak (player)
        tt = t(0.5)
        f = 260 + 90 * np.sin(tt * 7)
        ph = np.cumsum(f) / SR
        cr = np.sign(np.sin(2 * math.pi * ph)) * 0.18 * (0.5 + 0.5 * np.sin(tt * 31))
        s["rdoor"] = _to_sound(_lp_fast(cr, 9) * _env(len(tt), 0.04, 0.15) + _lp_fast(_noise(len(tt), rng), 30) * 0.8 * _env(len(tt), 0.02, 0.2), 0.7)

        # ambient drone (loops)
        tt = t(6.0)
        amb = (np.sin(2 * math.pi * 41 * tt) * 0.3 + np.sin(2 * math.pi * 61.5 * tt) * 0.15 +
               _lp_fast(_noise(len(tt), rng), 200) * 3)
        amb *= 0.7 + 0.3 * np.sin(2 * math.pi * tt / 6.0)
        s["ambient"] = _to_sound(amb, 0.35)

        # ------------------------------------------------------------------ the monster's voice
        # (all of these can be heard through walls - muffled copies are made below)
        def band(x, lo_w, hi_w):
            return _lp_fast(x, lo_w) - _lp_fast(x, hi_w)

        def voice(dur, f0, formants, rough=0.0, gain=1.0):
            tt = t(dur)
            f = f0(tt)
            ph = 2 * math.pi * np.cumsum(f) / SR
            out = np.zeros_like(tt)
            for k in range(1, 28):
                fk = k * f
                amp = np.zeros_like(tt)
                for F, g, bw in formants:
                    amp += g * np.exp(-((fk - F) / bw) ** 2)
                out += amp * np.sin(k * ph) / k ** 0.3
            if rough:
                out *= 1.0 + rough * (_lp_fast(_noise(len(tt), rng), 40) * 8)
            return out * gain / max(1e-6, np.abs(out).max())

        # wet, rattling breath: a ragged inhale, then a long gurgling exhale (loops)
        d = 3.2
        tt = t(d)
        n = _noise(len(tt), rng)
        inh = band(n, 3, 14) * (0.6 + 0.4 * np.sign(np.sin(2 * math.pi * 27 * tt)))
        exh = band(n, 10, 60) * (0.55 + 0.45 * np.sin(2 * math.pi * 17 * tt) ** 2)
        fry = np.clip(np.sin(2 * math.pi * 62 * tt), 0.9, 1.0) - 0.9
        env_in = np.clip(np.sin(np.clip(tt / 1.1, 0, 1) * math.pi), 0, 1) * (tt < 1.1)
        env_ex = np.clip(np.sin(np.clip((tt - 1.25) / 1.7, 0, 1) * math.pi), 0, 1) * (tt > 1.25) * (tt < 2.95)
        wheeze = inh * env_in * 2.4 + (exh * 3.2 + fry * 6.0) * env_ex
        s["wheeze"] = _to_sound(wheeze * 1.6, 0.9)

        # a low, never-ending murmur of a groan (loops)
        g = voice(6.0, lambda x: 78 + 9 * np.sin(x * 0.9) + 4 * np.sin(x * 5.3),
                  [(480, 1.0, 140), (1050, 0.5, 220), (2400, 0.12, 400)], rough=0.6)
        g *= 0.55 + 0.45 * np.sin(2 * math.pi * t(6.0) / 6.0)
        g *= np.clip(np.sin(np.linspace(0, math.pi, len(g))) * 3, 0, 1)
        s["groanl"] = _to_sound(g * 0.9, 0.7)

        # one-shots: a rising moan, teeth clacking, sniffing, chain dragging, a shriek
        s["groan"] = _to_sound(voice(1.8, lambda x: 150 - 60 * x / 1.8 + 6 * np.sin(x * 31),
                                     [(600, 1.0, 160), (1000, 0.6, 200), (2600, 0.15, 400)], rough=0.9) *
                               _env(len(t(1.8)), 0.08, 0.6), 0.95)
        tt = t(0.55)
        clack = np.zeros_like(tt)
        for c0 in (0.02, 0.09, 0.13, 0.24, 0.29, 0.41):
            m_ = tt >= c0
            k = tt[m_] - c0
            clack[m_] += (np.sin(2 * math.pi * 2600 * k) * 0.6 + _noise(m_.sum(), rng) * 0.7) * np.exp(-k * 170)
        s["clack"] = _to_sound(clack * 1.4, 0.9)
        tt = t(0.9)
        sn = np.zeros_like(tt)
        for c0, ln in ((0.0, 0.13), (0.2, 0.12), (0.38, 0.22)):
            m_ = (tt >= c0) & (tt < c0 + ln)
            k = (tt[m_] - c0) / ln
            sn[m_] += band(_noise(m_.sum(), rng), 2, 9) * np.sin(k * math.pi)
        s["sniff"] = _to_sound(sn * 3.0, 0.85)
        tt = t(0.7)
        drag = band(_noise(len(tt), rng), 4, 30) * _env(len(tt), 0.05, 0.3) * 1.4
        for c0, fr in ((0.05, 2400), (0.21, 3700), (0.33, 2900), (0.5, 5100)):
            m_ = tt >= c0
            k = tt[m_] - c0
            drag[m_] += np.sin(2 * math.pi * fr * k) * np.exp(-k * 28) * 0.45
        s["drag"] = _to_sound(drag, 0.8)
        tt = t(1.1)
        f = 700 + 900 * np.exp(-tt * 1.5) + 60 * np.sin(tt * 75)
        ph = np.cumsum(f) / SR
        shr = (np.sin(2 * math.pi * ph) + 0.5 * np.sin(4 * math.pi * ph)) * 0.6 + band(_noise(len(tt), rng), 2, 12) * 1.5
        s["shriek"] = _to_sound(shr * _env(len(tt), 0.02, 0.4), 1.0)
        # heavier footfall with a wet slap
        tt = t(0.3)
        s["mstep"] = _to_sound((np.sin(2 * math.pi * 52 * tt) * 0.9 + _lp_fast(_noise(len(tt), rng), 16) * 2.4 +
                                band(_noise(len(tt), rng), 3, 12) * np.exp(-tt * 60) * 1.2) * np.exp(-tt * 20), 1.0)

        # recorded monster sounds (CC0, see sounds/CREDITS.txt) replace the synthesised ones when present
        folder = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "sounds")
        for name, fn, vol in (("wheeze", "monster_breathing", 0.9), ("groan", "monster_moan", 0.9),
                              ("growl", "monster_growl", 0.9), ("shriek", "monster_shriek", 0.9),
                              ("mstep", "monster_step", 0.9), ("drag", "monster_drag", 0.9),
                              ("kill", "monster_kill_scream", 1.0), ("crossscream", "monster_cross_scream", 1.0),
                              ("breath_a", "player_breath_near", 1.0), ("breath_b", "player_breath_hiding", 1.0),
                              ("breath_c", "player_breath_very_near", 1.0),
                              ("door_bash1", "door_bash1", 1.0), ("door_bash2", "door_bash2", 1.0),
                              ("door_break", "door_break", 1.0), ("door_slam", "door_slam", 1.0),
                              ("door_creak", "door_creak", 1.0),
                              ("glass_shatter", "glass_shatter", 1.0), ("glass_clink", "glass_clink", 1.0),
                              ("glass_crunch", "glass_crunch", 1.0), ("prop_bump", "prop_bump", 1.0),
                              ("prop_fall_light", "prop_fall_light", 1.0), ("prop_fall_heavy", "prop_fall_heavy", 1.0),
                              ("metal_fall", "metal_fall", 1.0), ("prop_scrape", "prop_scrape", 1.0),
                              ("prowl_warning", "prowl_warning", 1.0),
                              ("amb_oubliette", "amb_oubliette", 1.0), ("amb_catacombs", "amb_catacombs", 1.0),
                              ("amb_undercroft", "amb_undercroft", 1.0), ("amb_keep", "amb_keep", 1.0),
                              ("bones_1", "bones_1", 1.0), ("bones_2", "bones_2", 1.0), ("bones_3", "bones_3", 1.0),
                              ("wade_1", "wade_1", 1.0), ("wade_2", "wade_2", 1.0), ("wade_3", "wade_3", 1.0),
                              ("wade_4", "wade_4", 1.0), ("torches_out", "torches_out", 1.0),
                              ("whisper_1", "whisper_1", 1.0), ("whisper_2", "whisper_2", 1.0),
                              ("stinger", "stinger", 1.0), ("knocks", "knocks", 1.0),
                              ("kill_crunch", "kill_crunch", 1.0)) + tuple((n, n, 1.0) for n in FURNITURE_SOUNDS):
            path = os.path.join(folder, fn + ".wav")
            if not os.path.exists(path):
                path = os.path.join(folder, fn + ".ogg")
            try:
                snd = pygame.mixer.Sound(path)
                arr = pygame.sndarray.array(snd).astype(np.float32) / 32767.0
                mono = arr.mean(axis=1) if arr.ndim == 2 else arr
                s[name] = _to_sound(mono, vol)
            except Exception as e:
                print("Using built-in sound for", name, "-", e)
        for name, fallback in (("kill", "scream"), ("crossscream", "shriek"),
                               ("breath_a", "breath"), ("breath_b", "breath"), ("breath_c", "breath"),
                               ("door_bash1", "bang"), ("door_bash2", "bang"), ("door_break", "crash"),
                               ("door_slam", "bang"), ("door_creak", "rdoor"),
                               ("glass_shatter", "shatter"), ("glass_clink", "click"), ("glass_crunch", "click"),
                               ("prop_bump", "bang"), ("prop_fall_light", "crash"), ("prop_fall_heavy", "crash"),
                               ("metal_fall", "crash"), ("prop_scrape", "scrape"), ("prowl_warning", "groan"),
                               ("amb_oubliette", "ambient"), ("amb_catacombs", "ambient"),
                               ("amb_undercroft", "ambient"), ("amb_keep", "ambient"),
                               ("bones_1", "step"), ("bones_2", "step"), ("bones_3", "step"), ("wade_1", "step"),
                               ("wade_2", "step"), ("wade_3", "step"), ("wade_4", "step"), ("torches_out", "ambient"),
                               ("whisper_1", "breath"), ("whisper_2", "breath"), ("stinger", "scream"), ("knocks", "bang"), ("kill_crunch", "crash"),
                               ("door_open_1", "rdoor"), ("door_open_2", "rdoor"), ("door_close_1", "rdoor"),
                               ("door_close_2", "rdoor"), ("drawer_open_1", "drawer"), ("drawer_open_2", "drawer"),
                               ("drawer_close_1", "drawer"), ("drawer_close_2", "drawer"), ("wardrobe_in", "drawer"),
                               ("wardrobe_out", "drawer"), ("wardrobe_creak", "rdoor"), ("bed_in", "drawer"),
                               ("bed_out", "drawer"), ("chandelier_creak", "creak"), ("chandelier_crash", "crash"),
                               ("lighter_open", "click"), ("lighter_strike", "click"), ("lighter_close", "click"),
                               ("lantern_light", "mask"), ("lantern_off", "click")):
            s.setdefault(name, s[fallback])
        # the old droning groan loop is replaced by one-off moans, so it stays silent
        s["groanl"] = _to_sound(np.zeros(SR // 2, dtype=np.float32), 0.0)

        # muffled copies (what you hear through stone): low-passed and a little quieter
        self.spatial = ["wheeze", "groanl", "growl", "groan", "clack", "sniff", "drag", "mstep", "bang", "crash",
                        "scream", "shriek", "door_bash1", "door_bash2", "door_break", "door_slam", "door_creak",
                        "glass_shatter", "glass_clink", "prop_bump", "prop_fall_light", "prop_fall_heavy",
                        "metal_fall", "prop_scrape", "prowl_warning", "wade_1", "wade_2", "wade_3", "wade_4", "knocks", "step",
                        "door_open_1", "door_open_2", "door_close_1", "door_close_2", "wardrobe_creak",
                        "chandelier_creak", "chandelier_crash"]
        for name in self.spatial:
            arr = pygame.sndarray.array(s[name])[:, 0].astype(np.float32) / 32767.0
            muff = _lp_fast(_lp_fast(arr, 38), 38) * 1.6
            s[name + "_m"] = _to_sound(muff, 0.85)

        self.s = s
        self.loops = {}
        names = ("amb_oubliette", "amb_catacombs", "amb_undercroft", "amb_keep", "breath_a", "breath_b", "breath_c", "heart", "ambient", "growl", "growl_m", "wheeze", "wheeze_m", "groanl", "groanl_m")
        for i, name in enumerate(names):
            ch = pygame.mixer.Channel(i)
            ch.play(s[name], loops=-1)
            ch.set_volume(0.0)
            self.loops[name] = ch
        pygame.mixer.set_reserved(len(names))
        self.loops["ambient"].set_volume(0.5 * MASTER)

    # ------------------------------------------------------------------ playback
    def play(self, name, vol=1.0, pan=0.0):
        if not self.ok:
            return
        ch = self.s[name].play()
        if ch:
            l = vol * MASTER * min(1.0, 1.0 - pan)
            r = vol * MASTER * min(1.0, 1.0 + pan)
            ch.set_volume(max(0.0, l), max(0.0, r))

    @staticmethod
    def spatialise(dx, dz, yaw, maxd, occlusion):
        """Returns (left, right, muffle) gains for a source at (dx, dz) from the listener.

        Equal-power panning on the angle to the source; quieter with distance; sources behind you are
        slightly duller and quieter so front and back can be told apart; walls (occlusion 0..1+) muffle
        and soften the sound but never silence it."""
        d = math.hypot(dx, dz)
        if d > maxd:
            return 0.0, 0.0, 0.0
        rx, rz = math.cos(yaw), math.sin(yaw)      # listener's right
        fx, fz = math.sin(yaw), -math.cos(yaw)     # listener's forward
        dd = max(d, 0.3)
        side = (dx * rx + dz * rz) / dd            # -1 left .. +1 right
        front = (dx * fx + dz * fz) / dd           # -1 behind .. +1 ahead
        near = min(1.0, d / 2.5)                   # very close: centred, inside your head
        side *= near * 0.88                        # a little bleed into the far ear sounds natural
        a = (side + 1) * math.pi / 4
        l, r = math.cos(a), math.sin(a)
        gain = max(0.0, 1 - d / maxd) ** 1.3
        muffle = min(1.0, occlusion * 0.75)
        gain *= 0.8 ** min(occlusion, 4)
        if front < 0:
            gain *= 1 + 0.18 * front
            muffle = min(1.0, muffle - front * 0.25)
        return l * gain * 1.41, r * gain * 1.41, muffle

    def play3d(self, name, dx, dz, yaw, maxd=25.0, vol=1.0, occlusion=0.0):
        if not self.ok:
            return
        l, r, muff = self.spatialise(dx, dz, yaw, maxd, occlusion)
        if l + r < 0.01:
            return
        for nm, w in ((name, 1 - muff), (name + "_m", muff)):
            if w > 0.02 and nm in self.s:
                ch = self.s[nm].play()
                if ch:
                    ch.set_volume(min(1.0, l * w * vol * MASTER), min(1.0, r * w * vol * MASTER))

    def loop3d(self, name, dx, dz, yaw, maxd=25.0, vol=1.0, occlusion=0.0):
        if not self.ok:
            return
        l, r, muff = self.spatialise(dx, dz, yaw, maxd, occlusion)
        vol *= MASTER
        self.loops[name].set_volume(min(1.0, l * (1 - muff) * vol), min(1.0, r * (1 - muff) * vol))
        self.loops[name + "_m"].set_volume(min(1.0, l * muff * vol), min(1.0, r * muff * vol))

    def play_at(self, name, src, listener, yaw, maxd=20.0, vol=1.0):
        """Positioned one-shot without wall information (kept for simple uses)."""
        self.play3d(name, src[0] - listener[0], src[1] - listener[1], yaw, maxd, vol, 0.0)

    def solo(self, name, vol=1.0):
        """Play one sound on its own: every other sound is cut first so nothing piles up and distorts."""
        if not self.ok:
            return
        for ch in self.loops.values():
            ch.set_volume(0.0)
        for i in range(len(self.loops), pygame.mixer.get_num_channels()):
            pygame.mixer.Channel(i).stop()
        ch = self.s[name].play()
        if ch:
            ch.set_volume(vol, vol)

    def set_loop(self, name, vol):
        if self.ok:
            self.loops[name].set_volume(max(0.0, min(1.0, vol * MASTER)))

    def stop_all_loops(self):
        if self.ok:
            for ch in self.loops.values():
                ch.set_volume(0.0)

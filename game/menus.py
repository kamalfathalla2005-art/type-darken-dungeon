"""Title screen, pause menu, settings, difficulty, checkpoint saves, the intro and the ending.

settings.json and save.json live next to main.py.
"""
import json
import math
import os

import pygame

from . import config as C
from .ui import BEIGE, BEIGE_DIM

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SETTINGS_PATH = os.path.join(ROOT, "settings.json")
SAVE_PATH = os.path.join(ROOT, "save.json")

DEFAULT_SETTINGS = {"volume": 1.0, "sensitivity": 1.0, "brightness": 1.0, "fov": 75, "difficulty": "Normal", "quality": "High",
                    "display": "Fullscreen",
                    "best_time": None}


def _load(path, default):
    try:
        with open(path) as f:
            d = json.load(f)
        out = dict(default) if default is not None else {}
        out.update(d)
        return out
    except Exception:
        return dict(default) if default is not None else None


def _save(path, data):
    try:
        with open(path, "w") as f:
            json.dump(data, f, indent=1)
    except Exception:
        pass


def load_settings():
    return _load(SETTINGS_PATH, DEFAULT_SETTINGS)


def save_settings(s):
    _save(SETTINGS_PATH, s)


def load_save():
    d = _load(SAVE_PATH, None)
    return d if d and "seed" in d else None


def write_save(data):
    _save(SAVE_PATH, data)


def clear_save():
    try:
        os.remove(SAVE_PATH)
    except OSError:
        pass


# ------------------------------------------------------------------ difficulty
_BASE = {k: getattr(C, k) for k in ("MONSTER_CHASE_SPEED", "MASK_SAFE_TIME", "WALK_NOISE", "SPRINT_NOISE",
                                     "MONSTER_SPAWN_DELAY", "MONSTER_DAMAGE") if hasattr(C, k)}
DIFFICULTIES = {
    "Easy": dict(speed=0.85, mask=7.0, hear=0.8, spawn=+10, prowl=1.5, cross=True,
                 blurb="A slower hunter, a gentler mask, more time between its searches."),
    "Normal": dict(speed=1.0, mask=5.0, hear=1.0, spawn=0, prowl=1.0, cross=True,
                   blurb="The dungeon as it was meant to be."),
    "Nightmare": dict(speed=1.12, mask=3.5, hear=1.35, spawn=-5, prowl=0.65, cross=False,
                      blurb="It is faster, it hears more, it searches often. There is no crucifix."),
}
DIFF_ORDER = ["Easy", "Normal", "Nightmare"]


def apply_difficulty(name):
    d = DIFFICULTIES.get(name, DIFFICULTIES["Normal"])
    if "MONSTER_CHASE_SPEED" in _BASE:
        b = _BASE["MONSTER_CHASE_SPEED"]
        C.MONSTER_CHASE_SPEED = [v * d["speed"] for v in b] if isinstance(b, (list, tuple)) else b * d["speed"]
    C.MASK_SAFE_TIME = d["mask"]
    C.MASK_STRAIN_MAX = d["mask"] * 2
    C.WALK_NOISE = _BASE["WALK_NOISE"] * d["hear"]
    C.SPRINT_NOISE = _BASE["SPRINT_NOISE"] * d["hear"]
    C.MONSTER_SPAWN_DELAY = [max(5, v + d["spawn"]) for v in _BASE["MONSTER_SPAWN_DELAY"]]
    C.PROWL_SCALE = d["prowl"]
    C.CROSS_ENABLED = d["cross"]


# ------------------------------------------------------------------ the story
INTRO = [
    "They brought you down in the dark, past the last of the lamps.",
    "Four depths under the old Keep, each sealed by a door that does not want to open.",
    "Something was walled in down here, long ago. The monks called it the Martyr.",
    "They say it was a man once. They say it still remembers being one.",
    "It hunts by sound. It hunts by light. It does not stop.",
    "Find the marks. Open the doors. Climb toward the daylight.",
]


class Menu:
    """A vertical list of options; works with keys (up/down/left/right/enter) and the mouse."""

    def __init__(self, game):
        self.g = game
        self.sel = 0
        self.page = "title"          # title | settings | pause
        self.back_to = "title"
        self.rects = []

    # -------- items for the current page: (label, value-or-None, action)
    def items(self):
        g, st = self.g, self.g.settings
        if self.page == "title":
            out = []
            if load_save() is not None:
                sv = load_save()
                out.append(("Continue", "%s  -  %s" % (C.SECTOR_NAMES[sv["sector"]], sv.get("difficulty", "Normal")),
                            "continue"))
            out += [("New descent", None, "new"),
                    ("Difficulty", st["difficulty"], "diff"),
                    ("Settings", None, "settings"),
                    ("Leave", None, "quit")]
            return out
        if self.page == "chapters":
            return [("The Monster", None, "ch_monster"), ("Doors, Marks & Gems", None, "ch_doors"),
                    ("Hazards & Objects", None, "ch_hazards"), ("Showcase: walk the dungeon", None, "ch_showcase"),
                    ("Settings", None, "settings"), ("Leave", None, "quit")]
        if self.page == "pause":
            return [("Return", None, "resume"), ("Settings", None, "settings"),
                    ("Back to the chapters" if g.test_chapters else "Abandon the descent", None, "title"),
                    ("Leave", None, "quit")]
        return [("Volume", "%d%%" % round(st["volume"] * 100), "volume"),
                ("Mouse sensitivity", "%.1fx" % st["sensitivity"], "sensitivity"),
                ("Brightness", "%d%%" % round(st["brightness"] * 100), "brightness"),
                ("Field of view", "%d" % st["fov"], "fov"),
                ("Graphics quality", st.get("quality", "High"), "quality"),
                ("Display  (F11)", st.get("display", "Fullscreen"), "display"),
                ("Back", None, "back")]

    def open(self, page):
        self.page, self.sel = page, 0

    def adjust(self, action, d):
        g, st = self.g, self.g.settings
        if action == "diff":
            i = (DIFF_ORDER.index(st["difficulty"]) + d) % len(DIFF_ORDER)
            st["difficulty"] = DIFF_ORDER[i]
        elif action == "volume":
            st["volume"] = round(min(1.0, max(0.0, st["volume"] + 0.1 * d)), 2)
        elif action == "sensitivity":
            st["sensitivity"] = round(min(3.0, max(0.3, st["sensitivity"] + 0.1 * d)), 2)
        elif action == "brightness":
            st["brightness"] = round(min(1.8, max(0.6, st["brightness"] + 0.05 * d)), 2)
        elif action == "fov":
            st["fov"] = int(min(100, max(60, st["fov"] + 5 * d)))
        elif action == "display":
            if hasattr(g, "set_display"):
                g.set_display(st.get("display", "Fullscreen") != "Fullscreen")
        elif action == "quality":
            st["quality"] = "Low" if st.get("quality", "High") == "High" else "High"
            save_settings(st)
            g.set_quality()
        else:
            return False
        g.apply_settings()
        save_settings(st)
        g.audio.play("click", 0.4)
        return True

    def activate(self, action):
        g = self.g
        g.audio.play("click", 0.5)
        if self.adjust(action, +1):
            return
        if action == "continue":
            g.continue_game()
        elif action == "new":
            g.start_new_descent()
        elif action.startswith("ch_"):
            g.start_chapter(action[3:])
        elif action == "settings":
            self.back_to = self.page
            self.open("settings")
        elif action == "back":
            self.open(self.back_to)
        elif action == "resume":
            g.state = "play"
            g.grab(True)
        elif action == "title":
            g.to_title()
        elif action == "quit":
            g.quit_requested = True

    def event(self, e):
        items = self.items()
        if e.type == pygame.KEYDOWN:
            if e.key in (pygame.K_UP, pygame.K_w):
                self.sel = (self.sel - 1) % len(items)
            elif e.key in (pygame.K_DOWN, pygame.K_s):
                self.sel = (self.sel + 1) % len(items)
            elif e.key in (pygame.K_LEFT, pygame.K_a):
                self.adjust(items[self.sel][2], -1)
            elif e.key in (pygame.K_RIGHT, pygame.K_d):
                self.adjust(items[self.sel][2], +1)
            elif e.key in (pygame.K_RETURN, pygame.K_SPACE, pygame.K_e):
                self.activate(items[self.sel][2])
            elif e.key == pygame.K_ESCAPE:
                if self.page == "settings":
                    self.open(self.back_to)
                elif self.page == "pause":
                    self.activate("resume")
        elif e.type == pygame.MOUSEMOTION:
            for i, r in enumerate(self.rects):
                if r[0] <= e.pos[0] <= r[2] and r[1] <= e.pos[1] <= r[3]:
                    self.sel = i
        elif e.type == pygame.MOUSEBUTTONDOWN and e.button in (1, 3):
            for i, r in enumerate(self.rects):
                if r[0] <= e.pos[0] <= r[2] and r[1] <= e.pos[1] <= r[3]:
                    self.sel = i
                    act = items[i][2]
                    if e.button == 3:
                        self.adjust(act, -1)
                    else:
                        self.activate(act)

    def draw(self, ui, W, H, S, t, title=True):
        items = self.items()
        self.sel = min(self.sel, len(items) - 1)
        cx = W * 0.27 if self.page != "pause" else W / 2      # keep the hallway (and what's in it) in view
        if self.page != "pause":
            ui.rect(0, 0, W * 0.54, H, (0.0, 0.0, 0.0, 0.35))
        if self.page == "title":
            ui.text("Darken Dungeon", cx, H * 0.14, 84, BEIGE, "center", style="title")
            ui.flourish(cx, H * 0.14 + 112 * S, 220 * S)
        elif self.page == "chapters":
            ui.text("Test Chapters", cx, H * 0.14, 70, BEIGE, "center", style="title")
            ui.flourish(cx, H * 0.14 + 96 * S, 200 * S)
        elif self.page == "pause":
            ui.text("Paused", W / 2, H * 0.2, 64, BEIGE, "center", style="title")
            ui.flourish(W / 2, H * 0.2 + 88 * S, 160 * S)
        else:
            ui.text("Settings", cx, H * 0.2, 60, BEIGE, "center", style="title")
            ui.flourish(cx, H * 0.2 + 84 * S, 160 * S)
        y0 = H * 0.46
        self.rects = []
        for i, (label, value, act) in enumerate(items):
            y = y0 + i * 46 * S
            on = i == self.sel
            col = BEIGE if on else BEIGE_DIM
            a = 1.0 if on else 0.75
            if value is None:
                txt = label
            elif act == "continue":
                txt = "%s   -   %s" % (label, value)
            else:
                txt = "%s      <  %s  >" % (label, value)
            ui.text(txt, cx, y, 26 if on else 23, col, "center", style="title", alpha=a)
            if on:
                ui.rect(cx - 170 * S, y + 36 * S, 340 * S, max(1, S), (*BEIGE_DIM, 0.5 + 0.3 * math.sin(t * 3)))
            self.rects.append((cx - 260 * S, y - 4 * S, cx + 260 * S, y + 40 * S))
        if self.page == "title":
            d = DIFFICULTIES[self.g.settings["difficulty"]]
            ui.text(d["blurb"], cx, y0 + len(items) * 46 * S + 14 * S, 16, BEIGE_DIM, "center", italic=True)
            ui.text("Arrow keys or mouse  -  Enter to choose  -  Left / Right to change", cx, H - 46 * S, 14,
                    (*BEIGE_DIM, 0.7), "center", italic=True)
        elif self.page == "settings":
            ui.text("Left / Right (or right-click) to change  -  Esc to go back", cx, H - 46 * S, 14,
                    (*BEIGE_DIM, 0.7), "center", italic=True)
        elif self.page == "chapters":
            blurb = {"ch_monster": "One hall. It wakes at the far end. Let it catch you, or hold out the crucifix.",
                     "ch_doors": "The last door, with all four locks: padlock, key, old lock, gem. No monster.",
                     "ch_hazards": "Chandeliers, glass, barrels, drawers, hiding places, the mask's burn. No monster.",
                     "ch_showcase": "All four depths with no doors and no monster. Press 1 to 4 to jump between them."}
            act = items[self.sel][2]
            if act in blurb:
                ui.text(blurb[act], cx, y0 + len(items) * 46 * S + 14 * S, 16, BEIGE_DIM, "center", italic=True)
            ui.text("Pause (Esc) in a chapter to come back here", cx, H - 46 * S, 14, (*BEIGE_DIM, 0.7), "center",
                    italic=True)


def draw_intro(ui, W, H, S, t):
    """The story, a line at a time."""
    per = 3.6
    i = int(t / per)
    for k in range(min(i + 1, len(INTRO))):
        age = t - k * per
        a = min(1.0, age / 1.2) * (0.55 if k < i else 1.0)
        ui.text(INTRO[k], W / 2, H * 0.24 + k * 44 * S, 22, BEIGE, "center", italic=True, alpha=a)
    ui.text("Click or press Space to begin", W / 2, H * 0.88, 15, (*BEIGE_DIM, 0.6 + 0.3 * math.sin(t * 2.5)),
            "center", italic=True)
    return t > per * len(INTRO) + 2.0


def draw_ending(ui, W, H, S, g):
    st = g.stats
    mins, secs = divmod(int(g.play_time), 60)
    ui.text("You Have Escaped", W / 2, H * 0.16, 80, (0.30, 0.24, 0.16), "center", style="title", shadow=False)
    ui.text("The daylight finds you. Behind you, far below, something screams.", W / 2, H * 0.16 + 104 * S, 20,
            (0.38, 0.30, 0.20), "center", italic=True, shadow=False)
    rows = [("Time in the dark", "%d min %02d s" % (mins, secs)),
            ("Difficulty", g.settings["difficulty"]),
            ("Times you died", str(st.get("deaths", 0))),
            ("Times you hid", str(st.get("hid", 0))),
            ("Glass you broke", str(st.get("glass", 0))),
            ("Doors you slammed", str(st.get("slams", 0))),
            ("Pages of the Martyr found", "%d of %d" % (st.get("notes", 0), st.get("notes_total", 0)))]
    best = g.settings.get("best_time")
    if best is not None:
        bm, bs = divmod(int(best), 60)
        rows.append(("Best time", "%d min %02d s%s" % (bm, bs, "   (new best!)" if st.get("new_best") else "")))
    for i, (k, v) in enumerate(rows):
        y = H * 0.40 + i * 34 * S
        ui.text(k, W / 2 - 20 * S, y, 19, (0.36, 0.28, 0.19), "right", italic=True, shadow=False)
        ui.text(v, W / 2 + 20 * S, y, 19, (0.25, 0.19, 0.12), "left", shadow=False)
    ui.text("Click to return to the title     X to leave", W / 2, H * 0.9, 16, (0.42, 0.34, 0.24), "center",
            italic=True, shadow=False)

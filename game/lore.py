"""Pages scattered through the depths that tell the Martyr's story. Three in each depth.

Reading a page pauses the dungeon (the "read" state); the ending counts how many you found.
"""
import math

from . import meshes as MS
from .gl import Mesh

PAGES = [
    # ---- The Oubliette
    ("A gaoler's tally",
     "Forty-one days since they sealed the lower doors. The prisoners in the deep cells have stopped "
     "calling out. I tell myself it is the cold.\n\nLast night something walked the halls beneath us. "
     "Slow. One foot dragging. It breathed like a man drowning.\n\nI do not go down there with a lamp any more."),
    ("Scratched into a cell wall",
     "IT HEARS YOU RUN\nIT DOES NOT HEAR YOU CREEP\nHIDE BEFORE IT SEES\nNEVER LET IT SEE YOU HIDE"),
    ("A monk's letter, unsent",
     "Brother, the Abbot has given me the Veil to keep. An old mask of bone and linen. Through it the "
     "hidden things are plain: marks on the walls that no torch shows, the true stone among the false.\n\n"
     "But it burns. Wear it too long and it takes the skin. Take it off and let the burning fade before "
     "you wear it again."),
    # ---- The Catacombs
    ("From the Abbey chronicle",
     "In that year Brother Aldric came to us, who wished to bear the sins of others upon his own body. "
     "He wore the thorns. He took the lash. He would not eat.\n\nThe people came from three valleys to "
     "touch him. They called him the Martyr. The Abbot did not like that name."),
    ("A second hand, cramped and hurried",
     "Aldric no longer sleeps. He says he can hear every sin in the Keep above, every lie whispered in "
     "the dark. He says the noise will not stop.\n\nToday he tore out his own eye so that he would only "
     "have to see half of it."),
    ("A note pinned beneath a skull",
     "The bones are loud. Every step on them cracks like a bell rung in the dark.\n\nGo low. Go slow. It "
     "is never far, and it is always listening."),
    # ---- The Undercroft
    ("The Abbot's confession",
     "God forgive me. We walled him in alive, in the deepest place, with the water rising. We told the "
     "valleys he had ascended.\n\nThe sealed doors were my doing. Four depths, four doors, and a key "
     "for each that I gave to men I trusted. I have outlived them all."),
    ("Water-stained, half legible",
     "...it has learned. It used to pass us by when we hid in the cupboards. Now it opens them.\n\n"
     "If it loses you, do not hide close by. It will look. It will look everywhere you might have gone."),
    ("A child's prayer, copied many times",
     "Brother Aldric, who carries the sins,\ncarry not mine.\nI kept the cross you gave me.\nI hold it up "
     "when you come.\nAnd you remember, and you scream, and you go away."),
    # ---- The Keep
    ("The last entry in the guard book",
     "The wind came up the stair tonight and every torch in the Keep went out at once.\n\nWe heard it on "
     "the floors below. Then we heard it on ours."),
    ("On the back of a map of the Keep",
     "The great door at the top opens on the old stair to the yard. Daylight. Real daylight.\n\nWhen the "
     "last lock gives, it will hear. It always hears the doors. Do not stop. Do not look back. Run for the light."),
    ("Unsigned",
     "I think he was a good man, once. I think he still believes he is saving us. Every soul he catches "
     "he means to carry.\n\nI am not ready to be carried. If you are reading this, neither are you. Climb."),
]


class Note:
    def __init__(self, idx, x, y, z, yaw, sector):
        self.idx, self.x, self.y, self.z, self.yaw, self.sector = idx, x, y, z, yaw, sector
        self.read = False


def place_notes(level, props, rng):
    """Three pages per depth on free surfaces (not under a pickup or a bottle)."""
    taken = [(it.x, it.z) for it in level.pickups] + [(m.x, m.z) for m in props.items if m.support is not None]
    notes = []
    per = 3
    for s in range(4):
        spots = [(x, y, z) for (x, y, z, ss) in level.surfaces if ss == s and
                 not any(abs(x - a) < 0.25 and abs(z - b) < 0.25 for a, b in taken)]
        rng.shuffle(spots)
        chosen = []
        for sp in spots:
            if all((sp[0] - c[0]) ** 2 + (sp[2] - c[2]) ** 2 > 36 for c in chosen):
                chosen.append(sp)
            if len(chosen) == per:
                break
        for i, (x, y, z) in enumerate(chosen):
            notes.append(Note(s * per + i, x + rng.uniform(-0.05, 0.05), y + 0.004, z + rng.uniform(-0.05, 0.05),
                              rng.uniform(0, 6.28), s))
    return notes


def build_mesh():
    b = MS.MeshBuilder(jitter=0.0, seed=4)
    b.box(-0.105, 0.0, -0.14, 0.105, 0.004, 0.14, (0.78, 0.70, 0.52), emit=0.10)
    for i in range(7):                                              # faint lines of writing
        z = -0.1 + i * 0.03
        b.box(-0.08, 0.0045, z, 0.07 - (i % 3) * 0.02, 0.005, z + 0.006, (0.30, 0.22, 0.14))
    b.prism(0.06, 0.004, 0.1, 0.018, 0.018, 0.004, 8, (0.45, 0.05, 0.04))   # wax seal
    return Mesh(b.array(), MS.LAYOUT)


def wrap(text, n=62):
    out = []
    for para in text.split("\n"):
        line = ""
        for w in para.split(" "):
            if len(line) + len(w) + 1 > n:
                out.append(line)
                line = w
            else:
                line = (line + " " + w).strip()
        out.append(line)
    return out


def draw_page(ui, W, H, S, idx, found):
    title, body = PAGES[idx]
    pw, ph = 620 * S, 560 * S
    x0, y0 = W / 2 - pw / 2, H / 2 - ph / 2
    ui.rect(0, 0, W, H, (0, 0, 0, 0.55))
    ui.rect(x0, y0, pw, ph, (0.80, 0.72, 0.54, 0.97))
    ui.rect(x0 + 8 * S, y0 + 8 * S, pw - 16 * S, ph - 16 * S, (0.74, 0.66, 0.48, 0.6))
    ink, faded = (0.22, 0.15, 0.09), (0.38, 0.28, 0.18)
    ui.text(title, W / 2, y0 + 30 * S, 30, ink, "center", style="title", shadow=False)
    y = y0 + 92 * S
    for line in wrap(body):
        ui.text(line, x0 + 50 * S, y, 18, ink, italic=True, shadow=False)
        y += 27 * S
    ui.text("Page %d of %d found  -  click or press E to put it down" % (found, len(PAGES)), W / 2,
            y0 + ph - 42 * S, 14, faded, "center", italic=True, shadow=False)

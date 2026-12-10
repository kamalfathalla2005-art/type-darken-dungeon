"""Hand-made room layouts.

Each room is drawn in a canonical frame: u runs left-to-right along the wall with the entrance,
v runs from that wall (v = 0) deeper into the room. The entrance is in the wall just below v = 0, at
column `door`. When a room is placed, the frame is rotated (and sometimes mirrored) to fit the
hallway it grows from - the layout stays exactly as designed.

Furniture: (kind, u, v, facing) where (u, v) is the footprint's lowest cell and facing is the
direction the front points: "U" deeper into the room, "D" back toward the entrance wall, "L"/"R"
toward lower/higher u. Every drawer front, wardrobe door and bed side has a free cell in front of it,
and the cells inside the doorway are always kept clear.

`extra_doors` (large rooms only): optional second entrances, used only if a hallway runs past them,
given as (u, v) ring cells outside the room (u = -1 / u = W, or v = D).
"""

# footprint along the wall (A) and depth into the room (D), in cells
FOOTPRINT = {
    "bed": (2, 2), "closet": (2, 1), "dresser": (2, 1), "cabinet": (1, 1), "nightstand": (1, 1),
    "small_table": (1, 1), "barrel": (1, 1), "crates": (1, 1), "bones": (1, 1), "table": (2, 1), "pole": (1, 1),
}
# real size of each piece (width along its front, depth front-to-back)
SIZE = {
    "bed": (1.15, 1.9), "closet": (1.25, 0.72), "dresser": (1.2, 0.5), "cabinet": (0.85, 0.5),
    "nightstand": (0.5, 0.45), "small_table": (0.7, 0.7), "barrel": (0.8, 0.8), "crates": (0.85, 0.85),
    "bones": (0.6, 0.6), "table": (1.6, 0.9), "pole": (0.42, 0.42),
}
FREE_STANDING = {"table", "pole"}

ROOMS = [
    # ------------------------------------------------------------------ small
    dict(name="cell", size="small", W=4, D=4, door=1, items=[
        ("bed", 0, 2, "R"), ("nightstand", 3, 2, "L"), ("barrel", 3, 0, "L"), ("bones", 3, 3, "L")]),
    dict(name="bedchamber", size="small", W=4, D=5, door=2, items=[
        ("bed", 0, 3, "D"), ("nightstand", 2, 4, "D"), ("closet", 3, 1, "L"), ("dresser", 0, 0, "R")]),
    dict(name="storeroom", size="small", W=5, D=4, door=2, items=[
        ("crates", 0, 3, "R"), ("barrel", 1, 3, "D"), ("barrel", 0, 2, "R"), ("cabinet", 3, 3, "D"),
        ("crates", 4, 3, "L"), ("closet", 4, 1, "L"), ("small_table", 0, 0, "R")]),
    dict(name="shrine", size="small", W=4, D=4, door=2, items=[
        ("small_table", 1, 3, "D"), ("bones", 0, 3, "R"), ("barrel", 3, 3, "L"), ("nightstand", 0, 1, "R"),
        ("crates", 3, 1, "L")]),
    # ------------------------------------------------------------------ medium
    dict(name="bedroom", size="medium", W=6, D=5, door=1, items=[
        ("bed", 3, 3, "D"), ("nightstand", 5, 4, "D"), ("nightstand", 2, 4, "D"), ("closet", 5, 0, "L"),
        ("dresser", 0, 2, "R"), ("small_table", 0, 4, "D")]),
    dict(name="study", size="medium", W=6, D=6, door=3, items=[
        ("table", 2, 3, "U"), ("cabinet", 0, 5, "D"), ("cabinet", 1, 5, "D"), ("dresser", 3, 5, "D"),
        ("barrel", 5, 5, "L"), ("closet", 5, 2, "L"), ("small_table", 0, 0, "R")]),
    dict(name="pantry", size="medium", W=5, D=6, door=2, items=[
        ("crates", 0, 5, "D"), ("barrel", 1, 5, "D"), ("cabinet", 2, 5, "D"), ("crates", 4, 5, "L"),
        ("barrel", 4, 4, "L"), ("closet", 0, 2, "R"), ("dresser", 4, 1, "L"), ("small_table", 0, 0, "R")]),
    dict(name="dormitory", size="medium", W=6, D=5, door=2, items=[
        ("bed", 0, 3, "R"), ("bed", 4, 3, "L"), ("nightstand", 5, 1, "L"), ("cabinet", 0, 1, "R"),
        ("barrel", 5, 2, "L"), ("bones", 0, 0, "R")]),
    # ------------------------------------------------------------------ large
    dict(name="great hall", size="large", W=9, D=8, door=4, extra_doors=[(-1, 4), (9, 3), (4, 8)], items=[
        ("pole", 2, 2, "U"), ("pole", 6, 2, "U"), ("pole", 2, 5, "U"), ("pole", 6, 5, "U"),
        ("table", 3, 4, "U"), ("closet", 0, 7, "D"), ("cabinet", 3, 7, "D"), ("dresser", 5, 7, "D"),
        ("barrel", 7, 7, "D"), ("crates", 8, 7, "L"), ("cabinet", 0, 3, "R"), ("small_table", 0, 1, "R"),
        ("barrel", 8, 1, "L"), ("crates", 8, 2, "L"), ("nightstand", 8, 4, "L"), ("bones", 8, 6, "L")]),
    dict(name="archive", size="large", W=10, D=8, door=2, extra_doors=[(10, 6), (6, 8)], items=[
        ("cabinet", 3, 3, "D"), ("cabinet", 4, 3, "D"), ("cabinet", 6, 3, "D"), ("cabinet", 7, 3, "D"),
        ("cabinet", 3, 4, "U"), ("cabinet", 4, 4, "U"), ("cabinet", 6, 4, "U"), ("cabinet", 7, 4, "U"),
        ("dresser", 0, 7, "D"), ("dresser", 8, 7, "D"), ("closet", 4, 7, "D"), ("barrel", 2, 7, "D"),
        ("small_table", 7, 7, "D"), ("closet", 0, 3, "R"), ("cabinet", 9, 4, "L"), ("nightstand", 9, 2, "L"),
        ("bones", 9, 0, "L"), ("barrel", 0, 0, "R")]),
    dict(name="chapel", size="large", W=9, D=8, door=4, extra_doors=[(-1, 3), (9, 3)], items=[
        ("table", 1, 2, "U"), ("table", 6, 2, "U"), ("table", 1, 4, "U"), ("table", 6, 4, "U"),
        ("small_table", 4, 7, "D"), ("bones", 3, 7, "D"), ("bones", 5, 7, "D"),
        ("closet", 0, 6, "R"), ("closet", 8, 6, "L"), ("cabinet", 0, 0, "R"), ("dresser", 8, 0, "L")]),
    dict(name="barracks", size="large", W=10, D=7, door=5, extra_doors=[(-1, 2), (10, 2)], items=[
        ("bed", 0, 5, "D"), ("bed", 3, 5, "D"), ("bed", 6, 5, "D"), ("nightstand", 2, 6, "D"),
        ("nightstand", 5, 6, "D"), ("nightstand", 8, 6, "D"), ("closet", 9, 4, "L"),
        ("crates", 0, 0, "U"), ("barrel", 1, 0, "U"), ("dresser", 2, 0, "U"), ("cabinet", 8, 0, "U"),
        ("table", 6, 2, "U")]),
]


def footprint(kind, facing):
    a, d = FOOTPRINT[kind]
    return (a, d) if facing in ("U", "D") else (d, a)


def facing_vec(facing):
    return {"U": (0, 1), "D": (0, -1), "L": (-1, 0), "R": (1, 0)}[facing]


def canonical_center(kind, u, v, facing):
    """Centre of the piece in canonical (continuous) coordinates, pushed back against its wall."""
    fw, fd = footprint(kind, facing)
    w, d = SIZE[kind]
    cu, cv = u + fw / 2.0, v + fd / 2.0
    if kind in FREE_STANDING:
        return cu, cv
    gap = 0.03
    if facing == "U":
        cv = v + d / 2 + gap
    elif facing == "D":
        cv = v + fd - d / 2 - gap
    elif facing == "R":
        cu = u + d / 2 + gap
    else:
        cu = u + fw - d / 2 - gap
    return cu, cv


def validate():
    """Sanity-check every layout: inside the room, no overlaps, doorway clear, fronts clear."""
    problems = []
    for r in ROOMS:
        W, D, o = r["W"], r["D"], r["door"]
        used = {}
        for kind, u, v, f in r["items"]:
            fw, fd = footprint(kind, f)
            for i in range(fw):
                for j in range(fd):
                    c = (u + i, v + j)
                    if not (0 <= c[0] < W and 0 <= c[1] < D):
                        problems.append((r["name"], kind, "outside", c))
                    if c in used:
                        problems.append((r["name"], kind, "overlaps " + used[c], c))
                    used[c] = kind
        for c in ((o, 0), (o, 1), (o - 1, 0), (o + 1, 0)):
            if c in used:
                problems.append((r["name"], used[c], "blocks the doorway", c))
        for kind, u, v, f in r["items"]:
            if kind in ("pole", "bones", "barrel", "crates", "small_table"):
                continue
            fw, fd = footprint(kind, f)
            fu, fv = facing_vec(f)
            front = []
            if f == "U":
                front = [(u + i, v + fd) for i in range(fw)]
            elif f == "D":
                front = [(u + i, v - 1) for i in range(fw)]
            elif f == "R":
                front = [(u + fw, v + j) for j in range(fd)]
            else:
                front = [(u - 1, v + j) for j in range(fd)]
            for c in front:
                if c in used or not (0 <= c[0] < W and 0 <= c[1] < D):
                    problems.append((r["name"], kind, "front blocked", c))
        # everything you need to reach must be reachable on foot from the entrance
        seen, q = {(o, 0)}, [(o, 0)]
        while q:
            cu, cv = q.pop()
            for du, dv in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                c = (cu + du, cv + dv)
                if 0 <= c[0] < W and 0 <= c[1] < D and c not in used and c not in seen:
                    seen.add(c)
                    q.append(c)
        for kind, u, v, f in r["items"]:
            if kind in ("pole", "bones", "barrel", "crates", "small_table"):
                continue
            fw, fd = footprint(kind, f)
            if f == "U":
                front = [(u + i, v + fd) for i in range(fw)]
            elif f == "D":
                front = [(u + i, v - 1) for i in range(fw)]
            elif f == "R":
                front = [(u + fw, v + j) for j in range(fd)]
            else:
                front = [(u - 1, v + j) for j in range(fd)]
            if not any(c in seen for c in front):
                problems.append((r["name"], kind, "can't be reached from the entrance", (u, v)))
        for (eu, ev) in r.get("extra_doors", []):
            inside = (0, ev) if eu < 0 else ((W - 1, ev) if eu >= W else (eu, D - 1))
            if inside in used:
                problems.append((r["name"], "extra door", "blocked by " + used[inside], inside))
    return problems

"""Procedural 4-sector dungeon on a 1 m grid.

Layout per sector:
  * a network of 3 m wide HALLWAYS: 2-3 east-west hallways (one lines up with the previous
    sector's door, one with this sector's exit door) tied together by 2-3 north-south hallways,
    which gives loops for escaping the monster;
  * separate ROOMS grown off the hallway walls. Every room is enclosed by its own walls and is
    entered only through its door(s) - real wooden doors you open and close;
  * one larger open HALL (pillars, chandeliers) with two doors.
Sectors sit side by side along +X; the wall column between them holds the sealed exit door,
which has 1-4 locks (padlock, key, lockpick, gem).
"""
import math
import random
from collections import deque

import numpy as np

from . import config as C
from . import meshes as MS
from . import themes as TH
from . import mathutil as M
from . import rooms as RP
from .entities import (Prop, Drawer, HideSpot, Chandelier, Pickup, Gem, Clue, Torch, ExitDoor, RoomDoor)

WALL, FLOOR = 0, 1
DIRS = [(1, 0), (-1, 0), (0, 1), (0, -1)]


def yaw_facing(fx, fz):
    """Yaw that turns a model whose front is -Z so its front points along (fx, fz)."""
    return math.atan2(-fx, -fz)


class Room:
    def __init__(self, rid, x0, y0, x1, y1, sector, kind):
        self.id = rid
        self.x0, self.y0, self.x1, self.y1 = x0, y0, x1, y1      # interior, x1/y1 exclusive
        self.sector = sector
        self.kind = kind
        self.doors = []
        self.preset = None
        self.frame = None          # (wx, wy, ddx, ddy, door_u): maps the layout's canonical frame to the world

    def to_world(self, cu, cv):
        """Canonical layout coordinates (continuous) -> world x, z."""
        wx, wy, ddx, ddy, o = self.frame
        tx, ty = abs(ddy), abs(ddx)
        return (wx + 0.5 + ddx * (0.5 + cv) + tx * (cu - 0.5 - o),
                wy + 0.5 + ddy * (0.5 + cv) + ty * (cu - 0.5 - o))

    def cell_world(self, u, v):
        wx, wy, ddx, ddy, o = self.frame
        tx, ty = abs(ddy), abs(ddx)
        return wx + ddx * (1 + v) + tx * (u - o), wy + ddy * (1 + v) + ty * (u - o)

    def dir_world(self, fu, fv):
        wx, wy, ddx, ddy, o = self.frame
        tx, ty = abs(ddy), abs(ddx)
        return tx * fu + ddx * fv, ty * fu + ddy * fv

    @property
    def w(self):
        return self.x1 - self.x0

    @property
    def h(self):
        return self.y1 - self.y0

    def center(self):
        return (self.x0 + self.x1) / 2.0, (self.y0 + self.y1) / 2.0

    def contains(self, x, y):
        return self.x0 <= x < self.x1 and self.y0 <= y < self.y1

    def cells(self):
        for x in range(self.x0, self.x1):
            for y in range(self.y0, self.y1):
                yield x, y


class Level:
    def __init__(self, seed=None, arena=False):
        self.arena = arena
        self.seed = seed if seed is not None else random.randrange(1 << 30)
        self.rng = random.Random(self.seed)
        self.SW, self.SH = C.SECTOR_W, C.SECTOR_H
        self.stair_len = int(C.STAIR_STEPS * C.STAIR_RUN) + C.STAIR_LANDING
        self.stride = self.SW + 1 + self.stair_len      # sector + door column + stairwell
        self.GW = C.NUM_SECTORS * self.stride + 2
        self.GH = self.SH
        shape = (self.GW, self.GH)
        self.grid = np.zeros(shape, dtype=np.int8)
        self.ceil = np.full(shape, C.WALL_H, dtype=np.float32)
        self.area = np.full(shape, -1, dtype=np.int32)
        self.is_room = np.zeros(shape, dtype=bool)
        self.is_hall = np.zeros(shape, dtype=bool)
        self.is_stair = np.zeros(shape, dtype=bool)
        self.used = np.zeros(shape, dtype=bool)       # furniture occupies the cell
        self.reserved = np.zeros(shape, dtype=bool)   # keep clear (in front of doors / hide spots)
        self.rooms = []
        self.room_of = {}                             # room id -> Room
        self.segments = []                            # (sector, 'h'/'v', centre, a, b)
        self.props, self.drawers, self.hides = [], [], []
        self.chandeliers, self.pickups, self.gems = [], [], []
        self.clues, self.torches, self.doors = [], [], []
        self.room_doors = []
        self.door_map = {}                            # (cx, cy) -> RoomDoor / ExitDoor
        self.surfaces = []
        self.movable_spawns = []      # barrels / small tables that can be shoved (see props.py)
        self.static_data = []
        self.door_rows = [self.rng.randint(8, self.SH - 9) for _ in range(C.NUM_SECTORS)]
        self.start = (0.0, 0.0)
        self.start_yaw = math.pi / 2
        self._builders = {}
        self._generate()

    # ------------------------------------------------------------------ queries
    def ox(self, s):
        return s * self.stride

    def sector_of_cell(self, cx):
        return min(cx // self.stride, C.NUM_SECTORS - 1)

    @staticmethod
    def base(s):
        """Floor height of a sector: each one is a stairwell higher than the last."""
        return min(s, C.NUM_SECTORS - 1) * C.STAIR_STEPS * C.STAIR_RISE

    def stair_x0(self, s):
        return self.ox(s) + self.SW + 1

    def floor_at(self, x, z):
        cx, cy = self.cell_of(x, z)
        s = self.sector_of_cell(max(0, cx))
        if self.in_bounds(cx, cy) and self.is_stair[cx, cy]:
            k = int((x - self.stair_x0(s)) / C.STAIR_RUN) + 1
            k = max(0, min(C.STAIR_STEPS, k))
            return self.base(s) + k * C.STAIR_RISE
        return self.base(s)

    def on_stairs(self, x, z):
        cx, cy = self.cell_of(x, z)
        return self.in_bounds(cx, cy) and bool(self.is_stair[cx, cy])

    def sector_at(self, x):
        return self.sector_of_cell(int(x // C.CELL))

    def cell_of(self, x, z):
        return int(x // C.CELL), int(z // C.CELL)

    def in_bounds(self, cx, cy):
        return 0 <= cx < self.GW and 0 <= cy < self.GH

    def is_floor(self, cx, cy):
        return self.in_bounds(cx, cy) and self.grid[cx, cy] == FLOOR

    def door_at(self, cx, cy):
        """Sealed exit door covering this cell (or None)."""
        d = self.door_map.get((cx, cy))
        return d if isinstance(d, ExitDoor) else None

    def room_door_at(self, cx, cy):
        d = self.door_map.get((cx, cy))
        return d if isinstance(d, RoomDoor) else None

    def blocked(self, cx, cy):
        """Wall or closed door: used for collision and line of sight."""
        if not (0 <= cx < self.GW and 0 <= cy < self.GH) or self.grid[cx, cy] != FLOOR:
            return True
        d = self.door_map.get((cx, cy))
        if d is None:
            return False
        if isinstance(d, RoomDoor):
            return d.closed
        return d.open < 0.85

    def area_at(self, x, z):
        cx, cy = self.cell_of(x, z)
        if not self.in_bounds(cx, cy):
            return -1
        return int(self.area[cx, cy])

    def room_at(self, x, z):
        return self.room_of.get(self.area_at(x, z))

    def cell_center(self, cx, cy):
        return (cx + 0.5) * C.CELL, (cy + 0.5) * C.CELL

    def floor_cells(self, sector):
        x0 = self.ox(sector)
        for x in range(x0, x0 + self.SW):
            for y in range(self.GH):
                if self.grid[x, y] == FLOOR:
                    yield x, y

    def random_floor_far_from(self, s, x, z, mind):
        """A hallway cell at least `mind` metres away (monster spawn points)."""
        cells = [c for c in self.floor_cells(s) if self.is_hall[c] and c not in self.door_map]
        self.rng.shuffle(cells)
        for cx, cy in cells:
            wx, wz = self.cell_center(cx, cy)
            if math.hypot(wx - x, wz - z) >= mind:
                return wx, wz
        best = max(cells, key=lambda c: math.hypot(c[0] + 0.5 - x, c[1] + 0.5 - z))
        return self.cell_center(*best)

    # ------------------------------------------------------------------ generation
    def _generate(self):
        if self.arena:
            self._generate_arena()
            return
        for s in range(C.NUM_SECTORS):
            self._gen_sector_layout(s)
        self._assign_areas()
        for s in range(C.NUM_SECTORS):
            self._populate_sector(s)
        self._build_static_meshes()

    def _carve_hall_rect(self, x0, y0, x1, y1):
        for x in range(x0, x1 + 1):
            for y in range(y0, y1 + 1):
                if 0 <= x < self.GW and 0 <= y < self.GH:
                    self.grid[x, y] = FLOOR
                    self.ceil[x, y] = C.HALL_H
                    self.is_hall[x, y] = True

    def _gen_sector_layout(self, s):
        rng = self.rng
        ox, SW, SH = self.ox(s), self.SW, self.SH
        hw = C.HALL_WIDTH // 2

        # ---- hallway network
        ey = self.door_rows[s - 1] if s > 0 else rng.randint(8, SH - 9)
        dy = self.door_rows[s]
        rows = [ey]
        if abs(dy - ey) >= 5:
            rows.append(dy)
        for _ in range(40):
            r = rng.randint(5, SH - 6)
            if all(abs(r - q) >= 10 for q in rows + [dy]):
                rows.append(r)
                break
        for r in sorted(set(rows + [dy])):
            x0 = 0 if (r == ey and s > 0) else 3
            x1 = SW - 1 if r == dy else SW - 4
            self._carve_hall_rect(ox + x0, r - hw, ox + x1, r + hw)
            self.segments.append((s, "h", r, ox + x0, ox + x1))
        all_rows = sorted(set(rows + [dy]))
        ymin, ymax = all_rows[0] - hw, all_rows[-1] + hw
        cols = []
        want = rng.choice((2, 3, 3))
        for _ in range(80):
            if len(cols) >= want:
                break
            c = rng.randint(5, SW - 6)
            if all(abs(c - q) >= 11 for q in cols):
                cols.append(c)
        if len(cols) < 2:
            cols = [10, SW - 11]
        for c in cols:
            y0, y1 = ymin, ymax
            if rng.random() < 0.65:
                y0 = rng.randint(3, max(3, ymin))
            if rng.random() < 0.65:
                y1 = rng.randint(min(ymax, SH - 4), SH - 4)
            self._carve_hall_rect(ox + c - hw, y0, ox + c + hw, y1)
            self.segments.append((s, "v", ox + c, y0, y1))

        # ---- sealed exit door (3 cells wide) in the boundary column
        bx = ox + SW
        for y in range(dy - 1, dy + 2):
            self.grid[bx, y] = FLOOR
            self.ceil[bx, y] = C.HALL_H
            self.is_hall[bx, y] = True
        door = ExitDoor(s, bx, dy, (bx + 0.5) * C.CELL, (dy + 0.5) * C.CELL, 2.6, s + 1)
        self.doors.append(door)
        for c in door.cells:
            self.door_map[c] = door
        # stairwell climbing to the next sector (or, from the last door, up into daylight)
        for x in range(bx + 1, bx + 1 + self.stair_len):
            for y in range(dy - 1, dy + 2):
                self.grid[x, y] = FLOOR
                self.ceil[x, y] = C.HALL_H
                self.is_stair[x, y] = True

        # ---- rooms grown off the hallway walls
        edges = []
        for x in range(ox + 1, ox + SW - 1):
            for y in range(1, SH - 1):
                if self.grid[x, y] != WALL:
                    continue
                for ddx, ddy in DIRS:
                    hx, hy = x - ddx, y - ddy
                    if self.is_floor(hx, hy) and self.is_hall[hx, hy] and self.sector_of_cell(hx) == s:
                        edges.append((x, y, ddx, ddy))
        rng.shuffle(edges)
        by_size = {sz: [r for r in RP.ROOMS if r["size"] == sz] for sz in ("small", "medium", "large")}
        order = ["large", "medium", "small", "medium", "small", "large", "medium", "small", "medium", "small",
                 "small", "medium"]
        rooms = []
        ki = 0
        fails = 0
        for (wx, wy, ddx, ddy) in edges:
            if len(rooms) >= C.ROOMS_PER_SECTOR or ki >= len(order):
                break
            size = order[ki]
            fails += 1
            if fails > 160:
                ki += 1               # no space for this size here; move on to the next
                fails = 0
                continue
            for preset in rng.sample(by_size[size], len(by_size[size])):
                room = self._try_room(s, wx, wy, ddx, ddy, preset, len(self.rooms) + len(rooms))
                if room:
                    rooms.append(room)
                    ki += 1
                    fails = 0
                    break
        if s == 0:
            beds = [r for r in rooms if r.kind != "hall" and any(it[0] == "bed" for it in r.preset["items"])]
            normal = beds or [r for r in rooms if r.kind != "hall"] or rooms
            start = min(normal, key=lambda r: r.x0)
            start.kind = "start"
            cx, cy = start.center()
            self.start = (cx * C.CELL, cy * C.CELL)
            d = start.doors[0]
            self.start_yaw = math.atan2(d.x - self.start[0], -(d.z - self.start[1]))
        self.rooms.extend(rooms)
        for r in rooms:
            self.room_of[r.id] = r

    def _try_room(self, s, wx, wy, ddx, ddy, preset, rid):
        """Place a hand-made room layout so its entrance is wall cell (wx, wy), opening along (ddx, ddy)."""
        tx, ty = abs(ddy), abs(ddx)
        along, depth, o = preset["W"], preset["D"], preset["door"]
        xs = [wx + ddx * (1 + j) + tx * (i - o) for i in (0, along - 1) for j in (0, depth - 1)]
        ys = [wy + ddy * (1 + j) + ty * (i - o) for i in (0, along - 1) for j in (0, depth - 1)]
        x0, x1 = min(xs), max(xs) + 1
        y0, y1 = min(ys), max(ys) + 1
        ox = self.ox(s)
        if x0 - 1 < ox or x1 + 1 > ox + self.SW or y0 - 1 < 0 or y1 + 1 > self.GH:
            return None
        # the room plus its surrounding wall ring must be solid rock: rooms never merge with
        # hallways or other rooms, they only connect through doors
        for x in range(x0 - 1, x1 + 1):
            for y in range(y0 - 1, y1 + 1):
                if self.grid[x, y] != WALL or (x, y) in self.door_map:
                    return None
        kind = "hall" if preset["size"] == "large" else preset["size"]
        room = Room(rid, x0, y0, x1, y1, s, kind)
        room.preset = preset
        room.frame = (wx, wy, ddx, ddy, o)
        ceil = 3.4 if kind == "hall" else C.WALL_H
        for x, y in room.cells():
            self.grid[x, y] = FLOOR
            self.ceil[x, y] = ceil
            self.is_room[x, y] = True
        self._add_room_door(room, wx, wy, ddx, ddy)
        # a second entrance where the layout allows one and a hallway runs past it
        for (eu, ev) in self.rng.sample(preset.get("extra_doors", []), len(preset.get("extra_doors", []))):
            fu, fv = (1, 0) if eu < 0 else ((-1, 0) if eu >= along else (0, -1))
            cx, cy = room.cell_world(eu, ev)
            dx2, dy2 = room.dir_world(fu, fv)
            hx, hy = cx - dx2, cy - dy2
            if self.grid[cx, cy] == WALL and self.is_floor(hx, hy) and self.is_hall[hx, hy]:
                self._add_room_door(room, cx, cy, dx2, dy2)
                break
        return room

    def _add_room_door(self, room, x, y, ddx, ddy):
        self.grid[x, y] = FLOOR
        self.ceil[x, y] = C.DOOR_H
        d = RoomDoor(x, y, ddx, ddy, room.sector, room.id)
        if self.rng.random() < 0.35:
            d.open = d.target = 1.0
        room.doors.append(d)
        self.room_doors.append(d)
        self.door_map[(x, y)] = d
        # keep the cells just inside the doorway clear of furniture (and the door's swing)
        for k in (1, 2):
            ix, iy = x + ddx * k, y + ddy * k
            if room.contains(ix, iy):
                self.reserved[ix, iy] = True
                if k == 1:
                    for tx, ty in ((abs(ddy), abs(ddx)), (-abs(ddy), -abs(ddx))):
                        if room.contains(ix + tx, iy + ty):
                            self.reserved[ix + tx, iy + ty] = True

    def _assign_areas(self):
        for r in self.rooms:
            for x, y in r.cells():
                self.area[x, y] = r.id
            for d in r.doors:
                self.area[d.cx, d.cy] = r.id
        nid = 10000
        for x in range(self.GW):
            for y in range(self.GH):
                if self.grid[x, y] == FLOOR and self.area[x, y] < 0:
                    sec = self.sector_of_cell(x)
                    q = deque([(x, y)])
                    self.area[x, y] = nid
                    while q:
                        cx, cy = q.popleft()
                        for dx, dy in DIRS:
                            nx, ny = cx + dx, cy + dy
                            if (self.is_floor(nx, ny) and self.area[nx, ny] < 0
                                    and self.sector_of_cell(nx) == sec):
                                self.area[nx, ny] = nid
                                q.append((nx, ny))
                    nid += 1

    # ------------------------------------------------------------------ furniture
    def _wall_slots(self, r):
        slots = []
        for x, y in r.cells():
            for dx, dy in DIRS:
                if not r.contains(x + dx, y + dy) and (x + dx, y + dy) not in self.door_map:
                    slots.append((x, y, dx, dy))
        self.rng.shuffle(slots)
        return slots

    def _footprint(self, r, slot, n, k):
        x, y, dx, dy = slot
        tx, ty = abs(dy), abs(dx)
        cells = [(x + tx * i - dx * j, y + ty * i - dy * j) for i in range(n) for j in range(k)]
        for cx, cy in cells:
            if not r.contains(cx, cy) or self.used[cx, cy] or self.reserved[cx, cy]:
                return None
            # the whole back edge must be against the wall (not a doorway)
        for i in range(n):
            wx, wy = x + tx * i + dx, y + ty * i + dy
            if (wx, wy) in self.door_map or r.contains(wx, wy):
                return None
        return cells

    def _place_against_wall(self, r, slots, along, depth, front_clear=False):
        n = max(1, math.ceil(along - 0.06))
        k = max(1, math.ceil(depth - 0.06))
        for slot in list(slots):
            cells = self._footprint(r, slot, n, k)
            if not cells:
                continue
            x, y, dx, dy = slot
            tx, ty = abs(dy), abs(dx)
            front = []
            if front_clear:
                front = [(x + tx * i - dx * k, y + ty * i - dy * k) for i in range(n)]
                if not all(r.contains(fx, fy) and not self.used[fx, fy] for fx, fy in front):
                    continue
            for c in cells:
                self.used[c] = True
            for c in front:
                self.reserved[c] = True
            bx = x + 0.5 + tx * (n - 1) / 2
            bz = y + 0.5 + ty * (n - 1) / 2
            off = 0.5 - depth / 2 - 0.03
            slots.remove(slot)
            return bx + dx * off, bz + dy * off, yaw_facing(-dx, -dy)
        return None

    def _add_container(self, kind, x, z, yaw, s):
        spec = {"nightstand": (0.5, 0.45, 0.62, 1), "dresser": (1.2, 0.5, 0.95, 3),
                "cabinet": (0.85, 0.5, 1.35, 4)}[kind]
        w, d, h, n = spec
        self.props.append(Prop(kind, x, z, yaw, w, d, h))
        fx, fz = -math.sin(yaw), -math.cos(yaw)
        dh = (h - 0.12) / n
        ncols = 2 if kind == "dresser" else 1
        dw = (w - 0.1) / ncols
        rx, rz = math.cos(yaw), -math.sin(yaw)
        for i in range(n):
            for c in range(ncols):
                lx = (c - (ncols - 1) / 2) * dw
                y = 0.06 + dh * (i + 0.5)
                px = x + fx * (d / 2) + rx * lx
                pz = z + fz * (d / 2) + rz * lx
                self.drawers.append(Drawer(px, y, pz, yaw, dw - 0.04, dh - 0.04, s, kind))
        self.surfaces.append((x, h + 0.05, z, s))
        return w, d, h

    def _populate_sector(self, s):
        rng = self.rng
        rooms = [r for r in self.rooms if r.sector == s]
        b = MS.MeshBuilder(jitter=0.07, seed=s)
        self._builders[s] = b

        def model(fn, x, z, yaw, *args):
            b.push(M.translate(x, 0, z) @ M.rot_y(yaw))
            fn(b, *args)
            b.pop()

        for r in rooms:
            for kind, u, v, facing in r.preset["items"]:
                fw, fd = RP.footprint(kind, facing)
                for a_ in range(fw):
                    for b_ in range(fd):
                        self.used[r.cell_world(u + a_, v + b_)] = True
                cu, cv = RP.canonical_center(kind, u, v, facing)
                x, z = r.to_world(cu, cv)
                fx, fz = r.dir_world(*RP.facing_vec(facing))
                yaw = yaw_facing(fx, fz)
                if kind == "bed":
                    model(MS.build_bed, x, z, yaw)
                    self.props.append(Prop("bed", x, z, yaw, 1.15, 1.9, 0.75))
                    self.hides.append(HideSpot("bed", x, z, yaw, 0.28, 1.4, s, r.id))
                elif kind == "closet":
                    model(MS.build_closet, x, z, yaw)
                    self.props.append(Prop("closet", x, z, yaw, 1.25, 0.72, 2.3))
                    self.hides.append(HideSpot("closet", x, z, yaw, 1.5, 0.95, s, r.id))
                elif kind in ("nightstand", "dresser", "cabinet"):
                    w_, d_, h_ = self._add_container(kind, x, z, yaw, s)
                    nd = {"nightstand": 1, "dresser": 3, "cabinet": 4}[kind]
                    model(MS.build_cabinet, x, z, yaw, nd, w_, d_, h_, 2 if kind == "dresser" else 1)
                    # keep the floor in front of the drawers clear (no gem pedestals there later)
                    fu, fv = RP.facing_vec(facing)
                    for a_ in range(fw):
                        for b_ in range(fd):
                            cu_, cv_ = u + a_ + fu, v + b_ + fv
                            if 0 <= cu_ < r.preset["W"] and 0 <= cv_ < r.preset["D"]:
                                self.reserved[r.cell_world(cu_, cv_)] = True
                elif kind == "table":
                    model(MS.build_table, x, z, yaw)
                    self.props.append(Prop("table", x, z, yaw, 1.6, 0.9, 0.8, occluder=False, solid=True))
                    self.hides.append(HideSpot("table", x, z, yaw, 0.55, 1.05, s, r.id))
                    self.surfaces.append((x + 0.35 * math.cos(yaw), 0.85, z - 0.35 * math.sin(yaw), s))
                elif kind == "small_table":
                    # movable: drawn and pushed around by game/props.py, not baked into the sector
                    self.movable_spawns.append(("small_table", x, z, yaw, s))
                    self.surfaces.append((x, 0.7, z, s))
                elif kind == "barrel":
                    self.movable_spawns.append(("barrel", x, z, yaw, s))
                elif kind == "crates":
                    model(MS.build_crates, x, z, yaw, rng)
                    self.props.append(Prop("crates", x, z, yaw, 0.85, 0.85, 1.25))
                elif kind == "bones":
                    model(MS.build_bones, x, z, yaw, rng)
                elif kind == "pole":
                    model(MS.build_pole, x, z, 0.0)
                    self.props.append(Prop("pole", x, z, 0.0, 0.42, 0.42, 3.4))
            # keep the spots in front of hiding places clear (the monster stands there to stare)
            for h in self.hides:
                if h.area == r.id:
                    for px, pz in (h.exit_pos(), h.stare_pos()):
                        c = (int(px), int(pz))
                        if r.contains(*c):
                            self.reserved[c] = True
            # torches
            tslots = [sl for sl in self._wall_slots(r)
                      if not self.used[sl[0], sl[1]] and not self.reserved[sl[0], sl[1]]]
            for sl in tslots[: (2 if r.kind == "hall" else 1)]:
                x, y, dx, dy = sl
                self._add_torch(x + 0.5 + dx * 0.47, 1.8, y + 0.5 + dy * 0.47, dx, dy, s)
            # wooden door frames
            for d in r.doors:
                tx, tz = abs(d.dy), abs(d.dx)
                for side in (-1, 1):
                    px, pz = d.x + tx * side * 0.47, d.z + tz * side * 0.47
                    b.box(px - 0.06 - abs(d.dx) * 0.06, 0, pz - 0.06 - abs(d.dy) * 0.06,
                          px + 0.06 + abs(d.dx) * 0.06, C.DOOR_H, pz + 0.06 + abs(d.dy) * 0.06, MS.WOOD_DARK)
                b.box(d.x - 0.5 * tx - 0.08 * abs(d.dx), C.DOOR_H - 0.12, d.z - 0.5 * tz - 0.08 * abs(d.dy),
                      d.x + 0.5 * tx + 0.08 * abs(d.dx), C.DOOR_H, d.z + 0.5 * tz + 0.08 * abs(d.dy), MS.WOOD_DARK)

        self._hallway_dressing(s, b)

        # ---------------- puzzle items ----------------
        door = self.doors[s]
        door.code = "".join(str(rng.randint(0, 9)) for _ in range(4))
        door.pick_sweet = rng.uniform(-1.3, 1.3)
        self._place_clues(s, door)
        sec_drawers = [d for d in self.drawers if d.sector == s]
        rng.shuffle(sec_drawers)
        if "key" in door.locks and sec_drawers:
            sec_drawers.pop().content = "key"
        if "lockpick" in door.locks:
            surfs = [p for p in self.surfaces if p[3] == s]
            rng.shuffle(surfs)
            for k in range(C.LOCKPICKS_PER_SECTOR):
                if k % 2 == 0 and sec_drawers:
                    sec_drawers.pop().content = "lockpick"
                elif surfs:
                    x, y, z, _ = surfs.pop()
                    self.pickups.append(Pickup("lockpick", x, y, z, rng.uniform(0, 6.28), s))
                elif sec_drawers:
                    sec_drawers.pop().content = "lockpick"
        for _ in range(2):
            if sec_drawers:
                sec_drawers.pop().content = "medicine"
        # lamp oil: half in drawers, half left on tables and cabinets
        surfs = [p for p in self.surfaces if p[3] == s and
                 not any(abs(p[0] - q.x) < 0.05 and abs(p[2] - q.z) < 0.05 for q in self.pickups)]
        rng.shuffle(surfs)
        for k in range(C.FUEL_PER_SECTOR):
            if k % 2 == 0 and sec_drawers:
                sec_drawers.pop().content = "fuel"
            elif surfs:
                x, y, z, _ = surfs.pop()
                self.pickups.append(Pickup("fuel", x, y, z, rng.uniform(0, 6.28), s))
            elif sec_drawers:
                sec_drawers.pop().content = "fuel"
        # the crucifix: one waits in every sector, but only the first one you take is real
        # (the game removes the others once you have it)
        sx, sz = self.start
        far = [p for p in surfs if s > 0 or math.hypot(p[0] - sx, p[2] - sz) > 12]
        if far:
            x, y, z, _ = far[0]
            self.pickups.append(Pickup("cross", x, y, z, rng.uniform(0, 6.28), s))
        elif sec_drawers:
            sec_drawers.pop().content = "cross"
        if "gem" in door.locks:
            self._place_gems(s, rooms, b)

        # sealed door frame (stone arch)
        b.push(M.translate(door.face_x + 0.08, 0, door.z) @ M.rot_y(math.pi / 2))
        MS.build_exit_door_frame(b, door.width)
        b.pop()
        # torches up the stairwell
        x0 = self.stair_x0(s)
        for k, side in ((5, -1), (13, 1)):
            sx_ = x0 + k * C.STAIR_RUN + 0.25
            sy_ = (k + 1) * C.STAIR_RISE + 1.75
            self._add_torch(sx_, sy_, door.cy + 0.5 + side * 1.47, 0, side, s)
        for t in self.torches:
            if t.sector == s:
                b.push(M.translate(t.x, t.y, t.z) @ M.rot_y(t.yaw))
                MS.build_torch(b, flame=(s != C.NUM_SECTORS - 1))   # the Keep's flames can be blown out
                b.pop()

    def _add_torch(self, x, y, z, dx, dy, s):
        self.torches.append(Torch(x, y, z, yaw_facing(-dx, -dy), s))

    def _place_table(self, r, s, model):
        if r.w < 4 or r.h < 4:
            return
        cx, cy = r.center()
        horiz = r.w >= r.h
        if horiz:
            cells = [(int(cx) - 1, int(cy)), (int(cx), int(cy))]
        else:
            cells = [(int(cx), int(cy) - 1), (int(cx), int(cy))]
        if any(not r.contains(*c) or self.used[c] or self.reserved[c] for c in cells):
            return
        for c in cells:
            self.used[c] = True
        x = (cells[0][0] + cells[1][0]) / 2 + 0.5
        z = (cells[0][1] + cells[1][1]) / 2 + 0.5
        yaw = 0.0 if horiz else math.pi / 2
        model(MS.build_table, x, z, yaw)
        self.props.append(Prop("table", x, z, yaw, 1.6, 0.9, 0.8, occluder=False, solid=True))
        self.hides.append(HideSpot("table", x, z, yaw, 0.55, 1.05, s, r.id))
        self.surfaces.append((x + 0.3 * math.cos(yaw), 0.85, z - 0.3 * math.sin(yaw), s))

    def _hallway_dressing(self, s, b):
        """Wooden support frames, wall torches and chandelier traps along the hallways."""
        rng = self.rng
        sx, sz = self.start
        for (sec, kind, c, a0, a1) in self.segments:
            if sec != s:
                continue
            k = rng.randint(0, 4)
            for t in range(a0 + 1, a1):
                if kind == "h":
                    cells, sides = [(t, c - 1), (t, c), (t, c + 1)], [(t, c - 2), (t, c + 2)]
                else:
                    cells, sides = [(c - 1, t), (c, t), (c + 1, t)], [(c - 2, t), (c + 2, t)]
                straight = all(self.is_floor(*q) and self.is_hall[q] for q in cells) and \
                    all(self.in_bounds(*q) and self.grid[q] == WALL for q in sides)
                if not straight:
                    continue
                k += 1
                h = C.HALL_H
                if k % 5 == 0:
                    if kind == "h":
                        b.box(t + 0.4, 0, c - 1.0, t + 0.6, h, c - 0.82, MS.WOOD_DARK)
                        b.box(t + 0.4, 0, c + 1.82, t + 0.6, h, c + 2.0, MS.WOOD_DARK)
                        b.box(t + 0.38, h - 0.25, c - 1.0, t + 0.62, h, c + 2.0, MS.WOOD)
                    else:
                        b.box(c - 1.0, 0, t + 0.4, c - 0.82, h, t + 0.6, MS.WOOD_DARK)
                        b.box(c + 1.82, 0, t + 0.4, c + 2.0, h, t + 0.6, MS.WOOD_DARK)
                        b.box(c - 1.0, h - 0.25, t + 0.38, c + 2.0, h, t + 0.62, MS.WOOD)
                if k % 9 == 4:
                    side = rng.choice((-1, 1))
                    if kind == "h":
                        self._add_torch(t + 0.5, 1.75, c + 0.5 + side * 1.47, 0, side, s)
                    else:
                        self._add_torch(c + 0.5 + side * 1.47, 1.75, t + 0.5, side, 0, s)
                if k % 4 == 2:
                    px, pz = (t + 0.5, c + 0.5) if kind == "h" else (c + 0.5, t + 0.5)
                    if (math.hypot(px - sx, pz - sz) > 9 and
                            all(math.hypot(px - ch.x, pz - ch.z) > 11 for ch in self.chandeliers) and
                            all(math.hypot(px - d.x, pz - d.z) > 6 for d in self.doors) and
                            sum(1 for ch in self.chandeliers if ch.sector == s) < 6 and rng.random() < 0.35):
                        self.chandeliers.append(Chandelier(px, pz, C.HALL_H, s))
        for r in self.rooms:
            if r.sector == s and r.kind == "hall":
                for _ in range(2):
                    x, y = rng.randint(r.x0 + 1, r.x1 - 2), rng.randint(r.y0 + 1, r.y1 - 2)
                    if not self.used[x, y] and not self.reserved[x, y] and \
                            all(math.hypot(x + 0.5 - ch.x, y + 0.5 - ch.z) > 3 for ch in self.chandeliers):
                        self.chandeliers.append(Chandelier(x + 0.5, y + 0.5, float(self.ceil[x, y]), s))

    def _place_clues(self, s, door):
        rng = self.rng
        faces = []
        for x, y in self.floor_cells(s):
            if (x, y) in self.door_map or self.used[x, y]:
                continue
            if math.hypot(x - door.cx, y - door.cy) < 6:
                continue
            for dx, dy in DIRS:
                if not self.is_floor(x + dx, y + dy):
                    faces.append((x, y, dx, dy))
        rng.shuffle(faces)
        chosen = []
        for min_sep in (14, 9, 4, 0):
            for f in faces:
                if len(chosen) == 4:
                    break
                if all(abs(f[0] - c[0]) + abs(f[1] - c[1]) > min_sep for c in chosen):
                    chosen.append(f)
        for i, (x, y, dx, dy) in enumerate(chosen):
            px, pz = x + 0.5 + dx * 0.48, y + 0.5 + dy * 0.48
            self.clues.append(Clue(door.code[i], i, px, 1.45, pz, -dx, -dy, s))

    def _place_gems(self, s, rooms, b):
        rng = self.rng
        cand = list(rooms)
        rng.shuffle(cand)
        picked = []
        for r in cand * 2:
            if len(picked) == C.NUM_GEMS:
                break
            cells = [c for c in r.cells() if not self.used[c] and not self.reserved[c]
                     and all(r.contains(c[0] + dx, c[1] + dy) for dx, dy in DIRS)]
            if not cells:
                continue
            c = rng.choice(cells)
            self.used[c] = True
            picked.append(c)
        if not picked:
            return
        real = rng.randrange(len(picked))
        for i, (x, y) in enumerate(picked):
            gx, gz = x + 0.5, y + 0.5
            b.push(M.translate(gx, 0, gz))
            MS.build_pedestal(b)
            b.pop()
            self.props.append(Prop("pedestal", gx, gz, 0.0, 0.6, 0.6, 1.0))
            self.gems.append(Gem(gx, gz, (0.75, 0.12, 0.18), i == real, s))

    # ------------------------------------------------------------------ static geometry
    def _generate_arena(self):
        """Test arena: one great hall off a short hallway, no locks to solve, nothing else."""
        hw = C.HALL_WIDTH // 2
        row = 5
        self._carve_hall_rect(2, row - hw, 16, row + hw)
        self.segments.append((0, "h", row, 2, 16))
        # a sealed door object is still needed by the HUD; it sits out of reach in the rock
        door = ExitDoor(0, self.SW, row, (self.SW + 0.5) * C.CELL, (row + 0.5) * C.CELL, 2.6, 1)
        self.doors.append(door)
        for c in door.cells:
            self.door_map[c] = door
        preset = next(r for r in RP.ROOMS if r["name"] == "great hall")
        room = self._try_room(0, 9, row + 2, 0, 1, preset, 0)
        room.kind = "hall"
        for d in room.doors:
            d.open = d.target = 1.0
        self.rooms.append(room)
        self.room_of[room.id] = room
        self.start = (9.5, row + 4.5)
        self.start_yaw = math.pi                     # facing into the hall
        self._assign_areas()
        self._populate_sector(0)
        b = self._builders[0]
        for x in range(self.GW):
            for y in range(self.GH):
                if self.grid[x, y] == FLOOR and not self.is_stair[x, y] and (x, y) not in self.door_map:
                    self._cell_geometry(b, x, y)
        self.static_data = [b.array()] + [np.zeros(0, dtype=np.float32)] * (C.NUM_SECTORS - 1)
        self._builders = {}
        # the crucifix and some lamp oil on the table by the entrance
        self.pickups = [p for p in self.pickups if p.kind != "cross"]
        for d in self.drawers:
            if d.content == "cross":
                d.content = None
        self.pickups.append(Pickup("cross", 10.4, 0.9, row + 3.6, 0.3, 0))
        self.pickups.append(Pickup("fuel", 8.6, 0.9, row + 3.6, 0.0, 0))
        from .entities import Prop as _P
        b2 = MS.MeshBuilder(jitter=0.07, seed=9)
        b2.push(M.translate(9.5, 0, row + 3.6))
        MS.build_table(b2)
        b2.pop()
        self.static_data[0] = np.concatenate([self.static_data[0], b2.array()])
        self.props.append(_P("table", 9.5, row + 3.6, 0.0, 1.6, 0.9, 0.8, occluder=False, solid=True))

    def _build_static_meshes(self):
        for s in range(C.NUM_SECTORS):
            b = self._builders[s]
            x0 = self.ox(s)
            x1 = x0 + self.stride if s < C.NUM_SECTORS - 1 else self.GW
            for x in range(x0, x1):
                for y in range(self.GH):
                    if self.grid[x, y] == FLOOR and not self.is_stair[x, y]:
                        self._cell_geometry(b, x, y)
            self._stair_geometry(b, s)
            TH.decorate(self, b, s, np.random.default_rng((self.seed or 0) * 31 + s * 7 + 1))
            arr = b.array()
            arr.reshape(-1, 10)[:, 1] += self.base(s)      # lift the whole sector to its height
            TH.recolor(arr, s, self.base(s))                 # this depth's stone colour and damp stains
            self.static_data.append(arr)
        self._builders = {}

    def _stair_geometry(self, b, s):
        """Stepped stairwell (relative to this sector's floor). The last one ends in daylight."""
        d = self.doors[s]
        x0 = float(self.stair_x0(s))
        z0, z1 = float(d.cy - 1), float(d.cy + 2)
        H = C.HALL_H
        step_col = (0.36, 0.34, 0.32)
        prev_c = H
        rng = self.rng
        n = C.STAIR_STEPS
        segs = [(x0 + i * C.STAIR_RUN, x0 + (i + 1) * C.STAIR_RUN, (i + 1) * C.STAIR_RISE) for i in range(n)]
        top = n * C.STAIR_RISE
        segs.append((x0 + n * C.STAIR_RUN, x0 + n * C.STAIR_RUN + C.STAIR_LANDING, top))
        prev_y = 0.0
        for xa, xb, y in segs:
            col = tuple(v * rng.uniform(0.9, 1.08) for v in step_col)
            b.quad_facing((xa, y, z0), (xb, y, z0), (xb, y, z1), (xa, y, z1), (0, 1, 0), col)
            if y > prev_y:
                b.quad_facing((xa, prev_y, z0), (xa, y, z0), (xa, y, z1), (xa, prev_y, z1), (-1, 0, 0), MS.STONE_DARK)
                b.box(xa - 0.04, y - 0.03, z0, xa + 0.04, y, z1, (0.28, 0.26, 0.24))      # worn step nosing
            c = y + H
            b.quad_facing((xa, c, z0), (xb, c, z0), (xb, c, z1), (xa, c, z1), (0, -1, 0), MS.CEIL)
            if c > prev_c:
                b.quad_facing((xa, prev_c, z0), (xa, c, z0), (xa, c, z1), (xa, prev_c, z1), (-1, 0, 0), MS.STONE)
            for zz, nz in ((z0, 1), (z1, -1)):
                k = 0
                yy = 0.0
                while yy < c - 1e-3:
                    y2 = min(c, yy + 0.6)
                    wc = tuple(v * rng.uniform(0.9, 1.06) for v in MS.STONE)
                    b.quad_facing((xa, yy, zz), (xb, yy, zz), (xb, y2, zz), (xa, y2, zz), (0, 0, nz), wc)
                    yy = y2
                    k += 1
            prev_c, prev_y = c, y
        if s == C.NUM_SECTORS - 1:
            # the way out: an archway full of daylight
            xe = segs[-1][1]
            b.quad_facing((xe, top, z0), (xe, top, z1), (xe, top + H, z1), (xe, top + H, z0), (-1, 0, 0),
                          (1.0, 0.95, 0.85), emit=6.0)

    def _cell_geometry(self, b, x, y):
        X0, Z0 = float(x), float(y)
        X1, Z1 = X0 + 1, Z0 + 1
        h = float(self.ceil[x, y])
        rng = self.rng
        fcol = MS.FLOOR if not self.is_hall[x, y] else (0.30, 0.28, 0.26)
        col = tuple(v * rng.uniform(0.85, 1.1) for v in fcol)
        b.quad_facing((X0, 0, Z0), (X1, 0, Z0), (X1, 0, Z1), (X0, 0, Z1), (0, 1, 0), col, emit=MS.MAT_FLOOR)
        b.quad_facing((X0, h, Z0), (X1, h, Z0), (X1, h, Z1), (X0, h, Z1), (0, -1, 0), MS.CEIL, emit=MS.MAT_CEIL)
        for dx, dy in DIRS:
            nx, ny = x + dx, y + dy
            if self.is_floor(nx, ny):
                h2 = float(self.ceil[nx, ny])
                if h2 >= h:
                    continue
                lo = h2
            else:
                lo = 0.0
            if dx == 1:
                (ax, az), (ex, ez) = (X1, Z0), (X1, Z1)
            elif dx == -1:
                (ax, az), (ex, ez) = (X0, Z1), (X0, Z0)
            elif dy == 1:
                (ax, az), (ex, ez) = (X1, Z1), (X0, Z1)
            else:
                (ax, az), (ex, ez) = (X0, Z0), (X1, Z0)
            n = (-dx, 0, -dy)
            bands = max(1, int(round((h - lo) / 0.6)))
            for k in range(bands):
                ya = lo + (h - lo) * k / bands
                yb = lo + (h - lo) * (k + 1) / bands
                off = 0.3 if (k + x + y) % 2 else 0.7
                mx, mz = ax + (ex - ax) * off, az + (ez - az) * off
                for (sx_, sz_), (tx_, tz_) in (((ax, az), (mx, mz)), ((mx, mz), (ex, ez))):
                    c = tuple(v * rng.uniform(0.95, 1.03) for v in MS.STONE)
                    b.quad_facing((sx_, ya, sz_), (tx_, ya, tz_), (tx_, yb, tz_), (sx_, yb, sz_), n, c, emit=MS.MAT_WALL)
            if lo == 0.0:
                ix, iz = -dx * 0.06, -dy * 0.06
                b.quad_facing((ax + ix, 0.2, az + iz), (ex + ix, 0.2, ez + iz), (ex, 0.2, ez), (ax, 0.2, az),
                              (0, 1, 0), MS.STONE_DARK, emit=MS.MAT_WALL)
                b.quad_facing((ax + ix, 0, az + iz), (ex + ix, 0, ez + iz), (ex + ix, 0.2, ez + iz),
                              (ax + ix, 0.2, az + iz), n, MS.STONE_DARK, emit=MS.MAT_WALL)

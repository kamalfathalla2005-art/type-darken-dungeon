"""Plain data objects that live in the level."""
import math


class Prop:
    """Static furniture: baked into the sector mesh, has a collision box."""

    def __init__(self, kind, x, z, yaw, w, d, h, occluder=True, solid=True):
        self.kind = kind
        self.x, self.z, self.yaw = x, z, yaw
        self.h = h
        self.occluder = occluder
        self.solid = solid
        # yaw is always a multiple of 90 degrees, so the box is axis-aligned
        if abs(math.sin(yaw)) > 0.5:
            w, d = d, w
        self.aabb = (x - w / 2, z - d / 2, x + w / 2, z + d / 2)


class Drawer:
    def __init__(self, x, y, z, yaw, w, h, sector, owner):
        self.x, self.y, self.z, self.yaw = x, y, z, yaw
        self.w, self.h = w, h
        self.sector = sector
        self.owner = owner          # 'nightstand' / 'dresser' / 'cabinet'
        self.open = 0.0
        self.target = 0.0
        self.content = None         # 'key' / 'lockpick' / 'medicine' / None
        self.searched = False

    def front(self):
        """World position of the handle, which moves as the drawer slides out."""
        fx, fz = -math.sin(self.yaw), -math.cos(self.yaw)
        o = self.open * 0.32
        return (self.x + fx * (0.06 + o), self.y, self.z + fz * (0.06 + o))


class HideSpot:
    def __init__(self, kind, x, z, yaw, eye, exit_dist, sector, area):
        self.kind = kind            # 'closet' / 'bed' / 'table'
        self.x, self.z, self.yaw = x, z, yaw
        self.eye = eye
        self.exit_dist = exit_dist
        self.sector = sector
        self.area = area
        self.look_limit = {"closet": 0.7, "bed": 0.9, "table": 1.3}[kind]

    def facing(self):
        return -math.sin(self.yaw), -math.cos(self.yaw)

    def exit_pos(self):
        fx, fz = self.facing()
        return self.x + fx * self.exit_dist, self.z + fz * self.exit_dist

    def stare_pos(self):
        """Where the monster stands to stare at whoever is hiding here."""
        fx, fz = self.facing()
        d = {"closet": 1.45, "bed": 1.5, "table": 1.25}[self.kind]
        return self.x + fx * d, self.z + fz * d

    def interact_point(self):
        fx, fz = self.facing()
        d = {"closet": 0.4, "bed": 0.9, "table": 0.5}[self.kind]
        y = {"closet": 1.1, "bed": 0.4, "table": 0.5}[self.kind]
        return self.x + fx * d, y, self.z + fz * d


class Chandelier:
    def __init__(self, x, z, ceil, sector):
        self.x, self.z = x, z
        self.ceil = ceil
        self.hang_y = ceil - 0.62
        self.y = self.hang_y
        self.sector = sector
        self.state = "idle"         # idle -> warn -> fall -> down
        self.t = 0.0
        self.sway = 0.0


class Pickup:
    def __init__(self, kind, x, y, z, yaw, sector):
        self.kind = kind            # 'lockpick' / 'medicine'
        self.x, self.y, self.z, self.yaw = x, y, z, yaw
        self.sector = sector
        self.taken = False


class Gem:
    def __init__(self, x, z, color, real, sector):
        self.x, self.z = x, z
        self.y = 1.05
        self.color = color
        self.real = real
        self.sector = sector
        self.taken = False
        self.shattered = False


class Clue:
    """A code digit painted on a wall, only visible through the mask."""

    def __init__(self, digit, index, x, y, z, nx, nz, sector):
        self.digit, self.index = digit, index
        self.x, self.y, self.z = x, y, z
        self.nx, self.nz = nx, nz
        self.sector = sector


class Torch:
    def __init__(self, x, y, z, yaw, sector):
        self.x, self.y, self.z, self.yaw = x, y, z, yaw
        self.sector = sector
        fx, fz = -math.sin(yaw), -math.cos(yaw)
        self.lx, self.ly, self.lz = x + fx * 0.3, y + 0.38, z + fz * 0.3
        self.phase = (x * 7.13 + z * 3.7) % 6.28


LOCK_ORDER = ["padlock", "key", "lockpick", "gem"]
LOCK_NAMES = {"padlock": "Padlock", "key": "Keyhole", "lockpick": "Old Lock", "gem": "Gem Socket"}


class RoomDoor:
    """An ordinary wooden door in a room's doorway. Blocks movement and sight while closed."""

    def __init__(self, cx, cy, dx, dy, sector, room_id):
        self.cx, self.cy = cx, cy
        self.dx, self.dy = dx, dy            # direction from the hallway INTO the room
        self.sector = sector
        self.room = room_id
        self.open = 0.0
        self.target = 0.0
        self.x, self.z = cx + 0.5, cy + 0.5   # cell centre (CELL = 1 m)
        self.broken = False                  # smashed in by the monster: gone for good
        self.hits = 0                        # how many times it has been rammed
        self.shake = 0.0                     # rattles in its frame after a hit

    @property
    def closed(self):
        return not self.broken and self.open < 0.5

    def hinge_and_angles(self):
        """Hinge position plus closed/open yaw for a leaf modelled along local +X."""
        tx, tz = abs(self.dy), abs(self.dx)  # tangent along the wall
        hx, hz = self.x - tx * 0.45, self.z - tz * 0.45
        a_closed = math.atan2(-tz, tx)
        a_open = math.atan2(-self.dy, self.dx)
        return hx, hz, a_closed, a_open


class ExitDoor:
    def __init__(self, sector, cx, cy, x, z, width, nlocks):
        self.sector = sector
        self.cx, self.cy = cx, cy
        self.cells = [(cx, cy - 1), (cx, cy), (cx, cy + 1)]
        self.x, self.z = x, z        # centre of the doorway (door spans along Z, faces along X)
        self.width = width
        self.locks = LOCK_ORDER[:nlocks]
        self.solved = set()
        self.open = 0.0
        self.opening = False
        self.code = ""
        self.pick_sweet = 0.0        # lockpick sweet spot angle (radians, -pi/2..pi/2)
        self.face_x = x - 0.45       # the west face of the door leaves (the side you approach from)
        self.key_in = 0.0            # key animation state left in the lock (0..1 turned)
        self.gem_set = False

    def fitting(self, lock):
        """World position (relative to the sector floor) of each lock fitting on the door."""
        fx, z = self.face_x, self.z
        return {
            "padlock": (fx - 0.10, 1.12, z),          # hangs on the hasp across the seam
            "key": (fx - 0.02, 1.02, z + 0.55),       # keyhole plate on the right leaf
            "lockpick": (fx - 0.04, 0.72, z - 0.55),  # old lock box low on the left leaf
            "gem": (fx - 0.22, 2.86, z),              # the cup in the medallion above the doors (its front face)
        }[lock]

    @property
    def unlocked(self):
        return len(self.solved) == len(self.locks)

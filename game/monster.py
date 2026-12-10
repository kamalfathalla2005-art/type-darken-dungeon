"""The monster.

States
  dormant      not in the level yet (spawn delay)
  wander       roams hallways and rooms, often drifting towards the player
  investigate  walks to a noise
  chase        has seen the player, runs at them
  room_hunt    lost sight because the player slipped into a room (e.g. shut the door behind
               them): it KNOWS which room you're in and goes in after you
  stare        you hid while it was hunting you: it walks up to your hiding spot and stands in
               front of it, staring at you (closet slats / from under the bed you see it), then...
  leave        ...turns and leaves the room, wandering off elsewhere
  search       lost you in the open: sniffs around the last place it saw you

It opens closed doors in its way (with a bang). If it actually WATCHES you climb into a hiding
spot, it drags you out.
"""
import heapq
import math
import random

from . import config as C
from .mathutil import angle_diff


class Monster:
    EYE = 2.05

    def __init__(self, level, physics):
        self.level = level
        self.phys = physics
        self.rng = random.Random(level.seed + 99)
        self.sector = 0
        self.x, self.z = 0.0, 0.0
        self.yaw = 0.0
        self.state = "dormant"
        self.path = []
        self.target = None
        self.repath_t = 0.0
        self.pause_t = 0.0
        self.lost_t = 0.0
        self.search_t = 0.0
        self.stare_t = 0.0
        self.calm_t = 0.0            # after leaving a room it ignores noises for a while
        self.last_seen = None
        self.sees_player = False
        self.saw_hide = None         # hide spot it WATCHED the player climb into -> kill
        self.known_hide = None       # hide spot it knows about (hid during a hunt) -> stare
        self.hunt_room = None
        self.walk_phase = 0.0
        self.stride = 0.0
        self.reach = 0.0
        self.bash_door, self.bash_t = None, 0.0
        self.prowl_warn = 0.0
        self.step_flag = False
        self.dormant_t = 0.0
        self.growl_t = 3.0
        self.waiting_door = None
        self.prowl_t = 40.0          # every so often it comes looking for you
        self.disabled = False        # test mode: never spawns
        self.flee_t = 0.0
        self.returning = False       # driven off by the crucifix; comes back after a while
        self.stationary = False      # test arena: stands still and only kills if you walk into it
        self.home = None

    # ------------------------------------------------------------ spawning
    def spawn(self, sector, px, pz, delay=0.0):
        self.sector = sector
        self.x, self.z = self.level.random_floor_far_from(sector, px, pz, 22.0)
        self.state = "dormant" if delay > 0 or self.disabled else "wander"
        self.dormant_t = float("inf") if self.disabled else delay
        self.path = []
        self.saw_hide = None
        self.known_hide = None
        self.hunt_room = None
        self.last_seen = None
        self.reach = 0.0
        self.calm_t = 0.0
        self.prowl_t = self.rng.uniform(30, 45)
        self.returning = False

    @property
    def active(self):
        return self.state != "dormant"

    @property
    def hunting(self):
        return self.state in ("chase", "room_hunt", "stare")

    # ------------------------------------------------------------ navigation
    def _passable(self, cx, cy):
        lv = self.level
        return (lv.is_floor(cx, cy) and lv.sector_of_cell(cx) == self.sector and lv.door_at(cx, cy) is None
                and not lv.is_stair[cx, cy])

    def find_path(self, tx, tz):
        lv = self.level
        sx, sy = lv.cell_of(self.x, self.z)
        if not self._passable(sx, sy):
            # pushed into a wall somehow: step back onto the nearest open cell
            near = [(sx + i, sy + j) for i in range(-2, 3) for j in range(-2, 3) if self._passable(sx + i, sy + j)]
            if near:
                sx, sy = min(near, key=lambda c: abs(c[0] - sx) + abs(c[1] - sy))
                self.x, self.z = lv.cell_center(sx, sy)
        gx, gy = lv.cell_of(tx, tz)
        if not self._passable(gx, gy):
            return []
        if (sx, sy) == (gx, gy):
            return [(tx, tz)]
        openq = [(0, 0, (sx, sy))]
        came = {(sx, sy): None}
        cost = {(sx, sy): 0}
        n = 0
        while openq and n < 15000:
            n += 1
            _, g, cur = heapq.heappop(openq)
            if cur == (gx, gy):
                break
            cx, cy = cur
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
                nx, ny = cx + dx, cy + dy
                if not self._passable(nx, ny):
                    continue
                if dx and dy:
                    # no cutting corners, and doorways are entered straight
                    if not (self._passable(cx + dx, cy) and self._passable(cx, cy + dy)):
                        continue
                    if (nx, ny) in lv.door_map or (cx, cy) in lv.door_map:
                        continue
                step = 1.414 if dx and dy else 1.0
                if lv.used[nx, ny]:
                    step += 3.0
                ng = g + step
                if ng < cost.get((nx, ny), 1e9):
                    cost[(nx, ny)] = ng
                    came[(nx, ny)] = cur
                    heapq.heappush(openq, (ng + math.hypot(gx - nx, gy - ny), ng, (nx, ny)))
        if (gx, gy) not in came:
            return []
        cells = []
        cur = (gx, gy)
        while cur is not None:
            cells.append(cur)
            cur = came[cur]
        cells.reverse()
        pts = [lv.cell_center(*c) for c in cells[1:-1]]
        pts.append((tx, tz))
        return pts

    def _random_target(self, player, near_player=0.45, min_dist=0.0):
        lv = self.level
        cells = [c for c in lv.floor_cells(self.sector) if self._passable(*c)]
        if self.rng.random() < near_player:
            near = [c for c in cells if math.hypot(c[0] + 0.5 - player.x, c[1] + 0.5 - player.z) < 12]
            if near:
                cells = near
        elif self.rng.random() < 0.6:
            halls = [c for c in cells if lv.is_hall[c]]
            cells = halls or cells
        if min_dist:
            far = [c for c in cells if math.hypot(c[0] + 0.5 - player.x, c[1] + 0.5 - player.z) > min_dist]
            cells = far or cells
        c = self.rng.choice(cells)
        return lv.cell_center(*c)

    # ------------------------------------------------------------ senses
    def can_see(self, player):
        if player.hidden:
            return False
        dx, dz = player.x - self.x, player.z - self.z
        d = math.hypot(dx, dz)
        rng = C.MONSTER_VIEW_DIST if player.lantern else C.MONSTER_VIEW_DIST_DARK
        if player.crouch:
            rng *= 0.7
        if d > rng:
            return False
        if d > 2.2:
            ang = math.atan2(dx, -dz)
            if abs(angle_diff(ang, self.yaw)) > math.radians(C.MONSTER_FOV_DEG) / 2:
                return False
        # player's eye measured from this sector's floor (they may be part-way up a stairwell)
        eye = getattr(player, "eye_abs", player.eye) - self.level.base(self.sector)
        return self.phys.line_of_sight((self.x, self.EYE, self.z), (player.x, eye, player.z))

    def flee(self, player):
        """The crucifix burned it: shriek, bolt for somewhere far away and out of sight."""
        lv = self.level
        self.state = "flee"
        self.flee_t = 0.0
        self.saw_hide = self.known_hide = None
        self.reach = 0.0
        cells = [c for c in lv.floor_cells(self.sector) if self._passable(*c)]
        far = [c for c in cells if math.hypot(c[0] + 0.5 - player.x, c[1] + 0.5 - player.z) > 16]
        self.rng.shuffle(far)
        if len(far) < 3:
            # small place (e.g. the test arena): just run for the farthest corner
            far = sorted(cells, key=lambda c: -math.hypot(c[0] + 0.5 - player.x, c[1] + 0.5 - player.z))[:8]
        self.path = []
        for c in far[:6]:
            self.path = self.find_path(*lv.cell_center(*c))
            if self.path:
                break

    def _stand_still(self, dt, player, game):
        """Test arena: rooted to the spot, turning to stare at you, reaching out when you come close."""
        self.path = []
        dist = math.hypot(player.x - self.x, player.z - self.z)
        want = math.atan2(player.x - self.x, -(player.z - self.z))
        self.yaw += angle_diff(want, self.yaw) * min(1.0, dt * 3)
        self.stride += (0.0 - self.stride) * min(1.0, dt * 6)
        self.walk_phase += dt * 1.5
        self.reach += ((1.0 if dist < 2.5 else 0.0) - self.reach) * min(1.0, dt * 4)
        self.growl_t -= dt
        if self.growl_t <= 0:
            self.growl_t = self.rng.uniform(5.0, 9.0)
            game.sound_at(self.rng.choice(["groan", "growl"]), self.x, self.z, 28, 0.55)
        if player.alive and player.hidden is None and dist < C.MONSTER_KILL_DIST:
            game.kill_player(self)

    def hear(self, x, z, radius):
        if not self.active or self.hunting or self.calm_t > 0 or self.state in ("leave", "flee"):
            return
        if self.level.sector_at(x) != self.sector:
            return
        if math.hypot(x - self.x, z - self.z) <= radius:
            self.state = "investigate"
            self.target = (x, z)
            self.path = self.find_path(x, z)
            self.pause_t = 0.0

    def on_player_hides(self, player, spot):
        if not self.active:
            return
        if self.can_see_point(player.x, player.eye, player.z) and self.hunting:
            self.saw_hide = spot          # it watched you get in
        elif self.hunting or (self.state == "search" and self.search_t > 4):
            self.known_hide = spot        # it knows you're in there
            self.state = "room_hunt"
            self.hunt_room = spot.area
            self.path = []

    def can_see_point(self, x, y, z):
        d = math.hypot(x - self.x, z - self.z)
        if d > C.MONSTER_VIEW_DIST:
            return False
        if d > 2.2:
            ang = math.atan2(x - self.x, -(z - self.z))
            if abs(angle_diff(ang, self.yaw)) > math.radians(C.MONSTER_FOV_DEG) / 2:
                return False
        return self.phys.line_of_sight((self.x, self.EYE, self.z), (x, y, z))

    # ------------------------------------------------------------ update
    def update(self, dt, player, game):
        self.step_flag = False
        lv = self.level
        if self.state == "dormant":
            self.dormant_t -= dt
            if self.dormant_t <= 0 and player.alive:
                self.state = "wander"
                if self.returning:
                    # back from wherever the crucifix drove it
                    self.returning = False
                    if self.stationary and self.home is not None:
                        self.x, self.z = self.home
                    else:
                        self.x, self.z = lv.random_floor_far_from(self.sector, player.x, player.z, 20.0)
                    self.path = []
                    self.prowl_t = self.rng.uniform(20, 35)
                    game.msg("A distant shriek echoes through the halls. It has returned.", 5)
                    game.sound_at("shriek", self.x, self.z, 60, 0.6)
            return
        self.calm_t = max(0.0, self.calm_t - dt)

        if self.state == "flee":
            self.flee_t += dt
            moved = False
            if self.path:
                tx, tz = self.path[0]
                nxt = lv.room_door_at(*lv.cell_of(tx, tz))
                if nxt is not None and nxt.closed:
                    nxt.target = 1.0
                    nxt.slam = True
                dx, dz = tx - self.x, tz - self.z
                d = math.hypot(dx, dz)
                if d < 0.25:
                    self.path.pop(0)
                elif nxt is None or not nxt.closed:
                    step = min(d, C.CROSS_FLEE_SPEED * dt)
                    self.x += dx / d * step
                    self.z += dz / d * step
                    self.yaw += angle_diff(math.atan2(dx, -dz), self.yaw) * min(1.0, dt * 10)
                    moved = True
            dist = math.hypot(player.x - self.x, player.z - self.z)
            out_of_sight = dist > 6 and self.phys.wall_between(player.x, player.z, self.x, self.z)
            if (out_of_sight and self.flee_t > 1.2) or not self.path or self.flee_t > C.CROSS_FLEE_MAX:
                self.state = "dormant"                  # around the corner... gone
                self.dormant_t = C.CROSS_GONE_TIME
                self.returning = True
                self.path = []
            self.stride += ((1.0 if moved else 0.0) - self.stride) * min(1.0, dt * 6)
            old = self.walk_phase
            self.walk_phase += dt * C.CROSS_FLEE_SPEED * 2.2
            self.step_flag = moved and int(old / math.pi) != int(self.walk_phase / math.pi)
            self.reach += (0.0 - self.reach) * min(1.0, dt * 6)
            return

        if self.stationary:
            self._stand_still(dt, player, game)
            return

        self.sees_player = self.can_see(player)
        if self.sees_player:
            if self.state != "chase":
                game.sound_at("shriek", self.x, self.z, 34, 0.8)        # it has seen you
            self.state = "chase"
            self.last_seen = (player.x, player.z)
            self.lost_t = 0.0
            self.known_hide = None

        speed = C.MONSTER_WANDER_SPEED
        st = self.state
        if st != "wander":
            self.prowl_warn = 0.0
        if st == "search" and getattr(self, "_prev_st", None) != "search":
            self.checks_left = 2 if self.sector >= 2 else 0     # it learns: from the Undercroft on it looks inside
            self.checked = set()
            self.inspect = None
        self._prev_st = st
        if st == "chase":
            speed = C.MONSTER_CHASE_SPEED[min(self.sector, 3)]
            if self.saw_hide is not None and player.hidden is self.saw_hide:
                goal = self.saw_hide.exit_pos()
            elif self.sees_player:
                goal = (player.x, player.z)
            else:
                self.lost_t += dt
                goal = self.last_seen
                room = lv.room_at(player.x, player.z)
                if room is not None and lv.room_at(*self.last_seen) is room or \
                        (room is not None and any(math.hypot(d.x - self.last_seen[0], d.z - self.last_seen[1]) < 3.5
                                                  for d in room.doors)):
                    # you slipped into a room (and maybe shut the door): it knows
                    self.state = "room_hunt"
                    self.hunt_room = room.id
                    self.path = []
                elif self.lost_t > C.MONSTER_LOSE_TIME:
                    self.state = "search"
                    self.search_t = 9.0
                    self.path = []
            self.repath_t -= dt
            if self.state == "chase" and (self.repath_t <= 0 or not self.path):
                self.repath_t = 0.35
                self.path = self.find_path(*goal)
                if self.sees_player and math.hypot(player.x - self.x, player.z - self.z) < 2.5:
                    self.path = [goal]
        elif st == "room_hunt":
            speed = C.MONSTER_CHASE_SPEED[min(self.sector, 3)] * 0.8
            if self.known_hide is not None:
                gx, gz = self.known_hide.stare_pos()
            else:
                gx, gz = self.last_seen       # where it last saw you, not where you are now
            self.repath_t -= dt
            if self.repath_t <= 0 or not self.path:
                self.repath_t = 0.6
                self.path = self.find_path(gx, gz)
            if self.known_hide is not None and math.hypot(gx - self.x, gz - self.z) < 0.45:
                self.state = "stare"
                self.stare_t = self.rng.uniform(*C.MONSTER_STARE_TIME)
                self.path = []
                game.sound_at("groan", self.x, self.z, 12, 0.45)
            elif self.known_hide is None and player.hidden is None and lv.room_at(player.x, player.z) is None:
                self.state = "search"
                self.search_t = 6.0
            elif self.known_hide is None and math.hypot(gx - self.x, gz - self.z) < 0.8:
                self.state = "search"            # got there and you're not: sweep the area
                self.search_t = 7.0
                self.path = []
        elif st == "stare":
            # stand in front of the hiding spot and look right at it
            spot = self.known_hide
            if spot is None or player.hidden is not spot:
                self.state = "search" if player.hidden is None else "leave"
                self.search_t = 4.0
            else:
                want = math.atan2(spot.x - self.x, -(spot.z - self.z))
                self.yaw += angle_diff(want, self.yaw) * min(1.0, dt * 4)
                self.stare_t -= dt
                if self.stare_t <= 0:
                    self.state = "leave"
                    self.known_hide = None
                    self.saw_hide = None
                    self.path = self.find_path(*self._random_target(player, near_player=0.0, min_dist=16))
                    self.calm_t = 14.0
        elif st == "leave":
            if not self.path:
                self.state = "wander"
                self.pause_t = 2.0
        elif st == "investigate":
            speed = C.MONSTER_SEARCH_SPEED
            if not self.path:
                self.state = "search"
                self.search_t = 6.0
        elif st == "search":
            speed = C.MONSTER_SEARCH_SPEED * 0.8
            self.search_t -= dt
            # deeper down it has learned your tricks: it checks the hiding places near where it lost you
            if getattr(self, "inspect", None) is None and getattr(self, "checks_left", 0) > 0:
                c = self.last_seen or (self.x, self.z)
                cands = [h for h in game.level.hides if h.sector == self.sector and id(h) not in self.checked
                         and math.hypot(h.x - c[0], h.z - c[1]) < 7.0]
                if cands:
                    h = min(cands, key=lambda h: math.hypot(h.x - self.x, h.z - self.z))
                    sx, sz = h.stare_pos()
                    path = self.find_path(sx, sz)
                    self.checked.add(id(h))
                    if path is not None:
                        self.inspect, self.inspect_t, self.path = h, 0.0, path
                        self.inspect_travel = 0.0
                        self.search_t = max(self.search_t, 6.0)
                else:
                    self.checks_left = 0
            if getattr(self, "inspect", None) is not None:
                h = self.inspect
                sx, sz = h.stare_pos()
                self.search_t = max(self.search_t, 1.5)        # it keeps searching until it has looked
                speed = C.MONSTER_SEARCH_SPEED
                self.inspect_travel = getattr(self, "inspect_travel", 0.0) + dt
                if self.inspect_travel > 12.0 and self.inspect_t == 0.0:
                    self.inspect, self.path, self.inspect_travel = None, [], 0.0   # too far: give up on that one
                    self.checks_left -= 1
                elif math.hypot(sx - self.x, sz - self.z) < 0.8 or not self.path:
                    self.path = []
                    speed = 0.0
                    fx, fz = h.x - self.x, h.z - self.z
                    self.yaw += angle_diff(math.atan2(fx, -fz), self.yaw) * min(1.0, dt * 5)
                    if self.inspect_t == 0.0:
                        game.sound_at("sniff", self.x, self.z, 16, 0.8)
                        if h.kind == "closet":
                            game.sound_at("wardrobe_creak", h.x, h.z, 16, 0.7)
                    self.inspect_t += dt
                    self.reach = min(1.0, self.inspect_t)
                    if self.inspect_t > 1.7:
                        if player.hidden is h and player.alive:
                            game.msg("It found you.", 3)
                            game.kill_player(self)
                        self.inspect = None
                        self.reach = 0.0
                        self.checks_left -= 1
                        self.search_t = max(self.search_t, 3.0)
            if self.search_t <= 0:
                self.state = "wander"
                self.saw_hide = None
                self.inspect = None
            elif not self.path and getattr(self, "inspect", None) is None:
                c = self.last_seen or (self.x, self.z)
                ang = self.rng.uniform(0, 6.28)
                tx, tz = c[0] + math.cos(ang) * 4, c[1] + math.sin(ang) * 4
                self.path = self.find_path(tx, tz) or self.find_path(*self._random_target(player))
        else:  # wander
            # it comes looking every so often: sooner if your lantern is lit (and every noise you make
            # shaves time off, see game.player_noise), later if you keep to the dark
            self.prowl_t -= dt * (1.25 if player.lantern else 0.7)
            if self.prowl_warn > 0:
                # the warning: it stops and listens while the howl echoes and the flames gutter
                self.prowl_warn -= dt
                self.path = []
                speed = 0.0
                if self.prowl_warn <= 0:
                    tx, tz = game.prowl_target()     # where you WERE (or your last noise), not where you are
                    self.state = "investigate"
                    self.last_seen = (tx, tz)
                    self.path = self.find_path(tx, tz)
            elif self.prowl_t <= 0 and player.alive:
                self.prowl_t = self.rng.uniform(35, 60) * getattr(C, "PROWL_SCALE", 1.0)
                self.prowl_warn = C.PROWL_WARNING
                self.path = []
                game.prowl_warning(self)
            elif not self.path:
                if self.pause_t > 0:
                    self.pause_t -= dt
                else:
                    self.path = self.find_path(*self._random_target(player))
                    self.pause_t = self.rng.uniform(0.8, 2.5)

        # ---- follow the path, opening doors on the way
        moving = False
        if self.path:
            tx, tz = self.path[0]
            nxt = lv.room_door_at(*lv.cell_of(tx, tz))
            if nxt is None and len(self.path) > 1:
                nxt = lv.room_door_at(*lv.cell_of(*self.path[1]))
            if nxt is not None and nxt.closed and math.hypot(nxt.x - self.x, nxt.z - self.z) < 1.6:
                want = math.atan2(nxt.x - self.x, -(nxt.z - self.z))
                self.yaw += angle_diff(want, self.yaw) * min(1.0, dt * 8)
                if self.hunting:
                    # in a chase it can't be bothered with handles: it rams the door until it gives way
                    if self.bash_door is not nxt:
                        self.bash_door, self.bash_t = nxt, 0.35
                    self.bash_t -= dt
                    self.reach = 1.0
                    if self.bash_t <= 0:
                        self.bash_t = C.DOOR_BASH_INTERVAL
                        nxt.hits += 1
                        nxt.shake = 1.0
                        need = C.DOOR_BASH_HITS + game.props.barricade_bonus(nxt)   # a barricade buys one more ram
                        if nxt.hits >= need:
                            nxt.broken = True                 # smashed in: no door here any more
                            nxt.open = nxt.target = 1.0
                            self.bash_door = None
                            game.sound_at("door_break", nxt.x, nxt.z, 44, 1.0)
                            game.door_impact(nxt, 1.0)
                            game.props.door_rammed(nxt, self, game, True)
                        else:
                            game.sound_at("door_bash1" if nxt.hits == 1 else "door_bash2", nxt.x, nxt.z, 40, 1.0)
                            game.door_impact(nxt, 0.6)
                            game.props.door_rammed(nxt, self, game, False)
                elif nxt.target < 0.5:
                    nxt.target = 1.0                          # roaming: it just opens it, slowly
                    nxt.slam = False
                    game.sound_at(random.choice(("door_open_1", "door_open_2")), nxt.x, nxt.z, 20, 0.6)
            else:
                dx, dz = tx - self.x, tz - self.z
                d = math.hypot(dx, dz)
                if d < 0.2:
                    self.path.pop(0)
                else:
                    step = min(d, speed * dt)
                    self.x += dx / d * step
                    self.z += dz / d * step
                    want = math.atan2(dx, -dz)
                    self.yaw += angle_diff(want, self.yaw) * min(1.0, dt * 8)
                    moving = True
        elif self.state == "chase" and self.sees_player:
            want = math.atan2(player.x - self.x, -(player.z - self.z))
            self.yaw += angle_diff(want, self.yaw) * min(1.0, dt * 8)

        # ---- animation
        if not moving:
            target_stride = 0.0
        else:
            target_stride = 1.0 if speed > 3 else 0.6
        self.stride += (target_stride - self.stride) * min(1.0, dt * 6)
        old = self.walk_phase
        self.walk_phase += dt * max(speed, 1.0) * 2.2
        if moving and int(old / math.pi) != int(self.walk_phase / math.pi):
            self.step_flag = True
        dist = math.hypot(player.x - self.x, player.z - self.z)
        target_reach = 1.0 if (self.state == "chase" and dist < 3.0) else (0.35 if self.state == "stare" else 0.0)
        self.reach += (target_reach - self.reach) * min(1.0, dt * 5)

        # its breathing never stops (a loop in game.update_dread); on top of that, spaced-out
        # moans while it roams and low growls while it hunts. Silence between them is part of the fear.
        self.growl_t -= dt
        if self.growl_t <= 0:
            st = self.state
            if st == "stare":
                self.growl_t = self.rng.uniform(4.0, 7.0)
                game.sound_at("groan", self.x, self.z, 12, 0.4)
            elif st in ("chase", "room_hunt"):
                self.growl_t = self.rng.uniform(3.0, 5.0)
                game.sound_at(self.rng.choice(["growl", "growl", "groan"]), self.x, self.z, 30, 0.7)
            elif st in ("search", "investigate"):
                self.growl_t = self.rng.uniform(5.0, 9.0)
                game.sound_at(self.rng.choice(["groan", "growl"]), self.x, self.z, 26, 0.6)
            else:
                self.growl_t = self.rng.uniform(7.0, 13.0)
                game.sound_at("groan", self.x, self.z, 28, 0.6)

        # ---- the kill
        if player.alive:
            if player.hidden is None and dist < C.MONSTER_KILL_DIST:
                game.kill_player(self)
            elif player.hidden is not None and player.hidden is self.saw_hide and dist < 1.7:
                game.kill_player(self)   # it watched you hide: drags you out

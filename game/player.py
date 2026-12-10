"""First-person player: movement, crouch, sprint/stamina, health, mask, hiding, inventory."""
import math
from . import config as C
from .mathutil import clamp, angle_diff


class Player:
    def __init__(self, x, z):
        self.x, self.z = x, z
        self.yaw = math.pi / 2       # looking +X (towards the exits)
        self.pitch = 0.0
        self.eye = C.EYE_STAND
        self.held = None          # a bottle or jar picked up to throw
        self.crouch = False
        self.sprinting = False
        self.moving = False
        self.stamina = C.STAMINA_MAX
        self.health = C.MAX_HEALTH
        self.lantern = True          # is the flame lit
        self.fuel = C.LANTERN_FUEL_MAX
        self.lantern_anim = None     # ("off" | "light" | "dry", seconds elapsed)
        self.has_cross = False
        self.cross_out = False       # holding the crucifix out in front of you
        self.hidden = None           # HideSpot when hiding
        self.bob = 0.0
        self.step_acc = 0.0
        # mask: off -> raising -> on -> lowering -> off. mask_worn is a strain meter: it fills while the mask
        # is on and drains while it's off; above MASK_SAFE_TIME the mask burns you. No cooldown.
        self.mask_state = "off"
        self.mask_anim = 0.0         # 0 = at your side, 1 = on your face
        self.mask_worn = 0.0
        self.mask_vis = 0.0          # 0..1 strength of the mask view (post effect)
        # inventory
        self.keys = set()            # sector indices whose key we hold
        self.lockpicks = 0
        self.gem = None
        self.found_digits = {}       # sector -> {index: digit}
        self.alive = True

    # ------------------------------------------------------------ helpers
    def forward(self):
        return math.sin(self.yaw), -math.cos(self.yaw)

    def look_vector(self):
        cp = math.cos(self.pitch)
        return math.sin(self.yaw) * cp, math.sin(self.pitch), -math.cos(self.yaw) * cp

    def eye_pos(self):
        return self.x, self.eye, self.z

    @property
    def mask_on(self):
        return self.mask_state == "on"

    def mask_toggle(self):
        """Returns 'raise', 'lower' or None."""
        if self.mask_state == "off":
            self.mask_state = "raising"
            return "raise"
        if self.mask_state == "on":
            self.mask_state = "lowering"
            return "lower"
        return None

    def mask_off_now(self):
        self.mask_state = "off"
        self.mask_anim = 0.0
        self.mask_vis = 0.0

    def damage(self, amount):
        self.health = max(0.0, self.health - amount)

    # ------------------------------------------------------------ look
    def look(self, dx, dy):
        self.yaw += dx * C.MOUSE_SENS
        self.pitch = clamp(self.pitch - dy * C.MOUSE_SENS, -1.45, 1.45)
        if self.hidden:
            fx, fz = self.hidden.facing()
            base = math.atan2(fx, -fz)
            lim = self.hidden.look_limit
            d = angle_diff(self.yaw, base)
            self.yaw = base + clamp(d, -lim, lim)
            self.pitch = clamp(self.pitch, -0.35, 0.35 if self.hidden.kind != "closet" else 0.75)

    # ------------------------------------------------------------ hiding
    def enter_hide(self, spot):
        self.hidden = spot
        self.x, self.z = spot.x, spot.z
        fx, fz = spot.facing()
        self.yaw = math.atan2(fx, -fz)
        self.pitch = 0.0
        self.mask_off_now()
        self.cross_out = False

    def exit_hide(self):
        spot = self.hidden
        self.hidden = None
        self.x, self.z = spot.exit_pos()

    # ------------------------------------------------------------ update
    def update(self, dt, keys_down, physics):
        """keys_down: dict of logical inputs (forward, back, left, right, sprint, crouch)."""
        if self.mask_state == "raising":
            self.mask_anim = min(1.0, self.mask_anim + dt / C.MASK_RAISE_TIME)
            if self.mask_anim >= 1.0:
                self.mask_state = "on"
        elif self.mask_state == "lowering":
            self.mask_anim = max(0.0, self.mask_anim - dt / C.MASK_LOWER_TIME)
            if self.mask_anim <= 0.0:
                self.mask_state = "off"
        if self.mask_state == "on":
            self.mask_worn = min(C.MASK_STRAIN_MAX, self.mask_worn + dt)
            if self.mask_worn > C.MASK_SAFE_TIME:
                self.damage(C.MASK_DAMAGE_PER_SEC * dt)
        else:
            self.mask_worn = max(0.0, self.mask_worn - dt * C.MASK_RECOVER_RATE)
        # the mask view fades in during the last part of the raise
        a = self.mask_anim
        self.mask_vis = 0.0 if a < 0.7 else (a - 0.7) / 0.3

        if self.hidden:
            self.eye += (self.hidden.eye - self.eye) * min(1.0, dt * 8)
            self.moving = self.sprinting = False
            self.stamina = min(C.STAMINA_MAX, self.stamina + C.STAMINA_REGEN * dt)
            return 0.0

        f = (1 if keys_down["forward"] else 0) - (1 if keys_down["back"] else 0)
        s = (1 if keys_down["right"] else 0) - (1 if keys_down["left"] else 0)
        self.crouch = keys_down["crouch"]
        want_sprint = keys_down["sprint"] and f > 0 and not self.crouch
        self.moving = bool(f or s)
        if want_sprint and self.stamina > 1.0:
            self.sprinting = True
            self.stamina -= C.STAMINA_DRAIN * dt
        else:
            if self.stamina <= 1.0:
                self.sprinting = False
            self.sprinting = self.sprinting and want_sprint and self.stamina > 1.0
            self.stamina = min(C.STAMINA_MAX, self.stamina + C.STAMINA_REGEN * dt * (0.5 if self.moving else 1.0))
        speed = C.CROUCH_SPEED if self.crouch else C.SPRINT_SPEED if self.sprinting else C.WALK_SPEED
        if self.mask_state != "off":
            speed *= 0.7
        speed *= getattr(self, "speed_mul", 1.0)     # e.g. wading through flooded halls

        fx, fz = self.forward()
        rx, rz = math.cos(self.yaw), math.sin(self.yaw)
        mx, mz = fx * f + rx * s, fz * f + rz * s
        ln = math.hypot(mx, mz)
        moved = 0.0
        if ln > 0:
            mx, mz = mx / ln * speed * dt, mz / ln * speed * dt
            nx, nz = physics.move(self.x, self.z, mx, mz, C.PLAYER_RADIUS)
            moved = math.hypot(nx - self.x, nz - self.z)
            self.x, self.z = nx, nz
        target_eye = C.EYE_CROUCH if self.crouch else (1.32 if keys_down.get("stoop") else C.EYE_STAND)
        self.eye += (target_eye - self.eye) * min(1.0, dt * 10)
        self.bob += moved * (2.2 if not self.crouch else 1.6)
        return moved

    def head_bob(self):
        if self.hidden:
            return 0.0, 0.0
        return math.sin(self.bob * 2) * 0.035, math.cos(self.bob) * 0.02

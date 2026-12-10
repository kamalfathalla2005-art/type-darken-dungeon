"""Scripted smoke test: drives the game through its systems and saves screenshots to ./shots.
Run with:  python main.py --test --seed 3
"""
import math
import os

import numpy as np
import pygame
from OpenGL import GL as gl

from game import config as C


def shot(game, name):
    game.render()
    data = gl.glReadPixels(0, 0, game.w, game.h, gl.GL_RGB, gl.GL_UNSIGNED_BYTE)
    arr = np.frombuffer(data, dtype=np.uint8).reshape(game.h, game.w, 3)[::-1]
    surf = pygame.surfarray.make_surface(arr.swapaxes(0, 1))
    os.makedirs("shots", exist_ok=True)
    pygame.image.save(surf, os.path.join("shots", name + ".png"))
    pygame.display.flip()
    print("saved", name)


def step(game, secs, dt=1 / 60):
    for _ in range(int(secs / dt)):
        pygame.event.pump()
        game.update(dt)


def face(p, x, z, pitch=0.0):
    p.yaw = math.atan2(x - p.x, -(z - p.z))
    p.pitch = pitch


def key(game, k):
    game.handle_event(pygame.event.Event(pygame.KEYDOWN, key=k, mod=0, unicode="", scancode=0))


def run_smoke(game):
    shot(game, "00_menu")
    game.state = "play"
    p, lv, mon = game.player, game.level, game.monster
    mon.state, mon.dormant_t = "dormant", 1e9
    step(game, 1.5)
    shot(game, "01_start_title_card")

    # ---- the sealed door of sector I
    d0 = lv.doors[0]
    p.x, p.z = d0.face_x - 1.6, d0.z
    p.yaw, p.pitch = math.pi / 2, 0.0
    step(game, 0.2)
    shot(game, "02_sealed_door")
    fx, fy, fz = d0.fitting("padlock")
    face(p, fx, fz, -0.25)
    step(game, 0.1)
    print("padlock prompt:", game.prompt)
    game.interact()
    step(game, 0.7)
    a = game.action
    # dial in the code one click at a time
    for i, ch in enumerate(d0.code):
        while a["sel"] != i:
            key(game, pygame.K_d)
        while a["digits"][i] != int(ch):
            key(game, pygame.K_w)
            step(game, C.DIAL_TURN_TIME + 0.02)
        if i == 1:
            shot(game, "03_padlock_in_hands")
    key(game, pygame.K_e)
    step(game, 0.35)
    shot(game, "04_padlock_shackle_open")
    step(game, 1.0)
    print("padlock solved:", "padlock" in d0.solved, "door opening:", d0.opening)
    step(game, 3.0)
    p.yaw, p.pitch = math.pi / 2, 0.0
    shot(game, "05_door_open_stairs")

    # climb the stairs
    x0 = lv.stair_x0(0)
    p.x, p.z = x0 + 3.0, d0.z
    p.yaw, p.pitch = math.pi / 2, 0.15
    step(game, 0.5)
    shot(game, "06_climbing_stairs")
    p.x = lv.ox(1) + 1.0
    step(game, 0.5)
    print("sector after the stairs:", game.sector, "floor", round(lv.floor_at(p.x, p.z), 2),
          "monster delay", round(mon.dormant_t, 1), "checkpoint", tuple(round(v, 1) for v in game.checkpoint))
    mon.state, mon.dormant_t = "dormant", 1e9

    # ---- the four-lock door of sector IV: key, lockpick, gem
    game.sector = 3
    d3 = lv.doors[3]
    p.keys.add(3)
    p.lockpicks = 2
    p.x, p.z = d3.face_x - 1.2, d3.z
    fx, fy, fz = d3.fitting("key")
    face(p, fx, fz, -0.3)
    step(game, 0.6)
    game.begin_lock(d3, "key")
    step(game, 0.95)
    shot(game, "07_key_inserting")
    step(game, 0.9)
    shot(game, "08_key_turning")
    step(game, 2.0)
    print("key solved:", "key" in d3.solved)

    game.begin_lock(d3, "lockpick")
    step(game, 0.9)
    shot(game, "09_lockpick_crouch_hands")
    step(game, 0.6)
    print("lockpick phase:", game.action and game.action["phase"], "UI open:", game.lockpick is not None)
    game.lockpick.pick = game.lockpick.sweet
    shot(game, "10_lockpicking")
    real_pressed = pygame.mouse.get_pressed
    pygame.mouse.get_pressed = lambda *a, **k: (True, False, False)
    step(game, 1.5)
    pygame.mouse.get_pressed = real_pressed
    step(game, 0.7)
    print("lockpick solved:", "lockpick" in d3.solved)

    real = next(g for g in lv.gems if g.real)
    real.taken = True
    p.gem = real
    game.begin_lock(d3, "gem")
    step(game, 0.8)
    shot(game, "11_gem_pressing")
    step(game, 0.5)
    print("gem solved:", "gem" in d3.solved)
    d3.solved.add("padlock")
    d3.opening = True
    step(game, 3.0)
    p.x, p.z = d3.face_x - 1.2, d3.z
    p.yaw, p.pitch = math.pi / 2, 0.1
    step(game, 0.1)
    shot(game, "12_final_door_open")

    # the last stairs, into the light
    p.x = lv.stair_x0(3) + 4.0
    step(game, 0.3)
    shot(game, "13_final_stairs")
    p.x = lv.stair_x0(3) + 6.5
    step(game, 1.2)
    shot(game, "14_into_the_light")
    step(game, 3.0)
    print("state at the end:", game.state)
    shot(game, "15_escaped")

    # ---- HUD / pause / death screens
    game.state = "pause"
    shot(game, "16_pause")
    import time
    game.state = "play"
    game.escaping = False
    game.white = 0.0
    p.x, p.z = lv.start
    game.sector = 0
    t0 = time.time()
    for _ in range(30):
        game.update(1 / 60)
        game.render()
    gl.glFinish()
    print("avg frame ms (software renderer)", (time.time() - t0) / 30 * 1000)

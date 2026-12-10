"""Benchmark mode: measures how well this PC runs the game on High and on Low quality.

Puts the player in a torch-lit hall with the monster in view, slowly sweeps the camera, and times
every frame. The result is shown on screen and saved to benchmark_result.txt next to main.py.
"""
import math
import platform
import time

import pygame
from OpenGL import GL as gl

WARMUP = float(__import__("os").environ.get("DD_BENCH_WARM", 3.0))
MEASURE = float(__import__("os").environ.get("DD_BENCH_SECS", 12.0))


def _stage(game):
    lv, p, m = game.level, game.player, game.monster
    best = None
    for c in lv.floor_cells(0):
        if not lv.is_hall[c]:
            continue
        for d in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            if all(lv.is_floor(c[0] + d[0] * k, c[1] + d[1] * k) and not lv.blocked(c[0] + d[0] * k, c[1] + d[1] * k)
                   for k in range(1, 7)):
                best = (c, d)
                break
        if best:
            break
    if best is None:
        c = lv.floor_cells(0)[0]
        best = (c, (1, 0))
    return best


def _run(game, label, secs, pose, sweep_t0):
    p, m = game.player, game.monster
    (cx, cz), (dx, dz), base_yaw = pose
    times = []
    t_end = time.perf_counter() + secs
    last = time.perf_counter()
    while time.perf_counter() < t_end:
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                return None
        now = time.perf_counter()
        dt = now - last
        last = now
        times.append(dt)
        game.update(min(dt, 0.05))
        # hold the scene still: player in the hall, monster standing 5 m ahead, camera sweeping
        sw = now - sweep_t0
        p.x, p.z = cx, cz
        p.yaw = base_yaw + math.sin(sw * 0.5) * 0.7
        p.pitch = 0.05 + math.sin(sw * 0.31) * 0.08
        p.hidden = None
        p.health = 100
        m.x, m.z = cx + dx * 5.0, cz + dz * 5.0
        m.yaw = math.atan2(p.x - m.x, -(p.z - m.z))
        m.state = "stare"
        game.messages = []
        game.render()
        ui = game.ui
        ui.begin()
        ui.text("Benchmark  -  %s quality  -  %d s left   (Esc to stop)" % (label, max(0, int(t_end - now) + 1)),
                game.w / 2, game.h - 60 * ui.s, 18, (0.9, 0.85, 0.75), "center")
        pygame.display.flip()
    return times


def _stats(times):
    times = sorted(times[3:]) if len(times) > 10 else sorted(times)
    if not times:
        return 0, 0, 0
    avg = len(times) / sum(times)
    p99 = times[min(len(times) - 1, int(len(times) * 0.99))]
    return avg, 1.0 / p99, len(times)


def _verdict(avg, low):
    if avg >= 55 and low >= 35:
        return "smooth"
    if avg >= 35 and low >= 22:
        return "playable"
    if avg >= 22:
        return "slow - use Low"
    return "too slow"


def run_benchmark(game):
    game.state = "play"
    game.fade = 0
    game.show["fps"] = True
    lv = game.level
    (c, d) = _stage(game)
    cx, cz = c[0] + 0.5, c[1] + 0.5
    pose = ((cx, cz), d, math.atan2(d[0], -d[1]))
    game.monster.spawn(0, cx, cz, delay=0)
    game.monster.dormant_t = 0
    try:
        renderer = gl.glGetString(gl.GL_RENDERER).decode(errors="replace")
        vendor = gl.glGetString(gl.GL_VENDOR).decode(errors="replace")
        version = gl.glGetString(gl.GL_VERSION).decode(errors="replace")
    except Exception:
        renderer = vendor = version = "unknown"
    results = {}
    old_q = game.settings.get("quality", "High")
    for q in ("High", "Low"):
        game.settings["quality"] = q
        game.set_quality()
        t0 = time.perf_counter()
        if _run(game, q, WARMUP, pose, t0) is None:
            break
        times = _run(game, q, MEASURE, pose, t0)
        if times is None:
            break
        results[q] = _stats(times)
    game.settings["quality"] = old_q
    game.set_quality()

    lines = ["Darken Dungeon benchmark", "",
             "Graphics:    %s" % renderer,
             "Vendor:      %s" % vendor,
             "OpenGL:      %s" % version,
             "Resolution:  %d x %d" % (game.w, game.h),
             "Processor:   %s" % (platform.processor() or platform.machine()),
             "System:      %s" % platform.platform(), ""]
    for q, (avg, low, n) in results.items():
        lines.append("%-5s quality: %5.1f FPS average, %5.1f FPS in the worst 1%% of frames  ->  %s"
                     % (q, avg, low, _verdict(avg, low)))
    if not results:
        lines.append("Stopped before any result.")
    lines += ["", "If the FPS sits at exactly 60 (or your screen's refresh rate), the game is capped by vsync",
              "and the PC could go faster."]
    text = "\n".join(lines)
    try:
        with open("benchmark_result.txt", "w", encoding="utf-8") as f:
            f.write(text + "\n")
    except Exception:
        pass
    # show the result until a key is pressed
    t_end = time.perf_counter() + 120
    while time.perf_counter() < t_end:
        stop = False
        for e in pygame.event.get():
            if e.type in (pygame.QUIT, pygame.KEYDOWN, pygame.MOUSEBUTTONDOWN):
                stop = True
        if stop:
            break
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, 0)
        gl.glViewport(0, 0, game.w, game.h)
        gl.glClearColor(0, 0, 0, 1)
        gl.glClear(gl.GL_COLOR_BUFFER_BIT | gl.GL_DEPTH_BUFFER_BIT)
        ui = game.ui
        ui.begin()
        y = game.h * 0.2
        for i, ln in enumerate(lines + ["", "Saved to benchmark_result.txt.  Press any key to close."]):
            ui.text(ln, game.w * 0.12, y + i * 28 * ui.s, 20 if i == 0 else 16, (0.9, 0.85, 0.75) if i == 0 else (0.75, 0.7, 0.6))
        pygame.display.flip()
        time.sleep(0.05)
    return text

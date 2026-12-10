"""Darken Dungeon - a low-poly first-person horror escape game (Python + modern OpenGL).

Run:   python main.py
Flags: --seed N        play a specific dungeon layout
       --windowed      play in a 1280x720 window instead of fullscreen
       --no-monster    explore without the monster (for testing)
       --benchmark     measure frame rate on High and Low quality
       --chapters      test chapters (pick the monster, the doors, or the hazards)
       --arena         one room with the monster already awake and a crucifix (for testing)
"""
import argparse
import os
import sys

import OpenGL
OpenGL.ERROR_CHECKING = False   # big speed-up for PyOpenGL; set True when debugging GL
import pygame

from game import config as C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--windowed", action="store_true")
    ap.add_argument("--exclusive", action="store_true", help="old-style exclusive fullscreen (may blink on some laptops)")
    ap.add_argument("--no-monster", action="store_true", help="explore without the monster (testing)")
    ap.add_argument("--arena", action="store_true", help="one room with the monster awake (testing)")
    ap.add_argument("--chapters", action="store_true", help="test chapters: monster, doors/marks/gems, hazards")
    ap.add_argument("--showcase", action="store_true", help="walk all four depths: no doors, no monster")
    ap.add_argument("--test", action="store_true", help="scripted smoke test that saves screenshots")
    ap.add_argument("--benchmark", action="store_true", help="measure FPS on High and Low quality")
    args = ap.parse_args()

    if sys.platform == "win32":
        # stop Windows display scaling (125%/150%) from blurring or mis-sizing fullscreen
        try:
            import ctypes
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass
    # stay put if the game loses focus (alt-tab, a display change): don't minimise
    os.environ.setdefault("SDL_VIDEO_MINIMIZE_ON_FOCUS_LOSS", "0")
    pygame.init()
    pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MAJOR_VERSION, 3)
    pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MINOR_VERSION, 3)
    pygame.display.gl_set_attribute(pygame.GL_CONTEXT_PROFILE_MASK, pygame.GL_CONTEXT_PROFILE_CORE)
    pygame.display.gl_set_attribute(pygame.GL_DEPTH_SIZE, 24)
    flags = pygame.OPENGL | pygame.DOUBLEBUF
    w, h = C.WIDTH, C.HEIGHT
    borderless = False
    try:
        from game.menus import load_settings
        display_mode = load_settings().get("display", "Fullscreen")
    except Exception:
        display_mode = "Fullscreen"
    if display_mode == "Window":
        args.windowed = True
    if C.FULLSCREEN and not args.windowed and not args.test:
        if args.exclusive:
            flags |= pygame.FULLSCREEN
            w, h = 0, 0                  # (0, 0) = use the desktop resolution
        else:
            # Borderless fullscreen: a frameless window exactly covering the screen. It looks the same as
            # fullscreen, but Windows never has to switch display modes, so laptops that change refresh
            # rate / brightness on the charger don't make the screen blink on and off.
            # The window is one pixel TALLER than the screen. A window that exactly matches the screen gets
            # promoted by Windows / the graphics driver to exclusive fullscreen, and then every brightness or
            # refresh-rate change on a laptop blanks it for seconds. One extra (off-screen) row keeps it an
            # ordinary window that the desktop compositor draws, so nothing blinks.
            borderless = True
            w, h = pygame.display.get_desktop_sizes()[0]
            h += 1
            os.environ["SDL_VIDEO_WINDOW_POS"] = "0,0"
            flags |= pygame.NOFRAME
    surf = pygame.display.set_mode((w, h), flags)
    w, h = surf.get_size()
    pygame.display.set_caption("Darken Dungeon")

    from game.game import Game   # imported after the GL context exists
    game = Game(w, h, args.seed, no_monster=args.no_monster, arena=args.arena,
                chapters=args.chapters or args.showcase)
    if args.showcase:
        game.start_chapter("showcase")

    if args.benchmark:
        from game.benchmark import run_benchmark
        run_benchmark(game)
        pygame.quit()
        return

    if args.test:
        from tests_smoke import run_smoke
        run_smoke(game)
        return

    win_ref = []
    mode = {"borderless": borderless}

    def window():
        if not win_ref:
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                win_ref.append(pygame.Window.from_display_module())
        return win_ref[0]

    def fit_to_screen():
        """Keep the borderless window covering the whole screen (plus one row) if the desktop size changes."""
        try:
            dw, dh = pygame.display.get_desktop_sizes()[0]
            if dw < 320 or dh < 240:          # mid display change: wait for real numbers
                return
            win = window()
            if tuple(win.size) != (dw, dh + 1):
                win.size = (dw, dh + 1)
                win.position = (0, 0)
        except Exception:
            pass

    def set_display(full):
        """Switch between borderless fullscreen and a normal window without rebuilding anything."""
        try:
            win = window()
            if full:
                win.borderless = True
                mode["borderless"] = True
                fit_to_screen()
            else:
                mode["borderless"] = False
                win.borderless = False
                dw, dh = pygame.display.get_desktop_sizes()[0]
                ww, wh = min(1280, dw - 80), min(720, dh - 120)
                win.size = (ww, wh)
                win.position = ((dw - ww) // 2, max(30, (dh - wh) // 2))
            game.resize(*pygame.display.get_window_size())
            game.settings["display"] = "Fullscreen" if full else "Window"
            from game.menus import save_settings
            save_settings(game.settings)
        except Exception:
            pass

    game.set_display = set_display
    if not args.test:
        game.settings["display"] = "Fullscreen" if borderless else "Window"

    clock = pygame.time.Clock()
    running = True
    check_t = 0.0
    while running:
        dt = min(clock.tick(120) / 1000.0, 0.05)
        for e in pygame.event.get():
            if e.type == pygame.QUIT or getattr(game, "quit_requested", False):
                running = False
            elif e.type in (pygame.WINDOWSIZECHANGED, pygame.WINDOWRESIZED, pygame.VIDEORESIZE):
                game.resize(*pygame.display.get_window_size())
            elif e.type == pygame.KEYDOWN and e.key == pygame.K_F11:
                set_display(not mode["borderless"])
            else:
                if e.type == getattr(pygame, "WINDOWDISPLAYCHANGED", -1) and mode["borderless"]:
                    fit_to_screen()
                game.handle_event(e)
        check_t -= dt
        if check_t <= 0:
            check_t = 1.0
            if mode["borderless"]:
                fit_to_screen()
            game.resize(*pygame.display.get_window_size())
        if getattr(game, "quit_requested", False):
            break
        game.update(dt)
        game.render()
        pygame.display.flip()
    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception:
        import traceback
        err = traceback.format_exc()
        print(err)
        with open("error_log.txt", "w") as f:
            f.write(err)
        sys.exit(1)

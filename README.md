# Darken Dungeon

A low-poly, first-person horror escape game written in **Python and modern OpenGL 3.3 (GLSL shaders)**.
You wake at the bottom of a four-storey dungeon. You must climb out, past sealed doors and a monster that hunts by sound and sight.

Computer Graphics course project by **Kamal Fathalla** (ID 231000980), Arab Academy for Science and Technology (AAST).

![Gameplay preview](media/preview.gif)

**Full gameplay video (1 minute):** [media/gameplay.mp4](media/gameplay.mp4). It shows the title screen, a tour of all four depths and the monster.

Every 3D model, texture and shader is made in code. Sound effects are processed public-domain (CC0) recordings; the credits are in `sounds/CREDITS.txt`.

---

## How to start the game

### Option 1: the ready-to-play Windows build (easiest, nothing to install)

1. Download **[release/Darken_Dungeon.zip](release/Darken_Dungeon.zip)**. On that page, click the **Download raw file** button.
2. Right-click the zip and choose **Extract All**.
3. Open the `Darken Dungeon` folder and double-click **`Darken Dungeon.exe`**.

Python is already bundled inside the `data` folder. On a laptop with two graphics cards, the game asks Windows to use the faster one (for example an NVIDIA RTX card).
If Windows SmartScreen warns about an unknown app, click **More info → Run anyway**.

The `Test modes` folder contains other ways to start the game:

| File | What it does |
|---|---|
| `Darken Dungeon (windowed).exe` | plays in a window instead of fullscreen |
| `Darken Dungeon (test chapters).exe` | jump straight to one part: the monster, the door puzzles, or hazards and objects |
| `Darken Dungeon (showcase).exe` | walk all four depths with no monster and no locked doors. Keys 1 to 4 jump between depths |
| `Darken Dungeon (no monster).exe` | the normal game without the monster |
| `Darken Dungeon (safe start).exe` | starts in the most compatible way, in case the main .exe won't open |

### Option 2: run from the source code (Windows, macOS or Linux)

You need Python 3.10 or newer, and a graphics card that supports OpenGL 3.3.

```bash
git clone https://github.com/kamalfathalla2005-art/type-darken-dungeon.git
cd type-darken-dungeon
pip install -r requirements.txt
python main.py
```

On Windows you can double-click `run.bat` instead. It installs the libraries and starts the game.

| Command | Batch file | Mode |
|---|---|---|
| `python main.py` | `run.bat` | the full game, fullscreen |
| `python main.py --windowed` | `run_windowed.bat` | 1280×720 window |
| `python main.py --chapters` | `run_test_chapters.bat` | test chapters menu |
| `python main.py --showcase` | `run_showcase.bat` | showcase: no monster, no doors, keys 1–4 jump between depths |
| `python main.py --no-monster` | `run_no_monster.bat` | explore without the monster |
| `python main.py --arena` | `run_test_arena.bat` | one hall with the monster awake |
| `python main.py --seed 42` | | play a fixed dungeon layout |

---

## How to play

### The goal

The dungeon has four depths, from the bottom up: **The Oubliette → The Catacombs → The Undercroft → The Keep**.
Each depth ends in a sealed exit door. Open it and climb the stairs to the next depth.
Above the last door, the stairs lead up into daylight. Reach the daylight and you escape.

### Controls

| Key | Action |
|---|---|
| W A S D + mouse | move and look |
| Shift | sprint (noisy: the monster hears it) |
| Ctrl or C | crouch (silent; you can hide behind barrels, crates and tables) |
| E or left click | interact: open drawers and doors, hide, pick things up, work a lock |
| F or right click | put the mask on or take it off |
| L or Q | put out or light the lantern |
| G or middle click | hold out the crucifix (once you have found it) |
| T | throw a bottle or jar to make a noise somewhere else |
| Space | slam the door you just ran through |
| Esc | pause, or step back from a lock |
| F11 | switch between fullscreen and window |
| F1 / F2 / F3 / F4 | presentation views: wireframe, bloom on/off, materials on/off, FPS and GPU info |

### Opening the sealed doors

Depth 1's door has one lock, depth 2's has two, and so on. The locks are:

1. **Padlock:** it has a 4-digit code. Each digit is painted on a wall somewhere in that depth, but you can only see it **through the mask**. The Roman numeral above a digit tells you its position in the code. Turn each wheel with W/S or the mouse wheel, pick a wheel with A/D, and pull the shackle with E.
2. **Key:** it is hidden in a drawer (a cabinet, dresser or nightstand). Find it and use it on the keyhole.
3. **Old lock:** pick it. Move the mouse to sweep the pick, then hold D or the left mouse button to turn. In the sweet spot the lock turns all the way. If you force it in the wrong spot, the pick breaks. Lockpicks lie on tables and in drawers.
4. **Gem socket (last door only):** six gems sit on pedestals. Through the mask the real one glows and the fakes go dark. A fake gem shatters in the socket and hurts you.

### The mask

The mask shows hidden marks and the true gem. You can also faintly see the monster through walls with it.
Wearing it too long burns you, so take it off to let it cool. Don't stare at the monster through it for long, or it senses you and comes looking.

### The lantern

The lantern burns oil. The small amber gauge shows how much is left. Find lamp-oil flasks in drawers and on tables.
Putting the lantern out (L) makes you harder to see, but you see less too.

### The monster

- It wanders, follows noises, and chases you when it sees you. One touch kills you.
- **Hide** in closets, under beds or under tables (E). If it sees you climb in, it drags you out.
- **Shut doors** behind you to break its line of sight. In a chase it smashes a shut door after three blows.
- **The crucifix:** hold it out (G) when it grabs you, and it flees for 30 seconds. It works once.
- Play with headphones: its footsteps and breathing tell you where it is.

### Other dangers

- **Chandeliers** creak, then fall when you walk under them. Sprint through to get clear.
- **Broken glass** crunches loudly unless you crouch.
- Knocking furniture over or breaking bottles makes noise that the monster comes to check.
- **Medicine** found in drawers heals you.

If you die, you wake at the entrance of the current depth and keep your items.

### Settings

From the title screen open **Settings** to change difficulty, volume, mouse sensitivity, brightness, field of view and **graphics quality**.
*Low* quality turns off bloom and surface detail and uses a lighter monster model, for weak laptops.

---

## Computer graphics techniques used

| Technique | Where in the code |
|---|---|
| VAO/VBO interleaved meshes, GLSL 3.30 core profile | `game/gl.py` |
| Hand-written perspective, view and model matrices | `game/mathutil.py` |
| Procedural low-poly modelling (lathe, torus, ellipsoids), flat shading | `game/meshes.py`, `game/props.py` |
| Per-pixel lighting: lantern plus up to 16 flickering point lights, inverse-square falloff, hemisphere ambient, fog | `game/shaders.py` |
| Shadows cast by the lantern's cage, done in the fragment shader | `game/shaders.py` |
| HDR render target (RGBA16F), bloom, ACES tone mapping | `game/gl.py`, `game/shaders.py` |
| Post-processing: vignette, radial blur, chromatic aberration, mask view, grain | `game/shaders.py` |
| Additive flames and particles, alpha-blended decals | `game/game.py`, `game/props.py` |
| First-person view-model pass (hands, lantern, lighter, padlock, key, lockpick) | `game/game.py` |
| Pre-baked skeletal-style animation for the monster | `game/meshes.py` |
| Procedural dungeon generation and grid A* path-finding | `game/level.py`, `game/monster.py` |
| Collision and line-of-sight tests | `game/physics.py` |
| 3D audio: stereo panning, distance falloff, wall occlusion | `game/audio.py` |

## Project layout

```
main.py             entry point and game loop
game/               all game code (rendering, level, monster, player, UI, audio)
sounds/             sound effects (CC0) and their credits
tests_smoke.py      scripted test: python main.py --test --seed 3 plays through and saves screenshots
media/              gameplay video and preview GIF
release/            ready-to-play Windows build (zip)
tools/launcher.c    source of the Windows .exe launcher (asks for the dedicated GPU)
```

## Requirements

- Python 3.10+ with `pygame-ce`, `PyOpenGL` and `numpy` (see `requirements.txt`), or just the Windows build.
- A GPU with OpenGL 3.3 support.

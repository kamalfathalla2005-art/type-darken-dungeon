"""All gameplay tunables in one place, so balancing doesn't mean hunting through code."""

# ---------------- display ----------------
WIDTH, HEIGHT = 1280, 720
FOV = 75.0
NEAR, FAR = 0.05, 60.0
MOUSE_SENS = 0.0022
FULLSCREEN = True          # run with --windowed to get a 1280x720 window

# ---------------- world ----------------
CELL = 1.0                 # metres per grid cell
SECTOR_W, SECTOR_H = 46, 40  # cells per sector
NUM_SECTORS = 4
WALL_H = 2.7               # room ceiling height (low = claustrophobic)
HALL_H = 3.2               # hallway ceiling height
HALL_WIDTH = 3             # hallway width in cells (metres)
DOOR_H = 2.15              # height of room doorways
ROOMS_PER_SECTOR = 11
# stairwells: each sector lies higher than the last; you climb up out of the dungeon
STAIR_STEPS = 20           # steps per stairwell
STAIR_RUN = 0.5            # metres of floor per step
STAIR_RISE = 0.18          # height per step
STAIR_LANDING = 2          # cells of flat landing at the top
SECTOR_NAMES = ["The Oubliette", "The Catacombs", "The Undercroft", "The Keep"]
FOG_DENSITY = 0.11

# ---------------- player ----------------
PLAYER_RADIUS = 0.3
EYE_STAND = 1.65
EYE_CROUCH = 0.95
WALK_SPEED = 2.6
SPRINT_SPEED = 5.0
CROUCH_SPEED = 1.3
STAMINA_MAX = 100.0
STAMINA_DRAIN = 22.0       # per second while sprinting
STAMINA_REGEN = 14.0
MAX_HEALTH = 100.0

# ---------------- lantern ----------------
LANTERN_FUEL_MAX = 100.0
LANTERN_BURN = 0.55        # oil per second while lit (a full lantern lasts about 3 minutes)
LANTERN_LOW = 20.0         # below this it gutters and dims
FUEL_PICKUP = 45.0         # oil in one flask
FUEL_PER_SECTOR = 4        # flasks hidden in each sector (drawers and tabletops)
LANTERN_OFF_TIME = 0.45    # reach over and shut it
LANTERN_LIGHT_TIME = 1.15  # take out the lighter, flick it, light the wick

# ---------------- crucifix ----------------
CROSS_GONE_TIME = 30.0     # how long the monster stays away after the crucifix drives it off
CROSS_FLEE_SPEED = 6.0
CROSS_FLEE_MAX = 7.0       # seconds it spends fleeing before vanishing

# ---------------- mask ----------------
MASK_SAFE_TIME = 5.0       # seconds before it starts hurting
GLASS_CRUNCH_NOISE = 4.5   # walking on broken glass (crouch to step through quietly)
THROWN_GLASS_NOISE = 24.0  # a thrown bottle shattering: the monster goes to look
THROW_SPEED = 9.5
PROWL_WARNING = 5.0        # seconds of warning (a distant howl, the flames gutter) before it comes looking
PROWL_TRAIL_AGE = 20.0     # it goes to where you were this many seconds ago...
PROWL_NOISE_MEMORY = 25.0  # ...or to the last noise you made, if that's more recent than this
DOOR_BASH_HITS = 3          # in a chase the monster rams a shut door this many times before it breaks
DOOR_BASH_INTERVAL = 0.85  # seconds between rams
DOOR_SLAM_RANGE = 2.6      # you can slam a door shut behind you from this far (Space)
MASK_SIGHT_RANGE = 10.0    # through the mask you can make out the monster through walls this close
MASK_SIGHT_GAZE = 2.5      # ...but stare at it longer than this and it senses you and comes
MASK_SIGHT_CONE = 0.55     # radians either side of where you look that count as 'looking at it'
MASK_DAMAGE_PER_SEC = 12.0
# No cooldown: a strain meter instead. It fills while you wear the mask and drains at this rate while it's off.
# Above MASK_SAFE_TIME it burns. Wear it 10 s -> take it off -> 5 s later you're back at the 5 s mark.
MASK_RECOVER_RATE = 1.0
MASK_STRAIN_MAX = 10.0     # the meter never fills past this, so a long burn can't lock you out forever
MASK_RAISE_TIME = 0.55     # animation: bringing the mask up to your face
MASK_LOWER_TIME = 0.40

# ---------------- traps ----------------
CHANDELIER_TRIGGER_R = 1.5     # entering this radius starts the creak
CHANDELIER_WARN_TIME = 0.5     # creaking before it drops
CHANDELIER_FALL_TIME = 0.38
CHANDELIER_HIT_R = 0.95        # still inside this radius at impact = hit
CHANDELIER_DAMAGE = 35.0
CHANDELIER_NOISE = 16.0        # metres the crash can be heard by the monster

FAKE_GEM_DAMAGE = 20.0
FAKE_GEM_NOISE = 20.0
MEDICINE_HEAL = 30.0

# ---------------- monster ----------------
MONSTER_WANDER_SPEED = 1.5
MONSTER_SEARCH_SPEED = 2.4
MONSTER_CHASE_SPEED = [3.6, 3.9, 4.2, 4.5]   # per sector, gets faster
MONSTER_VIEW_DIST = 16.0
MONSTER_VIEW_DIST_DARK = 7.0   # if player's lantern is off
MONSTER_FOV_DEG = 130.0
MONSTER_KILL_DIST = 1.05
MONSTER_LOSE_TIME = 4.0        # seconds without sight before giving up the chase
MONSTER_DESIGN = "martyr"   # "original", "prisoner", "monk", "butcher", "penitent", "saint" or "martyr"
MONSTER_STARE_TIME = (5.0, 8.0)  # how long it stands staring at your hiding spot
MONSTER_SPAWN_DELAY = [25.0, 20.0, 15.0, 10.0]  # grace period per sector (also after dying)
SPRINT_NOISE = 9.0
WALK_NOISE = 3.0

# ---------------- dread effects ----------------
DREAD_DIST = 11.0          # within this distance the effects start
DREAD_FADE_IN = 2.5
DREAD_FADE_OUT = 0.6

# ---------------- the sealed doors ----------------
KEY_TURN_TIME = 1.6        # slow, nerve-wracking key turn
DIAL_TURN_TIME = 0.16      # one click of a padlock dial

# ---------------- lockpicking ----------------
LOCKPICKS_PER_SECTOR = 4
PICK_HEALTH = 1.0
PICK_SWEET_WIDTH_DEG = [14.0, 11.0]   # sector 3, sector 4
PICK_WEAR_RATE = 0.9

# ---------------- gems ----------------
NUM_GEMS = 6

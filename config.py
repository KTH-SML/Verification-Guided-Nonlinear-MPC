import os
from math import ceil, pi, radians

from corridor import load_task_spec, route_length
from obstacles import roundabout_path


# ------------------------------------------------------------------
# Scenario
#   'corridor'   : original small-scale corridor (SVEA 1:10, point vehicle)
#   'urban_road' : full-size passenger car on a two-lane urban road, with
#                  static blockages and several road users crossing it
#   'roundabout' : full-size passenger car entering a single-lane roundabout,
#                  with another car already driving around it
#   'task_spec'  : full-size passenger car on a map exported by task_spec (CommonRoad
#                  lanelets): JSON file given by the environment variable TASK_SPEC
#                  (default: task_spec/set_ESP_Toledo-22_1_T-1.json)
# Select it here or with the environment variable SCENARIO=... at launch.
# Everything that depends on the scenario (vehicle, map, obstacles, window,
# grid, initial state) is defined in its block below.
# ------------------------------------------------------------------

SCENARIO = os.environ.get('SCENARIO', 'urban_road')
SCENARIOS = ('corridor', 'urban_road', 'roundabout', 'task_spec')
if SCENARIO not in SCENARIOS:
    raise ValueError(f"Unknown SCENARIO '{SCENARIO}' (expected one of {', '.join(SCENARIOS)})")

# ------------------------------------------------------------------
# Verifier (HJ reachability)
# ------------------------------------------------------------------

HJ_TIMESTEP = 0.2    # s
# HJ_HORIZON (s, time length of each long-horizon window, receding horizon): see the scenarios below
HJ_PREDICTION = 2.0  # s
HJ_DELAY      = 0.8   # s, how far in the future each short-horizon window starts (T_DELAY)
HJ_SHORT_PERIOD = 0.8  # s, fixed time between the starts of consecutive short-horizon windows (T_L)
# Short-horizon schedule (simulation time): window k = [k*T_L, k*T_L + HJ_PREDICTION], computed
# at k*T_L - HJ_DELAY. Requirements:
#   short-horizon compute time <= HJ_DELAY        (set ready before its window starts)
#   short-horizon compute time <= HJ_SHORT_PERIOD (the schedule does not drift)
#   HJ_SHORT_PERIOD    <  HJ_PREDICTION   (consecutive short-horizon sets overlap)

# Spatial crop of the short-horizon grid: the short-horizon PDE is solved only on a box of the window.
#   'none'       : whole window (reference, no crop)
#   'reach'      : box reachable from the current state in HJ_DELAY + HJ_PREDICTION
#                  with worst-case speeds (fixed size, centred on the vehicle)
#   'zero_level' : bounding box of the long-horizon zero sublevel set over the short-horizon window
#                  (the short-horizon set is contained in it). The size is set by the first set and
#                  kept afterwards: an axis only grows when the needed box does not fit
#                  (fewer shapes -> fewer JIT compilations)
# Per-set statistics are written to results/crop_<method>.csv.
HJ_CROP_METHOD = 'zero_level'
HJ_CROP_AXES   = ('x', 'y', '*yaw', 'vel')   # axes to crop (names as in AXES)
HJ_CROP_MARGIN = 2                            # extra cells per side (numerical boundary effects)

# Receding long-horizon window: every LONG_UPDATE seconds the long-horizon problem is
# re-solved on a WINDOW_W x WINDOW_H spatial window placed around the vehicle
# (WINDOW_BACK metres behind it, the rest ahead). The target is a band of depth
# LONG_TARGET_DEPTH on the right edge of the window, or GOAL once it is inside.
# LONG_TARGET_Y = (y_lo, y_hi) restricts the band to a range of y (e.g. one lane);
# None: the whole window height.
# Long-horizon schedule (simulation time): long-horizon set j covers [j*T_U, j*T_U + HJ_HORIZON], is
# computed from j*T_U - T_G on the state at that moment, and is used by the short-horizon
# windows starting in [j*T_U, (j+1)*T_U). Requirements:
#   long-horizon compute time <= T_G - HJ_DELAY   (ready before the first short-horizon set using it is computed)
#   long-horizon compute time <= T_U              (the schedule does not drift)
#   T_U + HJ_PREDICTION <= HJ_HORIZON       (every short-horizon window ends inside its long-horizon set)
#   MAX_VEL * (T_G + T_U + HJ_PREDICTION) <= WINDOW_W - WINDOW_BACK  (worst case: the vehicle does
#                                            not pass the target band before the next long-horizon set is used)
#   (WINDOW_W - WINDOW_BACK) / MAX_VEL + MAX_VEL / (2 MAX_ACCEL) < HJ_HORIZON  (from standstill the
#                                            target band is reachable within the long horizon)
LONG_UPDATE       = 2.6          # s, T_U: long-horizon set j covers [j*T_U, j*T_U + HJ_HORIZON]
LONG_LEAD         = 2.6          # s, T_G: long-horizon set j is computed from j*T_U - T_G (background thread)
# WINDOW_W, WINDOW_H, WINDOW_BACK, LONG_TARGET_DEPTH, MISSION_TIME: see the scenarios below

# ------------------------------------------------------------------
# MPC (controller)
# ------------------------------------------------------------------

MPC_TIMESTEP = 0.1  # s
MPC_N        = 6    # horizon steps  →  total horizon = N * TIMESTEP = 0.6 s
Qhj          = 1.0        # cost weight for the time-to-reach (progress) map

# Safety constraint V_safe(x_k) <= -SAFETY_MARGIN at every MPC stage.
# Soft (slack) with a large penalty: identical to a hard constraint whenever a
# safe solution exists, but the solver does not break on small violations.
# SAFETY_MARGIN (extra margin on the value function, m): see the scenarios below
SAFETY_SLACK_L1 = 1e3     # linear penalty on the slack
SAFETY_SLACK_L2 = 1e2     # quadratic penalty on the slack

# Short-horizon value function used by the safety constraint:
#   'state' : V_l(t, x, y, yaw, vel) at the predicted state (sufficient for safety)
#   'min'   : min over (yaw, vel) of V_l, i.e. it only depends on (t, x, y), like the
#             TTR map. Only a NECESSARY condition: the constraint is satisfied if SOME
#             heading/speed is safe at that position, not necessarily the vehicle's own
#             (e.g. too fast to stop before a crossing pedestrian), and it gives no
#             gradient in yaw and vel.
SAFETY_V_MODE   = 'state'

# ------------------------------------------------------------------
# Scenario definitions
#
# Vehicle: the state (x, y) is the centre of the rear axle (kinematic bicycle).
#   VEHICLE_LENGTH = None -> point vehicle (obstacles are not inflated).
#   Otherwise the body is [-REAR_OVERHANG, LENGTH - REAR_OVERHANG] x [-WIDTH/2, WIDTH/2]
#   in the vehicle frame, and the verifier inflates every obstacle (static and moving)
#   by the body, separately for each yaw node of the grid (see obstacles.py).
#
# Map
#   X0, Y0: lower-left corner of the map, XW, YW: its size. The whole map (the
#   "city") is never gridded: only the long-horizon window is.
#   OBSTACLES, GOAL: (x_min, y_min, width, height). OBSTACLES matches the
#   geometry in verifier.build_env() and the animations. OBSTACLES may also hold
#   disks, rectangles minus a disk and the one-way rule of a roundabout (dicts,
#   see obstacles.py).
#
# Dynamic obstacles: list of road users, each crossing the band between_y along y at
#   center_x. width = x-extent, length = y-extent (along its motion).
#   crossings: list of entry times t (direction alternates, + first) or (t, dir)
#   with dir = +1 (towards +y) / -1 (towards -y). One crossing lasts
#   (band + length) / speed. Shared by verifier.py and animation.py (obstacles.py).
#   A road user may instead follow a path (list of (x, y) points of its body centre)
#   at constant speed from t_start; then width = across and length = along its motion.
#
# Grid: GRID_POINTS = number of nodes for (x, y, yaw, vel) of the long-horizon WINDOW.
# ------------------------------------------------------------------

if SCENARIO == 'corridor':

    # Vehicle (SVEA 1:10), point model
    WHEELBASE      = 0.32   # m
    VEHICLE_LENGTH = None
    VEHICLE_WIDTH  = None
    REAR_OVERHANG  = None

    # Verifier (HJ reachability) limits
    MAX_VEL_VERIFIER   = 0.7    # m/s
    MAX_ACCEL_VERIFIER = 0.5    # m/s^2
    MAX_STEER_VERIFIER = 0.6    # rad
    # MPC (controller) limits
    MAX_VEL_MPC        = MAX_VEL_VERIFIER    # m/s, must not exceed the HJ velocity grid
    MAX_ACCEL_MPC      = 0.8    # m/s^2
    MAX_STEER_MPC      = 0.7    # rad

    HJ_HORIZON          = 7.0          # s, (5 - 1.5) / 0.7 + 0.7 / 1.0 = 5.7 s from standstill
    WINDOW_W, WINDOW_H  = 5.0, 4.0     # m
    WINDOW_BACK         = 1.5          # m
    LONG_TARGET_DEPTH   = 0.3          # m
    LONG_TARGET_Y       = None         # band over the whole window height
    MISSION_TIME        = 20.0         # s
    SAFETY_MARGIN       = 0.2
    LONG_REUSE          = False

    X0, Y0 = 0.0, 0.0
    XW, YW = 12.0, 4.0

    # Horizontal corridor with a slalom of blocks
    OBSTACLES = [
        (2.5, 0.0, 0.5, 2.2),   # bottom block
        (5.0, 1.8, 0.5, 2.2),   # top block
        (8.0, 0.0, 0.5, 2.0),   # bottom block
    ]
    GOAL = (11.3, 1.86, 0.40, 0.4)

    DYN_OBSTACLES = [
        dict(name='box', speed=0.25, width=0.4, length=0.5,
             center_x=6.5, between_y=(0.0, 4.0), crossings=[5.0]),
    ]

    GRID_POINTS = (25, 25, 37, 17)
    X_INIT = [0.5, 2.0, 0.0, 0.0]   # left end of the corridor, heading right

elif SCENARIO == 'urban_road':

    # Vehicle: compact passenger car (e.g. VW Golf class)
    WHEELBASE      = 2.70   # m
    VEHICLE_LENGTH = 4.50   # m, bumper to bumper
    VEHICLE_WIDTH  = 1.80   # m, without mirrors
    REAR_OVERHANG  = 0.90   # m, rear bumper to rear axle (front overhang = 0.90 m)

    # Urban driving (30 km/h zone). The verifier assumes less control authority
    # than the MPC uses, as in the corridor scenario.
    MAX_VEL_VERIFIER   = 6.0    # m/s (28.8 km/h)
    MAX_ACCEL_VERIFIER = 4.0    # m/s^2
    MAX_STEER_VERIFIER = 0.5     # rad (~29 deg at the wheels)
    MAX_VEL_MPC        = 6.0    # m/s, must not exceed the HJ velocity grid
    MAX_ACCEL_MPC      = 4.0    # m/s^2 (comfortable braking / acceleration)
    MAX_STEER_MPC      = 0.5    # rad

    # Window: MAX_VEL * (T_G + T_U + HJ_PREDICTION) = 8 * 5 = 40 m <= WINDOW_W - WINDOW_BACK = 42 m.
    # The window covers the whole road width.
    # From standstill: 42 / 8 + 8 / (2 * 2) = 7.25 s to the target band -> horizon 9 s.
    HJ_HORIZON          = 10.0          # s
    WINDOW_W            = 48.0         # m (WINDOW_H = road width, set below)
    WINDOW_BACK         = 6.0          # m
    LONG_TARGET_DEPTH   = 2.0          # m (2 cells in x)
    MISSION_TIME        = 30.0         # s
    SAFETY_MARGIN       = 0.2
    LONG_REUSE          = False

    # Straight two-lane road, 120 m long, lanes of 3.5 m with a shoulder on each side
    # (more room between the blockages and the road edge):
    #   right shoulder y in [0, 1], right lane (direction of travel) [1, 4.5],
    #   left lane [4.5, 8], left shoulder [8, 9].
    LANE_WIDTH = 3.5
    SHOULDER   = 1.0
    X0, Y0 = 0.0, 0.0
    XW, YW = 120.0, 2 * LANE_WIDTH + 2 * SHOULDER
    Y_RIGHT  = Y0 + SHOULDER                 # right edge of the right lane
    Y_CENTRE = Y_RIGHT + LANE_WIDTH          # centre line
    WINDOW_H = YW                            # the window covers the whole road width

    # Curbs: just outside the road, so only their inflation (half the body plus
    # the heading allowance) enters the road. They keep the body on the asphalt.
    ROAD_CURBS = [
        (X0, Y0 - 1.0, XW, 1.0),          # right curb (y < 0)
        (X0, Y0 + YW,  XW, 1.0),          # left curb  (y > YW)
    ]
    # Blockages: the car has to change lane to pass them (slalom, as in the corridor).
    OBSTACLES = ROAD_CURBS + [
        (34.0, Y_RIGHT + 0.3, 6.5, 2.2),                           # double-parked delivery van, right lane
        (62.0, Y_CENTRE + 0.7, 8.0, LANE_WIDTH - 0.7 + SHOULDER),  # road works, left lane + shoulder
        (96.0, Y_RIGHT + 0.3, 4.5, 1.8),                           # broken-down car, right lane
    ]
    # Stop in the right lane past the last crosswalk (rear axle in the box, vel = 0)
    GOAL = (110.0, Y_RIGHT, 5.0, LANE_WIDTH)          # whole right lane
    # Band of the long-horizon target: right lane only (direction of travel). None: whole road
    LONG_TARGET_Y = (Y_RIGHT, Y_CENTRE)

    # Road users crossing the whole road (y in [0, YW]) at different places and times
    ROAD = (Y0, Y0 + YW)
    # Sequence along the road: intersection (car), zebra crossing (pedestrian),
    # intersection (tram), intersection (car). One crossing blocks the road for
    # (YW + length) / speed: car 2.7 s, pedestrian 6.4 s, tram 6.5 s.
    DYN_OBSTACLES = [
        dict(name='crossing car 1', speed=5.0, width=1.8, length=4.5,
             center_x=22.0, between_y=ROAD, crossings=[(1.0, +1)]),    # intersection, right to left
        dict(name='pedestrian',     speed=1.0, width=0.6, length=0.6,
             center_x=50.0, between_y=ROAD, crossings=[(3.0, -1)]),    # zebra crossing, left to right
        dict(name='tram',           speed=6.0, width=2.65, length=30.0,
             center_x=84.0, between_y=ROAD, crossings=[(8.0, +1)]),    # tram line, right to left
        dict(name='crossing car 2', speed=5.0, width=1.8, length=4.5,
             center_x=106.0, between_y=ROAD, crossings=[(15.5, -1)]),  # intersection, left to right
    ]

    # 1.0 m in x, 0.25 m in y (9 m road), 2pi/37 = 9.7 deg in yaw, 0.5 m/s in vel
    GRID_POINTS = (49, 37, 37, 17)
    # Right lane centre, heading along the road, standing still
    X_INIT = [5.0, Y_RIGHT + LANE_WIDTH / 2, 0.0, 0.0]

elif SCENARIO == 'roundabout':

    # Vehicle and limits: as in the urban road scenario
    WHEELBASE      = 2.70   # m
    VEHICLE_LENGTH = 4.50   # m
    VEHICLE_WIDTH  = 1.80   # m
    REAR_OVERHANG  = 0.90   # m
    MAX_VEL_VERIFIER   = 6.0    # m/s
    MAX_ACCEL_VERIFIER = 4.0    # m/s^2
    MAX_STEER_VERIFIER = 0.5    # rad (minimum turning radius 2.70 / tan 0.5 = 4.9 m)
    MAX_VEL_MPC        = 6.0    # m/s
    MAX_ACCEL_MPC      = 4.0    # m/s^2
    MAX_STEER_MPC      = 0.5    # rad

    # Single-lane roundabout (inscribed circle 28 m) with four two-lane legs, right-hand
    # traffic (counter-clockwise). No splitter islands: they would leave the rear axle a
    # corridor of a few grid cells next to them, where the sets propagate badly.
    LANE_WIDTH  = 3.5
    SHOULDER    = 1.0
    LEG_HALF    = LANE_WIDTH + SHOULDER    # half width of a leg
    RB_ISLAND   = 7.0     # m, radius of the central island
    RB_OUTER    = 14.0    # m, outer edge of the ring (ring 7 m wide)
    RB_LANE     = 10.5    # m, radius of the centre of the ring

    # Map: west leg (ego approach), roundabout, east leg (exit). The long-horizon window is
    # the whole map: it never moves and its target is always GOAL (WINDOW_BACK and
    # LONG_TARGET_DEPTH are not used).
    X0, Y0 = 0.0, 0.0
    XW, YW = 60.0, 32.0
    RB_CENTER = (X0 + 34.0, Y0 + YW / 2)
    WINDOW_W, WINDOW_H  = XW, YW
    WINDOW_BACK         = 6.0
    LONG_TARGET_DEPTH   = 2.0
    LONG_TARGET_Y       = None
    # From the start to the goal: 15 m approach + about half the ring + 8 m exit ~ 55 m,
    # about 10 s at full speed, more on the grid (numerical dissipation). The short-horizon
    # sets use the long-horizon set up to T_U + HJ_PREDICTION = 4.6 s after its start, where
    # 4.6 s less remain, and the car may have to wait at the entry -> horizon 18 s (with 16 s,
    # a car stopped before the entry is only just inside the short-horizon sets).
    HJ_HORIZON          = 18.0         # s
    MISSION_TIME        = 20.0         # s
    SAFETY_MARGIN       = 0.2
    # The window never moves, so every long-horizon problem is the same: solved once
    LONG_REUSE          = True

    cx, cy = RB_CENTER
    big = max(XW, YW)              # the roadside blocks reach past the map edges
    OBSTACLES = [
        dict(shape='disk', center=RB_CENTER, radius=RB_ISLAND),          # central island
        # roadside between the legs, outside the ring (NE, NW, SW, SE)
        dict(shape='outside_disk', rect=(cx + LEG_HALF, cy + LEG_HALF, big, big),
             center=RB_CENTER, radius=RB_OUTER),
        dict(shape='outside_disk', rect=(cx - LEG_HALF - big, cy + LEG_HALF, big, big),
             center=RB_CENTER, radius=RB_OUTER),
        dict(shape='outside_disk', rect=(cx - LEG_HALF - big, cy - LEG_HALF - big, big, big),
             center=RB_CENTER, radius=RB_OUTER),
        dict(shape='outside_disk', rect=(cx + LEG_HALF, cy - LEG_HALF - big, big, big),
             center=RB_CENTER, radius=RB_OUTER),
        # one-way ring: no heading more than 100 deg away from counter-clockwise. Entering
        # and leaving from the right lane of a leg needs less than 90 deg.
        dict(shape='one_way_ring', center=RB_CENTER, r_in=RB_ISLAND, r_out=RB_OUTER,
             max_dev=radians(100)),
    ]
    # Stop on the east leg, right lane (eastbound)
    GOAL = (cx + 17.0, cy - LANE_WIDTH, 5.0, LANE_WIDTH)

    # Traffic in the roundabout, all at 5 m/s. Times at which each car is at the west entry
    # (where the ego car joins the ring), and the gap that follows:
    #   car A  in the ring at t = 0, leaves at the south exit     1.6 - 3.2 s   gap 0.4 s (too short)
    #   car B  in the ring at t = 0, leaves at the east exit      3.6 - 5.2 s   gap 3.5 s
    #   car C  enters from the north leg, leaves at the south     8.7 - 10.2 s
    # The ego car has to wait for both A and B and enter in the gap before C, which then
    # drives behind it until the south exit. Car B leaves where the ego car does, so the
    # ego car follows it there. Paths end 20 m down their exit leg, outside the map.
    def ring_car(name, exit_angle, t_start=0.0, **start):
        return dict(name=name, speed=5.0, width=1.8, length=4.5, t_start=t_start,
                    path=roundabout_path(RB_CENTER, RB_LANE, exit_angle=exit_angle,
                                         lane_offset=LANE_WIDTH / 2, r_turn=8.0, straight=20.0,
                                         **start))
    DYN_OBSTACLES = [
        ring_car('car A', exit_angle=-pi / 2, theta0=radians(135)),
        ring_car('car B', exit_angle=0.0,     theta0=radians(80)),
        ring_car('car C', exit_angle=-pi / 2, t_start=1.0, entry_angle=pi / 2, approach=20.0),
    ]

    # 0.6 m in x and y, 10 deg in yaw, 0.5 m/s in vel. An even number of yaw nodes puts
    # nodes at 0, +-90 and 180 deg, the headings along the legs. With 0.8 m cells the
    # long-horizon set propagates too slowly around the ring (numerical dissipation) and
    # does not reach the start within the horizon. 2.6 M cells: a long-horizon set
    # (91 time slices) takes about 1 GB of GPU memory.
    GRID_POINTS = (101, 54, 36, 13)
    # West leg, right lane, heading east towards the roundabout at 5 m/s
    X_INIT = [X0 + 6.0, cy - LANE_WIDTH / 2, 0.0, 5.0]

elif SCENARIO == 'task_spec':

    # Vehicle and limits: as in the roundabout scenario
    WHEELBASE      = 2.70   # m
    VEHICLE_LENGTH = 4.50   # m
    VEHICLE_WIDTH  = 1.80   # m
    REAR_OVERHANG  = 0.90   # m
    MAX_VEL_VERIFIER   = 6.0    # m/s
    MAX_ACCEL_VERIFIER = 4.0    # m/s^2
    MAX_STEER_VERIFIER = 0.5    # rad
    MAX_VEL_MPC        = 6.0    # m/s
    MAX_ACCEL_MPC      = 4.0    # m/s^2
    MAX_STEER_MPC      = 0.5    # rad

    # Everything else comes from the JSON file: map, corridor (safe region), goal, start.
    # The corridor is the union of the lanelets of the set; outside it is unsafe
    # (verifier.build_env). Coordinates are those of the file (CommonRoad - origin).
    TASK_SPEC = os.environ.get('TASK_SPEC', os.path.join(
        os.path.dirname(os.path.abspath(__file__)), 'task_spec', 'set_ESP_Toledo-22_1_T-1.json'))
    _spec = load_task_spec(TASK_SPEC)

    # Map: the bounding box of the corridor plus MAP_MARGIN on every side (the corridor
    # edge is not on the grid edge).
    # Long-horizon window: WINDOW_SIZE = None -> the whole map: it never moves and its target
    # is always GOAL. (W, H) in m -> a window of that size placed around the vehicle
    # (WINDOW_BACK metres behind it along x, centred along y: verifier.place_window).
    # Target (any window): the lanelets of the set in the window with the fewest steps to
    # the goal, only the last LONG_TARGET_LENGTH metres of them inside the window; stopped
    # with 0 steps (verifier._step_target). LONG_TARGET_DEPTH and LONG_TARGET_Y are not used.
    WINDOW_SIZE = (40.0, 40.0)   # m (about 0.8 GB per long-horizon set: fits a 12 GB GPU)
    MAP_MARGIN = 2.0    # m
    GRID_STEP  = 0.6    # m in x and y (0.8 m is too coarse around a ring: see 'roundabout')
    X0, Y0 = -MAP_MARGIN, -MAP_MARGIN
    _nx = ceil((_spec['size'][0] + 2 * MAP_MARGIN) / GRID_STEP) + 1
    _ny = ceil((_spec['size'][1] + 2 * MAP_MARGIN) / GRID_STEP) + 1
    XW, YW = round((_nx - 1) * GRID_STEP, 6), round((_ny - 1) * GRID_STEP, 6)
    if WINDOW_SIZE is not None:
        # window grid with the same step, never larger than the map
        _nx = min(_nx, ceil(WINDOW_SIZE[0] / GRID_STEP) + 1)
        _ny = min(_ny, ceil(WINDOW_SIZE[1] / GRID_STEP) + 1)
    WINDOW_W, WINDOW_H  = round((_nx - 1) * GRID_STEP, 6), round((_ny - 1) * GRID_STEP, 6)
    WINDOW_BACK         = 6.0
    LONG_TARGET_DEPTH   = 2.0
    LONG_TARGET_Y       = None
    LONG_TARGET_LENGTH  = 5.0      # m of lanelet: same target size on every lanelet
    LONG_REUSE          = True

    # Horizon: HORIZON_FACTOR times the time of the shortest drive at full speed (2 as in
    # 'roundabout': 55 m -> 18 s), for the waiting and the numerical dissipation of the grid.
    # With a window the drive is at most its diagonal (the target is inside the window).
    # Memory of one long-horizon set: cells x (HJ_HORIZON / HJ_TIMESTEP + 1) x 4 bytes.
    HORIZON_FACTOR = 2.0
    ROUTE_LENGTH  = route_length(_spec)                       # m
    _drive = min(ROUTE_LENGTH, (WINDOW_W ** 2 + WINDOW_H ** 2) ** 0.5)
    HJ_HORIZON    = ceil(HORIZON_FACTOR * _drive / MAX_VEL_VERIFIER / HJ_TIMESTEP) * HJ_TIMESTEP
    # Mission: the whole route (the horizon above is for one window), HORIZON_FACTOR times
    # the time of the route at full speed, plus 2 s
    MISSION_TIME  = ceil(HORIZON_FACTOR * ROUTE_LENGTH / MAX_VEL_VERIFIER) + 2.0
    SAFETY_MARGIN = 0.2

    OBSTACLES = []
    DYN_OBSTACLES = []
    # GOAL: bounding box of the goal lanelets (logs, animation); the final target is a
    # piece of the goal lanelets, stopped (verifier.build_env)
    _goal = [l for l in _spec['lanelets'] if l['id'] in _spec['goal']['lanelets']]
    _gx = [p[0] for l in _goal for p in l['polygon']]
    _gy = [p[1] for l in _goal for p in l['polygon']]
    GOAL = (min(_gx), min(_gy), max(_gx) - min(_gx), max(_gy) - min(_gy))

    # 10 deg in yaw, 0.5 m/s in vel, as in 'roundabout'
    GRID_POINTS = (_nx, _ny, 36, 13)
    # Start of the file, at 5 m/s
    X_INIT = [*_spec['start']['position'], _spec['start']['heading'], 5.0]

# Axes of the long-horizon WINDOW grid (not of the whole map). x, y bounds are those
# of the initial window: the verifier moves them at every long-horizon update,
# keeping the same shape and resolution (snapped to a lattice anchored at X0, Y0).
# '*' prefix means periodic (pyspect convention);
# consumers triple-concat yaw to extend from [-pi, pi] to [-3pi, 3pi]
points = GRID_POINTS  # number of grid points for each axis (x,y,yaw,vel)
AXES = [
    dict(name='t',    bounds=[0.0, HJ_HORIZON],     step=HJ_TIMESTEP),
    dict(name='x',    bounds=[X0, X0 + WINDOW_W],   points=points[0]),
    dict(name='y',    bounds=[Y0, Y0 + WINDOW_H],   points=points[1]),
    dict(name='*yaw', bounds=[-pi, pi],         points=points[2]),
    dict(name='vel',  bounds=[0.0, MAX_VEL_VERIFIER],    points=points[3]),
]

# ------------------------------------------------------------------
# Registry interface
# ------------------------------------------------------------------

def run(registry):
    """Write all shared configuration into the registry.
    Called by Runtime before any subprocess is started.
    """
    registry['config'] = dict(
        scenario     = SCENARIO,
        # Vehicle
        wheelbase    = WHEELBASE,
        vehicle      = dict(
            wheelbase     = WHEELBASE,
            length        = VEHICLE_LENGTH,
            width         = VEHICLE_WIDTH,
            rear_overhang = REAR_OVERHANG,
        ),
        # Map
        X0           = X0,
        Y0           = Y0,
        XW           = XW,
        YW           = YW,
        mission_time = MISSION_TIME,
        x_init       = list(X_INIT),
        # Verifier
        verifier = dict(
            # Vehicle
            max_steer    = MAX_STEER_VERIFIER,
            max_accel    = MAX_ACCEL_VERIFIER,
            max_vel      = MAX_VEL_VERIFIER,
            # HJ reachability
            timestep  = HJ_TIMESTEP,
            horizon   = HJ_HORIZON,
            t_prediction = HJ_PREDICTION,
            t_delay      = HJ_DELAY,
            short_period = HJ_SHORT_PERIOD,
            crop_method  = HJ_CROP_METHOD,
            crop_axes    = HJ_CROP_AXES,
            crop_margin  = HJ_CROP_MARGIN,
            axes         = AXES,
            # Receding long-horizon window
            long_update         = LONG_UPDATE,
            long_lead           = LONG_LEAD,
            window_size         = (WINDOW_W, WINDOW_H),
            window_back         = WINDOW_BACK,
            long_target_depth   = LONG_TARGET_DEPTH,
            long_target_y       = LONG_TARGET_Y,
            long_target_length  = globals().get('LONG_TARGET_LENGTH'),   # task_spec only
            long_reuse          = LONG_REUSE,
        ),
        # MPC
        controller = dict(
            # Vehicle
            max_vel      = MAX_VEL_MPC,
            max_accel    = MAX_ACCEL_MPC,
            max_steer    = MAX_STEER_MPC,
            # MPC parameters
            timestep = MPC_TIMESTEP,
            n        = MPC_N,
            qhj      = Qhj,
            safety_margin   = SAFETY_MARGIN,
            safety_slack_l1 = SAFETY_SLACK_L1,
            safety_slack_l2 = SAFETY_SLACK_L2,
            safety_v_mode   = SAFETY_V_MODE,
        ),
        # Environment
        obstacles    = OBSTACLES,
        goal         = GOAL,
        task_spec    = TASK_SPEC if SCENARIO == 'task_spec' else None,
        dynamic_obstacles = [dict(d) for d in DYN_OBSTACLES],
    )

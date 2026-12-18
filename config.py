import os
from math import ceil, pi, radians

from verifier.corridor import lanelet_road_user, load_task_spec, route_length


# ------------------------------------------------------------------
# Scenario
#   'corridor'   : original small-scale corridor (SVEA 1:10, point vehicle)
#   'urban_road' : full-size passenger car on a two-lane urban road, with
#                  static blockages and several road users crossing it
#   'task_spec'  : full-size passenger car on a map exported by task_spec (CommonRoad
#                  lanelets): JSON file given by the environment variable TASK_SPEC
#                  (default: task_spec/set_ESP_Toledo-22_1_T-1.json)
# Select it here or with the environment variable SCENARIO=... at launch.
# ------------------------------------------------------------------

SCENARIO = os.environ.get('SCENARIO', 'task_spec')
SCENARIOS = ('corridor', 'urban_road', 'task_spec')
if SCENARIO not in SCENARIOS:
    raise ValueError(f"Unknown SCENARIO '{SCENARIO}' (expected one of {', '.join(SCENARIOS)})")


# ------------------------------------------------------------------
# Parameters: meaning (unit). Each scenario block below defines the ones it uses.
#
# Vehicle (the state (x, y) is the centre of the rear axle)
#   WHEELBASE            distance between the axles (m)
#   VEHICLE_LENGTH       bumper to bumper (m); None: point vehicle, obstacles not inflated
#   VEHICLE_WIDTH        (m)
#   REAR_OVERHANG        rear bumper to rear axle (m)
#   MAX_*_VERIFIER       vel / accel / steer limits assumed by the HJ sets (m/s, m/s^2, rad)
#   MAX_*_MPC            same limits used by the MPC; MAX_VEL_MPC <= MAX_VEL_VERIFIER
#
# HJ sets
#   HJ_TIMESTEP          time step of all sets, short and long (s)
#   GRID_POINTS          grid nodes in (x, y, yaw, vel) of the long-horizon window
#
# Short-horizon sets
#   SHORT_HORIZON        time length of each set (s)
#   SHORT_DELAY          each set is computed this long before it starts (s)
#   SHORT_SET_SPACING    time between the starts of two consecutive sets (s)
#   SHORT_CROP_METHOD    region where the PDE is solved: 'none' whole window,
#                        'reach' box reachable in SHORT_DELAY + SHORT_HORIZON,
#                        'zero_level' bounding box of the long-horizon set
#   SHORT_CROP_AXES      axes that are cropped
#   SHORT_CROP_MARGIN    extra cells on each side of the crop box
#
# Long-horizon sets
#   LONG_HORIZON         time length of each set (s)
#   LONG_DELAY           each set is computed this long before it starts (s)
#   LONG_SET_SPACING     time between the starts of two consecutive sets (s)
#   LONG_WINDOW_W, _H    size of the spatial window the set is solved on (m)
#   LONG_WINDOW_SIZE     task_spec: (W, H) of the window (m); None: whole map, never moves
#                        (the window is centred on the vehicle, shifted inside the map)
#   LONG_WINDOW_AHEAD    task_spec: the window centre is this far ahead of the vehicle,
#                        along its yaw (m); 0: centred on the vehicle
#   LONG_TARGET_DEPTH    target: band this deep on the right edge of the window (m)
#   LONG_TARGET_Y        (y_lo, y_hi) of that band (m); None: whole window height
#   LONG_TARGET_LENGTH   task_spec target: last metres of the lanelets closest to the goal (m)
#   HEADING_LIMIT        task_spec: |yaw - lane direction| < HEADING_LIMIT in the safe region
#                        (rad; None: no constraint)
#   LONG_TARGET_STOP     task_spec: every target is reached stopped, not only the goal
#   LONG_TARGET_HEADING  task_spec: |yaw - direction of the target lanelet| < this in the target
#                        (rad; None: any heading)
#   LONG_REUSE           reuse the previous set when the window has not moved
#   (once GOAL is inside the window, it is the target)
#
# MPC
#   MPC_TIMESTEP         time step (s)
#   MPC_N                number of steps
#   Qhj                  weight of the progress (time-to-reach) cost
#   SAFETY_MARGIN        safety constraint: V_short(x_k) <= -SAFETY_MARGIN at every step
#   SAFETY_SLACK_L1, _L2 linear / quadratic penalty on the slack of that constraint
#
# Mission and map
#   MISSION_TIME         duration of the simulation (s)
#   X0, Y0               lower-left corner of the map (m)
#   XW, YW               size of the map (m)
#   OBSTACLES            static obstacles: list of (x_min, y_min, width, height) (m)
#   GOAL                 (x_min, y_min, width, height) (m): stop with the rear axle inside
#   DYN_OBSTACLES        moving road users (formats: obstacles.py); task_spec: from TRAFFIC,
#                        road users given by lanelets of the map
#   X_INIT               initial state [x (m), y (m), yaw (rad), vel (m/s)]
#
# Timing requirements
#   short compute time <= SHORT_DELAY and <= SHORT_SET_SPACING
#   long compute time  <= LONG_DELAY - SHORT_DELAY and <= LONG_SET_SPACING
#   SHORT_SET_SPACING < SHORT_HORIZON
#   LONG_SET_SPACING + SHORT_HORIZON <= LONG_HORIZON
# ------------------------------------------------------------------

if SCENARIO == 'corridor':

    # Vehicle (SVEA 1:10), point model
    WHEELBASE      = 0.32   # m
    VEHICLE_LENGTH = None
    VEHICLE_WIDTH  = None
    REAR_OVERHANG  = None

    # Limits
    MAX_VEL_VERIFIER   = 0.7    # m/s
    MAX_ACCEL_VERIFIER = 0.5    # m/s^2
    MAX_STEER_VERIFIER = 0.6    # rad
    MAX_VEL_MPC        = MAX_VEL_VERIFIER    # m/s
    MAX_ACCEL_MPC      = 0.8    # m/s^2
    MAX_STEER_MPC      = 0.7    # rad

    HJ_TIMESTEP = 0.2   # s

    # Short-horizon sets
    SHORT_HORIZON     = 2.0     # s
    SHORT_DELAY       = 0.8     # s
    SHORT_SET_SPACING = 0.8     # s
    SHORT_CROP_METHOD = 'none'
    SHORT_CROP_AXES   = ('x', 'y', '*yaw', 'vel')
    SHORT_CROP_MARGIN = 2       # cells

    # Long-horizon sets
    LONG_HORIZON       = 7.0    # s, 2.5 / 0.7 + 0.7 / 1.0 = 4.3 s from standstill (centred window)
    LONG_SET_SPACING   = 2.6    # s
    LONG_DELAY         = 2.6    # s
    LONG_WINDOW_W      = 5.0    # m
    LONG_WINDOW_H      = 4.0    # m
    LONG_TARGET_DEPTH  = 0.3    # m
    LONG_TARGET_Y      = None   # band over the whole window height
    LONG_REUSE         = False

    # MPC
    MPC_TIMESTEP    = 0.1   # s
    MPC_N           = 6     # steps -> 0.6 s
    Qhj             = 1.0
    SAFETY_MARGIN   = 0.2
    SAFETY_SLACK_L1 = 1e3
    SAFETY_SLACK_L2 = 1e2

    MISSION_TIME = 20.0     # s

    # Map: horizontal corridor with a slalom of blocks
    X0, Y0 = 0.0, 0.0
    XW, YW = 12.0, 4.0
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

    # Limits: urban driving (30 km/h zone)
    MAX_VEL_VERIFIER   = 6.0    # m/s (28.8 km/h)
    MAX_ACCEL_VERIFIER = 4.0    # m/s^2
    MAX_STEER_VERIFIER = 0.5    # rad (~29 deg at the wheels)
    MAX_VEL_MPC        = 6.0    # m/s
    MAX_ACCEL_MPC      = 4.0    # m/s^2 (comfortable braking / acceleration)
    MAX_STEER_MPC      = 0.5    # rad

    HJ_TIMESTEP = 0.2   # s

    # Short-horizon sets
    SHORT_HORIZON     = 2.0     # s
    SHORT_DELAY       = 0.8     # s
    SHORT_SET_SPACING = 0.8     # s
    SHORT_CROP_METHOD = 'none'
    SHORT_CROP_AXES   = ('x', 'y', '*yaw', 'vel')
    SHORT_CROP_MARGIN = 2       # cells

    # Long-horizon sets
    # Window centred on the vehicle: LONG_WINDOW_W / 2 = 24 m ahead, less than
    # MAX_VEL * (LONG_DELAY + LONG_SET_SPACING + SHORT_HORIZON) = 8 * 5 = 40 m driven at full
    # speed while one long-horizon set is in use. The window covers the whole road width.
    # From standstill: 24 / 8 + 8 / (2 * 2) = 5 s to the target band.
    LONG_HORIZON       = 10.0   # s
    LONG_SET_SPACING   = 2.6    # s
    LONG_DELAY         = 2.6    # s
    LONG_WINDOW_W      = 48.0   # m (LONG_WINDOW_H = road width, set below)
    LONG_TARGET_DEPTH  = 2.0    # m (2 cells in x)
    LONG_REUSE         = False

    # MPC
    MPC_TIMESTEP    = 0.1   # s
    MPC_N           = 6     # steps -> 0.6 s
    Qhj             = 1.0
    SAFETY_MARGIN   = 0.2
    SAFETY_SLACK_L1 = 1e3
    SAFETY_SLACK_L2 = 1e2

    MISSION_TIME = 30.0     # s

    # Map: straight two-lane road, 120 m long, lanes of 3.5 m with a shoulder on each side
    # (more room between the blockages and the road edge):
    #   right shoulder y in [0, 1], right lane (direction of travel) [1, 4.5],
    #   left lane [4.5, 8], left shoulder [8, 9].
    LANE_WIDTH = 3.5
    SHOULDER   = 1.0
    X0, Y0 = 0.0, 0.0
    XW, YW = 120.0, 2 * LANE_WIDTH + 2 * SHOULDER
    Y_RIGHT  = Y0 + SHOULDER                 # right edge of the right lane
    Y_CENTRE = Y_RIGHT + LANE_WIDTH          # centre line
    LONG_WINDOW_H = YW                       # the window covers the whole road width
    LONG_TARGET_Y = (Y_RIGHT, Y_CENTRE)      # target band: right lane only (direction of travel)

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

elif SCENARIO == 'task_spec':

    # Vehicle and limits: as in the urban road scenario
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

    HJ_TIMESTEP = 0.2   # s

    # Short-horizon sets
    SHORT_HORIZON     = 2.0     # s
    SHORT_DELAY       = 0.8     # s
    SHORT_SET_SPACING = 0.8     # s
    SHORT_CROP_METHOD = 'none'
    SHORT_CROP_AXES   = ('x', 'y', '*yaw', 'vel')
    SHORT_CROP_MARGIN = 2       # cells

    # MPC
    MPC_TIMESTEP    = 0.1   # s
    MPC_N           = 8     # steps -> 0.8 s
    Qhj             = 1.0
    SAFETY_MARGIN   = 0.2
    SAFETY_SLACK_L1 = 1e3
    SAFETY_SLACK_L2 = 1e2

    # Everything else comes from the JSON file: map, corridor (safe region), goal, start.
    # The corridor is the union of the corridor lanelets; outside it is unsafe
    # (verifier.build_env). Coordinates are those of the file (CommonRoad - origin).
    TASK_SPEC = os.environ.get('TASK_SPEC', os.path.join(
        os.path.dirname(os.path.abspath(__file__)), 'task_spec', 'set_ESP_Toledo-22_1_T-1.json'))
    _spec = load_task_spec(TASK_SPEC)

    # Map: the bounding box of the corridor plus MAP_MARGIN on every side (the corridor
    # edge is not on the grid edge).
    # Long-horizon window: LONG_WINDOW_SIZE = None -> the whole map: it never moves and its
    # target is always GOAL. (W, H) in m -> a window of that size placed around the vehicle
    # (centred LONG_WINDOW_AHEAD ahead of it along its yaw, shifted inside the map:
    # verifier.place_window). Behind the vehicle W / 2 - LONG_WINDOW_AHEAD stays in the window.
    LONG_WINDOW_SIZE = (40.0, 40.0)   # m (about 0.8 GB per long-horizon set: fits a 12 GB GPU)
    LONG_WINDOW_AHEAD = 8.0           # m: the target up to W / 2 + 8 m ahead of the vehicle
    MAP_MARGIN = 2.0    # m
    GRID_STEP  = 0.6    # m in x and y (0.8 m is too coarse around a ring: the sets propagate too slowly)
    X0, Y0 = -MAP_MARGIN, -MAP_MARGIN
    _nx = ceil((_spec['size'][0] + 2 * MAP_MARGIN) / GRID_STEP) + 1
    _ny = ceil((_spec['size'][1] + 2 * MAP_MARGIN) / GRID_STEP) + 1
    XW, YW = round((_nx - 1) * GRID_STEP, 6), round((_ny - 1) * GRID_STEP, 6)
    if LONG_WINDOW_SIZE is not None:
        # window grid with the same step, never larger than the map
        _nx = min(_nx, ceil(LONG_WINDOW_SIZE[0] / GRID_STEP) + 1)
        _ny = min(_ny, ceil(LONG_WINDOW_SIZE[1] / GRID_STEP) + 1)
    LONG_WINDOW_W = round((_nx - 1) * GRID_STEP, 6)
    LONG_WINDOW_H = round((_ny - 1) * GRID_STEP, 6)

    # Long-horizon sets
    LONG_HORIZON       = 10.0   # s
    LONG_SET_SPACING   = 2.6    # s
    LONG_DELAY         = 2.6    # s
    LONG_TARGET_LENGTH = 2.0    # m of lanelet: same target size on every lanelet
    HEADING_LIMIT      = pi / 2 # rad: never more than 90 deg from the lane (edge excluded)
    # Intermediate targets as the goal: stopped, aligned with the lane. The long-horizon set
    # then only holds states that can still stop before the end of the window, and the vehicle
    # slows down towards it over the whole long horizon, instead of finding out within a
    # short-horizon window (a jump of V at a switch).
    LONG_TARGET_STOP    = True
    LONG_TARGET_HEADING = radians(25)   # rad, at least 2 yaw cells on each side
    LONG_REUSE         = True

    # Mission: the whole route (the horizon above is for one window), HORIZON_FACTOR times
    # the time of the route at full speed, plus 2 s
    HORIZON_FACTOR = 2.0
    ROUTE_LENGTH   = route_length(_spec)   # m
    MISSION_TIME   = ceil(HORIZON_FACTOR * ROUTE_LENGTH / MAX_VEL_VERIFIER) + 2.0

    OBSTACLES = []
    # Moving road users of each map (scenario id of the file), along lanelets of the map
    # (any lanelet, each one the successor of the previous), at constant speed; timing:
    # t_start (at the start of the first lanelet) or at=(lanelet, time) (at the start of
    # that lanelet). Converted to paths (verifier/corridor.py, lanelet_road_user).
    TRAFFIC = {
        # Route of the vehicle: 61605 (start) -> 61907 (entry) -> 61441 -> 61770 -> 61620
        # -> 61878 (exit lane) -> 61432 -> 61882 (goal). No road user comes from behind on
        # its lanes (they do not react: one faster than the vehicle would run into it).
        'ESP_Toledo-22_1_T-1': [
            # 1. outer lane of the ring, at the entry merge (start of 61441) together with
            #    the vehicle, which has to give way; it stays on the ring
            dict(name='ring car', speed=5.0, length=4.5, width=1.8,
                 lanelets=[61477, 61743, 61416, 61906, 61441, 61770, 61620, 61879, 61486,
                           61893, 61519, 61930],
                 at=(61441, 4.5)),
            # 2. inner lane of the ring, side by side with the ring car: no gap on the
            #    inner lane either
            dict(name='inner ring car', speed=5.0, length=4.5, width=1.8,
                 lanelets=[61476, 61741, 61415, 61905, 61440, 61769, 61619, 61877, 61485,
                           61892, 61518, 61927],
                 at=(61440, 4.5)),
            # 3. slow car ahead on the outer lane, through the merge before the vehicle;
            #    it takes the same exit lane, then the other branch (61883, not the goal)
            dict(name='slow exit car', speed=4.0, length=4.5, width=1.8,
                 lanelets=[61743, 61416, 61906, 61441, 61770, 61620, 61878, 61432, 61883,
                           61409],
                 at=(61441, 2.0)),
            # 4. lead car on the same road as the vehicle, well ahead: through the goal
            #    lanelet and past its end (61448) before the vehicle gets there
            dict(name='lead car', speed=5.0, length=4.5, width=1.8,
                 lanelets=[61743, 61416, 61906, 61441, 61770, 61620, 61878, 61432, 61882,
                           61448],
                 at=(61882, 9.0)),
            # 5. oncoming car on the south-west entry (61837, next to the goal lanelet),
            #    past the goal before the vehicle stops there; it enters the ring
            dict(name='oncoming car', speed=4.0, length=4.5, width=1.8,
                 lanelets=[61447, 61837, 61452, 61786, 61519, 61930],
                 at=(61837, 8.5)),
        ],
    }
    DYN_OBSTACLES = [lanelet_road_user(_spec, u) for u in TRAFFIC.get(_spec['scenario'], [])]
    # GOAL: bounding box of the goal lanelets (logs, animation); the final target is a
    # piece of the goal lanelets, stopped (verifier.build_env)
    _goal = [l for l in _spec['lanelets'] if l['id'] in _spec['goal']['lanelets']]
    _gx = [p[0] for l in _goal for p in l['polygon']]
    _gy = [p[1] for l in _goal for p in l['polygon']]
    GOAL = (min(_gx), min(_gy), max(_gx) - min(_gx), max(_gy) - min(_gy))

    # 10 deg in yaw, 0.5 m/s in vel
    GRID_POINTS = (_nx, _ny, 36, 13)
    # Start of the file, at 5 m/s
    X_INIT = [*_spec['start']['position'], _spec['start']['heading'], 5.0]

# Axes of the long-horizon window grid (not of the whole map). x, y bounds are those
# of the initial window: the verifier moves them at every long-horizon update,
# keeping the same shape and resolution (snapped to a lattice anchored at X0, Y0).
# '*' prefix means periodic (pyspect convention);
# consumers triple-concat yaw to extend from [-pi, pi] to [-3pi, 3pi]
AXES = [
    dict(name='t',    bounds=[0.0, LONG_HORIZON],          step=HJ_TIMESTEP),
    dict(name='x',    bounds=[X0, X0 + LONG_WINDOW_W],     points=GRID_POINTS[0]),
    dict(name='y',    bounds=[Y0, Y0 + LONG_WINDOW_H],     points=GRID_POINTS[1]),
    dict(name='*yaw', bounds=[-pi, pi],                    points=GRID_POINTS[2]),
    dict(name='vel',  bounds=[0.0, MAX_VEL_VERIFIER],      points=GRID_POINTS[3]),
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
            timestep     = HJ_TIMESTEP,
            axes         = AXES,
            # Short-horizon sets
            short_horizon     = SHORT_HORIZON,
            short_delay       = SHORT_DELAY,
            short_set_spacing = SHORT_SET_SPACING,
            short_crop_method = SHORT_CROP_METHOD,
            short_crop_axes   = SHORT_CROP_AXES,
            short_crop_margin = SHORT_CROP_MARGIN,
            # Long-horizon sets
            long_horizon       = LONG_HORIZON,
            long_set_spacing   = LONG_SET_SPACING,
            long_delay         = LONG_DELAY,
            long_window_size   = (LONG_WINDOW_W, LONG_WINDOW_H),
            long_window_ahead  = globals().get('LONG_WINDOW_AHEAD', 0.0),
            long_reuse         = LONG_REUSE,
            # target: band on the window edge ('corridor', 'urban_road') or piece of
            # lanelet ('task_spec'); the parameters of the other kind are not defined
            long_target_depth  = globals().get('LONG_TARGET_DEPTH'),
            long_target_y      = globals().get('LONG_TARGET_Y'),
            long_target_length = globals().get('LONG_TARGET_LENGTH'),
            heading_limit      = globals().get('HEADING_LIMIT'),
            long_target_stop    = globals().get('LONG_TARGET_STOP', False),
            long_target_heading = globals().get('LONG_TARGET_HEADING'),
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
        ),
        # Environment
        obstacles    = OBSTACLES,
        goal         = GOAL,
        task_spec    = globals().get('TASK_SPEC'),   # task_spec only
        dynamic_obstacles = [dict(d) for d in DYN_OBSTACLES],
    )

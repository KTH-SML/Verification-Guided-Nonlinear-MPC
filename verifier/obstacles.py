import numpy as np


# ------------------------------------------------------------------
# Dynamic (moving) obstacles
# ------------------------------------------------------------------

def crossing_events(dyn_obs):
    """
    Yield every crossing of one moving obstacle across its band between_y.

    `dyn_obs['crossings']` lists the crossings. Each entry is either
        t_enter          : direction alternates (+speed on even index, -speed on odd)
        (t_enter, dir)   : dir = +1 (towards +y) or -1 (towards -y)
    The obstacle enters the band at the crossing time t_enter (its front edge on
    the near side of the band), travels through it at constant speed and
    leaves it completely at t_exit (its back edge past the far side). Outside
    [t_enter, t_exit] it lies entirely outside the band.

    Both edges are straight lines in (y, t), in simulation time:
        y_lo(t) = y_lo0 + v * (t - t_enter)
        y_hi(t) = y_hi0 + v * (t - t_enter)

    Shared by Verifier.build_moving_object_short (implicit sets) and the
    animation (rectangles) so both use the exact same obstacle model.

    Yields
    ------
    (i, v, y_lo0, y_hi0, t_enter, t_exit) : (int, float, float, float, float, float)

    Road users that follow a path (see follows_path) have no crossings: nothing is yielded.
    """
    if follows_path(dyn_obs):
        return
    y_bot, y_top = dyn_obs['between_y']
    length = dyn_obs['length']
    speed = dyn_obs['speed']
    t_cross = (y_top - y_bot + length) / speed
    for i, entry in enumerate(dyn_obs['crossings']):
        if isinstance(entry, (tuple, list)):
            t_enter, direction = entry
        else:
            t_enter, direction = entry, (+1 if i % 2 == 0 else -1)
        if direction > 0:
            # upward: front (upper) edge enters at the bottom of the band
            v, y_hi0 = +speed, y_bot
        else:
            # downward: front (lower) edge enters at the top of the band
            v, y_hi0 = -speed, y_top + length
        yield i, v, y_hi0 - length, y_hi0, t_enter, t_enter + t_cross


def obstacle_rects(t, dyn_obs):
    """
    Rectangles (x_min, y_min, width, height) occupied by one moving obstacle
    at simulation time t, clipped to its band between_y (crossing road users only:
    see obstacle_polygons for every kind).
    """
    if follows_path(dyn_obs):
        return []
    y_bot, y_top = dyn_obs['between_y']
    rects = []
    for i, v, y_lo0, y_hi0, t_enter, t_exit in crossing_events(dyn_obs):
        if not t_enter <= t <= t_exit:
            continue
        y_lo = max(y_lo0 + v * (t - t_enter), y_bot)
        y_hi = min(y_hi0 + v * (t - t_enter), y_top)
        if y_hi <= y_lo:
            continue
        ox = dyn_obs['center_x'] - dyn_obs['width'] / 2
        rects.append((ox, y_lo, dyn_obs['width'], y_hi - y_lo))
    return rects


def obstacle_polygons(t, dyn_obs):
    """Polygons (arrays (n, 2)) occupied by one moving obstacle at simulation time t
    (any kind of road user), for drawing."""
    if not follows_path(dyn_obs):
        return [np.array([(ox, oy), (ox + ow, oy), (ox + ow, oy + oh), (ox, oy + oh)])
                for ox, oy, ow, oh in obstacle_rects(t, dyn_obs)]
    pose = path_pose(dyn_obs, t)
    if pose is None:
        return []
    x, y, yaw = pose
    l, w = dyn_obs['length'] / 2, dyn_obs['width'] / 2
    body = np.array([[-l, -w], [l, -w], [l, w], [-l, w]])
    c, s = np.cos(yaw), np.sin(yaw)
    return [body @ np.array([[c, s], [-s, c]]) + np.array([x, y])]


# ------------------------------------------------------------------
# Road users that follow a path (e.g. a car driving around a roundabout)
#   path    : list of (x, y) points of the centre of the body, closely spaced
#   speed   : m/s, constant along the path
#   t_start : simulation time at which the body centre is at path[0]
# Outside [t_start, t_start + path length / speed] the road user is not on the map.
# Its body (length x width rectangle, aligned with the path) is covered by N_COVER
# disks for the reachability problem (see path_disks).
# ------------------------------------------------------------------

N_COVER = 3


def follows_path(dyn_obs):
    return 'path' in dyn_obs


def _path_arrays(dyn_obs):
    """Arc length, x, y and unwrapped heading of the path points."""
    p = np.asarray(dyn_obs['path'], float)
    d = np.diff(p, axis=0)
    s = np.r_[0.0, np.cumsum(np.hypot(d[:, 0], d[:, 1]))]
    yaw = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
    yaw = np.r_[yaw, yaw[-1]]
    return s, p[:, 0], p[:, 1], yaw


def path_interval(dyn_obs):
    """(t_in, t_out): simulation times at which the road user is on its path."""
    s = _path_arrays(dyn_obs)[0]
    t0 = dyn_obs.get('t_start', 0.0)
    return t0, t0 + s[-1] / dyn_obs['speed']


def path_pose(dyn_obs, t):
    """(x, y, yaw) of the body centre at simulation time t, or None when it is not on its path."""
    s, x, y, yaw = _path_arrays(dyn_obs)
    st = dyn_obs['speed'] * (t - dyn_obs.get('t_start', 0.0))
    if not 0.0 <= st <= s[-1]:
        return None
    return float(np.interp(st, s, x)), float(np.interp(st, s, y)), float(np.interp(st, s, yaw))


def path_disks(dyn_obs, t):
    """
    Disks covering the body at simulation time t: centres (N_COVER, 2) along its axis
    and their common radius, or None when it is not on its path. The body is split into
    N_COVER equal pieces along its length; each disk is circumscribed to one piece.
    """
    pose = path_pose(dyn_obs, t)
    if pose is None:
        return None
    x, y, yaw = pose
    l, w = dyn_obs['length'], dyn_obs['width']
    offsets = (np.arange(N_COVER) - (N_COVER - 1) / 2) * l / N_COVER
    centres = np.column_stack([x + offsets * np.cos(yaw), y + offsets * np.sin(yaw)])
    return centres, float(np.hypot(l / (2 * N_COVER), w / 2))


def roundabout_path(center, r_lane, exit_angle, lane_offset, r_turn, straight,
                    theta0=None, entry_angle=None, approach=20.0, ds=0.1):
    """
    Path of a car driving counter-clockwise around a roundabout (right-hand traffic)
    and leaving it on the leg in direction `exit_angle` (from the centre, rad).

    The car starts either in the ring, on the circle of radius r_lane at angle theta0,
    or `approach` metres before the roundabout on the leg in direction entry_angle, in
    its incoming lane (offset by lane_offset to the right of the leg axis), and joins the
    circle with a right turn on an arc of radius r_turn tangent to the lane and to the
    circle. It follows the circle, leaves it with a right turn of radius r_turn onto the
    outgoing lane of the exit leg and drives `straight` metres along it.
    Returns a list of (x, y) points spaced by about ds.
    """
    if (theta0 is None) == (entry_angle is None):
        raise ValueError("give either theta0 (start in the ring) or entry_angle (start on a leg)")
    cx, cy = center
    a, R, rho = lane_offset, r_lane, r_turn
    # Right turn between a lane and the circle, built for the leg towards -y (south):
    # turn centre at distance R + rho from the centre and rho from the lane x = -a (exit)
    # or x = +a (entry, mirrored)
    tcx = a + rho
    tcy = -np.sqrt((R + rho) ** 2 - (a + rho) ** 2)

    def to_world(p, leg_angle):
        rot = leg_angle + np.pi / 2
        c, s = np.cos(rot), np.sin(rot)
        return p @ np.array([[c, s], [-s, c]]) + np.array([cx, cy])

    pts = []
    if entry_angle is not None:
        # northbound on x = +a, then clockwise around (tcx, tcy) onto the circle
        line = np.arange(-approach, 0.0, ds)
        seg = [np.column_stack([np.full_like(line, a), tcy + line])]
        turn = np.arange(np.pi, np.arctan2(-tcy, -tcx), -ds / rho)
        seg.append(np.column_stack([tcx + rho * np.cos(turn), tcy + rho * np.sin(turn)]))
        pts.append(to_world(np.vstack(seg), entry_angle))
        theta0 = np.arctan2(tcy, tcx) + entry_angle + np.pi / 2

    # counter-clockwise on the circle, from theta0 to the tangent point of the exit turn
    th_exit = np.arctan2(tcy, -tcx) + exit_angle + np.pi / 2
    th_exit = theta0 + (th_exit - theta0) % (2 * np.pi)
    ring = np.arange(theta0, th_exit, ds / R)
    pts.append(np.column_stack([cx + R * np.cos(ring), cy + R * np.sin(ring)]))

    # clockwise around (-tcx, tcy) from the tangent point to heading -y, then southbound on x = -a
    turn = np.arange(np.arctan2(-tcy, tcx), 0.0, -ds / rho)
    seg = [np.column_stack([-tcx + rho * np.cos(turn), tcy + rho * np.sin(turn)])]
    line = np.arange(0.0, straight + ds / 2, ds)
    seg.append(np.column_stack([np.full_like(line, -a), tcy - line]))
    pts.append(to_world(np.vstack(seg), exit_angle))
    return [tuple(map(float, q)) for q in np.vstack(pts)]


# ------------------------------------------------------------------
# Static obstacles
#   (x_min, y_min, width, height)                   rectangle (axis-aligned)
#   dict(shape='disk', center=(cx, cy), radius=r)   disk (e.g. roundabout central island)
#   dict(shape='outside_disk', rect=(x, y, w, h), center=(cx, cy), radius=r)
#       part of the rectangle outside the disk (e.g. the roadside between two
#       legs of a roundabout)
#   dict(shape='one_way_ring', center=(cx, cy), r_in=.., r_out=.., max_dev=..)
#       traffic rule, not a physical obstacle: in the ring r_in <= r <= r_out the
#       heading may differ by at most max_dev (rad) from the counter-clockwise tangent
# ------------------------------------------------------------------

def is_rect(obs):
    return not isinstance(obs, dict)


def static_polygon(obs, n=64):
    """Outline (array (k, 2)) of a static obstacle for drawing, or None (traffic rule)."""
    if is_rect(obs):
        ox, oy, ow, oh = obs
        return np.array([(ox, oy), (ox + ow, oy), (ox + ow, oy + oh), (ox, oy + oh)])
    shape = obs['shape']
    cx, cy = obs.get('center', (0.0, 0.0))
    r = obs.get('radius')
    if shape == 'disk':
        a = np.linspace(0, 2 * np.pi, n, endpoint=False)
        return np.column_stack([cx + r * np.cos(a), cy + r * np.sin(a)])
    if shape == 'outside_disk':
        # rectangle outline, points inside the disk moved radially onto the circle
        # (exact when the disk cuts one corner of the rectangle off)
        ox, oy, ow, oh = obs['rect']
        corners = [(ox, oy), (ox + ow, oy), (ox + ow, oy + oh), (ox, oy + oh), (ox, oy)]
        p = np.vstack([np.linspace(corners[i], corners[i + 1], 4 * n, endpoint=False) for i in range(4)])
        d = p - (cx, cy)
        rho = np.hypot(d[:, 0], d[:, 1])
        inside = rho < r
        p[inside] = (cx, cy) + d[inside] * (r / np.maximum(rho[inside], 1e-9))[:, None]
        return p
    return None


def _body_sdf(vehicle, qx, qy):
    """Signed distance from the point (qx, qy), in the vehicle frame (rear-axle centre at
    the origin), to the body rectangle (negative inside). Point vehicle: distance to the origin."""
    corners = footprint_corners(vehicle)
    if corners is None:
        return np.hypot(qx, qy)
    x_r, x_f, w = corners[0, 0], corners[1, 0], corners[2, 1]
    dx = np.abs(qx - (x_r + x_f) / 2) - (x_f - x_r) / 2
    dy = np.abs(qy) - w
    outside = np.hypot(np.maximum(dx, 0.0), np.maximum(dy, 0.0))
    return outside + np.minimum(np.maximum(dx, dy), 0.0)


def _rotation_slack(vehicle, half):
    """Largest displacement of a body point when the heading changes by at most `half`
    (a yaw grid node stands for headings yaw +- half)."""
    corners = footprint_corners(vehicle)
    if corners is None:
        return 0.0
    return float(np.hypot(corners[:, 0], corners[:, 1]).max()) * half


def disk_value(vehicle, x, y, yaw, half, cx, cy, r):
    """
    Implicit function (<= 0 inside) of the configuration-space disk: rear-axle states
    (x, y, yaw) for which the body, at some heading in [yaw - half, yaw + half], meets the
    disk of centre (cx, cy) and radius r. x, y, yaw broadcast together.
    """
    # disk centre in the vehicle frame
    dx, dy = cx - x, cy - y
    c, s = np.cos(yaw), np.sin(yaw)
    qx, qy = c * dx + s * dy, -s * dx + c * dy
    return _body_sdf(vehicle, qx, qy) - r - _rotation_slack(vehicle, half)


def _body_outline(vehicle, spacing):
    """Points along the body outline (vehicle frame), at most `spacing` apart, shape (k, 2)."""
    corners = footprint_corners(vehicle)
    pts = []
    for a, b in zip(corners, np.roll(corners, -1, axis=0)):
        n = max(1, int(np.ceil(np.hypot(*(b - a)) / spacing)))
        pts.append(a + (b - a) * (np.arange(n) / n)[:, None])
    return np.vstack(pts)


def rect_outside_disk_value(vehicle, x, y, yaw, half, rect, cx, cy, r, spacing=0.5):
    """
    Implicit function (<= 0 inside) of the rear-axle states (x, y, yaw) for which the body,
    at some heading in [yaw - half, yaw + half], meets the region rect minus disk.

    The body outline is sampled every `spacing` metres. The region reaches past the body
    (it is not contained in it), so the body meets it only if its outline does, i.e. if
    some sample is within spacing / 2 of the region: each sample is tested against the
    region grown by spacing / 2 plus the distance the sample moves over the yaw node
    (conservative). The rectangle is grown in the max norm, which contains the Euclidean
    growth.
    """
    ox, oy, ow, oh = rect
    if footprint_corners(vehicle) is None:
        samples = np.zeros((1, 2))
    else:
        samples = _body_outline(vehicle, spacing)
    c, s = np.cos(yaw), np.sin(yaw)
    value = np.inf
    for xb, yb in samples:
        buf = (spacing / 2 if len(samples) > 1 else 0.0) + np.hypot(xb, yb) * half
        px, py = x + c * xb - s * yb, y + s * xb + c * yb
        in_rect = np.maximum(np.maximum(ox - px, px - ox - ow), np.maximum(oy - py, py - oy - oh)) - buf
        out_disk = (r - buf) - np.hypot(px - cx, py - cy)
        value = np.minimum(value, np.maximum(in_rect, out_disk))
    return value


# ------------------------------------------------------------------
# Vehicle footprint
# The state (x, y) of the bicycle model is the centre of the rear axle. The body is
# the rectangle [-rear_overhang, length - rear_overhang] x [-width/2, width/2] in the
# vehicle frame. The verifier treats the vehicle as a point, so every obstacle O is
# replaced by its configuration-space version O (+) (-F(yaw)), F(yaw) being the body
# rotated by yaw. For each yaw grid node the bounding box of F over the yaw interval
# covered by that node is used (conservative, exact at yaw = 0 for a straight road).
# ------------------------------------------------------------------

def footprint_corners(vehicle):
    """Body corners in the vehicle frame (rear-axle centre at the origin), shape (4, 2),
    or None for a point vehicle."""
    if not vehicle or vehicle.get('length') is None:
        return None
    x_r = -vehicle['rear_overhang']
    x_f = vehicle['length'] - vehicle['rear_overhang']
    w = vehicle['width'] / 2
    return np.array([[x_r, -w], [x_f, -w], [x_f, +w], [x_r, +w]])


def _contains_angle(c, a, b):
    """True where some c + 2*pi*k lies in [a, b] (elementwise)."""
    two_pi = 2 * np.pi
    return np.floor((b - c) / two_pi) >= np.ceil((a - c) / two_pi)


def _cos_range(r, phase, a, b):
    """(min, max) of r * cos(yaw + phase) over yaw in [a, b] (elementwise, exact)."""
    va, vb = r * np.cos(a + phase), r * np.cos(b + phase)
    lo, hi = np.minimum(va, vb), np.maximum(va, vb)
    hi = np.where(_contains_angle(-phase, a, b), r, hi)
    lo = np.where(_contains_angle(np.pi - phase, a, b), -r, lo)
    return lo, hi


def footprint_extents(vehicle, yaw_lo, yaw_hi):
    """
    Axis-aligned bounding box of the body (relative to the rear-axle centre, world
    frame) over all headings in [yaw_lo, yaw_hi] (arrays of the same shape).

    Returns fx_min, fx_max, fy_min, fy_max (arrays). A point vehicle gives zeros.
    """
    yaw_lo, yaw_hi = np.asarray(yaw_lo, float), np.asarray(yaw_hi, float)
    corners = footprint_corners(vehicle)
    if corners is None:
        z = np.zeros_like(yaw_lo)
        return z, z, z, z
    fx_min = fy_min = np.full_like(yaw_lo, np.inf)
    fx_max = fy_max = np.full_like(yaw_lo, -np.inf)
    for xb, yb in corners:
        r, phase = np.hypot(xb, yb), np.arctan2(yb, xb)
        # x = r cos(yaw + phase), y = r sin(yaw + phase) = r cos(yaw + phase - pi/2)
        x_lo, x_hi = _cos_range(r, phase, yaw_lo, yaw_hi)
        y_lo, y_hi = _cos_range(r, phase - np.pi / 2, yaw_lo, yaw_hi)
        fx_min, fx_max = np.minimum(fx_min, x_lo), np.maximum(fx_max, x_hi)
        fy_min, fy_max = np.minimum(fy_min, y_lo), np.maximum(fy_max, y_hi)
    return fx_min, fx_max, fy_min, fy_max


def footprint_polygon(x, y, yaw, vehicle):
    """Body corners in the world frame for the pose (x, y, yaw), shape (4, 2), or None."""
    corners = footprint_corners(vehicle)
    if corners is None:
        return None
    c, s = np.cos(yaw), np.sin(yaw)
    rot = np.array([[c, -s], [s, c]])
    return corners @ rot.T + np.array([x, y])


def inflate_rect(rect, vehicle, yaw=0.0):
    """Configuration-space version of rect = (x_min, y_min, width, height) for the
    rear-axle centre at heading `yaw` (only for drawing)."""
    fx_min, fx_max, fy_min, fy_max = (float(v) for v in footprint_extents(vehicle, yaw, yaw))
    ox, oy, ow, oh = rect
    return (ox - fx_max, oy - fy_max, ow + fx_max - fx_min, oh + fy_max - fy_min)

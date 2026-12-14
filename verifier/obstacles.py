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
# Road users that follow a path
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


# ------------------------------------------------------------------
# Static obstacles: axis-aligned rectangles (x_min, y_min, width, height)
# ------------------------------------------------------------------

def static_polygon(obs):
    """Outline (array (4, 2)) of a static obstacle, for drawing."""
    ox, oy, ow, oh = obs
    return np.array([(ox, oy), (ox + ow, oy), (ox + ow, oy + oh), (ox, oy + oh)])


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

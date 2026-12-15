"""
Task specification written by task_spec (task_spec/build_task_spec.py), on the verifier side:
numpy and matplotlib only, no CommonRoad.

    load_task_spec(path)                     the JSON file, with the corridor rings as arrays
    corridor_value(x, y, exterior, holes)    signed distance to the corridor (m): < 0 inside
    heading_value(x, y, yaw, lanelets, limit)   heading constraint (rad): < 0 if yaw is within
                                             +-limit of the driving direction of a lanelet
    lanelet_path(data, ids)                  path of a moving road user along a lanelet sequence
    lanelet_road_user(data, user)            moving road user given by lanelets -> path format

corridor_value takes broadcastable x, y (e.g. impl.axis_vec('x'), impl.axis_vec('y'), shapes
(1, nx, 1, 1, 1) and (1, 1, ny, 1, 1)) and returns their broadcast shape, like the static
obstacle values of the verifier, so it can be wrapped in an ImplicitSet.

    python3 corridor.py        check: corridor on a 0.6 m grid, figure in results/task_spec/
"""
import json
from pathlib import Path

import numpy as np
from matplotlib.path import Path as MplPath

TASK_SPEC = Path(__file__).parent.parent / 'task_spec' / 'set_ESP_Toledo-22_1_T-1.json'


def load_task_spec(path=TASK_SPEC):
    """The exported set; corridor exterior and holes as (n, 2) arrays (frame of the file)."""
    data = json.loads(Path(path).read_text())
    data['corridor']['exterior'] = np.asarray(data['corridor']['exterior'], dtype=float)
    data['corridor']['holes'] = [np.asarray(h, dtype=float) for h in data['corridor']['holes']]
    return data


def _closed(ring):
    return ring if np.array_equal(ring[0], ring[-1]) else np.vstack([ring, ring[:1]])


def corridor_value(x, y, exterior, holes=(), chunk=4096):
    """
    Signed distance (m) from the points (x, y) to the boundary of the corridor (polygon
    `exterior` minus the polygons `holes`): negative inside, positive outside.

    Inside: in the exterior and in no hole (matplotlib point-in-polygon).
    Distance: to the nearest segment of the exterior and of the holes.
    """
    X, Y = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
    points = np.column_stack([X.ravel(), Y.ravel()])

    rings = [_closed(exterior)] + [_closed(h) for h in holes]
    a = np.vstack([r[:-1] for r in rings])          # segment starts (S, 2)
    ab = np.vstack([r[1:] - r[:-1] for r in rings])  # segment vectors (S, 2)
    ab2 = np.maximum((ab ** 2).sum(1), 1e-12)

    dist = np.empty(len(points))
    for i in range(0, len(points), chunk):          # chunks: (chunk, S) arrays stay small
        ap = points[i:i + chunk, None, :] - a        # (c, S, 2)
        t = np.clip((ap * ab).sum(2) / ab2, 0.0, 1.0)
        dist[i:i + chunk] = np.sqrt(((ap - t[..., None] * ab) ** 2).sum(2)).min(1)

    inside = MplPath(exterior).contains_points(points)
    for h in holes:
        inside &= ~MplPath(h).contains_points(points)
    return np.where(inside, -dist, dist).reshape(X.shape)


def goal_polygons(data):
    """Polygons (n, 2) of the goal lanelets."""
    by_id = {l['id']: l for l in data['lanelets']}
    return [np.asarray(by_id[i]['polygon'], dtype=float) for i in data['goal']['lanelets']]


def polygons_value(x, y, polygons):
    """Signed distance to the union of `polygons` (approximation: min of the single values,
    exact outside, inside it is the distance to the nearest edge of one polygon)."""
    return np.min([corridor_value(x, y, p) for p in polygons], axis=0)


def route_length(data):
    """
    Shortest drive (m) from the start lanelets to the goal lanelets along the centre lines:
    moving to a successor costs the length of the lanelet left behind, a lane change costs
    nothing. Used to choose the time horizon.
    """
    import heapq
    by_id = {l['id']: l for l in data['lanelets']}
    length = {i: float(np.sum(np.linalg.norm(np.diff(np.asarray(l['center']), axis=0), axis=1)))
              for i, l in by_id.items()}
    goal = set(data['goal']['lanelets'])
    queue = [(0.0, i) for i in data['start']['lanelets'] if i in by_id]
    done = set()
    while queue:
        d, i = heapq.heappop(queue)
        if i in done:
            continue
        done.add(i)
        if i in goal:
            return d + length[i]
        lanelet = by_id[i]
        for j in lanelet['successors']:
            heapq.heappush(queue, (d + length[i], j))
        for j in (lanelet['left'], lanelet['right']):
            if j is not None:
                heapq.heappush(queue, (d, j))
    raise ValueError('the goal cannot be reached from the start in the exported set')


def time_to_goal(data, max_vel):
    """
    Shortest time (s) from the start of every lanelet of the file to the end of a goal lanelet,
    driving each lanelet at v = min(max_vel, its speed limit) (max_vel without a limit):

        t(l) = length(l) / v(l)
        T(goal) = t(goal)
        T(l)    = min( t(l) + T(successor),  T(same-direction neighbour) )

    Dijkstra backward from the goal: moving to a successor costs the time of the lanelet left
    behind, a lane change costs nothing (as in route_length). Returns {lanelet id: T}.
    """
    import heapq
    by_id = {l['id']: l for l in data['lanelets']}
    t = {}
    for i, l in by_id.items():
        length = float(np.sum(np.linalg.norm(np.diff(np.asarray(l['center']), axis=0), axis=1)))
        limit = l.get('speed_limit')
        t[i] = length / (max_vel if limit is None else min(max_vel, limit))
    # reverse edges: w -> (u, cost) for every edge u -> w
    back = {i: [] for i in by_id}
    for u, l in by_id.items():
        for w in l['successors']:
            back[w].append((u, t[u]))
        for w in (l['left'], l['right']):
            if w is not None:
                back[w].append((u, 0.0))
    queue = [(t[g], g) for g in data['goal']['lanelets'] if g in by_id]
    T = {}
    while queue:
        d, w = heapq.heappop(queue)
        if w in T:
            continue
        T[w] = d
        for u, cost in back[w]:
            if u not in T:
                heapq.heappush(queue, (d + cost, u))
    return T


def lanelet_path(data, ids):
    """
    Path of a moving road user (verifier/obstacles.py) driving along the lanelets `ids` of
    the map (data['map_lanelets'], any lanelet, not only the corridor ones), each one the
    successor of the previous: their centre lines joined, (n, 2) array in the frame of the
    file. Lane changes are not supported (a jump between two centre lines).
    """
    by_id = {l['id']: l for l in data['map_lanelets']}
    missing = [i for i in ids if i not in by_id]
    if missing:
        raise ValueError(f'lanelets {missing} are not in the map of {data["scenario"]}')
    for a, b in zip(ids, ids[1:]):
        if b not in by_id[a]['successors']:
            raise ValueError(f'lanelet {b} is not a successor of {a} '
                             f'(successors: {by_id[a]["successors"]})')
    parts = [np.asarray(by_id[i]['center'], dtype=float) for i in ids]
    # consecutive centre lines share their end point: keep it once
    path = np.vstack([parts[0]] + [p[1:] if np.allclose(p[0], q[-1]) else p
                                   for q, p in zip(parts, parts[1:])])
    return path


def lanelet_road_user(data, user):
    """
    Moving road user given by lanelets, in the path format of verifier/obstacles.py:

        dict(name=..., lanelets=[id, ...], speed=m/s, length=m, width=m,
             t_start=s)            centre of its body at the start of the first lanelet at t_start
          or at=(lanelet id, s)    ... at the start of that lanelet (one of `lanelets`) at that time

    Returns a copy with `path` (lanelet_path, as a list) and `t_start` (may be negative: on
    its path already at t = 0), without `lanelets` and `at`.
    """
    path = lanelet_path(data, user['lanelets'])
    out = {k: v for k, v in user.items() if k not in ('lanelets', 'at')}
    out['path'] = path.tolist()
    if 'at' in user:
        lanelet, t_at = user['at']
        if lanelet not in user['lanelets']:
            raise ValueError(f"{user.get('name')}: at lanelet {lanelet} is not in its lanelets")
        before = user['lanelets'][:user['lanelets'].index(lanelet)]
        s = (float(np.sum(np.linalg.norm(np.diff(lanelet_path(data, before), axis=0), axis=1)))
             if before else 0.0)
        out['t_start'] = t_at - s / user['speed']
    out.setdefault('t_start', 0.0)
    return out


def centre_arclength(x, y, centre, chunk=4096):
    """
    Position of the points (x, y) along the centre line `centre` (n, 2): arc length (m) of
    their projection on the nearest segment. Broadcastable x, y as in corridor_value.
    """
    X, Y = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
    points = np.column_stack([X.ravel(), Y.ravel()])
    a, ab = centre[:-1], np.diff(centre, axis=0)
    ab2 = np.maximum((ab ** 2).sum(1), 1e-12)
    start = np.concatenate([[0.0], np.cumsum(np.sqrt(ab2))])[:-1]
    s = np.empty(len(points))
    for i in range(0, len(points), chunk):
        ap = points[i:i + chunk, None, :] - a                       # (c, S, 2)
        t = np.clip((ap * ab).sum(2) / ab2, 0.0, 1.0)
        nearest = np.sqrt(((ap - t[..., None] * ab) ** 2).sum(2)).argmin(1)
        rows = np.arange(len(nearest))
        s[i:i + chunk] = start[nearest] + t[rows, nearest] * np.sqrt(ab2[nearest])
    return s.reshape(X.shape)


def lanelet_piece_value(x, y, polygon, centre, s_from, s_to):
    """Signed value (< 0 inside) of the part of a lanelet between the arc lengths s_from and
    s_to (m) of its centre line: inside the polygon and between the two cross sections."""
    s = centre_arclength(x, y, centre)
    return np.maximum(corridor_value(x, y, polygon), np.maximum(s_from - s, s - s_to))


def lane_direction(x, y, centre, chunk=4096):
    """Direction (rad) of the centre line `centre` (n, 2) at its segment nearest to the points
    (x, y). Broadcastable x, y as in corridor_value."""
    X, Y = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
    points = np.column_stack([X.ravel(), Y.ravel()])
    a, ab = centre[:-1], np.diff(centre, axis=0)
    ab2 = np.maximum((ab ** 2).sum(1), 1e-12)
    direction = np.arctan2(ab[:, 1], ab[:, 0])
    psi = np.empty(len(points))
    for i in range(0, len(points), chunk):
        ap = points[i:i + chunk, None, :] - a                       # (c, S, 2)
        t = np.clip((ap * ab).sum(2) / ab2, 0.0, 1.0)
        psi[i:i + chunk] = direction[np.sqrt(((ap - t[..., None] * ab) ** 2).sum(2)).argmin(1)]
    return psi.reshape(X.shape)


def heading_value(x, y, yaw, lanelets, limit, edge=1e-6):
    """
    Heading constraint (rad): < 0 where yaw is strictly within +-limit of the driving direction
    of a lanelet containing (x, y) (one is enough where lanelets overlap, e.g. an entry merging
    into a roundabout):

        angle_l(x, y, yaw) = |wrap(yaw - psi_l(x, y))| - limit     psi_l: lane_direction of l
        heading_value      = min over the lanelets l containing (x, y) of angle_l

    Outside every lanelet: angle_l of the nearest lanelet (the corridor set excludes those
    points anyway). The edge |yaw - psi_l| = limit is excluded (`edge`). Combined with the
    corridor (intersection: max) it gives the zero level of min_l max(inside_l, angle_l)
    without the zeros of inside_l on the boundaries between adjacent lanelets.

    lanelets: dicts with 'polygon' and 'centre' (n, 2). x, y, yaw broadcastable (e.g.
    impl.axis_vec('x'), ('y'), ('yaw')); returns their broadcast shape.
    """
    x, y, yaw = (np.asarray(v, dtype=float) for v in (x, y, yaw))
    best = nearest = None
    for l in lanelets:
        inside = corridor_value(x, y, l['polygon'])                  # (x, y) shape
        delta = (yaw - lane_direction(x, y, l['centre']) + np.pi) % (2 * np.pi) - np.pi
        angle = np.abs(delta) - limit + edge
        if best is None:
            best = np.where(inside <= 0, angle, np.inf)
            nearest, nearest_angle = inside, angle
        else:
            best = np.minimum(best, np.where(inside <= 0, angle, np.inf))
            closer = inside < nearest
            nearest_angle = np.where(closer, angle, nearest_angle)
            nearest = np.minimum(nearest, inside)
    return np.where(np.isinf(best), nearest_angle, best)


def _check(step=0.6,out=Path('results/task_spec/corridor_check.png')):
    """Corridor on a grid with the shapes of the verifier axes; zero level over the lanelets."""
    import matplotlib.pyplot as plt

    data = load_task_spec()
    width, height = data['size']
    x = np.arange(0.0, width + step, step).reshape(1, -1, 1, 1, 1)    # like impl.axis_vec('x')
    y = np.arange(0.0, height + step, step).reshape(1, 1, -1, 1, 1)   # like impl.axis_vec('y')
    c = data['corridor']
    value = corridor_value(x, y, c['exterior'], c['holes'])
    print(f"{data['scenario']}: {len(data['lanelets'])} lanelets, size {data['size']} m")
    print(f'grid x {x.shape}, y {y.shape} -> value {value.shape}')
    print(f'inside {np.sum(value < 0)} of {value.size} nodes ({100 * np.mean(value < 0):.1f} %), '
          f'value in [{value.min():.2f}, {value.max():.2f}] m')

    v = value[0, :, :, 0, 0]
    fig, ax = plt.subplots(figsize=(8, 7))
    m = ax.pcolormesh(x.ravel(), y.ravel(), v.T, cmap='RdBu', vmin=-10, vmax=10,
                      shading='nearest')
    fig.colorbar(m, ax=ax, shrink=0.7, label='corridor value (m): < 0 inside')
    for lanelet in data['lanelets']:
        ax.fill(*np.array(lanelet['polygon']).T, fc='none', ec='0.3', lw=0.4)
    ax.contour(x.ravel(), y.ravel(), v.T, levels=[0.0], colors='black', linewidths=1.5)
    ax.plot(*data['start']['position'], 'o', color='#ee6c4d')
    ax.set_aspect('equal')
    ax.set_title(f"{data['scenario']}: corridor value on a {step} m grid "
                 '(black: zero level, grey: lanelets)', fontsize=9)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120, bbox_inches='tight')
    print(f'figure -> {out}')


if __name__ == '__main__':
    _check()

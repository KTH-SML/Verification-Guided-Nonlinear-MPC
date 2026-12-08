"""
Export the lanelet set to a JSON file for the verifier (readable with the standard library
and numpy only: no CommonRoad, no shapely).

Frame: the CommonRoad coordinates are shifted by `origin` (lower-left corner of the corridor,
rounded down to the metre), so the corridor lies in [0, width] x [0, height]:

    exported = CommonRoad - origin

Content:
    scenario            CommonRoad scenario id
    origin              [x, y] subtracted from the CommonRoad coordinates (m)
    size                [width, height] of the corridor bounding box (m)
    start               lanelets, position [x, y] (m), heading (rad)
    goal                lanelets
    corridor            union of the lanelets of the set: exterior [[x, y], ...] and holes
                        [[[x, y], ...], ...] (e.g. the central island of a roundabout)
    lanelets            one entry per lanelet of the set:
        id, steps       lanelet id, steps to the goal
        polygon         boundary [[x, y], ...]
        center          centre line [[x, y], ...], in the driving direction
        successors      successors that are in the set
        left, right     same-direction neighbour in the set (null if none)
"""
import json
import math

from shapely.ops import unary_union

DECIMALS = 3   # mm


def _points(vertices, origin):
    return [[round(float(x) - origin[0], DECIMALS), round(float(y) - origin[1], DECIMALS)]
            for x, y in vertices]


def corridor_polygon(net, lanelet_ids):
    """Union of the lanelet polygons; one polygon (possibly with holes) expected."""
    union = unary_union([net.find_lanelet_by_id(i).polygon.shapely_object for i in lanelet_ids])
    if union.geom_type != 'Polygon':
        raise ValueError(f'the corridor is a {union.geom_type}, not a single polygon')
    return union


def export_set(path, scenario_id, net, start_ids, position, heading, goal_ids, steps):
    """Write the set (steps: {lanelet id: steps to the goal}) to `path` as JSON."""
    ids = sorted(steps)
    corridor = corridor_polygon(net, ids)
    x_min, y_min, x_max, y_max = corridor.bounds
    origin = [math.floor(x_min), math.floor(y_min)]

    def neighbour(lanelet, side):
        adj = getattr(lanelet, f'adj_{side}')
        same = getattr(lanelet, f'adj_{side}_same_direction')
        return adj if adj in steps and same else None

    lanelets = []
    for i in ids:
        lanelet = net.find_lanelet_by_id(i)
        lanelets.append(dict(
            id=i,
            steps=steps[i],
            polygon=_points(lanelet.polygon.vertices, origin),
            center=_points(lanelet.center_vertices, origin),
            successors=[s for s in lanelet.successor if s in steps],
            left=neighbour(lanelet, 'left'),
            right=neighbour(lanelet, 'right'),
        ))

    data = dict(
        scenario=scenario_id,
        origin=origin,
        size=[round(x_max - origin[0], DECIMALS), round(y_max - origin[1], DECIMALS)],
        start=dict(lanelets=list(start_ids),
                   position=_points([position], origin)[0],
                   heading=round(float(heading), 6)),
        goal=dict(lanelets=list(goal_ids)),
        corridor=dict(exterior=_points(corridor.exterior.coords, origin),
                      holes=[_points(h.coords, origin) for h in corridor.interiors]),
        lanelets=lanelets,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))
    return data

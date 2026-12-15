"""
Task specification for the verifier from a CommonRoad map: the corridor lanelets from the
start lanelet to the goal lanelets (see lanelet_graph.py), written to a JSON file.

    pip install -r task_spec/requirements.txt
    python -m task_spec.build_task_spec --scenario MAP.xml --start ID --goal ID [ID ...] \
        --out TASK.json [--plot FIGURE.png | --no-plot]

Without arguments: the ESP_Toledo-22_1_T-1 two-lane roundabout, from the north-west entry
(lanelet 61605) to the south-west exit (61882), written to task_spec/set_ESP_Toledo-22_1_T-1.json
(the default map of SCENARIO=task_spec).

The vehicle starts in the middle of the start lanelet, heading along the lane. The figure
shows the corridor lanelets coloured by their steps to the goal.

JSON file (readable with the standard library and numpy only: no CommonRoad, no shapely).
Frame: the CommonRoad coordinates are shifted by `origin` (lower-left corner of the corridor,
rounded down to the metre), so the corridor lies in [0, width] x [0, height]:

    exported = CommonRoad - origin

Content:
    scenario            CommonRoad scenario id
    origin              [x, y] subtracted from the CommonRoad coordinates (m)
    size                [width, height] of the corridor bounding box (m)
    start               lanelets, position [x, y] (m), heading (rad)
    goal                lanelets
    corridor            union of the corridor lanelets: exterior [[x, y], ...] and holes
                        [[[x, y], ...], ...] (e.g. the central island of a roundabout)
    lanelets            one entry per corridor lanelet:
        id, steps       lanelet id, steps to the goal
        polygon         boundary [[x, y], ...]
        center          centre line [[x, y], ...], in the driving direction
        successors      successors that are corridor lanelets
        left, right     same-direction neighbour that is a corridor lanelet (null if none)
"""
import argparse
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from shapely.ops import unary_union

from commonroad.common.file_reader import CommonRoadFileReader

from task_spec.lanelet_graph import corridor_lanelets, draw_corridor, lanelet_graph, steps_to_goal

SCENARIO = Path(__file__).parent / 'scenarios' / 'ESP_Toledo-22_1_T-1.xml'
START_LANELET = 61605                          # north-west entry
GOAL_LANELETS = [61882]                        # south-west exit (a quarter lap)
OUT = Path('task_spec/set_ESP_Toledo-22_1_T-1.json')
PLOT = Path('results/task_spec/corridor_lanelets.png')
PLOT_MARGIN = 10.0                             # m around the corridor in the figure
DECIMALS = 3                                   # mm in the JSON file


# ------------------------------------------------------------------
# Export
# ------------------------------------------------------------------

def _points(vertices, origin):
    return [[round(float(x) - origin[0], DECIMALS), round(float(y) - origin[1], DECIMALS)]
            for x, y in vertices]


def corridor_polygon(net, lanelet_ids):
    """Union of the lanelet polygons; one polygon (possibly with holes) expected."""
    union = unary_union([net.find_lanelet_by_id(i).polygon.shapely_object for i in lanelet_ids])
    if union.geom_type != 'Polygon':
        raise ValueError(f'the corridor is a {union.geom_type}, not a single polygon')
    return union


def write_task_spec(path, scenario_id, net, start_ids, position, heading, goal_ids, steps):
    """Write the task specification (steps: {corridor lanelet id: steps to the goal}) to
    `path` as JSON (format: module docstring). Returns the written data."""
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


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0].strip(),
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--scenario', type=Path, default=SCENARIO, help='CommonRoad map (XML)')
    p.add_argument('--start', type=int, default=START_LANELET,
                   help='start lanelet: the vehicle starts in the middle of it')
    p.add_argument('--goal', type=int, nargs='+', default=GOAL_LANELETS, help='goal lanelets')
    p.add_argument('--out', type=Path, default=OUT, help='JSON file for the verifier')
    p.add_argument('--plot', type=Path, default=PLOT, help='figure of the corridor lanelets')
    p.add_argument('--no-plot', action='store_true', help='do not draw the figure')
    return p.parse_args()


def main():
    args = parse_args()

    # ==== Map, start, goal ====
    scenario, _ = CommonRoadFileReader(str(args.scenario)).open()
    net = scenario.lanelet_network
    centre = net.find_lanelet_by_id(args.start).center_vertices
    i = len(centre) // 2
    position = centre[i]
    dx, dy = centre[i + 1] - centre[i]
    heading = np.arctan2(dy, dx)
    # every lanelet that contains the start position (overlapping lanelets: more than one)
    start = net.find_lanelet_by_position([position])[0]
    print(f'{scenario.scenario_id}: {len(net.lanelets)} lanelets')
    print(f'start: position {position.round(1)}, lanelets {start}')
    print(f'goal lanelets: {args.goal}')

    # ==== Corridor lanelets and steps to the goal ====
    graph = lanelet_graph(net)
    corridor = corridor_lanelets(graph, start, args.goal)
    print(f'corridor lanelets ({len(corridor)}): {corridor}')
    steps = steps_to_goal(graph, args.goal, corridor)
    print('steps to the goal:')
    for lid, n in sorted(steps.items(), key=lambda kv: kv[1]):
        print(f'  {n:2d}  {lid}')
    print(f'not in the corridor ({len(net.lanelets) - len(corridor)} lanelets): '
          f'{sorted({l.lanelet_id for l in net.lanelets} - set(corridor))}')

    # ==== JSON ====
    data = write_task_spec(args.out, str(scenario.scenario_id), net, start, position, heading,
                           args.goal, steps)
    print(f'task specification -> {args.out} (origin {data["origin"]}, size {data["size"]} m, '
          f'{len(data["lanelets"])} lanelets, corridor with {len(data["corridor"]["holes"])} holes)')

    # ==== Figure ====
    if not args.no_plot:
        # limits: corridor bounding box plus PLOT_MARGIN (CommonRoad frame)
        x0, y0 = data['origin']
        w, h = data['size']
        limits = [x0 - PLOT_MARGIN, x0 + w + PLOT_MARGIN, y0 - PLOT_MARGIN, y0 + h + PLOT_MARGIN]
        fig, ax = plt.subplots(figsize=(9, 9))
        draw_corridor(ax, net, corridor, args.goal, position, heading, limits,
                      f'{scenario.scenario_id}: corridor lanelets from lanelet {args.start} '
                      f'to {args.goal} (id / steps to the goal)', steps=steps)
        args.plot.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.plot, dpi=130, bbox_inches='tight')
        print(f'figure -> {args.plot}')


if __name__ == '__main__':
    main()

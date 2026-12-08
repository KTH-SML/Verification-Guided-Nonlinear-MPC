"""
Example: all lanelets from which the goal can be reached, starting from the vehicle position.

    pip install -r task_spec/requirements.txt
    python -m task_spec.example_reachable

Same scenario as example_roundabout.py (ESP_Toledo-22_1_T-1, a two-lane roundabout); the
vehicle is in the middle of START_LANELET, heading along the lane. See reachable.py.
The set is exported for the verifier to EXPORT (see export.py).
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from commonroad.common.file_reader import CommonRoadFileReader

from task_spec.export import export_set
from task_spec.reachable import draw, lanelet_graph, reachable_set, steps_to_goal

SCENARIO = Path(__file__).parent / 'scenarios' / 'ESP_Toledo-22_1_T-1.xml'
START_LANELET = 61605                          # north-west entry
GOAL_LANELETS = [61882]                        # south-west exit (a quarter lap)
PLOT_LIMITS = [-1015, -890, -600, -465]        # x_min, x_max, y_min, y_max (m)
OUT = Path('results/task_spec/example_reachable.png')
EXPORT = Path('task_spec/set_ESP_Toledo-22_1_T-1.json')   # for the verifier


def main():
    scenario, _ = CommonRoadFileReader(str(SCENARIO)).open()
    net = scenario.lanelet_network
    centre = net.find_lanelet_by_id(START_LANELET).center_vertices
    i = len(centre) // 2
    position = centre[i]
    dx, dy = centre[i + 1] - centre[i]
    heading = np.arctan2(dy, dx)
    start = net.find_lanelet_by_position([position])[0]
    print(f'{scenario.scenario_id}: {len(net.lanelets)} lanelets')
    print(f'start: position {position.round(1)}, lanelets {start}')
    print(f'goal lanelets: {GOAL_LANELETS}')

    graph = lanelet_graph(net)
    reachable = reachable_set(graph, start, GOAL_LANELETS)
    print(f'set ({len(reachable)} lanelets): {reachable}')
    steps = steps_to_goal(graph, GOAL_LANELETS, reachable)
    print('steps to the goal:')
    for lid, n in sorted(steps.items(), key=lambda kv: kv[1]):
        print(f'  {n:2d}  {lid}')
    print(f'not in the set ({len(net.lanelets) - len(reachable)} lanelets): '
          f'{sorted({l.lanelet_id for l in net.lanelets} - set(reachable))}')

    fig, ax = plt.subplots(figsize=(9, 9))
    draw(ax, net, reachable, GOAL_LANELETS, position, heading, PLOT_LIMITS,
         f'{scenario.scenario_id}: lanelets leading from lanelet {START_LANELET} '
         f'to {GOAL_LANELETS} (id / steps to the goal)', steps=steps)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=130, bbox_inches='tight')
    print(f'figure -> {OUT}')

    data = export_set(EXPORT, str(scenario.scenario_id), net, start, position, heading,
                      GOAL_LANELETS, steps)
    print(f'set -> {EXPORT} (origin {data["origin"]}, size {data["size"]} m, '
          f'{len(data["lanelets"])} lanelets, corridor with {len(data["corridor"]["holes"])} hole)')


if __name__ == '__main__':
    main()

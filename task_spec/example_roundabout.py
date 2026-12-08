"""
Example: routes through a real two-lane roundabout with the CommonRoad tools only.

    pip install -r task_spec/requirements.txt
    python -m task_spec.example_roundabout

Scenario: ESP_Toledo-22_1_T-1 (CommonRoad scenario database, converted from OpenStreetMap),
a two-lane roundabout. Its planning problem has a start state and a goal that is only a time;
both are changed here: the start is moved to the middle of lanelet START_LANELET (heading
along the lane, original speed), and the goal is the lanelets GOAL_LANELETS.

1. commonroad-io           : read the scenario and its planning problem, set start and goal.
2. commonroad-route-planner: plan the routes from the start lanelet to the goal lanelets.
3. commonroad-io (MPRenderer): draw all lanelets (grey) and the route lanelets (green);
   the lanelet ids and the start (orange dot and heading arrow) are added with matplotlib.
"""
import copy
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from commonroad.common.file_reader import CommonRoadFileReader
from commonroad.planning.goal import GoalRegion
from commonroad.planning.planning_problem import PlanningProblem
from commonroad.scenario.lanelet import LaneletNetwork
from commonroad.visualization.mp_renderer import MPRenderer
from commonroad_route_planner.route_planner import RoutePlanner

SCENARIO = Path(__file__).parent / 'scenarios' / 'ESP_Toledo-22_1_T-1.xml'
START_LANELET = 61918                          # south entry
GOAL_LANELETS = [61882]
PLOT_LIMITS = [-1015, -890, -600, -465]        # x_min, x_max, y_min, y_max (m)
OUT = Path('results/task_spec/example_roundabout.png')


def main():
    # 1. scenario, planning problem, start, goal
    scenario, problems = CommonRoadFileReader(str(SCENARIO)).open()
    original = next(iter(problems.planning_problem_dict.values()))
    start = copy.deepcopy(original.initial_state)
    centre = scenario.lanelet_network.find_lanelet_by_id(START_LANELET).center_vertices
    i = len(centre) // 2
    start.position = centre[i]
    dx, dy = centre[i + 1] - centre[i]
    start.orientation = np.arctan2(dy, dx)
    goal = GoalRegion(original.goal.state_list, lanelets_of_goal_position={0: GOAL_LANELETS})
    problem = PlanningProblem(original.planning_problem_id, start, goal)
    print(f'{scenario.scenario_id}: {len(scenario.lanelet_network.lanelets)} lanelets')
    print(f'start: lanelet {START_LANELET}, position {problem.initial_state.position.round(1)}, '
          f'heading {problem.initial_state.orientation:.2f} rad')
    print(f'goal lanelets: {GOAL_LANELETS}')

    # 2. routes
    routes = RoutePlanner(scenario.lanelet_network, problem).plan_routes()
    for r in routes:
        print(f'route: {r.lanelet_ids}')

    # 3. figure: all lanelets (grey, with their ids), route lanelets on top (green, one
    #    colour for all routes), start
    renderer = MPRenderer(plot_limits=PLOT_LIMITS, figsize=(9, 9))
    params = renderer.draw_params.lanelet_network.lanelet
    params.fill_lanelet = True
    params.facecolor = '#d9d9d9'
    params.zorder = 20
    scenario.lanelet_network.draw(renderer)
    on_route = sorted({lid for r in routes for lid in r.lanelet_ids})
    route_net = LaneletNetwork.create_from_lanelet_list(
        [scenario.lanelet_network.find_lanelet_by_id(lid) for lid in on_route])
    params.facecolor = '#469d89'
    params.zorder = 30
    route_net.draw(renderer)
    renderer.render()
    # lanelet ids, small, at the middle of each centre line (CommonRoad's label boxes are
    # too large for this map and hide the routes)
    for lanelet in scenario.lanelet_network.lanelets:
        c = lanelet.center_vertices[len(lanelet.center_vertices) // 2]
        plt.text(*c, str(lanelet.lanelet_id), fontsize=6, ha='center', va='center',
                 zorder=90, clip_on=True,
                 color='white' if lanelet.lanelet_id in on_route else 'black')
    # start on top of everything (the lanelet labels would cover a CommonRoad shape)
    p, h = problem.initial_state.position, problem.initial_state.orientation
    plt.plot(*p, 'o', color='#ee6c4d', ms=9, zorder=100)
    plt.annotate('', xy=p + 6 * np.array([np.cos(h), np.sin(h)]), xytext=p, zorder=100,
                 arrowprops=dict(arrowstyle='->', color='#ee6c4d', lw=2.5))
    plt.title(f'{scenario.scenario_id}: routes to lanelets {GOAL_LANELETS}')
    OUT.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUT, dpi=130, bbox_inches='tight')
    print(f'figure -> {OUT}')


if __name__ == '__main__':
    main()

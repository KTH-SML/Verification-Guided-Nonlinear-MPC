"""
Lanelet graph of a CommonRoad map, and the corridor lanelets of a task: the lanelets the
vehicle can drive on from the start lanelets to the goal lanelets.

A lanelet is a corridor lanelet if some drive start -> lanelet -> goal exists, with any number
of laps around a roundabout:

    corridor lanelets = downstream(start) ∩ upstream(goal)

    downstream(ids)   the lanelets ids and every lanelet that can be driven to from them
    upstream(ids)     the lanelets ids and every lanelet from which one of them can be driven to

The graph is the one the CommonRoad Route Planner searches: successor edges and lane changes
to every same-direction neighbour (line markings are ignored, i.e. no walls).
"""
import logging

import matplotlib.pyplot as plt
import matplotlib as mpl
import networkx as nx
import numpy as np
from matplotlib.patches import Polygon

from commonroad.scenario.lanelet import LaneletNetwork
from commonroad.visualization.mp_renderer import MPRenderer
from commonroad_route_planner.planners.networkx import NetworkxRoutePlanner

GREY, GREEN, BLUE, ORANGE = '#d9d9d9', '#469d89', '#3d5a80', '#ee6c4d'
# one-hue ramp for the steps to the goal: light = close, dark = far
STEPS_RAMP = ['#84b9f3', '#519ced', '#257de0', '#1b64be', '#0f4a96', '#0e3d7e']


def lanelet_graph(net):
    """Lanelet graph of the Route Planner (not exposed publicly: _digraph)."""
    return NetworkxRoutePlanner(net, logging.getLogger(__name__))._digraph


def downstream(graph, ids):
    """The lanelets ids and every lanelet that can be driven to from them."""
    return set(ids).union(*(nx.descendants(graph, i) for i in ids))


def upstream(graph, ids):
    """The lanelets ids and every lanelet from which one of them can be driven to."""
    return set(ids).union(*(nx.ancestors(graph, i) for i in ids))


def corridor_lanelets(graph, start_ids, goal_ids):
    """Lanelets on some drive from the start lanelets to the goal lanelets (sorted ids)."""
    return sorted(downstream(graph, start_ids) & upstream(graph, goal_ids))


def steps_to_goal(graph, goal_ids, lanelets):
    """Smallest number of steps from each lanelet to the goal: goal 0, the lanelets one edge
    before it 1, and so on (breadth-first search backward from the goal; a successor and a
    lane change are one step each). Only the given lanelets are kept."""
    steps = nx.multi_source_dijkstra_path_length(graph.reverse(copy=False), set(goal_ids),
                                                 weight=lambda u, v, d: 1)
    return {lid: steps[lid] for lid in lanelets}


def draw_corridor(ax, net, corridor, goal_ids, position, heading, limits, title='', steps=None):
    """All lanelets (grey), the corridor lanelets (green), the goal (blue), ids, start (orange).
    steps (optional): {lanelet id: steps to the goal}; then the corridor is coloured by the
    steps (light = close to the goal, dark = far), with a colour bar, and the steps are
    written under the ids."""
    renderer = MPRenderer(ax=ax, plot_limits=limits)
    params = renderer.draw_params.lanelet_network.lanelet
    params.fill_lanelet = True
    layers = [([l.lanelet_id for l in net.lanelets], GREY, 20)]
    if steps is None:
        layers += [(corridor, GREEN, 30), (goal_ids, BLUE, 40)]
    for ids, colour, z in layers:
        params.facecolor = colour
        params.zorder = z
        LaneletNetwork.create_from_lanelet_list(
            [net.find_lanelet_by_id(lid) for lid in ids]).draw(renderer)
    renderer.render()
    dark = set()
    if steps is not None:
        n = max(steps.values())
        cmap = mpl.colors.LinearSegmentedColormap.from_list('steps', STEPS_RAMP, N=n + 1)
        norm = mpl.colors.BoundaryNorm(np.arange(-0.5, n + 1.5), cmap.N)
        for lid, k in steps.items():
            ax.add_patch(Polygon(net.find_lanelet_by_id(lid).polygon.vertices,
                                 facecolor=cmap(norm(k)), edgecolor='white', lw=0.4,
                                 zorder=30))
            if k > n / 2:
                dark.add(lid)
        bar = ax.figure.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax,
                                 shrink=0.6, ticks=range(0, n + 1, 2))
        bar.set_label('steps to the goal')
    x0, x1, y0, y1 = limits
    for lanelet in net.lanelets:
        c = lanelet.center_vertices[len(lanelet.center_vertices) // 2]
        if x0 <= c[0] <= x1 and y0 <= c[1] <= y1:
            label = str(lanelet.lanelet_id)
            if steps is not None and lanelet.lanelet_id in steps:
                label += f'\n{steps[lanelet.lanelet_id]}'
            ax.text(*c, label, fontsize=5, ha='center', va='center',
                    zorder=90, clip_on=True,
                    color=('black' if lanelet.lanelet_id not in corridor
                           else 'white' if steps is None or lanelet.lanelet_id in dark
                           else 'black'))
    size = 0.04 * max(x1 - x0, y1 - y0)
    ax.plot(*position, 'o', color=ORANGE, ms=7, zorder=100)
    ax.annotate('', xy=position + size * np.array([np.cos(heading), np.sin(heading)]),
                xytext=position, zorder=100,
                arrowprops=dict(arrowstyle='->', color=ORANGE, lw=2))
    ax.set_title(title, fontsize=8)

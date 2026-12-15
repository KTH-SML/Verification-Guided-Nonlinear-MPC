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
# one-hue ramp for the time to the goal: light = close, dark = far
TIME_RAMP = ['#84b9f3', '#519ced', '#257de0', '#1b64be', '#0f4a96', '#0e3d7e']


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


def lanelet_length(lanelet):
    """Length of the centre line (m)."""
    return float(np.linalg.norm(np.diff(lanelet.center_vertices, axis=0), axis=1).sum())


def speed_limit(net, lanelet):
    """Speed limit of the lanelet (m/s): the smallest MAX_SPEED traffic sign that refers to it
    (any country), None if it has none."""
    limits = [float(e.additional_values[0])
              for ts in (net.find_traffic_sign_by_id(i) for i in lanelet.traffic_signs)
              for e in ts.traffic_sign_elements
              if e.traffic_sign_element_id.name == 'MAX_SPEED' and e.additional_values]
    return min(limits) if limits else None


def compass(lanelet, at_end):
    """Direction of travel at the start (at_end False) or end of the lanelet: N, NE, E, ..."""
    c = lanelet.center_vertices
    dx, dy = (c[-1] - c[-2]) if at_end else (c[1] - c[0])
    k = int(round(np.degrees(np.arctan2(dy, dx)) / 45.0)) % 8
    return ['E', 'NE', 'N', 'NW', 'W', 'SW', 'S', 'SE'][k]


def entries_exits(net):
    """Lanelets without predecessors (entries of the map) and without successors (exits)."""
    entries = [l for l in net.lanelets if not l.predecessor]
    exits = [l for l in net.lanelets if not l.successor]
    return entries, exits


def draw_map(ax, net, title=''):
    """Every lanelet of the map with its id and driving direction (arrow at the end of the
    centre line): entries (no predecessor) blue, exits (no successor) orange, the others
    grey. Made to choose the start and goal lanelets of a task."""
    entries, exits = entries_exits(net)
    entry_ids = {l.lanelet_id for l in entries}
    exit_ids = {l.lanelet_id for l in exits}
    for lanelet in net.lanelets:
        lid = lanelet.lanelet_id
        colour = BLUE if lid in entry_ids else ORANGE if lid in exit_ids else GREY
        ax.add_patch(Polygon(lanelet.polygon.vertices, facecolor=colour, edgecolor='0.35',
                             lw=0.4, alpha=0.85 if colour != GREY else 1.0, zorder=20))
    for lanelet in net.lanelets:
        c = lanelet.center_vertices
        ax.plot(*c.T, color='0.5', lw=0.4, ls=':', zorder=25)
        ax.annotate('', xy=c[-1], xytext=c[-2] + 0.3 * (c[-1] - c[-2]), zorder=26,
                    arrowprops=dict(arrowstyle='-|>', color='0.25', lw=0.6, mutation_scale=7))
    for lanelet in net.lanelets:
        lid = lanelet.lanelet_id
        v = lanelet.center_vertices
        i = len(v) // 2
        dx, dy = v[min(i + 1, len(v) - 1)] - v[max(i - 1, 0)]
        angle = (np.degrees(np.arctan2(dy, dx)) + 90) % 180 - 90   # along the lane, readable
        main = lid in entry_ids or lid in exit_ids
        ax.text(*v[i], str(lid), fontsize=6 if main else 4, ha='center', va='center', zorder=90,
                rotation=angle, rotation_mode='anchor',
                fontweight='bold' if main else 'normal', color='white' if main else 'black')
    pts = np.vstack([l.polygon.vertices for l in net.lanelets])
    (x0, y0), (x1, y1) = pts.min(0) - 5, pts.max(0) + 5
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect('equal')
    ax.grid(True, lw=0.3, alpha=0.5)
    ax.legend(handles=[Polygon([[0, 0]], facecolor=BLUE, label='entry (no predecessor)'),
                       Polygon([[0, 0]], facecolor=ORANGE, label='exit (no successor)'),
                       Polygon([[0, 0]], facecolor=GREY, label='other lanelets')],
              loc='upper left', bbox_to_anchor=(1.01, 1.0), fontsize=8, frameon=False)
    ax.set_title(title, fontsize=9)


def draw_corridor(ax, net, corridor, goal_ids, position, heading, limits, title='', times=None):
    """All lanelets (grey), the corridor lanelets (green), the goal (blue), ids, start (orange).
    times (optional): {lanelet id: time to the goal (s)}; then the corridor is coloured by the
    time (light = close to the goal, dark = far), with a colour bar, the goal is outlined in
    black and the times are written under the ids."""
    renderer = MPRenderer(ax=ax, plot_limits=limits)
    params = renderer.draw_params.lanelet_network.lanelet
    params.fill_lanelet = True
    layers = [([l.lanelet_id for l in net.lanelets], GREY, 20)]
    if times is None:
        layers += [(corridor, GREEN, 30), (goal_ids, BLUE, 40)]
    for ids, colour, z in layers:
        params.facecolor = colour
        params.zorder = z
        LaneletNetwork.create_from_lanelet_list(
            [net.find_lanelet_by_id(lid) for lid in ids]).draw(renderer)
    renderer.render()
    dark = set()
    if times is not None:
        cmap = mpl.colors.LinearSegmentedColormap.from_list('time', TIME_RAMP)
        norm = mpl.colors.Normalize(0.0, max(times.values()))
        for lid, t in times.items():
            ax.add_patch(Polygon(net.find_lanelet_by_id(lid).polygon.vertices,
                                 facecolor=cmap(norm(t)), edgecolor='white', lw=0.4,
                                 zorder=30))
            if norm(t) > 0.5:
                dark.add(lid)
        for lid in goal_ids:
            ax.add_patch(Polygon(net.find_lanelet_by_id(lid).polygon.vertices, fill=False,
                                 edgecolor='black', lw=1.2, zorder=31))
        bar = ax.figure.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, shrink=0.6)
        bar.set_label('time to the goal (s)')
    x0, x1, y0, y1 = limits
    for lanelet in net.lanelets:
        c = lanelet.center_vertices[len(lanelet.center_vertices) // 2]
        if x0 <= c[0] <= x1 and y0 <= c[1] <= y1:
            label = str(lanelet.lanelet_id)
            if times is not None and lanelet.lanelet_id in times:
                label += f'\n{times[lanelet.lanelet_id]:.1f} s'
            ax.text(*c, label, fontsize=5, ha='center', va='center',
                    zorder=90, clip_on=True,
                    color=('black' if lanelet.lanelet_id not in corridor
                           else 'white' if times is None or lanelet.lanelet_id in dark
                           else 'black'))
    size = 0.04 * max(x1 - x0, y1 - y0)
    ax.plot(*position, 'o', color=ORANGE, ms=7, zorder=100)
    ax.annotate('', xy=position + size * np.array([np.cos(heading), np.sin(heading)]),
                xytext=position, zorder=100,
                arrowprops=dict(arrowstyle='->', color=ORANGE, lw=2))
    ax.set_title(title, fontsize=8)

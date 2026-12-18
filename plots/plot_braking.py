"""
Braking diagnostics of a run: does V jump at the short-horizon set switches?

Every short-horizon set is evaluated along the real trajectory over its whole window, not
only while it is in use: at a switch, the new set and the old one are compared at the same
state and time. A jump of V from below -SAFETY_MARGIN to above it means that the danger was
beyond the end of the old window (see the discussion on the lookahead H - S).

Panels (shared time axis, vertical lines: set switches):
    1. V of every set along the trajectory (thin), V of the set in use (bold), -margin
    2. max over the MPC prediction of V + margin (> 0: the MPC needs the slack), and the
       lookahead of the set in use (t_end - t)
    3. speed and acceleration
    4. steering angle (from the yaw rate of the trajectory)
    5. distance from the rear axle to the centre of every road user (closest ones)

Reads results/run_data.pkl and the full sets in sets/data_<n>.npy, which the next run
deletes: run it right after the run.

    python3 plots/plot_braking.py [run_data.pkl] [-o figure.png]
"""
import argparse
import os
import pickle
import sys

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from verifier.obstacles import obstacle_polygons   # noqa: E402


def set_grids(cfg, entry, vf_shape):
    """Time and spatial grids (t, x, y, yaw, vel) of a short-horizon set (controller._query_vf)."""
    nt, nx, ny, nyaw, nvel = vf_shape
    dt = cfg['verifier']['timestep']
    (x_lo, x_hi), (y_lo, y_hi) = entry['window']
    vel_hi = [a for a in cfg['verifier']['axes'] if a['name'] == 'vel'][0]['bounds'][1]
    return (entry['interval'][0] + np.arange(nt) * dt,
            np.linspace(x_lo, x_hi, nx), np.linspace(y_lo, y_hi, ny),
            -np.pi + np.arange(nyaw) * 2 * np.pi / nyaw, np.linspace(0.0, vel_hi, nvel))


def interp(vf, grids, pts):
    """Multilinear interpolation of vf (nt, nx, ny, nyaw, nvel) at pts (M, 5) = (t, x, y, yaw, vel);
    yaw periodic, the other axes clipped to the grid (as controller._query_vf)."""
    M = len(pts)
    i0, i1, w = np.zeros((5, M), int), np.zeros((5, M), int), np.zeros((5, M))
    for d, g in enumerate(grids):
        n = len(g)
        if n == 1:
            continue
        step = g[1] - g[0]
        if d == 3:
            u = (pts[:, d] - g[0]) / step
            lo = np.floor(u).astype(int)
            w[d], i0[d], i1[d] = u - lo, lo % n, (lo + 1) % n
        else:
            lo = np.clip(np.floor((pts[:, d] - g[0]) / step).astype(int), 0, n - 2)
            w[d] = np.clip((pts[:, d] - g[lo]) / step, 0.0, 1.0)
            i0[d], i1[d] = lo, lo + 1
    out = np.zeros(M)
    for bits in range(32):
        weight, idx = np.ones(M), []
        for d in range(5):
            hi = (bits >> d) & 1
            weight *= w[d] if hi else 1.0 - w[d]
            idx.append(i1[d] if hi else i0[d])
        out += weight * np.asarray(vf[tuple(idx)])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run', nargs='?', default='results/run_data.pkl')
    ap.add_argument('-o', '--out', default='results/braking.png')
    ap.add_argument('--users', type=int, default=3, help='road users shown in panel 5')
    args = ap.parse_args()

    d = pickle.load(open(args.run, 'rb'))
    cfg = d['config']
    margin = cfg['controller']['safety_margin']
    L = cfg['wheelbase']
    path = np.asarray(d['real_path'])             # (n + 1, 5): t, x, y, yaw, vel
    pred = np.asarray(d['pred_path'])             # (n, N + 1, 4)
    n = len(pred)
    t = path[:n, 0]
    mpc_dt = d['controller'].get('mpc_dt', cfg['controller']['timestep'])
    used = np.asarray(d['controller']['used_sets'][:n])
    sets = {e['set_idx']: e for e in d['short_timeline']}

    # ---- V of every set along the trajectory, and along the MPC predictions of its steps ----
    v_all = {}                                    # set -> (times, V)
    v_used = np.full(n, np.nan)
    pred_viol = np.full(n, np.nan)
    missing = []
    for s, e in sorted(sets.items()):
        p = e.get('path')
        if not p or not os.path.exists(p):
            missing.append(s)
            continue
        vf = np.load(p, mmap_mode='r')
        grids = set_grids(cfg, e, vf.shape)
        # its window, and after it while still in use (published late: the controller then
        # queries its last time slice, as interp does by clipping)
        t0, t1 = e['interval']
        in_use = (used == s) | np.r_[False, used[:-1] == s]     # + the step of the switch
        k = np.flatnonzero((t >= t0 - 1e-9) & ((t <= t1 + 1e-9) | in_use))
        if k.size:
            v_all[s] = (t[k], interp(vf, grids, np.column_stack([t[k], path[k, 1:5]])))
        k = np.flatnonzero(used == s)
        if k.size:
            v_used[k] = interp(vf, grids, np.column_stack([t[k], path[k, 1:5]]))
            stages = pred[k]                                          # (m, N + 1, 4)
            ts = t[k, None] + np.arange(stages.shape[1]) * mpc_dt     # (m, N + 1)
            vp = interp(vf, grids, np.column_stack([ts.ravel(), stages.reshape(-1, 4)]))
            pred_viol[k] = vp.reshape(ts.shape)[:, 1:].max(axis=1) + margin
    if missing:
        print(f'sets without file (deleted or not saved): {missing}')
    rc = np.asarray(d.get('real_cost', []))[:n]
    if rc.size == n and np.isfinite(v_used).any():
        print(f'check: max |V here - V of the controller| = {np.nanmax(np.abs(v_used - rc)):.2e}')

    # ---- set switches: V of the old and the new set at the same state ----
    switches = [i for i in range(1, n) if used[i] != used[i - 1]]
    print(f'{"t (s)":>7} {"set":>9} {"V old":>8} {"V new":>8} {"jump":>8} {"lookahead old (s)":>18}')
    for i in switches:
        old, new = used[i - 1], used[i]
        if old not in v_all or new not in v_all:
            continue
        to, vo = v_all[old]
        j = np.flatnonzero(np.isclose(to, t[i]))
        v_old = vo[j[0]] if j.size else np.nan
        flag = '  <-- crosses -margin' if v_old <= -margin < v_used[i] else ''
        print(f'{t[i]:7.2f} {old:>4}->{new:<4} {v_old:+8.3f} {v_used[i]:+8.3f} {v_used[i] - v_old:+8.3f} '
              f'{sets[old]["interval"][1] - t[i]:18.2f}{flag}')

    # ---- controls from the trajectory ----
    vel = path[:, 4]
    accel = np.diff(vel)[:n] / mpc_dt
    yaw_rate = np.diff(np.unwrap(path[:, 3]))[:n] / mpc_dt
    steer = np.where(vel[:n] > 0.1, np.arctan(L * yaw_rate / np.maximum(vel[:n], 0.1)), np.nan)

    # ---- distance to the road users ----
    dists = {}
    for u in cfg.get('dynamic_obstacles', []):
        dd = np.full(n, np.nan)
        for i in range(n):
            polys = obstacle_polygons(t[i], u)
            if polys:
                c = np.mean(np.vstack(polys), axis=0)
                dd[i] = np.hypot(*(c - path[i, 1:3]))
        if np.isfinite(dd).any():
            dists[u.get('name', f'user {len(dists)}')] = dd
    closest = sorted(dists, key=lambda k: np.nanmin(dists[k]))[:args.users]

    # ---- figure ----
    fig, ax = plt.subplots(5, 1, figsize=(13, 15), sharex=True,
                           gridspec_kw=dict(height_ratios=[3, 1.5, 1.5, 1.2, 1.5]))
    for s, (ts_, vs_) in v_all.items():
        gap = np.flatnonzero(np.diff(ts_) > 1.5 * mpc_dt) + 1      # no line across a gap
        ts_, vs_ = np.insert(ts_, gap, np.nan), np.insert(vs_, gap, np.nan)
        ax[0].plot(ts_, vs_, lw=0.8, alpha=0.6, color=plt.cm.tab10(s % 10))
    ax[0].plot(t, v_used, 'k', lw=2.0, label='V of the set in use')
    ax[0].axhline(-margin, color='r', ls='--', lw=1, label=f'-margin ({-margin})')
    ax[0].axhline(0, color='0.5', lw=0.6)
    ax[0].set_ylabel('V at the vehicle state')
    ax[0].legend(loc='upper left', fontsize=8)
    ax[0].set_title('Thin lines: every short-horizon set over its whole window (colour = set). '
                    'A jump at a switch = the danger was past the end of the old window.', fontsize=10)

    ax[1].plot(t, pred_viol, color='tab:red', label='max over prediction of V + margin (> 0: slack)')
    ax[1].axhline(0, color='0.5', lw=0.6)
    ax1b = ax[1].twinx()
    look = np.array([sets[s]['interval'][1] - ti if s in sets else np.nan for s, ti in zip(used, t)])
    ax1b.plot(t, look, color='tab:green', lw=1, label='lookahead of the set in use (s)')
    ax1b.set_ylabel('lookahead (s)', color='tab:green')
    ax[1].legend(loc='upper left', fontsize=8)
    ax1b.legend(loc='upper right', fontsize=8)

    ax[2].plot(t, vel[:n], label='speed (m/s)')
    ax2b = ax[2].twinx()
    ax2b.plot(t, accel, color='tab:orange', lw=1, label='accel (m/s²)')
    ax2b.axhline(0, color='0.5', lw=0.6)
    ax[2].set_ylabel('speed (m/s)')
    ax2b.set_ylabel('accel (m/s²)', color='tab:orange')

    ax[3].plot(t, np.degrees(steer), color='tab:purple')
    ax[3].set_ylabel('steering (deg)')

    for name in closest:
        ax[4].plot(t, dists[name], label=name)
    ax[4].set_ylabel('distance (m)')
    ax[4].set_xlabel('time (s)')
    ax[4].legend(loc='upper right', fontsize=8)
    ax[4].set_ylim(0, 25)

    for a in ax:
        for i in switches:
            a.axvline(t[i], color='0.75', lw=0.6, zorder=0)
        a.grid(alpha=0.3)
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    fig.savefig(args.out, dpi=110)
    print(f'figure -> {args.out}')


if __name__ == '__main__':
    main()

"""
SYDE 572 - Assignment 5, Problem 1: value iteration in simple_rl.

Every experiment is the one the demo script examples/value_iteration_update_viz_example.py
runs: it builds the MDP with that script's own generate_MDP(), runs simple_rl's
ValueIteration.run_vi_histories() with the given delta / max_iter, and times it the same way
the demo does (time.time() around constructing ValueIteration and running it). The demo's
pygame frames are saved as PNG "screenshots" with the library's own drawing code
(mdp_visualizer._vis_init + grid_visualizer._draw_state), so they are pixel-identical to
what the demo window shows.

Equivalent demo command lines (Windows) are printed for each run.

    python code/p1_value_iteration.py

Writes results/p1_results.json and figures/p1_*.png.
"""

import json
import math
import os
import random
import statistics
import time

import numpy as np

from srl_setup import FIG, RES, load_example

import pygame
from simple_rl.planning.ValueIterationClass import ValueIteration
from simple_rl.tasks.grid_world.grid_visualizer import _draw_state
from simple_rl.utils import mdp_visualizer as mdpv

demo = load_example("value_iteration_update_viz_example")
ACTION_CHARS = {"up": "^", "down": "v", "left": "<", "right": ">"}
SEED = 572


# ------------------------------------------------------------------ helpers
def cli(width, height, il, gl, ll, walls, gamma=0.95, slip=0.05, delta=0.0001, max_iter=500):
    return ("python value_iteration_update_viz_example.py -w {} -H {} -s {} -g {} -il {} -gl {} "
            "-ll {} -W {} -d {} -m {} --skip").format(
        width, height, slip, gamma, str(il).replace(" ", ""), str(gl).replace(" ", ""),
        str(ll).replace(" ", ""), str(walls).replace(" ", ""), delta, max_iter)


def run(width, height, il, gl, ll, walls, gamma=0.95, slip=0.05, delta=0.0001, max_iter=500,
        seed=SEED, shot=None, shot_first=None):
    """Run VI exactly as the demo does; return a summary dict (and optionally save frames)."""
    random.seed(seed)
    np.random.seed(seed)
    mdp = demo.generate_MDP(width, height, il, gl, ll, gamma, walls, slip)

    st = time.time()
    vi = ValueIteration(mdp, max_iterations=max_iter, delta=delta)
    t_build0 = time.time()
    vi._compute_matrix_from_trans_func()          # (run_vi_histories would do this first anyway)
    t_build = time.time() - t_build0
    num_hist, v_init, q_hist, v_hist = vi.run_vi_histories()
    took = time.time() - st

    states = vi.get_states()
    # Largest change in the last sweep (the quantity compared with delta).
    def sweep_change(k):
        prev = v_hist[k - 1] if k > 0 else {}
        return max(abs(v_hist[k][s] - prev.get(s, 0.0)) for s in states)
    last_change = sweep_change(num_hist - 1)

    grid_v, grid_p = {}, {}
    for s in states:
        key = "{},{}".format(s.x, s.y)
        grid_v[key] = v_hist[-1][s]
        grid_p[key] = q_hist[-1].get(s, "") if not s.is_terminal() else "terminal"

    out = dict(width=width, height=height, init=il, goals=gl, lava=ll, walls=walls,
               gamma=gamma, slip=slip, delta=delta, max_iter=max_iter, seed=seed,
               cli=cli(width, height, il, gl, ll, walls, gamma, slip, delta, max_iter),
               n_states=len(states), iterations=num_hist, converged=num_hist < max_iter or
               last_change <= delta, took_s=took, build_s=t_build, sweep_s=took - t_build,
               v_init=v_hist[-1][mdp.get_init_state()], v_init_greedy=v_init,
               last_change=last_change, values=grid_v, policy=grid_p,
               v_init_history=[h[mdp.get_init_state()] for h in v_hist],
               changes=[sweep_change(k) for k in range(num_hist)])

    if shot:
        save_frame(mdp, q_hist[-1], v_hist[-1], os.path.join(FIG, shot))
    if shot_first:
        save_frame(mdp, q_hist[0], v_hist[0], os.path.join(FIG, shot_first))
    return out


def save_frame(mdp, q_act, values, path):
    """Draw one frame of the demo window with simple_rl's own code and save it."""
    pygame.init()
    screen = pygame.display.set_mode((720, 720))
    cur = mdp.get_init_state()
    policy = lambda s: q_act[s]
    value = lambda s: values[s]
    mdpv._vis_init(screen, mdp, _draw_state, cur, value=value)
    _draw_state(screen, mdp, cur, policy=policy, value=value, action_char_dict=ACTION_CHARS,
                show_value=False, draw_statics=True)
    pygame.image.save(crop_grid(screen), path)


def crop_grid(screen):
    """Trim the blank margin the demo leaves around the grid (same buffers as _draw_state)."""
    w, h = screen.get_width(), screen.get_height()
    wb, hb, pad = w / 10.0, 30 + h / 10.0, 8
    return screen.subsurface(pygame.Rect(int(wb - pad), int(hb - pad),
                                         int(w - 2 * wb + 2 * pad), int(h - 2 * hb + 2 * pad)))


def show(r, label):
    print("{:<28s} iters={:>4d}  conv={}  V(start)={: .6f}  took={:.4f}s  last|dV|={:.3g}".format(
        label, r["iterations"], r["converged"], r["v_init"], r["took_s"], r["last_change"]))


def policy_grid(r):
    rows = []
    for y in range(r["height"], 0, -1):
        row = []
        for x in range(1, r["width"] + 1):
            key = "{},{}".format(x, y)
            if (x, y) in [tuple(w) for w in r["walls"]]:
                row.append("#")
            elif (x, y) in [tuple(g) for g in r["goals"]]:
                row.append("G")
            elif (x, y) in [tuple(l) for l in r["lava"]]:
                row.append("L")
            else:
                row.append(ACTION_CHARS[r["policy"][key]])
        rows.append(" ".join(row))
    return rows


def value_grid(r):
    rows = []
    for y in range(r["height"], 0, -1):
        row = []
        for x in range(1, r["width"] + 1):
            key = "{},{}".format(x, y)
            row.append("  ####  " if key not in r["values"] else "{: .4f}".format(r["values"][key]))
        rows.append(" ".join(row))
    return rows


# ------------------------------------------------------------------ experiments
results = {}
BASE = dict(width=4, height=4, il=(1, 1), gl=[(4, 4)], ll=[(4, 3)], walls=[(1, 2)])

# (a) the 4x4 world, defaults otherwise (gamma 0.95, delta 1e-4, slip 0.05)
r = run(**BASE, shot="p1a_gridworld.png", shot_first="p1a_iter1.png")
results["a"] = r
show(r, "(a) gamma=0.95")
print("   ", r["cli"])

# (b) gamma sweep at delta = 1e-4
results["b"] = {}
for g in (0.9, 0.7, 0.1, 0.001, 1.0):
    r = run(**BASE, gamma=g, shot="p1b_gamma_{}.png".format(str(g).replace(".", "p")))
    results["b"][str(g)] = r
    show(r, "(b) gamma={}".format(g))
    for line in policy_grid(r):
        print("      ", line)

# (b)(ii) a world in which VI cannot converge with gamma = 1: enclose the start cell.
r = run(**dict(BASE, walls=[(1, 2), (2, 1), (2, 2)]), gamma=1.0, shot="p1b_gamma1_enclosed.png")
results["b_enclosed"] = r
show(r, "(b) gamma=1, start enclosed")

# (c) delta sweep at gamma = 0.95
results["c"] = {}
for d in (1, 0.1, 0.01, 0.001, 0.0001):
    r = run(**BASE, delta=d, shot="p1c_delta_{}.png".format(str(d).replace(".", "p")))
    results["c"][str(d)] = r
    show(r, "(c) delta={}".format(d))

# (d) start enclosed by three walls, goal top-right, no lava, all else default
D = dict(width=4, height=4, il=(1, 1), gl=[(4, 4)], ll=[], walls=[(1, 2), (2, 1), (2, 2)])
r = run(**D, shot="p1d_enclosed.png")
results["d"] = r
show(r, "(d) enclosed start")
print("   ", r["cli"])
for line in value_grid(r):
    print("      ", line)
k = r["iterations"]
print("    closed form -2(1-0.95^k) at k={}: {:.10f}; simple_rl: {:.10f}".format(
    k, -2 * (1 - 0.95 ** k), r["v_init"]))

# (e) timing vs grid size, everything else at the demo's defaults
# (goal (3,3), lava (3,2), wall (2,2), start (1,1), gamma 0.95, slip 0.05, delta 1e-4)
results["e"] = {}
REPS = 5
for n in (5, 10, 15, 20, 25):
    runs = [run(n, n, (1, 1), [(3, 3)], [(3, 2)], [(2, 2)], seed=SEED + i) for i in range(REPS)]
    results["e"][str(n)] = dict(
        n=n, n_states=runs[0]["n_states"], iterations=[x["iterations"] for x in runs],
        took=[x["took_s"] for x in runs], build=[x["build_s"] for x in runs],
        sweep=[x["sweep_s"] for x in runs], cli=runs[0]["cli"],
        took_median=statistics.median(x["took_s"] for x in runs),
        build_median=statistics.median(x["build_s"] for x in runs),
        sweep_median=statistics.median(x["sweep_s"] for x in runs))
    e = results["e"][str(n)]
    print("(e) {:>2d}x{:<2d} |S|={:>3d} iters={} took(median)={:.3f}s  build={:.3f}s  sweeps={:.3f}s".format(
        n, n, e["n_states"], e["iterations"], e["took_median"], e["build_median"], e["sweep_median"]))

with open(os.path.join(RES, "p1_results.json"), "w") as f:
    json.dump(results, f, indent=1, default=list)
print("wrote", os.path.join(RES, "p1_results.json"))

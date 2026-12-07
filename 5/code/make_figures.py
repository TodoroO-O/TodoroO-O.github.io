"""
Figures for Problem 2 (cumulative-reward graphs) from results/p2_results.json, plus a frame of
the default Q-learning maze drawn by simple_rl's visualizer (its value-iteration policy).

The curves are exactly what the demo's `-m agent` plot shows: for every episode, the reward
summed over all episodes so far, averaged over the 5 instances; the band is a 95% confidence
interval (1.96 standard errors over the instances).

    python code/make_figures.py
"""

import json
import os
import random

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from srl_setup import FIG, RES, load_example

R = json.load(open(os.path.join(RES, "p2_results.json")))
RUNS = R["runs"]

# Categorical slots 1-3 of the reference palette (validated as a set) and a neutral gray
# for the random-agent baseline.
C = ["#257de0", "#f47230", "#00b894"]
GRAY = "#8a8a8a"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9.5, "axes.edgecolor": "#bdbdbd",
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "legend.frameon": False,
    "axes.titlesize": 10.5, "axes.titleweight": "bold", "savefig.dpi": 200,
})


def cum_stats(rewards):
    A = np.cumsum(np.array(rewards), axis=1)
    m = A.mean(axis=0)
    ci = 1.96 * A.std(axis=0, ddof=1) / np.sqrt(A.shape[0])
    return m, ci


def draw(ax, series, title, label_last=True):
    """series: list of (label, rewards[instance][episode], color, dashes)."""
    x = np.arange(1, 61)
    ends = []
    for label, rew, col, ls in series:
        m, ci = cum_stats(rew)
        ax.fill_between(x, m - ci, m + ci, color=col, alpha=0.13, linewidth=0)
        ax.plot(x, m, color=col, lw=2, ls=ls, label=label, solid_capstyle="round")
        ends.append((m[-1], label, col))
    ax.set_xlim(1, 60)
    ax.set_xlabel("Episode")
    ax.set_title(title, loc="left")
    ax.axhline(0, color="#9e9e9e", lw=0.8)
    if label_last:
        # Direct labels at the right end, nudged apart so they do not collide.
        ends.sort()
        lo, hi = ax.get_ylim()
        gap = 0.045 * (hi - lo)
        placed = []
        for y, label, col in ends:
            yy = y if not placed or y - placed[-1] >= gap else placed[-1] + gap
            placed.append(yy)
            ax.annotate(label, xy=(60, y), xytext=(63, yy), textcoords="data", va="center",
                        fontsize=8.5, color=INK, annotation_clip=False,
                        arrowprops=dict(arrowstyle="-", color=col, lw=0.8) if abs(yy - y) > 1e-9 else None)


def rand_pool(*names):
    return [row for n in names for row in RUNS[n]["demo"]["random"]["rewards"]]


def q(name):
    return RUNS[name]["demo"]["q"]["rewards"]


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG, name + ".png"), bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- (b) epsilon
fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.9), sharey=True)
draw(axes[0], [(r"$\varepsilon=0.01$", q("eps_0.01"), C[0], "-"),
               (r"$\varepsilon=0.5$", q("eps_0.5"), C[1], "-"),
               (r"$\varepsilon=0.99$", q("eps_0.99"), C[2], "-"),
               ("Random", rand_pool("eps_0.01", "eps_0.5", "eps_0.99"), GRAY, "--")],
     r"Requested values $\varepsilon \in \{0.01, 0.5, 0.99\}$")
draw(axes[1], [(r"$\varepsilon=0$", q("eps_0"), C[0], "-"),
               (r"$\varepsilon=0.1$ (default)", q("default"), C[1], "-"),
               (r"$\varepsilon=1$", q("eps_1"), C[2], "-"),
               ("Random", rand_pool("eps_0", "default", "eps_1"), GRAY, "--")],
     r"Extremes $\varepsilon=0$ and $\varepsilon=1$")
axes[0].set_ylabel("Cumulative reward")
for ax in axes:
    ax.legend(loc="lower left", fontsize=8.5)
fig.tight_layout(w_pad=6)
save(fig, "p2b_epsilon")

# ---------------------------------------------------------------- (c) alpha
fig, ax = plt.subplots(figsize=(6.4, 3.9))
draw(ax, [(r"$\alpha=0.01$", q("alpha_0.01"), C[0], "-"),
          (r"$\alpha=0.5$", q("alpha_0.5"), C[1], "-"),
          (r"$\alpha=0.99$", q("alpha_0.99"), C[2], "-"),
          ("Random", rand_pool("alpha_0.01", "alpha_0.5", "alpha_0.99"), GRAY, "--")],
     r"Learning rate $\alpha$ ($\varepsilon=0.1$, uniform exploration)")
ax.set_ylabel("Cumulative reward")
ax.legend(loc="lower left", fontsize=8.5)
save(fig, "p2c_alpha")

# ---------------------------------------------------------------- (d) exploration scheme
fig, ax = plt.subplots(figsize=(6.4, 3.9))
draw(ax, [("Uniform ($\\varepsilon$-greedy)", q("default"), C[0], "-"),
          ("Softmax", q("softmax"), C[1], "-"),
          ("Random", rand_pool("default", "softmax"), GRAY, "--")],
     "Exploration scheme (all else default)")
ax.set_ylabel("Cumulative reward")
ax.legend(loc="lower left", fontsize=8.5)
save(fig, "p2d_explore")

# ---------------------------------------------------------------- (f) blocked start
fig, ax = plt.subplots(figsize=(6.4, 3.6))
draw(ax, [("Q-learning", q("blocked"), C[0], "-"),
          ("Random", RUNS["blocked"]["demo"]["random"]["rewards"], GRAY, (0, (4, 3)))],
     "Start cell walled in (no reward is reachable)")
ax.set_ylabel("Cumulative reward")
ax.legend(loc="lower left", fontsize=8.5)
save(fig, "p2f_blocked")

# ---------------------------------------------------------------- maze frames (simple_rl's drawing)
import pygame
from simple_rl.planning import ValueIteration
from simple_rl.tasks.grid_world.grid_visualizer import _draw_state
from simple_rl.utils import mdp_visualizer as mdpv
import sys

demo = load_example("q_learning_viz_example")
ACTION_CHARS = {"up": "^", "down": "v", "left": "<", "right": ">"}


def maze_frame(argv, path):
    old = sys.argv
    sys.argv = ["q_learning_viz_example.py"] + argv
    args = demo.parse_args()
    sys.argv = old
    random.seed(0)
    mdp = demo.generate_MDP(args.width, args.height, args.i_loc, args.g_loc, args.l_loc,
                            args.gamma, args.Walls, args.slip)
    vi = ValueIteration(mdp)
    vi.run_vi()
    pygame.init()
    screen = pygame.display.set_mode((720, 720))
    cur = mdp.get_init_state()
    pol = lambda s: vi.policy(s)
    val = lambda s: vi.value_func[s]
    mdpv._vis_init(screen, mdp, _draw_state, cur, value=val)
    _draw_state(screen, mdp, cur, policy=pol, value=val, action_char_dict=ACTION_CHARS,
                show_value=False, draw_statics=True)
    pygame.image.save(crop_grid(screen), path)


def crop_grid(surface):
    """Trim the blank margin the demo leaves around the grid (same buffers as _draw_state)."""
    w, h = surface.get_width(), surface.get_height()
    wb, hb, pad = w / 10.0, 30 + h / 10.0, 8
    return surface.subsurface(pygame.Rect(int(wb - pad), int(hb - pad),
                                          int(w - 2 * wb + 2 * pad), int(h - 2 * hb + 2 * pad)))


# Frames saved by an older run of p1_value_iteration.py were not trimmed yet.
import glob
pygame.init()
for f in glob.glob(os.path.join(FIG, "p1*.png")):
    img = pygame.image.load(f)
    if img.get_size() == (720, 720):
        pygame.image.save(crop_grid(img), f)


maze_frame([], os.path.join(FIG, "p2_maze_policy.png"))
blocked = [tuple(w) for w in R["maze"]["walls"]] + [(1, 2), (2, 2)]
maze_frame(["-W", str(blocked).replace(" ", "")], os.path.join(FIG, "p2f_maze_blocked.png"))
print("figures written to", FIG)

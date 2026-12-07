"""
SYDE 572 - Assignment 5, Problem 2: Q-learning in simple_rl.

Each experiment is what `python q_learning_viz_example.py <args> -m agent` does: the demo's own
parse_args() and generate_MDP() build the default 10x10 maze, then simple_rl's
run_agents_on_mdp([RandomAgent, QLearningAgent], mdp, episodes=60, steps=200, instances=5)
runs the agents and writes the per-episode rewards to results/p2/<run>/.../<agent>.csv (and
the library's own cumulative-reward plot as a PDF). The only additions are
  * fixed random seeds, so every number in the report can be reproduced;
  * a thin wrapper that logs how each episode ended (goal / lava / 200-step time-out) and its
    length, which the CSV files do not record;
  * a second copy of every setting with 50 instances instead of 5, used for the summary tables
    (the graphs use the demo's 5 instances).
Part (e) replays the demo's `-m learning` loop (mdp_visualizer.visualize_learning: 500 episodes
of at most 200 steps) without drawing, with and without --anneal.

    python code/p2_q_learning.py

Writes results/p2_results.json (+ CSVs and library plots under results/p2/).
"""

import contextlib
import io
import json
import os
import random
import sys
from collections import deque

import numpy as np

from srl_setup import ROOT, RES, FIG, load_example

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib
matplotlib.use("Agg")

from simple_rl.agents import QLearningAgent, RandomAgent
from simple_rl.run_experiments import run_agents_on_mdp

demo = load_example("q_learning_viz_example")
os.chdir(ROOT)                         # simple_rl writes its results relative to the cwd

EPISODES, STEPS = 60, 200              # as in the demo's agent mode
DEFAULT_WALLS = None                   # filled from the demo's defaults below


def parse(argv):
    old = sys.argv
    sys.argv = ["q_learning_viz_example.py"] + argv
    try:
        return demo.parse_args()
    finally:
        sys.argv = old


def build(args):
    mdp = demo.generate_MDP(args.width, args.height, args.i_loc, args.g_loc, args.l_loc,
                            args.gamma, args.Walls, args.slip)
    ql = QLearningAgent(mdp.get_actions(), epsilon=args.epsilon, alpha=args.alpha,
                        gamma=args.gamma, explore=args.explore, anneal=args.anneal)
    return mdp, ql


def attach_logger(mdp, agents):
    """Record (outcome, steps) of every episode, per agent, without changing behaviour."""
    log = {str(a): [] for a in agents}
    cur = {"steps": 0, "outcome": "timeout"}
    orig_exec = mdp.execute_agent_action

    def execute(action):
        reward, nxt = orig_exec(action)
        cur["steps"] += 1
        if nxt.is_terminal():
            cur["outcome"] = "goal" if (nxt.x, nxt.y) in mdp.goal_locs else "lava"
        return reward, nxt
    mdp.execute_agent_action = execute

    for a in agents:
        orig_end = a.end_of_episode

        def end(a=a, orig_end=orig_end):
            log[str(a)].append((cur["outcome"], cur["steps"]))
            cur["steps"], cur["outcome"] = 0, "timeout"
            return orig_end()
        a.end_of_episode = end
    return log


def run(name, argv, instances=5, seed=572):
    args = parse(argv)
    random.seed(seed)
    np.random.seed(seed)
    mdp, ql = build(args)
    rnd = RandomAgent(actions=mdp.get_actions())
    log = attach_logger(mdp, [rnd, ql])
    out_dir = os.path.join("results", "p2", name)
    with contextlib.redirect_stdout(io.StringIO()):
        run_agents_on_mdp([rnd, ql], mdp, open_plot=False, episodes=EPISODES, steps=STEPS,
                          instances=instances, success_reward=1, dir_for_plot=out_dir)
    exp_dir = os.path.join(ROOT, out_dir, str(mdp))
    data = {}
    for agent in (rnd, ql):
        rows = []
        with open(os.path.join(exp_dir, str(agent) + ".csv")) as f:
            for line in f:
                vals = [float(v) for v in line.strip().split(",") if v != ""]
                if vals:
                    rows.append(vals)
        ep = log[str(agent)]
        outcomes = [ep[i * EPISODES:(i + 1) * EPISODES] for i in range(instances)]
        role = "random" if agent is rnd else "q"
        data[role] = dict(name=str(agent), rewards=rows, outcomes=outcomes)
        assert len(rows) == instances and all(len(r) == EPISODES for r in rows), name
        # Consistency check: reward implied by the logged outcome == reward in the CSV.
        for r_inst, o_inst in zip(rows, outcomes):
            for rew, (o, n) in zip(r_inst, o_inst):
                implied = {"goal": 1 - 0.1 * n, "lava": -0.9 - 0.1 * n, "timeout": -0.1 * n}[o]
                assert abs(implied - rew) < 1e-6, (name, rew, o, n)
    data["cli"] = "python q_learning_viz_example.py " + " ".join(argv) + " -m agent"
    data["args"] = {k: (v if not isinstance(v, (list, tuple)) else list(v))
                    for k, v in vars(args).items()}
    return data


def summarise(d, last=10):
    """Final cumulative reward and late-episode behaviour, mean over instances."""
    out = {}
    for role in ("q", "random"):
        R = np.array(d[role]["rewards"])
        cum = R.sum(axis=1)
        n = len(cum)
        late = [o for inst in d[role]["outcomes"] for o in inst[-last:]]
        goal_steps = [s for o, s in late if o == "goal"]
        out[role] = dict(
            final_cum_mean=float(cum.mean()),
            final_cum_ci=float(1.96 * cum.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0,
            late_goal_rate=sum(o == "goal" for o, _ in late) / len(late),
            late_lava_rate=sum(o == "lava" for o, _ in late) / len(late),
            late_timeout_rate=sum(o == "timeout" for o, _ in late) / len(late),
            late_goal_steps=float(np.mean(goal_steps)) if goal_steps else None,
            late_reward_mean=float(R[:, -last:].mean()),
            first_goal_episode=float(np.mean([next((i + 1 for i, (o, _) in enumerate(inst)
                                                   if o == "goal"), EPISODES + 1)
                                              for inst in d[role]["outcomes"]])))
    return out


def shortest_path(args):
    """BFS length from the start to the goal (moves), avoiding walls and lava."""
    walls, lava = set(map(tuple, args.Walls)), set(map(tuple, args.l_loc))
    start, goal = tuple(args.i_loc), tuple(args.g_loc[0])
    seen, q = {start: 0}, deque([start])
    while q:
        x, y = q.popleft()
        for dx, dy in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            n = (x + dx, y + dy)
            if (1 <= n[0] <= args.width and 1 <= n[1] <= args.height and n not in walls
                    and n not in lava and n not in seen):
                seen[n] = seen[(x, y)] + 1
                q.append(n)
    return seen.get(goal)


# ------------------------------------------------------------------ settings
default_args = parse([])
DEFAULT_WALLS = [tuple(w) for w in default_args.Walls]
BLOCKED = DEFAULT_WALLS + [(1, 2), (2, 2)]      # (2,1) is already a wall in the default maze

SETTINGS = {
    "default":     [],
    "eps_0.01":    ["-ep", "0.01"],
    "eps_0.5":     ["-ep", "0.5"],
    "eps_0.99":    ["-ep", "0.99"],
    "eps_1":       ["-ep", "1"],
    "eps_0":       ["-ep", "0"],
    "alpha_0.01":  ["-a", "0.01"],
    "alpha_0.5":   ["-a", "0.5"],
    "alpha_0.99":  ["-a", "0.99"],
    "softmax":     ["-ex", "softmax"],
    "anneal":      ["-an"],
    "blocked":     ["-W", str(BLOCKED).replace(" ", "")],
}

results = {"maze": dict(width=default_args.width, height=default_args.height,
                        start=list(default_args.i_loc), goal=[list(g) for g in default_args.g_loc],
                        lava=[list(l) for l in default_args.l_loc],
                        walls=[list(w) for w in DEFAULT_WALLS],
                        shortest_path=shortest_path(default_args),
                        defaults=dict(gamma=default_args.gamma, alpha=default_args.alpha,
                                      epsilon=default_args.epsilon, slip=default_args.slip,
                                      explore=default_args.explore, anneal=default_args.anneal)),
           "runs": {}}
print("default maze: shortest start->goal path =", results["maze"]["shortest_path"], "moves")

for i, (name, argv) in enumerate(SETTINGS.items()):
    d5 = run(name, argv, instances=5, seed=572 + i)
    d50 = run(name + "_n50", argv, instances=50, seed=1572 + i)
    s5, s50 = summarise(d5), summarise(d50)
    results["runs"][name] = dict(demo=d5, n50_summary=s50, demo_summary=s5, cli=d5["cli"])
    q, r = s50["q"], s50["random"]
    print("{:<11s} Q: cum={:8.1f}+-{:5.1f} goal(last10)={:4.0%} lava={:4.0%} steps={}  first goal ep={:4.1f} | "
          "Rand: cum={:8.1f} goal={:4.0%}".format(
              name, q["final_cum_mean"], q["final_cum_ci"], q["late_goal_rate"],
              q["late_lava_rate"], None if q["late_goal_steps"] is None else round(q["late_goal_steps"], 1),
              q["first_goal_episode"], r["final_cum_mean"], r["late_goal_rate"]))

# ------------------------------------------------------------------ (e) learning-mode replay
def learning_replay(anneal, seed, num_ep=500, num_steps=200):
    """Same loop as mdp_visualizer.visualize_learning(num_ep=500, num_steps=200), minus drawing."""
    args = parse(["-an"] if anneal else [])
    random.seed(seed)
    np.random.seed(seed)
    mdp, agent = build(args)
    cur, reward = mdp.get_init_state(), 0
    eps_log = []
    for i in range(num_ep):
        j, outcome = 0, "timeout"
        while j < num_steps:
            action = agent.act(cur, reward)
            reward, cur = mdp.execute_agent_action(action)
            j += 1
            if cur.is_terminal():
                outcome = "goal" if (cur.x, cur.y) in mdp.goal_locs else "lava"
                agent.act(cur, reward)
                cur = mdp.get_init_state()
                agent.end_of_episode()
                mdp.reset()
                break
        eps_log.append((outcome, j, agent.epsilon, agent.alpha))
        cur = mdp.get_init_state()
        mdp.reset()
    return eps_log


results["learning"] = {}
SEEDS = range(20)
for anneal in (False, True):
    logs = [learning_replay(anneal, 9000 + s) for s in SEEDS]
    blocks = {}
    for lo, hi in ((0, 50), (50, 100), (100, 200), (200, 300), (300, 400), (400, 500)):
        eps = [e for L in logs for e in L[lo:hi]]
        g = [e for e in eps if e[0] == "goal"]
        blocks["{}-{}".format(lo + 1, hi)] = dict(
            goal_rate=len(g) / len(eps), lava_rate=sum(e[0] == "lava" for e in eps) / len(eps),
            goal_steps=float(np.mean([e[1] for e in g])) if g else None,
            goal_steps_sd=float(np.std([e[1] for e in g])) if g else None,
            epsilon_end=float(np.mean([L[hi - 1][2] for L in logs])),
            alpha_end=float(np.mean([L[hi - 1][3] for L in logs])))
    results["learning"]["anneal" if anneal else "constant"] = blocks
    print("learning mode, anneal={}:".format(anneal))
    for k, b in blocks.items():
        print("   episodes {:>7s}: goal {:5.1%} lava {:5.1%} steps {:5.1f} (sd {:4.1f})  eps {:.4f} alpha {:.4f}".format(
            k, b["goal_rate"], b["lava_rate"], b["goal_steps"] or float("nan"),
            b["goal_steps_sd"] or float("nan"), b["epsilon_end"], b["alpha_end"]))

# Annealing factor reached in the 60-episode agent mode, for reference (max steps = 60*200).
results["anneal_factor_agent_mode_max"] = 1 + (EPISODES * STEPS / 1000.0) * (EPISODES + 1) / 2000.0

with open(os.path.join(RES, "p2_results.json"), "w") as f:
    json.dump(results, f, indent=1)
print("wrote", os.path.join(RES, "p2_results.json"))

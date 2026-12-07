"""
What did the Q-learning agent actually learn in the demo's 60 episodes?

The cumulative-reward graphs measure the agent *while it explores*. Because Q-learning is
off-policy, the greedy policy it has learned can be better (or worse) than its exploring
behaviour. Here every setting is trained exactly as in `-m agent` (60 episodes of at most 200
steps, simple_rl's run_single_agent_on_mdp), and then the greedy policy argmax_a Q(s,a) is run
with exploration and learning switched off (epsilon = 0, learning=False) for 20 episodes.
Repeated for 20 seeds per setting. Also records how far apart the four Q-values at the start
are (the optimal first move there is "up") and whether the greedy action at the start is "up".

    python code/p2_greedy_eval.py

Writes results/p2_greedy_eval.json.
"""

import contextlib
import io
import json
import os
import random
import sys

import numpy as np

from srl_setup import RES, load_example
from simple_rl.agents import QLearningAgent
from simple_rl.run_experiments import run_single_agent_on_mdp

demo = load_example("q_learning_viz_example")
SEEDS, EVAL_EPISODES = 20, 20

SETTINGS = {
    "eps_0": ["-ep", "0"], "eps_0.01": ["-ep", "0.01"], "default": [],
    "eps_0.5": ["-ep", "0.5"], "eps_0.99": ["-ep", "0.99"], "eps_1": ["-ep", "1"],
    "alpha_0.01": ["-a", "0.01"], "alpha_0.5": ["-a", "0.5"], "alpha_0.99": ["-a", "0.99"],
    "softmax": ["-ex", "softmax"], "anneal": ["-an"],
}


def parse(argv):
    old = sys.argv
    sys.argv = ["q_learning_viz_example.py"] + argv
    try:
        return demo.parse_args()
    finally:
        sys.argv = old


def evaluate(argv, seed):
    args = parse(argv)
    random.seed(seed)
    np.random.seed(seed)
    mdp = demo.generate_MDP(args.width, args.height, args.i_loc, args.g_loc, args.l_loc,
                            args.gamma, args.Walls, args.slip)
    agent = QLearningAgent(mdp.get_actions(), epsilon=args.epsilon, alpha=args.alpha,
                           gamma=args.gamma, explore=args.explore, anneal=args.anneal)
    with contextlib.redirect_stdout(io.StringIO()):
        run_single_agent_on_mdp(agent, mdp, episodes=60, steps=200)
    # How decided is the learned policy at the start? (the optimal first move is "up")
    q0 = {a: agent.get_q_value(mdp.get_init_state(), a) for a in mdp.get_actions()}
    spread = max(q0.values()) - min(q0.values())
    start_up = max(q0, key=q0.get) == "up"
    # Greedy policy, no exploration, no learning.
    agent.explore, agent.epsilon, agent.anneal = "uniform", 0.0, False
    out = []
    for _ in range(EVAL_EPISODES):
        mdp.reset()
        agent.end_of_episode()
        state, outcome, n = mdp.get_init_state(), "timeout", 0
        for n in range(1, 201):
            action = agent.act(state, 0, learning=False)
            _, state = mdp.execute_agent_action(action)
            if state.is_terminal():
                outcome = "goal" if (state.x, state.y) in mdp.goal_locs else "lava"
                break
        out.append((outcome, n))
    return out, spread, start_up


results = {}
for i, (name, argv) in enumerate(SETTINGS.items()):
    runs = [evaluate(argv, 50000 + 100 * i + s) for s in range(SEEDS)]
    eps = [e for r in runs for e in r[0]]
    g = [n for o, n in eps if o == "goal"]
    results[name] = dict(goal=len(g) / len(eps), lava=sum(o == "lava" for o, _ in eps) / len(eps),
                         timeout=sum(o == "timeout" for o, _ in eps) / len(eps),
                         goal_steps=float(np.mean(g)) if g else None,
                         start_q_spread=float(np.median([r[1] for r in runs])),
                         start_greedy_up=sum(r[2] for r in runs) / SEEDS,
                         seeds_solved=sum(any(o == "goal" for o, _ in eps[s * EVAL_EPISODES:(s + 1) * EVAL_EPISODES])
                                          for s in range(SEEDS)))
    r = results[name]
    print("{:<11s} greedy: goal {:5.1%}  lava {:5.1%}  timeout {:5.1%}  start Q spread {:.4f}  up at start {:4.0%}  steps {}".format(
        name, r["goal"], r["lava"], r["timeout"], r["start_q_spread"], r["start_greedy_up"],
        None if r["goal_steps"] is None else round(r["goal_steps"], 1)), flush=True)

json.dump(results, open(os.path.join(RES, "p2_greedy_eval.json"), "w"), indent=1)
print("wrote", os.path.join(RES, "p2_greedy_eval.json"))

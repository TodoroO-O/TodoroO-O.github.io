"""
Independent check of the Problem 1 numbers (no simple_rl code involved).

simple_rl's ValueIteration estimates T(s'|s,a) from 1000 samples of the transition function,
so its values carry a little sampling noise. Here the same gridworld is solved with the exact
transition probabilities (intended move 1 - slip, each perpendicular move slip/2, a blocked
move leaves the agent in place; reward 1 - 0.1 for entering a goal, -1 for entering lava,
-0.1 otherwise; goal and lava are absorbing with value 0), and the results are compared with
results/p1_results.json. It also times a dense sweep (sum over every s') to show the
O(|S|^2 |A|) cost per iteration from part (e)(ii).

    python code/p1_verify.py      (after p1_value_iteration.py)
"""

import json
import math
import os
import time

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(os.path.dirname(HERE), "results")
ACTIONS = ["up", "down", "left", "right"]
MOVE = {"up": (0, 1), "down": (0, -1), "left": (-1, 0), "right": (1, 0)}
PERP = {"up": ("left", "right"), "down": ("left", "right"),
        "left": ("up", "down"), "right": ("up", "down")}
CH = {"up": "^", "down": "v", "left": "<", "right": ">"}


class Grid:
    def __init__(self, w, h, goals, lava, walls, slip=0.05, step=0.1, lava_cost=1.0):
        self.w, self.h = w, h
        self.goals, self.lava, self.walls = set(goals), set(lava), set(walls)
        self.slip, self.step, self.lava_cost = slip, step, lava_cost
        self.states = [(x, y) for x in range(1, w + 1) for y in range(1, h + 1)
                       if (x, y) not in self.walls]
        self.T = {}
        for s in self.states:
            for a in ACTIONS:
                d = {}
                for b, p in [(a, 1 - slip)] + [(q, slip / 2) for q in PERP[a]]:
                    n = self.nxt(s, b)
                    d[n] = d.get(n, 0.0) + p
                self.T[s, a] = d

    def terminal(self, s):
        return s in self.goals or s in self.lava

    def nxt(self, s, a):
        x, y = s[0] + MOVE[a][0], s[1] + MOVE[a][1]
        if 1 <= x <= self.w and 1 <= y <= self.h and (x, y) not in self.walls:
            return (x, y)
        return s

    def R(self, s2):
        if s2 in self.goals:
            return 1.0 - self.step
        if s2 in self.lava:
            return -self.lava_cost
        return -self.step

    def q(self, V, s, a, g):
        return sum(p * (self.R(s2) + g * V[s2]) for s2, p in self.T[s, a].items())

    def solve(self, g, tol=1e-13, max_iter=100000):
        V = {s: 0.0 for s in self.states}
        for k in range(1, max_iter + 1):
            diff = 0.0
            for s in self.states:
                if self.terminal(s):
                    continue
                v = max(self.q(V, s, a, g) for a in ACTIONS)
                diff = max(diff, abs(v - V[s]))
                V[s] = v
            if diff <= tol:
                return V, k
        return V, max_iter

    def greedy(self, V, g):
        P = {}
        for s in self.states:
            if self.terminal(s):
                continue
            qs = {a: self.q(V, s, a, g) for a in ACTIONS}
            best = max(qs.values())
            P[s] = [a for a in ACTIONS if qs[a] >= best - 1e-9]   # all (near-)optimal actions
        return P


def key(s):
    return "{},{}".format(*s)


R1 = json.load(open(os.path.join(RES, "p1_results.json")))
out = {}

# ---------------------------------------------------------------- (a)/(b): exact V* and policies
G = Grid(4, 4, [(4, 4)], [(4, 3)], [(1, 2)])
out["b"] = {}
for gs, r in [("0.95", R1["a"])] + sorted(R1["b"].items(), key=lambda kv: -float(kv[0])):
    g = float(gs)
    V, k = G.solve(g)
    P = G.greedy(V, g)
    max_err = max(abs(V[s] - r["values"][key(s)]) for s in G.states)
    agree = [s for s in P if r["policy"][key(s)] in P[s]]
    disagree = {key(s): (r["policy"][key(s)], P[s]) for s in P if r["policy"][key(s)] not in P[s]}
    # Q-value gaps at the start state (how decisive the choice is)
    qs = {a: G.q(V, (1, 1), a, g) for a in ACTIONS}
    print("gamma={:<6s} exact V*(start)={: .6f}  simple_rl={: .6f}  max|V_srl-V*|={:.2e}  "
          "policy agrees in {}/{} states".format(gs, V[(1, 1)], r["v_init"], max_err,
                                                  len(agree), len(P)))
    if disagree:
        print("      differs at", disagree)
    print("      Q*(start,.) =", {a: round(v, 7) for a, v in qs.items()})
    for y in range(4, 0, -1):
        print("      ", " ".join("#" if (x, y) in G.walls else "G" if (x, y) in G.goals else
                                  "L" if (x, y) in G.lava else "/".join(CH[a] for a in P[(x, y)])
                                  for x in range(1, 5)), "    ",
              " ".join("  ####  " if (x, y) in G.walls else "{: .4f}".format(V[(x, y)])
                       for x in range(1, 5)))
    out["b"][gs] = dict(v_start=V[(1, 1)], iters_exact=k, max_err_vs_srl=max_err,
                        values={key(s): V[s] for s in G.states},
                        policy={key(s): P[s] for s in P}, q_start=qs, disagree=disagree)

# Deterministic shortest-path return from the start (6 moves, 5 step costs then +0.9).
for g in (1.0, 0.95, 0.9, 0.7):
    det = -0.1 * sum(g ** i for i in range(5)) + 0.9 * g ** 5
    print("deterministic 6-move return, gamma={}: {:.6f}".format(g, det))

# ---------------------------------------------------------------- (c): per-sweep changes
print("\n(c) iterations by delta (simple_rl):",
      {d: R1["c"][d]["iterations"] for d in R1["c"]})
hist = R1["a"]["v_init_history"]
print("    V(start) by iteration (delta=1e-4 run):", [round(v, 6) for v in hist])

# ---------------------------------------------------------------- (d): enclosed start
D = Grid(4, 4, [(4, 4)], [], [(1, 2), (2, 1), (2, 2)])
print("\n(d) transitions out of the start:", {a: D.T[(1, 1), a] for a in ACTIONS})
V, k = D.solve(0.95)
print("    exact V*(start) = {:.12f}  (closed form -0.1/(1-0.95) = {:.12f})".format(
    V[(1, 1)], -0.1 / (1 - 0.95)))
kstop = 1 + math.ceil(math.log(1e-4 / 0.1) / math.log(0.95))
print("    predicted stopping iteration: k = {}  (k-1 >= ln(1000)/ln(1/0.95) = {:.4f})".format(
    kstop, math.log(1000) / math.log(1 / 0.95)))
for kk in (kstop - 1, kstop):
    print("      k={}: change 0.1*0.95^(k-1) = {:.6e},  V_k = -2(1-0.95^k) = {:.10f},  "
          "V_k - V* = {:.6e}".format(kk, 0.1 * 0.95 ** (kk - 1), -2 * (1 - 0.95 ** kk),
                                     2 * 0.95 ** kk))
print("    simple_rl: iterations = {}, V(start) = {:.10f}".format(R1["d"]["iterations"],
                                                                 R1["d"]["v_init"]))
print("    error bound gamma/(1-gamma)*last change = {:.6e}".format(
    0.95 / 0.05 * R1["d"]["last_change"]))
maxerr = max(abs(V[s] - R1["d"]["values"][key(s)]) for s in D.states if s != (1, 1))
print("    other states: max |V_srl - V*| = {:.2e}".format(maxerr))
for y in range(4, 0, -1):
    print("      ", " ".join("  ####  " if (x, y) in D.walls else "{: .4f}".format(V[(x, y)])
                             for x in range(1, 5)))
out["d"] = dict(v_star_start=V[(1, 1)], k_pred=kstop, values={key(s): V[s] for s in D.states})

# ---------------------------------------------------------------- (e): dense vs sparse sweep cost
print("\n(e) one Bellman sweep, pure Python: dense sum over all s' vs. only the successors")
out["e"] = {}
for n in (5, 10, 15, 20, 25):
    Gn = Grid(n, n, [(3, 3)], [(3, 2)], [(2, 2)])
    S = Gn.states
    idx = {s: i for i, s in enumerate(S)}
    dense = {(s, a): [0.0] * len(S) for s in S for a in ACTIONS}
    for (s, a), d in Gn.T.items():
        for s2, p in d.items():
            dense[s, a][idx[s2]] = p
    Rv = [Gn.R(s2) for s2 in S]
    V = [0.0] * len(S)

    def dense_sweep():
        for i, s in enumerate(S):
            if Gn.terminal(s):
                continue
            best = -1e18
            for a in ACTIONS:
                row = dense[s, a]
                tot = 0.0
                for j in range(len(S)):                       # every s' in S
                    tot += row[j] * (Rv[j] + 0.95 * V[j])
                best = tot if tot > best else best
            V[i] = best

    def sparse_sweep():
        for i, s in enumerate(S):
            if Gn.terminal(s):
                continue
            best = -1e18
            for a in ACTIONS:
                tot = 0.0
                for s2, p in Gn.T[s, a].items():              # only reachable s'
                    j = idx[s2]
                    tot += p * (Rv[j] + 0.95 * V[j])
                best = tot if tot > best else best
            V[i] = best

    def timeit(f, reps):
        best = float("inf")
        for _ in range(reps):
            t = time.perf_counter()
            f()
            best = min(best, time.perf_counter() - t)
        return best

    td = timeit(dense_sweep, 3)
    ts = timeit(sparse_sweep, 20)
    print("    {:>2d}x{:<2d} |S|={:>3d}: dense {:.4f} s/sweep   sparse {:.5f} s/sweep".format(
        n, n, len(S), td, ts))
    out["e"][str(n)] = dict(n_states=len(S), dense_s=td, sparse_s=ts)

json.dump(out, open(os.path.join(RES, "p1_verify.json"), "w"), indent=1, default=str)

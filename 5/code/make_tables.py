"""
Writes the LaTeX tables of the report (tables/*.tex) straight from the JSON results, so no
number in a table is typed by hand.

    python code/make_tables.py
"""

import json
import os
import statistics

import numpy as np

from srl_setup import ROOT, RES

TAB = os.path.join(ROOT, "tables")
os.makedirs(TAB, exist_ok=True)
P1 = json.load(open(os.path.join(RES, "p1_results.json")))
V1 = json.load(open(os.path.join(RES, "p1_verify.json")))
ARROW = {"up": r"$\uparrow$", "down": r"$\downarrow$", "left": r"$\leftarrow$",
         "right": r"$\rightarrow$"}


def write(name, body):
    with open(os.path.join(TAB, name + ".tex"), "w", encoding="utf-8", newline="\n") as f:
        f.write(body.strip() + "\n")


def sci(x):
    """3 significant figures; powers of ten written out for small numbers."""
    if x == 0:
        return "0"
    if abs(x) >= 1e-3:
        return "{:.3g}".format(x)
    m, e = "{:.2e}".format(x).split("e")
    return r"${}\times10^{{{}}}$".format(m, int(e))


def num(x, d=4):
    s = "{:.{}f}".format(x, d)
    return s.replace("-", "$-$") if s.startswith("-") else s


# ---------------------------------------------------------------- P1 (b): gamma
rows = []
for g in ("0.95", "0.9", "0.7", "0.1", "0.001", "1.0"):
    r = P1["a"] if g == "0.95" else P1["b"][g]
    ex = V1["b"][g]
    srl_a = r["policy"]["1,1"]
    best = ex["policy"]["1,1"]
    if len(best) == 4:
        exact = "all tied"
    else:
        exact = ", ".join(ARROW[a] for a in best)
    horizon = r"$\infty$" if float(g) == 1 else "{:.4g}".format(1 / (1 - float(g)))
    rows.append(r"{} & {} & {} & {} & {} & {} & {} \\".format(
        g if g != "1.0" else "1", horizon, r["iterations"], num(r["v_init"]), num(ex["v_start"]),
        ARROW[srl_a], exact))
write("p1b_gamma", r"""
\begin{tabular}{lrrrrcc}
\toprule
$\gamma$ & $1/(1-\gamma)$ & Iterations & $V(s_0)$, simple\_rl & $V^*(s_0)$, exact & Action at $s_0$ & Exact best action \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
""")

# ---------------------------------------------------------------- P1 (c): delta
rows = []
final = P1["c"]["0.0001"]
for d in ("1", "0.1", "0.01", "0.001", "0.0001"):
    r = P1["c"][d]
    maxdv = max(abs(r["values"][k] - final["values"][k]) for k in final["values"])
    pdiff = sum(r["policy"][k] != final["policy"][k] for k in final["policy"]
                if final["policy"][k] != "terminal")
    rows.append(r"{} & {} & {} & {} & {} & {} \\".format(
        d, r["iterations"], sci(r["last_change"]), num(r["v_init"]), sci(maxdv), pdiff))
write("p1c_delta", r"""
\begin{tabular}{lrrrrr}
\toprule
$\delta$ & Iterations & Last sweep change & $V(s_0)$ & $\max_s|V(s)-V_{\delta=10^{-4}}(s)|$ & Arrows that differ \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
""")

# ---------------------------------------------------------------- P1 (e): timing
rows = []
for n in ("5", "10", "15", "20", "25"):
    e = P1["e"][n]
    it = statistics.median(e["iterations"])
    rows.append(r"${0}\times{0}$ & {1} & {2:g} & {3:.3f} & {4:.3f} & {5:.3f} & {6:.2f} \\".format(
        n, e["n_states"], it, e["took_median"], e["build_median"], e["sweep_median"],
        1000 * e["took_median"] / e["n_states"]))
write("p1e_timing", r"""
\begin{tabular}{lrrrrrr}
\toprule
Grid & $|S|$ & Iterations & Total time (s) & Building $\hat T$ (s) & VI sweeps (s) & ms per state \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
""")

ns = [P1["e"][n]["n_states"] for n in P1["e"]]
fits = {k: float(np.polyfit(np.log(ns), np.log([P1["e"][n][k + "_median"] for n in P1["e"]]), 1)[0])
        for k in ("took", "build", "sweep")}
for k in ("dense_s", "sparse_s"):
    fits[k] = float(np.polyfit(np.log(ns), np.log([V1["e"][n][k] for n in V1["e"]]), 1)[0])
rows = []
for n in ("5", "10", "15", "20", "25"):
    v = V1["e"][n]
    rows.append(r"${0}\times{0}$ & {1} & {2:.2f} & {3:.4f} \\".format(
        n, v["n_states"], 1000 * v["sparse_s"], v["dense_s"]))
rows.append(r"\midrule" + "\n" + r"Fitted exponent $b$ in $t\propto|S|^b$ & & {:.2f} & {:.2f} \\".format(
    fits["sparse_s"], fits["dense_s"]))
write("p1e_dense", r"""
\begin{tabular}{lrrr}
\toprule
Grid & $|S|$ & Sparse sweep (ms) & Dense sweep (s) \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
""")
json.dump(fits, open(os.path.join(RES, "p1_fits.json"), "w"), indent=1)
print("P1 fits:", fits)

# ---------------------------------------------------------------- P2 tables
p2 = os.path.join(RES, "p2_results.json")
if os.path.exists(p2):
    P2 = json.load(open(p2))
    LABEL = {"default": r"default",
             "eps_0": r"$\varepsilon=0$", "eps_0.01": r"$\varepsilon=0.01$",
             "eps_0.5": r"$\varepsilon=0.5$", "eps_0.99": r"$\varepsilon=0.99$",
             "eps_1": r"$\varepsilon=1$", "alpha_0.01": r"$\alpha=0.01$",
             "alpha_0.5": r"$\alpha=0.5$", "alpha_0.99": r"$\alpha=0.99$",
             "softmax": r"softmax exploration", "anneal": r"annealing on",
             "blocked": r"start walled in"}

    def pct(x):
        return r"{:.0f}\%".format(100 * x)

    GE = json.load(open(os.path.join(RES, "p2_greedy_eval.json")))

    def table(name, keys, with_random=True):
        rows = []
        for k in keys:
            q = P2["runs"][k]["n50_summary"]["q"]
            steps = "--" if q["late_goal_steps"] is None else "{:.0f}".format(q["late_goal_steps"])
            greedy = pct(GE[k]["goal"]) if k in GE else "--"
            rows.append(r"{} & {} $\pm$ {:.0f} & {} & {} & {} & {} & {} \\".format(
                LABEL[k], num(q["final_cum_mean"], 0), q["final_cum_ci"], pct(q["late_goal_rate"]),
                pct(q["late_lava_rate"]), pct(q["late_timeout_rate"]), steps, greedy))
        if with_random:
            rr = [P2["runs"][k]["n50_summary"]["random"] for k in keys]
            m = np.mean([r["final_cum_mean"] for r in rr])
            g = np.mean([r["late_goal_rate"] for r in rr])
            l = np.mean([r["late_lava_rate"] for r in rr])
            t = np.mean([r["late_timeout_rate"] for r in rr])
            rows.append(r"\midrule" + "\n" + r"Random agent (pooled) & {} & {} & {} & {} & -- & -- \\".format(
                num(m, 0), pct(g), pct(l), pct(t)))
        head = "\n".join([
            r"\begin{tabular}{lrrrrrr}",
            r"\toprule",
            r" & & \multicolumn{4}{c}{Last 10 of the 60 episodes} & Frozen greedy \\",
            r"\cmidrule(lr){3-6}",
            r"Setting & Cum.\ reward, ep.\ 60 & Goal & Lava & Time-out & Steps to goal & reaches goal \\",
            r"\midrule", ""])
        write(name, head + "\n".join(rows) + "\n" + r"\bottomrule" + "\n" + r"\end{tabular}" + "\n")

    table("p2b_epsilon", ["eps_0", "eps_0.01", "default", "eps_0.5", "eps_0.99", "eps_1"])
    table("p2c_alpha", ["alpha_0.01", "default", "alpha_0.5", "alpha_0.99"])
    table("p2d_explore", ["default", "softmax"])
    table("p2e_anneal_agent", ["default", "anneal"], with_random=False)
    table("p2f_blocked", ["blocked"])

    # learning-mode replay (part e)
    L = P2["learning"]
    rows = []
    for blk in L["constant"]:
        c, a = L["constant"][blk], L["anneal"][blk]
        rows.append(r"{} & {} & {:.1f} & {:.3f} & {} & {:.1f} & {:.3f} \\".format(
            blk.replace("-", "--"), pct(c["goal_rate"]), c["goal_steps"], c["epsilon_end"],
            pct(a["goal_rate"]), a["goal_steps"], a["epsilon_end"]))
    write("p2e_learning", r"""
\begin{tabular}{lrrrrrr}
\toprule
 & \multicolumn{3}{c}{Constant $\varepsilon,\alpha$} & \multicolumn{3}{c}{Annealing on} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}
Episodes & Goal & Steps to goal & $\varepsilon$ at end & Goal & Steps to goal & $\varepsilon$ at end \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
""")
    print("P2 tables written")
print("tables in", TAB)

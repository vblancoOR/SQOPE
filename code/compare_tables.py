"""Tables and figure of the computational comparison, from results/compare.csv.

    python compare_tables.py [file]        writes results/tables/{sizes,features,ablation}.tex and profile.tex (TikZ)
The gap of each approach is measured with its own bound and its own best solution. "Cost" is the difference between
its best solution and the best one of all the approaches with the same model. In the heads, B&C is the branch and cut, MOSEK+
is MOSEK with our inequalities, and the ablations are (i) separability inequalities only at integer solutions, (ii) no policies
obtained from the relaxation, and (iii) no separation in groups.
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "results", "tables")
NAMES = {"branch and cut": "Branch-and-cut", "MOSEK": "MOSEK", "MOSEK + cuts": "MOSEK with cuts", "big-M in Gurobi": "Gurobi", "cones": "Cones",
         "no separability cuts": "Only at integer solutions", "no dual directions": "No policies from the relaxation", "no groups": "No groups"}
HEADS = {"branch and cut": "B\\&C", "MOSEK + cuts": "MOSEK$^+$", "no separability cuts": "(i)", "no dual directions": "(ii)", "no groups": "(iii)"}
DATA = {"synthetic": "Synthetic", "ieee": "E-commerce fraud", "nyc": "Building complaints"}
SOLVERS = ["branch and cut", "MOSEK", "MOSEK + cuts", "big-M in Gurobi"]
STYLE = {"branch and cut": "blue!60!black,thick", "MOSEK": "red!70!black,thick,dashed", "MOSEK + cuts": "orange!85!black,thick,dash dot",
         "big-M in Gurobi": "black!65,thick,densely dotted"}
MODEL = ["data", "k", "shifts", "lanes", "K"]


def load(file):
    d = pd.read_csv(file)
    d = d[d.error.isna() & d.gap.notna()]
    d = d[d.seconds == d.seconds.max()].drop_duplicates(MODEL + ["method"], keep="last").copy()
    d["best"] = d.groupby(MODEL)["obj"].transform("min")
    d["cost"] = 100 * (d.obj / d.best - 1)
    d["solved"] = d.gap <= .1001
    d["order"] = d.data.map({k: i for i, k in enumerate(DATA)})
    wrong = d[d.lb > d.best * (1 + 1e-4)]
    if len(wrong):
        print("WARNING: bounds larger than the best cost\n", wrong[MODEL + ["method", "lb", "obj", "best"]].to_string())
    return d


def complete(d, methods):
    """Only the models that all these approaches have finished, so that the averages are comparable."""
    d = d[d.method.isin(methods)]
    return d[d.groupby(MODEL).method.transform("nunique") == len(methods)]


def table(d, methods, by, heads, value):
    """One row for each value of by, and gap, solved and cost of each approach."""
    n = len(methods)
    lines = ["\\begin{tabular}{@{}" + "l" * len(heads) + "r" * (3 * n) + "@{}}", "\\toprule"]
    g = [f"\\multicolumn{{{n}}}{{c}}{{{t}}}" for t in ("Gap (\\%)", "Solved", "Cost (\\%)")]
    lines.append(" & " * len(heads) + " & ".join(g) + "\\\\")
    k = len(heads)
    lines.append("".join(f"\\cmidrule(lr){{{k + 1 + i * n}-{k + (i + 1) * n}}}" for i in range(3)))
    lines.append(" & ".join(heads + [HEADS.get(m, NAMES[m]) for m in methods] * 3) + "\\\\")
    last = None
    for v, x in d.groupby(by, sort=True):
        h = value(v, x)
        if h[0] != last and (last is None or len(by) > 1):
            lines.append("\\midrule")
        a = x.groupby("method")
        gap, sol, cost = a.gap.mean(), a.solved.sum(), a.cost.mean()
        lines.append(" & ".join([h[0] if h[0] != last else "", *h[1:], *(f"{gap[m]:.1f}" for m in methods), *(f"{sol[m]}" for m in methods),
                                 *(f"{cost[m]:.1f}" for m in methods)]) + "\\\\")
        last = h[0]
    return "\n".join(lines + ["\\bottomrule", "\\end{tabular}", ""])


def steps(x, y, fx, fy):
    pts, last = [], None
    for a, b in zip(x, y):
        if last is not None:
            pts.append((fx(a), fy(last)))
        pts.append((fx(a), fy(b)))
        last = b
    return " -- ".join(f"({a:.3f},{b:.3f})" for a, b in pts)


def profile(d, limit):
    """Share of the models solved within a time (left), and with a final gap of at most a value (right)."""
    W, H, t0 = 6., 3.6, 1.
    fx = lambda t: W * np.log10(max(t, t0) / t0) / np.log10(limit / t0)
    out = ["\\begin{tikzpicture}[font=\\scriptsize]"]
    for s, (title, col) in enumerate((("time (seconds)", "time"), ("final gap (\\%)", "gap"))):
        out.append(f"\\begin{{scope}}[xshift={s * 8.2}cm]")
        out.append(f"\\draw (0,0) rectangle ({W},{H});")
        ticks = [(fx(t), f"{t:g}") for t in [1, 10, 100, 1000, 3600] if t <= limit] if col == "time" else [(W * v / 100, str(v)) for v in range(0, 101, 20)]
        out += [f"\\draw ({x:.3f},0) -- ++(0,-0.07) node[below] {{${t}$}};" for x, t in ticks]
        out += [f"\\draw (0,{H * v / 100:.3f}) -- ++(-0.07,0) node[left] {{${v}$}};" for v in range(0, 101, 20)]
        out.append(f"\\node at ({W / 2},-0.65) {{{title}}};")
        if s == 0:
            out.append(f"\\node[rotate=90] at (-0.75,{H / 2}) {{models (\\%)}};")
        for m in SOLVERS:
            x = d[d.method == m]
            if not len(x):
                continue
            v = np.sort(np.where(x.solved, np.minimum(x.time, limit), np.inf) if col == "time" else x.gap.clip(0, 100))
            v = v[np.isfinite(v)]
            grid = np.r_[t0 if col == "time" else 0., v, limit if col == "time" else 100.]
            share = [100 * (v <= g).sum() / len(x) for g in grid]
            out.append(f"\\draw[{STYLE[m]}] {steps(grid, share, fx if col == 'time' else lambda g: W * g / 100, lambda y: H * y / 100)};")
        out.append("\\end{scope}")
    x = 0.
    for m in SOLVERS:
        out.append(f"\\draw[{STYLE[m]}] ({x:.1f},{H + .45}) -- ++(0.6,0) node[right,black] {{{NAMES[m]}}};")
        x += 3.6
    return "\n".join(out + ["\\end{tikzpicture}", ""])


def main(file):
    d = load(file)
    os.makedirs(OUT, exist_ok=True)

    def write(name, text):
        with open(os.path.join(OUT, name + ".tex"), "w") as f:
            f.write(text)
        print("\n%", name + ".tex\n" + text)
    shifts = lambda v, x: "all" if v == 999 else str(v)
    a = complete(d[(d.K == 0)], SOLVERS)
    if len(a):
        for l, x in a.groupby("lanes"):
            write(f"sizes_{l}", table(x, SOLVERS, ["order", "shifts"], ["Dataset", "Shifts", "$N$"],
                                      lambda v, y: (list(DATA.values())[v[0]], shifts(v[1], y), f"{y.N.mean():,.0f}")))
        write("profile", profile(a, d.seconds.max()))
    few = ["cones", "branch and cut", "MOSEK"]
    b = complete(d[(d.K > 0) & (d.lanes == 1)], few)
    if len(b):
        write("features", table(b, few, ["order", "K", "shifts"], ["Dataset", "$K$", "Shifts"],
                                lambda v, y: (list(DATA.values())[v[0]], str(v[1]), shifts(v[2], y))))
    ab = ["branch and cut", "no separability cuts", "no dual directions", "no groups"]
    c = complete(d[(d.K == 0) & (d.lanes == 1) & (d.shifts == 20)], ab)
    if len(c):
        write("ablation", table(c, ab, ["order"], ["Dataset"], lambda v, y: (list(DATA.values())[v[0]],)))
    print("\nModels with results:", len(d.groupby(MODEL)), " Rows:", len(d), " Machines:", ", ".join(d.machine.dropna().unique()))
    print("Largest time over the limit (seconds):", round((d.time - d.seconds).max()))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "results", "compare.csv"))

"""Computational performance of the approaches that solve the model exactly.

    MOSEK               mixed-integer exponential-cone model with big-M constraints
    MOSEK + cuts        the same model with the separability inequalities found at the root of the branch and cut
    big-M in Gurobi     the same model with linearized cones, to separate the effect of the solver
    branch and cut      formulation without big-M constraints (branchcut.py), and without some of its elements
    cones               branch and bound on the direction of the score (cones.py), for few features and one lane

All of them start from the same policy (local search) and have the same time limit, two threads, and a relative gap of 0.1%.
Rows are saved in results/compare.csv as they finish, and the finished ones are skipped, so it can be stopped and continued.

    python compare.py [processes] [--without-fraud]
    python compare.py check                      # licenses and small instances where all the approaches must agree
    python compare.py count [--without-fraud]    # number of missing runs
    python compare.py tables                     # results/tables/*.tex
The time limit is in SQOPE_SECONDS (3600 seconds by default).
"""
import os
import sys

import methods as M                                  # sets one thread per process
import dataclasses
import platform
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
FILE = os.environ.get("SQOPE_COMPARE", os.path.join(RES, "compare.csv"))
SECONDS = float(os.environ.get("SQOPE_SECONDS", 3600))
THREADS, GAP, EVALS = 2, 1e-3, 1500
ALL = 999                                            # all the training shifts
SOLVERS = ["branch and cut", "MOSEK", "MOSEK + cuts", "big-M in Gurobi"]
ABLATION = ["no separability cuts", "no dual directions", "no groups"]
KEY = ["data", "k", "shifts", "lanes", "K", "method"]


def machine():
    try:
        return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip() or platform.machine()
    except OSError:
        return platform.machine()


def problem(data, k, shifts, lanes, K, C):
    import ieee, nyc, synthetic
    from branchcut import two_lanes
    if data == "synthetic":
        I, st = synthetic.generate(1000 + int(k), 1, 1)[0], synthetic.setting()
    elif data == "nyc":
        I, st = nyc.instance(str(k), 250)[0], nyc.setting()
    else:
        I, _, lv = ieee.instance(int(k), "amount")
        st = ieee.setting(lv)
    I = M.window(I, 0, shifts) if shifts < I.T else I
    par = two_lanes(st.par) if lanes == 2 else st.par
    return I, st, dataclasses.replace(par, C=C, K=K or None)


def solve(I, q, h, method, tlim):
    """Lower bound, best objective value and information of an approach, from the policy h."""
    from branchcut import BranchCut
    t0, start = time.time(), h.info["obj"]
    d = h.beta / np.linalg.norm(h.beta)
    if method in ("branch and cut", *ABLATION):
        r = BranchCut(I, q, THREADS).solve(d, tlim, gap=GAP, sep=method != "no separability cuts", heur=method != "no dual directions",
                                           small=10**9 if method == "no groups" else 300)
        return dict(lb=r["lb"], obj=r["obj"], nodes=r["nodes"], relax=r["relax"], root=r["root"], root_time=r["root_time"],
                    separability=r["sep"], capacity=r["cap"], learning=r["opt"], improvements=r["heur"])
    if method == "cones":
        from cones import BB
        r = BB(I, q).solve(start, GAP, tlim, K=min(q.K or I.p, I.p), thr=THREADS)
        return dict(lb=r["lb"], obj=min(start, r["ub"]), nodes=r["nodes"])
    if method == "big-M in Gurobi":
        from bigm import solve_bigm
        r = solve_bigm(I, q, h, tlim, THREADS, GAP)
        obj = start
        if r["beta"] is not None and np.linalg.norm(r["beta"]) > 1e-9:      # exact cost of its score
            obj = min(obj, BranchCut(I, q, 1).ex(r["beta"] / np.linalg.norm(r["beta"])))
        return dict(lb=r["lb"], obj=min(obj, max(r["obj"], r["lb"])), nodes=r["nodes"])
    from sqope import solve_sqope
    cuts, extra = [], {}
    if method == "MOSEK + cuts":                                            # the root has at most a fifth of the time
        b = BranchCut(I, q, THREADS)
        r = b.solve(d, .4 * tlim, gap=GAP, tree=False)
        first = np.unique(b.inv, return_index=True)[1]                      # one case of each group of equal cases
        at = lambda c: [int(first[i % b.n] + I.N * (i // b.n)) for i in c]
        cuts = [(at(S), at(D), J) for S, D, J in b.active]
        extra = dict(relax=r["relax"], root=r["root"], root_time=r["root_time"], separability=len(cuts))
        if r["obj"] < start - 1e-7:
            h = b.ex.policy(b.dir)
            start = h.info["obj"]
        if r["root"] >= start * (1 - GAP):
            return dict(lb=min(r["root"], start), obj=start, nodes=0, **extra)
    left = max(1., tlim - (time.time() - t0))
    p = solve_sqope(I, dataclasses.replace(q, time_limit=left, threads=THREADS, mip_gap=GAP, polish=False), warm=h, cuts=cuts)
    return dict(lb=max(p.info["bound"], extra.get("root", -np.inf)), obj=min(start, p.info["obj"]), nodes=p.info["nodes"], **extra)


def job(a, seconds=None):
    data, k, shifts, lanes, K, method, C = a
    seconds = seconds or SECONDS
    row = dict(data=data, k=k, shifts=shifts, lanes=lanes, K=K, method=method, C=C, seconds=seconds)
    out = dict.fromkeys(["T", "N", "p", "start", "start_time", "lb", "obj", "gap", "time", "nodes", "relax", "root", "root_time",
                         "separability", "capacity", "learning", "improvements", "threads", "machine", "error"], np.nan)
    try:
        I, st, q = problem(data, k, shifts, lanes, K, C)
        t0 = time.time()
        np.random.seed(0)
        h = M.fit_sqope(I, C, st, q, EVALS)
        q = dataclasses.replace(q, norm_bound=h.info["norm_bound"])
        out.update(T=I.T, N=I.N, p=I.p, start=h.info["obj"], start_time=time.time() - t0, threads=THREADS, machine=machine())
        t0 = time.time()
        r = solve(I, q, h, method, seconds)
        r["lb"] = min(max(r["lb"], 0.), r["obj"])                           # the cost is never negative
        out.update(r, gap=100 * (1 - r["lb"] / r["obj"]), time=time.time() - t0, error="")
    except Exception as e:                                                  # the other runs continue, and this one is tried again
        out["error"] = f"{type(e).__name__}: {e}"[:200].replace("\n", " ")
    return dict(row, **out)


# ------------------------------------------------------------------ runs
def instances(fraud=True):
    """Five instances of each dataset, with the parameter C selected in the experiments of the paper."""
    f = lambda name, cond: pd.read_csv(os.path.join(RES, name)).query("method == 'SQOPE'").query(cond)
    S = [("synthetic", int(r.instance), float(r.C)) for r in f("synthetic.csv", "scenario == 'both' and instance < 5").itertuples()]
    Y = [("nyc", int(r.boro), float(r.C)) for r in f("nyc_2016_2019.csv", "first_day == 250").itertuples()][:5]
    F = [("ieee", int(r.first_day), float(r.C)) for r in f("ieee.csv", "times == 'amount'").itertuples()][:5] if fraud else []
    return [x for i in range(5) for D in (S, Y, F) for x in D[i:i + 1]]


def jobs(fraud=True):
    """In blocks with one instance of each dataset, so that the results are balanced if the runs are stopped."""
    out, base = [], instances(fraud)
    n = 3 if fraud else 2
    for i in range(0, len(base), n):
        for shifts in (5, 10, 20, ALL):
            for data, k, C in base[i:i + n]:
                out += [(data, k, shifts, lanes, 0, m, C) for lanes in (1, 2) for m in SOLVERS]
                if shifts == 20:
                    out += [(data, k, shifts, 1, 0, m, C) for m in ABLATION]
                if shifts in (20, ALL):
                    out += [(data, k, shifts, 1, K, m, C) for K in (2, 3) for m in ("cones", "branch and cut", "MOSEK")]
    return out


def key(row):
    return tuple(str(x) for x in row)


def missing(todo):
    if not os.path.exists(FILE) or not os.path.getsize(FILE):
        return todo
    d = pd.read_csv(FILE)
    d = d[(d.seconds == SECONDS) & d.error.isna()]
    done = {key(r) for r in d[KEY].itertuples(index=False)}
    return [j for j in todo if key(j[:6]) not in done]


def prepare(fraud):
    """The caches of the data and the compiled library are written before the processes start."""
    import cones, nyc                                                       # noqa: F401
    nyc.prepare()
    if fraud:
        import ieee
        ieee.prepare()


def run(processes, fraud):
    prepare(fraud)
    todo, t0, bad = missing(jobs(fraud)), time.time(), 0
    print(time.strftime("%d %b %H:%M"), len(todo), "runs are missing,", processes, "processes, at most",
          round(len(todo) * (SECONDS + 60) / processes / 3600, 1), "hours", flush=True)
    with ProcessPoolExecutor(processes) as ex:
        for n, f in enumerate(as_completed([ex.submit(job, j) for j in todo]), 1):
            r = f.result()
            M.save(FILE, [r])
            if r["error"]:
                bad += 1
                print("ERROR", *[r[c] for c in KEY], r["error"], flush=True)
            if n % 10 == 0 or n == len(todo):
                print(time.strftime("%d %b %H:%M"), f"{n} of {len(todo)}, {(time.time() - t0) / 3600:.1f} hours", flush=True)
    print("All the runs are finished." if not bad else f"{bad} runs failed. Run it again to repeat them.")
    return bad == 0


def check(processes):
    """The five approaches in small instances: the bounds cannot exceed the best cost, and the solved ones must agree."""
    prepare(False)
    todo = [("synthetic", k, 3, lanes, K, m, .1) for k in (0, 1) for lanes in (1, 2) for K in (0, 2)
            for m in SOLVERS + (["cones"] if lanes == 1 and K else [])]
    with ProcessPoolExecutor(processes) as ex:
        d = pd.DataFrame(ex.map(job, todo, [60.] * len(todo)))
    good = (d.error == "").all()
    for (k, lanes, K), g in d.groupby(["k", "lanes", "K"]):
        best = g.obj.min()
        ok = (g.error == "").all() and (g.lb <= best * (1 + 1e-5) + 1e-6).all() and (g[g.gap <= .1001].obj <= best * (1 + 1.1e-3)).all()
        good = good and ok
        print(f"instance {k}, lanes {lanes}, K {K or '-'}, N {g.N.max():.0f}: best {best:.3f},",
              ", ".join(f"{r.method} [{r.lb:.2f}, {r.obj:.2f}] {r.time:.0f} s" for r in g.itertuples()), "ok" if ok else "ERROR")
    for e in d.error[d.error != ""].unique():
        print("ERROR", e)
    print("CHECK PASSED" if good else "CHECK FAILED")
    return good


if __name__ == "__main__":
    fraud = "--without-fraud" not in sys.argv
    arg = [a for a in sys.argv[1:] if not a.startswith("--")]
    default = max(1, (os.cpu_count() or 2) // 4)
    if arg[:1] == ["check"]:
        sys.exit(0 if check(int(arg[1]) if len(arg) > 1 else default) else 1)
    if arg[:1] == ["count"]:
        print(len(missing(jobs(fraud))), "of", len(jobs(fraud)), "runs are missing")
    elif arg[:1] == ["tables"]:
        import compare_tables
        compare_tables.main(FILE)
    else:
        sys.exit(0 if run(int(arg[0]) if arg else default, fraud) else 1)

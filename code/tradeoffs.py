"""Managerial trade-offs: size of the team, staffing cost, number of features and bursts. The
parameter C is the one selected in the base case (results/nyc_2016_2019.csv and results/ieee.csv).
Rows are saved as they finish, and the finished ones are skipped.

    python tradeoffs.py [processes]
    python tradeoffs.py check          # repeats some results of the paper
"""
import csv
import dataclasses
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

from methods import assess, fit, run_instance            # sets one thread per process
import ieee
import nyc
import synthetic
import numpy as np
import pandas as pd

RES = nyc.RES
FILES = {"real": os.path.join(RES, "tradeoffs.csv"), "bursts": os.path.join(RES, "bursts.csv")}
COMPARED = ["net value per hour", "congestion index", "SQOPE"]
EVALS_K = 60000          # sparse scores need a longer search (also used with all the features, K = 99)


def job(a):
    data, group, first_day, change, level, method, C, r_base = a
    np.random.seed(0)
    if data == "nyc":
        tr, te = nyc.instance(group, first_day)
        st = nyc.setting()
    else:
        tr, te, log_value = ieee.instance(first_day, "amount")
        st = ieee.setting(log_value)
    par, evals = st.par, None
    if change == "team":
        par = dataclasses.replace(par, r_fixed=max(1, int(level * r_base + .5)))
    elif change == "h":
        par = dataclasses.replace(par, h=level * par.h)
    elif change == "K":
        par, evals = dataclasses.replace(par, K=int(level)), EVALS_K
    pol = fit(method, tr, C, st, par, evals)
    e = assess(pol, te, par)
    beta = pol[0].beta
    return [dict(data=data, group=group, first_day=first_day, change=change, level=level, method=method, C=C,
                 r=pol[0].r, cost=e["cost_per_shift"], loss=e["cost_per_shift"] - par.h * pol[0].r,
                 limit=e["P_B_ge_b"], reviewed=e["reviewed"] / te.T, positives=e["positives_reviewed"] / te.T,
                 work=e["work_mean"], features=np.nan if beta is None else np.count_nonzero(beta),
                 objective=pol[0].info["obj"])]


def job_bursts(a):
    q, k = a
    tr, te = synthetic.generate(1000 + k, 1, 1, q=q)
    W = np.bincount(tr.t, tr.s, tr.T)                    # work of all the cases, per shift
    return [dict(q=q, instance=k, work_mean=W.mean(), work_sd=W.std(), **r)
            for r in run_instance(tr, te, synthetic.setting(), ["net value", *COMPARED])]


def run(ex, function, jobs, file):
    with open(file, "a", newline="") as f:
        w, empty = None, f.tell() == 0
        for k in as_completed([ex.submit(function, j) for j in jobs]):
            for row in k.result():
                if w is None:
                    w = csv.DictWriter(f, list(row))
                    if empty:
                        w.writeheader()
                w.writerow(row)
            f.flush()


def progress():
    for f in FILES.values():
        if os.path.exists(f):
            print(os.path.basename(f), len(pd.read_csv(f)), "rows")


def finished(file, columns):
    return {tuple(map(str, r)) for r in pd.read_csv(file)[columns].values} if os.path.exists(file) else set()


def check(processes):
    """Repeats some results of the paper on this computer, in about one minute."""
    nyc.prepare()
    base = pd.read_csv(os.path.join(RES, "nyc_2016_2019.csv")).assign(data="nyc").rename(columns={"boro": "group"})
    b = pd.concat([base[(base.first_day == 370) & base.method.isin(COMPARED[:2])],
                   base[(base.first_day == 130) & (base.group == 5) & (base.method == "SQOPE")]])
    if os.path.exists(os.path.join(ieee.DATA, "train_transaction.csv")):
        ieee.prepare()
        f = pd.read_csv(os.path.join(RES, "ieee.csv")).assign(data="ieee", group=0)
        b = pd.concat([b, f[(f.times == "amount") & (f.first_day == 135) & f.method.isin(COMPARED)]])
    jobs = [(x.data, str(x.group), x.first_day, "h", 1., x.method, x.C, 0) for x in b.itertuples()]
    with ProcessPoolExecutor(processes) as ex:
        new = [r[0]["cost"] for r in ex.map(job, jobs)]
    b = b.assign(here=new)[["data", "group", "first_day", "method", "cost", "here"]]
    print(b.to_string(index=False))
    gap = ((b.here - b.cost).abs() / b.cost).max()
    print(f"Largest relative difference with the paper: {gap:.1e}")
    print("CHECK PASSED" if gap < 1e-6 else "CHECK FAILED: this computer does not give the results of the paper")
    sys.exit(int(gap >= 1e-6))


if __name__ == "__main__":
    if sys.argv[1:2] == ["check"]:
        check(int(sys.argv[2]) if len(sys.argv) > 2 else None)
    nyc.prepare()                                        # the cache is written once, before the processes start
    base = pd.read_csv(os.path.join(RES, "nyc_2016_2019.csv")).assign(data="nyc").rename(columns={"boro": "group"})
    if os.path.exists(os.path.join(ieee.DATA, "train_transaction.csv")):
        ieee.prepare()
        f = pd.read_csv(os.path.join(RES, "ieee.csv"))
        base = pd.concat([f[f.times == "amount"].assign(data="ieee", group=0), base])
    team = base[base.method == "SQOPE"].set_index(["data", "group", "first_day"]).r
    jobs = []
    for change, levels, methods in (("team", [1., .5, .75, 1.25, 1.5], COMPARED), ("h", [.5, 2.], COMPARED),
                                    ("K", [3., 5., 10., 99.], ["SQOPE"])):
        jobs += [(b.data, str(b.group), b.first_day, change, x, m, b.C, int(team[b.data, b.group, b.first_day]))
                 for x in levels for m in methods for b in base[base.method == m].itertuples()]
    done = finished(FILES["real"], ["data", "group", "first_day", "change", "level", "method"])
    jobs = [j for j in jobs if tuple(map(str, j[:6])) not in done]
    done = finished(FILES["bursts"], ["q", "instance"])
    bursts = [(q, k) for q in (.3, .15, .075) for k in range(40) if (str(q), str(float(k))) not in done]
    print(len(bursts), "synthetic instances and", len(jobs), "runs on real data are missing", flush=True)
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else None) as ex:
        run(ex, job_bursts, bursts, FILES["bursts"])
        run(ex, job, jobs, FILES["real"])
    progress()

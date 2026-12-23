"""Validity of the service levels: share of test shifts at the limit on the backlog for several
values of rho, alpha and b, with the parameter C selected in the base case (results/nyc_2016_2019.csv
and results/ieee.csv). Rows are saved as they finish, and the finished ones are skipped.

    python validity.py [processes]
"""
import csv
import dataclasses
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

from methods import fit                                  # sets one thread per process
import ieee
import nyc
import numpy as np
import pandas as pd
from sqope import evaluate, shift_work, stationary_tail

RES = nyc.RES
FILE = os.path.join(RES, "validity.csv")
#          rho, alpha, factor of b (one change at a time)
CONFIGS = [(.5, .05, 1), (.75, .05, 1), (.9, .05, 1), (0, .05, 1), (.25, .05, 1), (.5, .01, 1),
           (.5, .1, 1), (.5, .05, .5), (.5, .05, 2)]
COMPARED = ["net value per hour", "congestion index", "SQOPE"]


def job(a):
    data, group, first_day, (rho, alpha, factor), method, C = a
    np.random.seed(0)
    if data == "nyc":
        tr, te = nyc.instance(group, first_day)
        st = nyc.setting()
    else:
        tr, te, log_value = ieee.instance(first_day, "amount")
        st = ieee.setting(log_value)
    par = dataclasses.replace(st.par, robust=rho, alpha=alpha, b=factor * st.par.b)
    pol, score = fit(method, tr, C, st, par)
    res = []
    for d in (tr, te):
        if score is not None:
            z = score(d)
            pol.scorer = lambda X: z
        res.append((evaluate(pol, d, par), shift_work(d, pol.route(d.X)[0])))
    (e1, W1), (e2, W2) = res
    cap = par.kappa * pol.r
    # tail of the backlog if the shifts were independent (training and test shifts)
    tail = lambda W: stationary_tail(W, cap, par.b, rng=0)[0] if W.mean() < cap else float(W.mean() > 0)
    return dict(data=data, group=group, first_day=first_day, rho=rho, alpha=alpha, b_factor=factor, method=method,
                C=C, r=pol.r, cost=e2["cost_per_shift"], limit_test=e2["P_B_ge_b"], limit_train=e1["P_B_ge_b"],
                independent_train=tail(W1), independent_test=tail(W2), work_train=W1.mean(), work_test=W2.mean())


if __name__ == "__main__":
    base = pd.read_csv(os.path.join(RES, "nyc_2016_2019.csv")).assign(data="nyc")
    base = base.rename(columns={"boro": "group"})
    path = os.path.join(RES, "ieee.csv")
    if os.path.exists(os.path.join(ieee.DATA, "train_transaction.csv")) and os.path.exists(path):
        f = pd.read_csv(path)
        base = pd.concat([f[f.times == "amount"].assign(data="ieee", group=0), base])
    done = set()
    if os.path.exists(FILE):
        done = {tuple(map(str, r)) for r in pd.read_csv(FILE)[["data", "group", "first_day", "rho", "alpha", "b_factor", "method"]]
                .astype({"rho": float, "alpha": float, "b_factor": float}).values}
    jobs = [(r.data, str(r.group), r.first_day, c, r.method, r.C) for c in CONFIGS for m in COMPARED
            for r in base[base.method == m].itertuples()]
    jobs = [j for j in jobs if (j[0], j[1], str(j[2]), *(str(float(x)) for x in j[3]), j[4]) not in done]
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else None) as ex, open(FILE, "a", newline="") as f:
        w = None
        for k in as_completed([ex.submit(job, j) for j in jobs]):
            row = k.result()
            if w is None:
                w = csv.DictWriter(f, list(row))
                if not done:
                    w.writeheader()
            w.writerow(row)
            f.flush()
    d = pd.read_csv(FILE)
    print(d.groupby(["data", "method", "rho", "alpha", "b_factor"])[["limit_test", "limit_train", "cost", "r"]].mean().round(3).to_string())

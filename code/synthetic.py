"""Synthetic instances: four scenarios with 40 instances each (table of the synthetic experiment).

    python synthetic.py [instances per scenario] [processes]
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

from methods import Setting, review_factor, run_instance, summary      # sets one thread per process
import numpy as np
import pandas as pd
from sqope import Instance, Params

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
SCENARIOS = {"neither": (0, 0), "long reviews": (0, 1), "bursts": (1, 0), "both": (1, 1)}
COMPARED = ["SVM", "cost-sensitive SVM", "net value", "net value per hour", "congestion index", "SQOPE"]


def generate(seed, bursts, long_reviews, T=180, q=.15):
    """Regular cases, and campaigns with (or without) bursts and long reviews. Half of the shifts
    are for training and half for test. A campaign appears in a shift with probability q, and its mean
    size is 6/q, so q changes the bursts and not the average work."""
    g = np.random.default_rng(seed)
    rows = []
    for t in range(T):
        n = g.poisson(25)
        c = np.zeros(n)
        if g.random() < q:
            c = np.r_[c, np.ones(g.poisson(6 / q))]                     # campaign
        if not bursts:
            c = (g.random(g.poisson(31)) < 6 / 31).astype(float)       # same mix, no bursts
        m = len(c)
        y = g.random(m) < .12
        X = g.normal(size=(m, 4))
        X[:, 0] += 1.5 * y
        X[:, 1] += .8 * y
        X[:, 2] += 3 * c                                               # reveals the campaign
        log_v = g.normal(4 + .8 * y, 1.)
        s = review_factor(g, m) * .6 * (1 + 2 * c * long_reviews)
        rows += [(t, y[i], np.exp(log_v[i]), s[i], *X[i], log_v[i]) for i in range(m)]
    A = np.array(rows)
    t = A[:, 0].astype(int)
    tr = t < T // 2
    X = A[:, 4:]
    X = (X - X[tr].mean(0)) / X[tr].std(0)
    make = lambda m, o: Instance(X[m], np.where(A[m, 1] > 0, 1, -1), A[m, 2], A[m, 3], t[m] - o, T // 2)
    return make(tr, 0), make(~tr, T // 2)


def setting():
    return Setting(Params(kappa=2, h=40, c_fa=5, delta=0, K=None, b=4, alpha=.05, robust=.5,
                          b_U=None, urgent_lane=False))


def job(a):
    name, k = a
    tr, te = generate(1000 + k, *SCENARIOS[name])
    return [dict(scenario=name, instance=k, **r) for r in run_instance(tr, te, setting(), COMPARED)]


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    with ProcessPoolExecutor(int(sys.argv[2]) if len(sys.argv) > 2 else None) as ex:
        df = pd.DataFrame([r for o in ex.map(job, [(s, k) for s in SCENARIOS for k in range(n)]) for r in o])
    if n == 40:
        df.to_csv(os.path.join(RES, "synthetic.csv"), index=False)
    for s, d in df.groupby("scenario", sort=False):
        print("\n" + s + "\n", summary(d, "instance").to_string())

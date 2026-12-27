"""SQOPE and the benchmark methods of the paper, and their evaluation on an instance.

    (B2) SVM, (B3) cost-sensitive SVM, (B4) gradient boosting, probability, (B5) net value,
    (B6) net value per hour, (B7) congestion index, and SQOPE with a linear score.

All the methods use the same exact choice of the threshold and the staffing level, with the robust
service-level condition. They only differ in the score.
"""
import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_k, "1")        # one thread per process: the experiments run in parallel

import csv
import dataclasses
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, PoissonRegressor

from gradient import WIDTHS, fit_gradient
from search import direction_search
from sqope import (Instance, Params, evaluate, fit_svm, learning_term, linear_scorer, shift_work,
                   solve_sqope, thresholds_by_enumeration)

METHODS = ["SVM", "cost-sensitive SVM", "gradient boosting", "probability", "net value",
           "net value per hour", "congestion index", "SQOPE"]


@dataclass
class Setting:
    """Parameters of an experiment: those of the organization (par) and those of the methods."""
    par: Params
    logit_iter: int = 5000
    poisson_alpha: float = 1e-3
    poisson_iter: int = 2000
    boosting_iter: int = 100
    grid: dict = field(default_factory=lambda: {"SVM": [.01, .1, 1], "SQOPE": [.1, 1, 10],
                                                "rules": [.01, .1, 1]})
    evals_selection: int = 6000           # evaluations of the search to select C
    evals_final: int = 6000               # evaluations of the search in the final fit
    mosek_time: float = 0.                # seconds of MOSEK in the final fit (0 = only the search)
    mosek_threads: int = 2
    log_value: Optional[tuple] = None     # (column of the log value, its standard deviation)

    def grid_of(self, method):
        if method == "gradient boosting":
            return [None]
        if method == "gradient training":
            return [(C, sigma) for C in self.grid["SQOPE"] for sigma in WIDTHS]
        return self.grid["SVM" if "SVM" in method else "SQOPE" if method == "SQOPE" else "rules"]


def save(file, rows):
    """Add rows to a file. It is only open while they are written, since a synchronized folder may
    replace a file that is open for a long time."""
    with open(file, "a", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        if f.tell() == 0:
            w.writeheader()
        w.writerows(rows)


def window(inst, a, b):
    """The shifts a, ..., b-1 of an instance."""
    m = (inst.t >= a) & (inst.t < b)
    return Instance(inst.X[m], inst.y[m], inst.v[m], inst.s[m], inst.t[m] - a, b - a)


def review_factor(g, n):
    """Random factor of the simulated review times: lognormal with mean one, truncated at 3, so that the
    review times are bounded (condition of the convergence theorem)."""
    return np.minimum(g.lognormal(-.125, .5, n), 3.)


# ------------------------------------------------------------------ scores and policies
def fit_rule(method, inst, C, st, par):
    """Rules that rank the cases with estimates. Returns the policy and its score function, which
    is applied to an instance because the net value uses the values v_i."""
    if method == "gradient boosting":
        clf = HistGradientBoostingClassifier(max_iter=st.boosting_iter, learning_rate=.05,
                                             max_leaf_nodes=8, min_samples_leaf=40, random_state=0)
    else:
        clf = LogisticRegression(C=C, max_iter=st.logit_iter)
    clf.fit(inst.X, inst.y == 1)

    def poisson(y):
        return PoissonRegressor(alpha=st.poisson_alpha, max_iter=st.poisson_iter).fit(inst.X, y / y.mean())

    def score(d, den):
        pr = clf.predict_proba(d.X)[:, 1]
        if method == "probability":
            return pr
        A = pr * d.v - par.c_fa * (1 - pr)                     # net value
        return A if den is None else A / np.maximum(den.predict(d.X), 1e-9)

    den = poisson(inst.s) if method in ("net value per hour", "congestion index") else None
    pol = thresholds_by_enumeration(score(inst, den), inst, par, None)
    if method == "congestion index":
        best = (pol.info["obj"], pol, den)
        for _ in range(4):
            W = shift_work(inst, score(inst, den) >= pol.tau_S)
            u = par.theta * (W - par.kappa * pol.r)
            omega = np.exp(u - u.max())                        # weights of the shifts
            den = poisson(inst.s * omega[inst.t] + 1e-12)      # congestion of each case
            pol = thresholds_by_enumeration(score(inst, den), inst, par, None)
            if pol.info["obj"] < best[0]:
                best = (pol.info["obj"], pol, den)
        _, pol, den = best
    return pol, lambda d: score(d, den)


def starting_points(inst, st, par):
    """Directions of a logistic regression, and of the logarithm of probability x value."""
    w = LogisticRegression(C=.1, max_iter=st.logit_iter).fit(inst.X, inst.y == 1).coef_[0]
    if par.K is not None and par.K < inst.p:                   # the K features with largest coefficients
        top = np.argsort(-np.abs(w))[:par.K]
        w = np.zeros(inst.p)
        w[top] = LogisticRegression(C=.1, max_iter=st.logit_iter).fit(inst.X[:, top], inst.y == 1).coef_[0]
    starts = [w]
    if st.log_value is not None:                               # also log(probability x value)
        j, sd = st.log_value
        w2 = w.copy()
        w2[j] += sd
        if par.K is None or np.count_nonzero(w2) <= par.K:
            starts.append(w2)
    return [x / np.linalg.norm(x) for x in starts]


def fit_sqope(inst, C, st, par, evals):
    """Local search on the direction of beta, from the direction of a logistic regression."""
    q = dataclasses.replace(par, C=C)
    starts = starting_points(inst, st, par)
    if len(starts) > 1:
        obj = [direction_search(inst, q, time_limit=1e9, seed=0, starts=[x], max_evals=1).info["obj"]
               for x in starts]
        starts = [starts[int(np.argmin(obj))]]
    return direction_search(inst, q, time_limit=1e9, seed=0, starts=starts, max_evals=evals)


def solve_from(start, inst, C, st, par):
    """The conic model solved with MOSEK from a feasible policy. The start is kept if the solution of
    MOSEK, with exact threshold and staffing, does not improve the objective in the training data."""
    q = dataclasses.replace(par, C=C, norm_bound=start.info["norm_bound"], time_limit=st.mosek_time,
                            threads=st.mosek_threads)
    pol = solve_sqope(inst, q, warm=start)
    info = dict(start.info, start_obj=start.info["obj"], mosek_obj=pol.info["obj"], bound=pol.info["bound"],
                nodes=pol.info["nodes"], mosek_time=pol.info["wall_time"])
    obj = pol.info["polished_operational_obj"] + learning_term(pol.beta, pol.beta0, inst, q)
    if obj < start.info["obj"] - 1e-7:
        start, info["obj"] = pol, obj
    info["gap"] = (info["obj"] - info["bound"]) / max(abs(info["obj"]), 1e-9)
    start.info = info
    return start


def fit(method, inst, C, st, par=None, evals=None, final=True):
    """Policy of a method. Returns (policy, score function or None if the policy has its own)."""
    par = par or st.par
    if method == "SQOPE":
        pol = fit_sqope(inst, C, st, par, evals or st.evals_final)
        return (solve_from(pol, inst, C, st, par) if final and st.mosek_time > 0 else pol), None
    if method == "gradient training":
        return fit_gradient(inst, *C, par, starting_points(inst, st, par)), None
    if "SVM" in method:
        b, b0 = fit_svm(inst, C, method.startswith("cost"))
        f = linear_scorer(b, b0)
        return thresholds_by_enumeration(f(inst.X), inst, par, f), None
    return fit_rule(method, inst, C, st, par)


def assess(fitted, inst, par):
    pol, score = fitted
    if score is not None:
        z = score(inst)
        pol.scorer = lambda X: z
    return evaluate(pol, inst, par)


def misses_service(e, par):
    """Whether the backlog reaches a limit in more than 5% of the shifts (in any of the lanes)."""
    return e["P_B_ge_b"] > .05 or (par.urgent_lane and par.b_U is not None and e["P_BU_ge_bU"] > .05)


# ------------------------------------------------------------------ complete experiment
def run_instance(tr, te, st, methods=METHODS):
    """C is selected with the last third of the training shifts, the method is fitted again with
    all of them, and it is evaluated in the test shifts, also at an equal service level."""
    cut = 2 * tr.T // 3
    first, val = window(tr, 0, cut), window(tr, cut, tr.T)
    rows = []
    for method in methods:
        np.random.seed(0)                 # the SVM solver of scikit-learn uses this generator
        Cs = st.grid_of(method)
        C = Cs[0]
        if len(Cs) > 1:
            cost = [assess(fit(method, first, c, st, evals=st.evals_selection, final=False), val, st.par)["cost_per_shift"]
                    for c in Cs]
            C = Cs[int(np.argmin(cost))]
        f = fit(method, tr, C, st)
        e = assess(f, te, st.par)
        pol, r0, q = f[0], f[0].r, e
        while misses_service(q, st.par):  # equal service level: add reviewers
            pol.r += 1
            q = assess(f, te, st.par)
        rows.append(dict(method=method, C=C, cost=e["cost_per_shift"], cost_equal=q["cost_per_shift"],
                         r=r0, r_equal=pol.r, limit=e["P_B_ge_b"],
                         value_found=e["value_caught"] / e["value_total"], N=tr.N, N_test=te.N))
    return rows


def summary(df, index):
    """Average results, and average difference (%) between SQOPE and each method."""
    out = df.groupby("method", sort=False)[["cost", "cost_equal", "r", "r_equal", "limit"]].mean()
    for c in ("cost", "cost_equal"):
        p = df.pivot_table(index=index, columns="method", values=c)
        if "SQOPE" not in p:
            continue
        d = p.rdiv(p["SQOPE"], axis=0).sub(1).mul(100)
        out[f"SQOPE vs, {c} (%)"], out[f"se, {c}"] = d.mean(), d.sem()
    return out.round(3)

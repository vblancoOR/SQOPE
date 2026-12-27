"""Direct training of the linear score with gradients, a benchmark in the style of Singh, Gurvich
and Van Mieghem (2026).

The decision of reviewing a case is smoothed with a sigmoid of width sigma on the unit direction of
beta, and the number of reviewers is replaced by the smallest continuous one that satisfies the
robust service-level condition. The result is the objective of SQOPE without integer variables,
which is minimized with L-BFGS, with decreasing widths and from several starts. The threshold and
the number of reviewers of the final score are exact, as in all the methods. (C, sigma) is selected
in validation. Only for a single lane.

    python gradient.py [processes] [synthetic nyc ieee]     results/gradient.csv
"""
import dataclasses
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.optimize import minimize

from search import DirectionOracle

WIDTHS = [.03, .1, .3]                    # final widths of the sigmoid
PATH = [1., .3, .1, .03]                  # decreasing widths of the training


class Smooth:
    """Smoothed objective and its gradient in x = (beta, beta0, tau)."""

    def __init__(self, inst, par, huber=.1):
        assert not par.urgent_lane and par.tail_control
        self.inst, self.par, self.huber = inst, par, huber
        pos = inst.y == 1
        self.a = np.where(pos, -(1 - par.delta) * inst.v, par.c_fa * inst.w)
        self.const = float(inst.v[pos].sum())
        self.s = inst.s * (1 + par.work_margin)
        m = (1 - par.robust) * inst.T     # number of shifts in the worst-case mean
        self.w = np.clip(m - np.arange(inst.T), 0, 1) / m

    def staff(self, W):
        """Continuous staffing level, and its derivative with respect to the work of each shift."""
        par, o = self.par, np.argsort(-W)
        u = par.theta * W[o]
        e = self.w * np.exp(u - u[0])
        p = np.empty(len(W))
        p[o] = e / e.sum()
        return (u[0] + np.log(e.sum())) / (par.theta * par.kappa), p / par.kappa

    def __call__(self, x, sigma):
        I, par = self.inst, self.par
        beta, b0, tau = x[:-2], x[-2], x[-1]
        n = max(np.linalg.norm(beta), 1e-9)
        f = I.X @ beta
        q = np.clip((f / n - tau) / sigma, -40, 40)
        z = 1 / (1 + np.exp(-q))
        r, dr = self.staff(np.bincount(I.t, self.s * z, I.T))
        cost = self.const + self.a @ z + par.h * I.T * r
        dg = (self.a + par.h * I.T * dr[I.t] * self.s) * z * (1 - z) / sigma
        G = I.X.T @ dg
        G = (G - (G @ beta) * beta / n ** 2) / n
        # learning term, with the hinge loss smoothed near zero
        e, k = 1 - I.y * (f + b0), self.huber
        loss = np.where(e <= 0, 0, np.where(e < k, e * e / (2 * k), e - k / 2))
        dl = -par.C * I.y * np.clip(e / k, 0, 1)
        return (cost + .5 * beta @ beta + par.C * loss.sum(),
                np.r_[G + beta + I.X.T @ dl, dl.sum(), -dg.sum()])


def fit_gradient(inst, C, sigma, par, starts, random_starts=3, iters=300):
    q = dataclasses.replace(par, C=C)
    F, exact = Smooth(inst, q), DirectionOracle(inst, q)
    g = np.random.default_rng(0)
    starts = list(starts)
    for _ in range(random_starts):
        d = starts[0] + .5 * g.normal(size=inst.p) / np.sqrt(inst.p)
        starts.append(d / np.linalg.norm(d))
    best = (np.inf, None)
    for d in starts:
        pol = exact.policy(d)
        n = max(np.linalg.norm(pol.beta), 1e-3)
        x = np.r_[n * d, pol.beta0, (pol.tau_S - pol.beta0) / n]
        for w in [w for w in PATH if w > sigma] + [sigma]:
            x = minimize(F, x, args=(w,), jac=True, method="L-BFGS-B", options=dict(maxiter=iters)).x
        d = x[:-2] / np.linalg.norm(x[:-2])
        obj = exact(d)
        if obj < best[0]:
            best = (obj, d)
    pol = exact.policy(best[1])
    pol.info.update(norm_bound=exact.Bn, method="gradient training")
    return pol


def job(a):
    from methods import run_instance
    import ieee, nyc, synthetic
    data, k = a
    if data == "synthetic":
        tr, te = synthetic.generate(1000 + k[1], *synthetic.SCENARIOS[k[0]])
        st = synthetic.setting()
    elif data == "nyc":
        (tr, te), st = nyc.instance(*k), nyc.setting()
    else:
        tr, te, log_value = ieee.instance(k[1], k[0])
        st = ieee.setting(log_value)
    return [dict(data=data, group=k[0], instance=k[1], **r) for r in run_instance(tr, te, st, ["gradient training"])]


if __name__ == "__main__":
    import ieee, nyc, synthetic
    from methods import save
    file = os.path.join(synthetic.RES, "gradient.csv")
    sets = sys.argv[2:] or ["synthetic", "nyc", "ieee"]
    jobs = {"synthetic": [(s, k) for s in synthetic.SCENARIOS for k in range(40)],
            "nyc": [(b, t) for b in nyc.BOROUGHS for t in nyc.FIRST_DAYS],
            "ieee": [(k, a) for k in ("amount", "constant") for a in ieee.FIRST_DAYS]}
    if os.path.exists(file):
        os.remove(file)
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else None) as ex:
        for rows in ex.map(job, [(d, k) for d in sets for k in jobs[d]]):
            save(file, rows)

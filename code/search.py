"""Direction search for SQOPE: a primal heuristic that optimizes the score itself.

The operational cost L only depends on the order of the cases, so it is invariant to the scale
and to the intercept of the score. SQOPE is therefore equivalent to

    min_d  F(d) = L*(d) + R*(d),      d in R^p, ||d||_2 = 1, ||d||_0 <= K,

    L*(d): best operational cost with the order given by d (thresholds and staffing), exact,
    R*(d): best learning term over the scale c > 0 and the intercept beta0, convex in (c, beta0).

Both terms are computed exactly in about one millisecond for hundreds of cases. F is piecewise
constant plus a smooth term, so it is minimized with a multi-start local search: rotations of d
towards each feature, random rotations, swaps of features, and perturbations.
"""
from __future__ import annotations

import time

import numpy as np

from sqope import (Instance, Params, Policy, default_norm_bound, fit_svm, learning_term,
                   linear_scorer, min_staff)


class DirectionOracle:
    """Exact evaluation of F(d) for a given instance."""

    def __init__(self, inst: Instance, par: Params):
        self.inst, self.par = inst, par
        pos = inst.y == 1
        self.npos = int(pos.sum())
        self.y = inst.y.astype(float)
        self.vpos = np.where(pos, inst.v, 0.0)
        self.wneg = np.where(~pos, inst.w, 0.0)
        self.const = float(self.vpos.sum())
        self.S = np.zeros((inst.N, inst.T))
        self.S[np.arange(inst.N), inst.t] = inst.s * (1 + par.work_margin)
        self.Bn = default_norm_bound(inst, par)
        self.evals = 0

    # ---- operational part: best pair of cuts and staffing for the order given by g
    def _staff(self, Wc, theta):
        return min_staff(Wc, theta, self.par.kappa, self.par.robust).astype(float)

    def operational(self, g):
        par, N, T = self.par, self.inst.N, self.inst.T
        o = np.argsort(-g, kind="stable")
        gs = g[o]
        # a cut needs a gap that the routing margin can separate (scale <= Bn)
        gap = np.full(N + 1, np.inf)
        gap[1:N] = gs[:-1] - gs[1:]
        ok = gap * self.Bn >= 2 * par.eps * (1 + 1e-6)
        Wc = np.vstack([np.zeros(T), np.cumsum(self.S[o], axis=0)])[ok]
        cv = np.concatenate([[0.0], np.cumsum(self.vpos[o])])[ok]
        cw = np.concatenate([[0.0], np.cumsum(self.wneg[o])])[ok]
        pos_cut = np.where(ok)[0]
        rS = (self._staff(Wc, par.theta) if par.tail_control
              else np.maximum(0, np.ceil(Wc.mean(1) / par.kappa - 1e-12)))
        if par.urgent_lane and par.tail_control and par.b_U is not None:
            rU = self._staff(Wc, par.theta_U)
        else:
            rU = np.zeros(len(cv))
        A = -(1 - par.delta) * cv + par.c_fa * cw
        B = -par.delta * cv if par.urgent_lane else np.zeros(len(cv))
        # rS and rU are nondecreasing in the cut, and B is nonincreasing. Hence, for a staffing
        # level R, the best urgent cut is the largest one that is feasible and not above k.
        levels = np.unique(np.concatenate([rS, rU])) if par.r_fixed is None else [par.r_fixed]
        best = (np.inf, 0, 0, 0)
        for R in levels:
            kmax = int(np.searchsorted(rS, R, side="right"))
            jmax = int(np.searchsorted(rU, R, side="right")) - 1
            if kmax == 0 or jmax < 0:
                continue
            k = np.arange(kmax)
            j = np.minimum(k, jmax) if par.urgent_lane else np.zeros(kmax, int)
            c = A[:kmax] + B[j]
            i = int(np.argmin(c))
            val = c[i] + par.h * T * R
            if val < best[0] - 1e-9:
                best = (float(val), i, int(j[i]), int(R))
        val, a, b, r = best
        k, j = int(pos_cut[a]), int(pos_cut[b])
        mingap = min(gap[k], gap[j] if par.urgent_lane else np.inf)
        return val + self.const, k, j, r, gs, mingap

    # ---- learning part: best scale and intercept
    def _hinge(self, c, g):
        """min over beta0 of sum_i (1 - y_i (c g_i + beta0))^+. The slope in beta0 is
        -N_+ plus the number of breakpoints y_i - c g_i passed, so the minimizer is the
        N_+-th smallest breakpoint."""
        b0 = float(np.partition(self.y - c * g, self.npos - 1)[self.npos - 1]) if self.npos else -1.0
        return float(np.maximum(0, 1 - self.y * (c * g + b0)).sum()), b0

    def learning(self, g, cmin, iters=22):
        C, phi = self.par.C, 0.6180339887498949
        f = lambda c: 0.5 * c * c + C * self._hinge(c, g)[0]
        lo, hi = cmin, max(self.Bn, cmin)
        x1, x2 = hi - phi * (hi - lo), lo + phi * (hi - lo)
        f1, f2 = f(x1), f(x2)
        for _ in range(iters):
            if f1 <= f2:
                hi, x2, f2 = x2, x1, f1
                x1 = hi - phi * (hi - lo); f1 = f(x1)
            else:
                lo, x1, f1 = x1, x2, f2
                x2 = lo + phi * (hi - lo); f2 = f(x2)
        c = min((cmin, x1, x2), key=f)
        return f(c), c

    def __call__(self, d, cutoff=np.inf):
        """F(d) for a unit vector d. If L*(d) alone reaches the cutoff, R* is skipped."""
        self.evals += 1
        g = self.inst.X @ d
        L, k, j, r, gs, gap = self.operational(g)
        if L >= cutoff:
            return np.inf
        cmin = 0.0 if not np.isfinite(gap) else 2 * self.par.eps / gap
        return L + self.learning(g, cmin)[0]

    def policy(self, d) -> Policy:
        g = self.inst.X @ d
        L, k, j, r, gs, gap = self.operational(g)
        cmin = 0.0 if not np.isfinite(gap) else 2 * self.par.eps / gap * (1 + 1e-6)
        R, c = self.learning(g, cmin, iters=60)
        _, b0 = self._hinge(c, g)
        beta = c * d
        N = len(gs)

        def tau(m):
            if m == 0:
                return c * gs[0] + b0 + 1.0
            if m == N:
                return c * gs[-1] + b0 - 1.0
            return 0.5 * c * (gs[m - 1] + gs[m]) + b0
        tU = tau(j) if self.par.urgent_lane else np.inf
        return Policy(linear_scorer(beta, b0), tau(k), tU, r, beta, b0,
                      dict(operational=L, learning=learning_term(beta, b0, self.inst, self.par),
                           obj=L + learning_term(beta, b0, self.inst, self.par)))


def _unit(d):
    n = np.linalg.norm(d)
    return d / n if n > 0 else d


def starting_directions(inst: Instance, par: Params):
    """SVMs with several case weights: plain, by value, and by value per review hour."""
    out = [fit_svm(inst, par.C, False, par.K)[0], fit_svm(inst, par.C, True, par.K)[0]]
    mv = np.where(inst.y == 1, inst.v / inst.s, 0.0)
    surrogate = Instance(inst.X, inst.y, mv, inst.s, inst.t, inst.T, inst.w)
    out.append(fit_svm(surrogate, par.C, True, par.K)[0])
    return [_unit(d) for d in out if np.linalg.norm(d) > 0]


def direction_search(inst: Instance, par: Params, time_limit=20.0, seed=0, starts=None,
                     max_iter=10**9, max_evals=None) -> Policy:
    """Multi-start iterated local search on F(d). Returns the best policy found, which is
    feasible for the SQOPE model (including the routing margin and the norm bound)."""
    rng = np.random.default_rng(seed)
    F = DirectionOracle(inst, par)
    p, K = inst.p, min(par.K or inst.p, inst.p)
    t0 = time.time()
    out_of_time = lambda: time.time() - t0 > time_limit or (max_evals is not None and F.evals >= max_evals)
    angles = np.concatenate([-np.geomspace(1.4, 0.003, 12), np.geomspace(0.003, 1.4, 12)])

    def breakpoint_angles(d, e, m=24, n=24):
        """Angles at the middle of the intervals in which the order of the cases is constant when
        d rotates towards e. Only pairs among m cases are used: those around the cuts of d and
        some random ones. At most n angles are returned (all of them in small instances)."""
        N = inst.N
        a, b = inst.X @ d, inst.X @ e
        if N <= m:
            S = np.arange(N)
        else:
            _, k, j, *_ = F.operational(a)
            o = np.argsort(-a, kind="stable")
            near = np.concatenate([np.arange(max(0, c - 5), min(N, c + 5)) for c in {k, j}])
            S = np.unique(np.concatenate([o[near], rng.choice(N, 6, replace=False)]))
        i1, i2 = np.triu_indices(len(S), 1)
        ph = np.sort(np.arctan2(-(a[S[i1]] - a[S[i2]]), b[S[i1]] - b[S[i2]]) % np.pi)
        mid = 0.5 * (ph + np.concatenate([ph[1:], [ph[0] + np.pi]]))
        mid = np.concatenate([mid, mid + np.pi])
        if N > m:                          # large instances: prefer small rotations
            size = np.abs((mid + np.pi) % (2 * np.pi) - np.pi)
            mid = mid[np.argsort(size)[:2 * n]]
        return rng.choice(mid, min(n, len(mid)), replace=False)

    def descend(d, fd):
        improved = True
        while improved and not out_of_time():
            improved = False
            supp = np.flatnonzero(d)
            moves = []
            for q in rng.permutation(p):
                if d[q] != 0 or len(supp) < K:
                    moves.append((None, q))                 # rotate towards feature q
                else:
                    moves += [(o, q) for o in supp]         # swap feature o by feature q
            moves += [(None, -1)] * len(supp)               # random rotations in the support
            for o, q in moves:
                base = d.copy()
                if o is not None:
                    base[o] = 0.0
                    base = _unit(base) if np.linalg.norm(base) > 0 else base
                if q >= 0:
                    e = np.zeros(p); e[q] = 1.0
                else:
                    e = np.zeros(p); e[supp] = rng.normal(size=len(supp))
                e = e - (e @ base) * base
                if np.linalg.norm(e) < 1e-9:
                    continue
                e = _unit(e)
                phis = np.concatenate([angles, breakpoint_angles(base, e)])
                cand = [_unit(np.cos(a) * base + np.sin(a) * e) for a in phis]
                if o is not None:
                    cand.append(base)
                vals = [F(c, fd) for c in cand]
                i = int(np.argmin(vals))
                if vals[i] < fd - 1e-7:
                    d, fd, improved = cand[i], vals[i], True
                    d[np.abs(d) < 1e-12] = 0.0
                    supp = np.flatnonzero(d)
                    if o is not None or len(supp) != np.count_nonzero(base):
                        break                               # the support changed: new move list
                if out_of_time():
                    break
        return d, fd

    pool = []
    for d in (starts or starting_directions(inst, par)):
        pool.append(descend(d, F(d)))
    best = min(pool, key=lambda x: x[1])
    f_start = best[1]
    it = stall = 0
    while not out_of_time() and it < max_iter:
        it += 1
        if stall > 15 or rng.random() < 0.15:               # restart from a random sparse direction
            d = np.zeros(p)
            d[rng.choice(p, K, replace=False)] = rng.normal(size=K)
            stall = 0
        else:
            d = best[0].copy()
            supp = np.flatnonzero(d)
            d[supp] += rng.choice([0.1, 0.3, 0.8]) * rng.normal(size=len(supp))
        d = _unit(d)
        d, fd = descend(d, F(d))
        if fd < best[1] - 1e-7:
            best, stall = (d, fd), 0
        else:
            stall += 1
    pol = F.policy(best[0])
    pol.info.update(norm_bound=F.Bn, method="direction search", first_descent=f_start, iterations=it,
                    evals=F.evals, wall_time=time.time() - t0)
    return pol

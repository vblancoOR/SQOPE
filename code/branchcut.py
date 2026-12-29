"""Branch and cut for SQOPE with linear scores, in the space of the decisions of the cases.

The coefficients of the score and the big-M constraints are not in the master problem. They are replaced by
    separability cuts   sum_S (1 - z_i) + sum_D z_i + sum_J u_j >= 1, if a point of conv(S) and a point of conv(D)
                        only differ in the features J,
    capacity cuts       kappa r >= Lambda(W') + sum_t p_t (W_t - W'_t),
    optimality cuts     for the learning term, from the routing constraints that are active for the best score.
Gurobi manages the tree. The cuts are separated here, in the root and in the nodes.
With two lanes, the decisions are a vector with the reviewed cases first and the urgent cases after them.
A conflict can use both lanes, with the same weight on both sides of each lane.

    python branchcut.py             check against enumeration in small instances with two features, with one and two
                                    lanes, and with and without the separation in groups
The comparison with the other approaches is in compare.py.
"""
import dataclasses
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import methods as M
import gurobipy as gp
import numpy as np
from gurobipy import GRB
from search import DirectionOracle, direction_search
from sklearn.svm import SVC
from sqope import Instance

HERE = os.path.dirname(os.path.abspath(__file__))


def environment(threads=1):
    return gp.Env(params=dict(OutputFlag=0, Threads=threads))


def capacity(W, theta, rho):
    """Required capacity Lambda(W) and its subgradient (the weights p_t of the shifts)."""
    m = (1 - rho) * len(W)
    o, w = np.argsort(-W), np.zeros(len(W))
    w[o] = np.clip(m - np.arange(len(W)), 0, 1) / m
    e = w * np.exp(theta * (W - W.max()))
    return W.max() + np.log(e.sum()) / theta, e / e.sum()


def certificate(X, x, y, L, tol, sparse):
    """Conflict (S, D, J) of the weights x, y of the cases in the L lanes (rows of X), or None if they do not prove it."""
    x, y = np.where(x > 1e-8, x, 0.), np.where(y > 1e-8, y, 0.)
    n = len(x) // L
    for l in range(L):                                  # equal weights on both sides of each lane, with total sum one
        k = slice(l * n, (l + 1) * n)
        a, b = x[k].sum(), y[k].sum()
        if min(a, b) <= 1e-8:
            x[k] = y[k] = 0.
        else:
            y[k] *= a / b
    if x.sum() <= 1e-8:
        return None
    S, D = np.flatnonzero(x), np.flatnonzero(y)
    r = np.abs(X[S].T @ x[S] - X[D].T @ y[D]) / x.sum()
    J = np.flatnonzero(r > tol / (2 * len(r))) if sparse else np.zeros(0, int)
    return (S, D, J) if np.delete(r, J).sum() < tol else None


class Separator:
    """min sum (1-z_i) p_i + sum z_i d_i + sum u_j |m_j|, with X'p - X'd = m, sum p = 1 and the same sum of p and d in
    each lane. X has the rows of the cases once for each of the L lanes."""

    def __init__(s, X, L, sparse, tol):
        s.X, s.L, s.sparse, s.tol = X, L, sparse, tol
        n, k = X.shape
        s.m = gp.Model(env=environment())
        s.m.Params.Method = 0
        s.p, s.d = s.m.addMVar(n), s.m.addMVar(n)
        s.m.addConstr(s.p.sum() == 1)
        for l in range(L):
            j = slice(l * n // L, (l + 1) * n // L)
            s.m.addConstr(s.p[j].sum() == s.d[j].sum())
        if sparse:
            s.a, s.b = s.m.addMVar(k), s.m.addMVar(k)
            s.eq = s.m.addConstr(X.T @ s.p - X.T @ s.d - s.a + s.b == 0)
        else:
            s.eq = s.m.addConstr(X.T @ s.p - X.T @ s.d == 0)
        s.last = None

    def cut(s, z, u=None, pert=0., force=None, lane=None):
        """(S, D, J), its violation, and the direction of the dual solution. force = (side, case, weight).
        lane: use only this lane (None = all together)."""
        s.p.Obj, s.d.Obj = 1 - z + pert, z + pert
        if s.sparse:
            s.a.Obj = s.b.Obj = u + 1e-6
        if s.last is not None:
            s.last.LB = 0.
            s.last = None
        if s.L > 1:
            ub = np.ones(len(z)) if lane is None else (np.arange(len(z)) // (len(z) // s.L) == lane) * 1.
            s.p.UB = s.d.UB = ub
        if force:
            s.last = (s.p, s.d)[force[0]][int(force[1])]
            s.last.LB = force[2]
        s.m.optimize()
        if s.m.Status != GRB.OPTIMAL:
            return None
        p, d = s.p.X, s.d.X
        if ((p > 1e-8) & (d > 1e-8)).any():             # the same case cannot be on both sides
            return None
        c = certificate(s.X, p, d, s.L, s.tol, s.sparse)
        if c is None:                                   # numerical check of the certificate
            return None
        S, D, J = c
        v = 1 - (1 - z[S]).sum() - z[D].sum() - (u[J].sum() if len(J) else 0.)
        return (tuple(S), tuple(D), tuple(J)), v, -s.eq.Pi


class BranchCut:
    def __init__(s, I, q, threads=2, lps=32, seed=0, size=8):
        """I: instance, q: parameters (one or two lanes), threads: for Gurobi and for the separation."""
        s.I, s.q, s.threads, s.lps, s.rng = I, q, threads, lps, np.random.default_rng(seed)
        s.ex = DirectionOracle(I, q)
        X = I.X.round(9)
        s.U, inv = np.unique(X, axis=0, return_inverse=True)       # cases with the same features: one decision
        s.inv = inv = inv.ravel()
        s.n, s.T = len(s.U), I.T
        s.L = 2 if q.urgent_lane else 1
        s.nz, s.UL = s.n * s.L, np.tile(s.U, (s.L, 1))              # decisions, and their features
        s.theta = [q.theta] + ([q.theta_U if q.b_U is not None else None] if s.L > 1 else [])
        s.a = np.bincount(inv, np.where(I.y == 1, (1 - q.delta) * I.v, -q.c_fa * I.w), s.n)
        if s.L > 1:
            s.a = np.r_[s.a, np.bincount(inv, np.where(I.y == 1, q.delta * I.v, 0.), s.n)]
        s.cst = float(I.v[I.y == 1].sum())
        s.A = np.zeros((s.T, s.n))
        np.add.at(s.A, (I.t, inv), I.s * (1 + q.work_margin))
        s.K = q.K if q.K is not None and q.K < I.p else None
        s.tol = q.eps / s.ex.Bn                                     # |beta_j| <= Bn and margin eps
        s.seps = [Separator(s.UL, s.L, s.K is not None, s.tol) for _ in range(threads)]
        s.pool = ThreadPoolExecutor(threads)
        s.env1, s.env, s.envs = environment(), environment(threads), [environment() for _ in range(threads)]
        s.gsize = size * (I.p + 1 + s.L)                                  # cases of the groups of the separation
        # lower bound of the learning term: dual solution of the SVM
        c = SVC(C=q.C, kernel="linear", tol=1e-5, cache_size=500).fit(I.X, I.y)
        ya = np.zeros(I.N)
        ya[c.support_] = c.dual_coef_[0]
        ya *= np.sign(np.sum(ya * I.y))
        w = I.X.T @ ya
        s.R0 = max(0., float((ya * I.y).sum() - .5 * w @ w))
        s.best, s.dir, s.cuts, s.stat = np.inf, None, [], dict(sep=0, cap=0, opt=0, heur=0)

    # ---------------------------------------------------------------- policies
    def policy(s, d):
        """Best policy with direction d (exact threshold and staffing). True if it improves the incumbent."""
        d = np.asarray(d, float).copy()
        if s.K is not None:
            d[np.argsort(-np.abs(d))[s.K:]] = 0
        k = np.linalg.norm(d)
        if k < 1e-9:
            return False
        better = False
        for e in (d / k, -d / k):
            f = s.ex(e, s.best)
            if f < s.best - 1e-7:
                s.best, s.dir, better = f, e, True
        return better

    def decisions(s):
        pol = s.ex.policy(s.dir)
        z = np.zeros(s.nz)
        for l, x in enumerate(pol.route(s.I.X)[:s.L]):
            z[l * s.n + s.inv] = x
        return z, pol

    # ---------------------------------------------------------------- separation
    def separate(s, z, u=None, lps=None):
        z = np.clip(z, 0, 1)
        lps, jobs = lps or s.lps, []
        frac = np.flatnonzero((z > 1e-4) & (z < 1 - 1e-4))
        for k in range(lps):
            lane = None if s.L == 1 or k % (s.L + 1) == s.L else k % (s.L + 1)
            if k <= s.L and (k == 0 or s.L > 1):
                jobs.append((1e-6, None, lane))
                continue
            pert = s.rng.uniform(size=s.nz) * s.rng.choice([.02, .3])
            f = frac if lane is None else frac[frac // s.n == lane]
            i = s.rng.choice(f) if len(f) and s.rng.random() < .7 else s.rng.integers(s.nz) if lane is None else lane * s.n + s.rng.integers(s.n)
            jobs.append((pert, (int(s.rng.random() < z[i]) ^ 1 if s.rng.random() < .8 else s.rng.integers(2), i, s.rng.choice([.2, .5, .9])), lane))
        work = lambda k: [s.seps[k].cut(z, u, *j) for j in jobs[k::s.threads]]
        out = [c for l in s.pool.map(work, range(s.threads)) for c in l if c is not None]
        dirs = [c[2] for c in out]
        return {c[0] for c in out if c[1] > 1e-3}, dirs

    def groups(s, near, size):
        """Partition of the cases into groups, at random or by closeness (random projections that halve the groups)."""
        o = s.rng.permutation(s.n)
        if not near:
            return np.array_split(o, max(1, s.n // size))
        out, todo, sd = [], [o], 1 / np.maximum(1e-9, s.U.std(0))
        while todo:
            i = todo.pop()
            if len(i) <= 1.5 * size:
                out.append(i)
                continue
            k = np.argsort(s.U[i] @ (sd * s.rng.normal(size=s.U.shape[1])), kind="stable")
            todo += [i[k[:len(i) // 2]], i[k[len(i) // 2:]]]
        return out

    def pack(s, g, z, u, env, seed):
        """Violated conflicts of a group of cases that do not share any case."""
        g = np.concatenate([g + l * s.n for l in range(s.L)])
        rng, X, z = np.random.default_rng(seed), s.UL[g], z[g]
        n, k = X.shape
        m = gp.Model(env=env)
        m.Params.Method = 0
        a, b = m.addMVar(n, obj=1 - z + .02 * rng.uniform(size=n)), m.addMVar(n, obj=z + .02 * rng.uniform(size=n))
        m.addConstr(a.sum() == 1)
        lane = np.arange(n) // (n // s.L)
        for l in range(s.L):
            m.addConstr(a[lane == l].sum() == b[lane == l].sum())
        if u is None:
            m.addConstr(X.T @ a - X.T @ b == 0)
        else:
            e, f = m.addMVar(k, obj=u + 1e-6), m.addMVar(k, obj=u + 1e-6)
            m.addConstr(X.T @ a - X.T @ b - e + f == 0)
        out, A, B = [], np.ones(n), np.ones(n)          # A, B: cases that can still be used on each side
        for use in ([None] if s.L == 1 else [*rng.permutation(s.L), None]):         # each lane, and all of them together
            ok, both = np.ones(n) if use is None else (lane == use) * 1., 0
            a.UB, b.UB = A * ok, B * ok
            while both < 40:
                m.optimize()
                if m.Status != GRB.OPTIMAL or m.ObjVal > .6:
                    break
                x, y = a.X, b.X
                c = np.flatnonzero((x > 1e-8) & (y > 1e-8))
                if len(c):                               # the same case cannot be on both sides
                    i, side = int(c[0]), rng.random() < .5
                    (a if side else b)[i].UB = (A if side else B)[i] = 0
                    both += 1
                    continue
                c = certificate(X, x, y, s.L, s.tol, u is not None)
                if c is not None:
                    S, D, J = c
                    if (1 - z[S]).sum() + z[D].sum() + (u[J].sum() if len(J) else 0) < 1 - 1e-3:
                        out.append((tuple(np.sort(g[S])), tuple(np.sort(g[D])), tuple(J)))
                i = np.flatnonzero((x > 1e-8) | (y > 1e-8))
                A[i] = B[i] = 0
                a[i].UB = b[i].UB = 0
        return out

    def separate_groups(s, z, u, near, tlim, size=None):
        """Disjoint conflicts in small groups of cases, in all the groups or until the time limit."""
        z, t0 = np.clip(z, 0, 1), time.time()
        G = s.groups(near, size or s.gsize)
        s.rng.shuffle(G) if len(G) > 1 and near else None
        seeds = s.rng.integers(2**31, size=len(G))
        work = lambda k: [c for g, e in list(zip(G, seeds))[k::s.threads] if time.time() - t0 < tlim for c in s.pack(g, z, u, s.envs[k], e)]
        return {c for l in s.pool.map(work, range(s.threads)) for c in l}

    def expr(s, c):
        S, D, J = c
        e = gp.quicksum(s.z[i] for i in D) - gp.quicksum(s.z[i] for i in S)
        return e + (gp.quicksum(s.u[j] for j in J) if J else 0) >= 1 - len(S)

    def cap_cuts(s, z, r):
        """Violated capacity cuts, at most one for each lane."""
        out = []
        for l, theta in enumerate(s.theta):
            if theta is None:
                continue
            x = z[l * s.n:(l + 1) * s.n]
            L, p = capacity(s.A @ x, theta, s.q.robust)
            if s.q.kappa * r < L - 1e-5 * (1 + L):
                g = p @ s.A
                k = np.flatnonzero(g > 1e-12)
                out.append(s.q.kappa * s.r - gp.LinExpr(g[k], [s.z[l * s.n + i] for i in k]) >= L - g @ x)
        return out

    # ---------------------------------------------------------------- learning term for given decisions
    def learn(s, z, u=None):
        """min R(beta, beta0) with the routing z. Returns the value, the cases of the active constraints and
        beta, or None and a separability cut if no score has these decisions."""
        I, q = s.I, s.q
        J = np.arange(I.p) if u is None else np.flatnonzero(u > .5)
        B, x = s.ex.Bn, z.reshape(s.L, s.n) > .5
        lanes = [l for l in range(s.L) if 0 < x[l].sum() < s.n]     # the other lanes do not restrict the score
        one, zero = [np.flatnonzero(x[l]) for l in lanes], [np.flatnonzero(~x[l]) for l in lanes]
        if lanes:
            m = gp.Model(env=s.env1)
            p, d = [m.addMVar(len(i)) for i in one], [m.addMVar(len(i)) for i in zero]
            e = m.addMVar(len(J), obj=1.)
            m.addConstr(gp.quicksum(i.sum() for i in p) == 1)
            for i, j in zip(p, d):
                m.addConstr(i.sum() == j.sum())
            D = sum(s.U[i][:, J].T @ v for i, v in zip(one, p)) - sum(s.U[i][:, J].T @ v for i, v in zip(zero, d))
            m.addConstr(e >= D); m.addConstr(e >= -D)
            m.optimize()
            if m.ObjVal < s.tol * (1 + 1e-6):
                S, D = (np.concatenate([l * s.n + i[v.X > 1e-9] for l, i, v in zip(lanes, c, w)]) for c, w in ((one, p), (zero, d)))
                return None, (tuple(S), tuple(D), tuple(np.setdiff1d(np.arange(I.p), J)) if u is not None else ()), None
        m = gp.Model(env=s.env)
        b, b0 = m.addMVar(len(J), lb=-B, ub=B), m.addMVar(1, lb=-GRB.INFINITY)
        xi = m.addMVar(I.N, obj=q.C)
        y = I.y.astype(float)
        m.addConstr(xi + (y[:, None] * I.X[:, J]) @ b + y[:, None] @ b0 >= 1)
        con = []
        for l, i, j in zip(lanes, one, zero):
            nu = m.addMVar(1, lb=-GRB.INFINITY)
            con.append((l * s.n + i, m.addConstr(s.U[i][:, J] @ b - np.ones((len(i), 1)) @ nu >= 0)))
            con.append((l * s.n + j, m.addConstr(s.U[j][:, J] @ b - np.ones((len(j), 1)) @ nu <= -q.eps)))
        m.setObjective(.5 * (b @ b) + q.C * xi.sum())
        m.optimize()
        act = [k[np.abs(c.Pi) > 1e-9] for k, c in con]
        beta = np.zeros(I.p); beta[J] = b.X
        return m.ObjVal, np.concatenate(act).astype(int) if act else np.zeros(0, int), beta

    # ---------------------------------------------------------------- algorithm
    def solve(s, start=None, tlim=300., root=.5, gap=1e-3, log=False, sep=True, heur=True, node=8, par=(), small=300, tree=True):
        """start: initial direction. root: largest fraction of the time in the root.
        small: with fewer cases, the separation does not use groups. tree: False to stop after the root."""
        q, t0 = s.q, time.time()
        if start is not None:
            s.policy(start)
        s.start = s.best
        m = s.m = gp.Model(env=environment(s.threads))
        s.z = m.addVars(s.nz, ub=1.)
        zv = [s.z[i] for i in range(s.nz)]
        m.setAttr("Obj", zv, list(-s.a))
        s.r = m.addVar(obj=q.h * s.T)
        s.th = m.addVar(lb=s.R0, obj=1.)
        s.u = None
        if s.K is not None:
            s.u = m.addVars(s.I.p, ub=1.)
            m.addConstr(s.u.sum() <= s.K)
        uv = [s.u[j] for j in range(s.I.p)] if s.u else None
        m.ObjCon = s.cst
        m.addConstr(q.kappa * s.r >= gp.LinExpr(s.A.mean(0), zv[:s.n]))
        if s.L > 1:
            m.addConstrs(s.z[s.n + i] <= s.z[i] for i in range(s.n))
        # ---- root
        m.Params.Method = 1
        trace, active, tm = [], {}, 0.
        while True:
            t1 = time.time()
            m.optimize()
            tm += time.time() - t1
            z, r, u = np.array(m.getAttr("X", zv)), s.r.X, np.array(m.getAttr("X", uv)) if uv else None
            trace.append((time.time() - t0, m.ObjVal))
            old = trace[max(0, len(trace) - 25)][1]
            if time.time() - t0 > root * tlim or m.ObjVal > s.best * (1 - gap) or (len(trace) > 40 and m.ObjVal - old < 2e-3 * abs(m.ObjVal)):
                break
            cap = s.cap_cuts(z, r)
            for c in cap:
                m.addConstr(c); s.stat["cap"] += 1
            new, dirs = s.separate(z, u, None if s.n < small else 4) if sep else ((), ())
            if sep and s.n >= small:
                new = new | s.separate_groups(z, u, len(trace) % 2, 3 + tm / len(trace))
            for k in new:
                if k not in active:
                    active[k] = m.addConstr(s.expr(k))
            s.stat["sep"] += len(new)
            if heur:
                s.stat["heur"] += sum(s.policy(d) for d in dirs[:4])
            if not cap and not new:
                break
            if len(trace) % 20 == 0:                                 # remove the cuts that are not active
                m.optimize()
                for k in [k for k, v in active.items() if v.Slack < -.2]:
                    m.remove(active.pop(k))
        s.trace, s.root, s.active = trace, m.ObjVal, list(active)
        s.troot = time.time() - t0
        info = lambda lb, nodes: dict(obj=s.best, start=s.start, lb=min(lb, s.best), gap=100 * max(0, 1 - lb / s.best), root=s.root,
                                      root_gap=100 * max(0, 1 - s.root / s.best), relax=trace[0][1], nodes=nodes, time=time.time() - t0,
                                      root_time=s.troot, n=s.n, **s.stat)
        if s.root >= s.best * (1 - gap) or not tree:
            return info(s.root, 0)
        # ---- tree
        for x in zv + (uv or []) + [s.r]:
            x.VType = GRB.INTEGER if x is s.r else GRB.BINARY
        s.r.BranchPriority = 10
        for x in uv or []:
            x.BranchPriority = 5
        m.Params.LazyConstraints = 1
        m.Params.PreCrush = 1
        m.Params.Method = -1
        m.Params.MIPGap = gap
        m.Params.MIPFocus = 3
        m.Params.Heuristics = 0
        m.Params.Cuts = 0                                           # only the cuts of this file
        m.Params.OutputFlag = int(log)
        for k, v in dict(par).items():
            m.setParam(k, v)
        m.Params.TimeLimit = max(1., tlim - (time.time() - t0))
        s.sent, s.err = np.inf, None

        def give(where=None):
            z, pol = s.decisions()
            val = dict(zip(zv, z)); val[s.r] = pol.r; val[s.th] = pol.info["learning"]
            if uv:
                val.update(zip(uv, (np.abs(pol.beta) > 0).astype(float)))
            return val

        def call(m, where):
            try:
                if where == GRB.Callback.MIPSOL:
                    z, r, th = np.round(m.cbGetSolution(zv)), m.cbGetSolution(s.r), m.cbGetSolution(s.th)
                    u = np.round(m.cbGetSolution(uv)) if uv else None
                    for c in s.cap_cuts(z, r):
                        m.cbLazy(c); s.stat["cap"] += 1
                    V, act, beta = s.learn(z, u)
                    if V is None:
                        m.cbLazy(s.expr(act)); s.stat["sep"] += 1
                        new, dirs = s.separate(z, u, 8)
                        for k in new:
                            m.cbLazy(s.expr(k)); s.stat["sep"] += 1
                    else:
                        s.policy(beta)
                        if th < V - 1e-6 * (1 + V):
                            dist = gp.quicksum(1 - s.z[i] if z[i] > .5 else s.z[i] for i in act)
                            if uv:
                                dist += gp.quicksum(s.u[j] for j in np.flatnonzero(u < .5))
                            m.cbLazy(s.th >= V - (V - s.R0) * dist); s.stat["opt"] += 1
                elif where == GRB.Callback.MIPNODE:
                    if s.best < s.sent - 1e-7:
                        val = give(); m.cbSetSolution(list(val), list(val.values())); s.sent = s.best
                    if m.cbGet(GRB.Callback.MIPNODE_STATUS) != GRB.OPTIMAL:
                        return
                    z, r = np.array(m.cbGetNodeRel(zv)), m.cbGetNodeRel(s.r)
                    u = np.array(m.cbGetNodeRel(uv)) if uv else None
                    for c in s.cap_cuts(z, r):
                        m.cbLazy(c); s.stat["cap"] += 1
                    if sep:
                        new, dirs = s.separate(z, u, node if s.n < small else 2)
                        if s.n >= small:
                            new = new | s.separate_groups(z, u, s.rng.integers(2), .5)
                        for k in new:
                            m.cbLazy(s.expr(k))
                        s.stat["sep"] += len(new)
                        if heur:
                            s.stat["heur"] += sum(s.policy(d) for d in dirs[:2])
            except Exception as e:
                s.err = e; m.terminate()
        if s.dir is not None:
            for x, v in give().items():
                x.Start = v
            s.sent = s.best
        m.optimize(call)
        if s.err:
            raise s.err
        if m.SolCount:                                              # policies of the model found in the tree
            s.best = min(s.best, m.ObjVal)
        return info(max(m.ObjBound, s.root), int(m.NodeCount))


def two_lanes(par):
    """Parameters with an urgent and a standard lane: the urgent one has a quarter of the limit on the backlog, and a
    positive in the standard lane loses 20% of its value."""
    return dataclasses.replace(par, urgent_lane=True, delta=.2, b_U=par.b / 4, alpha_U=.05)


def check(a):
    """An instance with two features: all the orders of the cases are enumerated."""
    import synthetic
    k, lanes, small = a
    q0 = dataclasses.replace(synthetic.setting().par, h=5)
    if lanes == 2:                                                  # parameters for which both lanes are used
        q0 = dataclasses.replace(two_lanes(q0), h=25, delta=.05, b_U=.05, alpha_U=.01)
    a = M.window(synthetic.generate(1000 + k, 1, 1)[0], 0, 6)
    X = a.X[:, [0, 2]].copy()
    if k % 2 == 0:
        X[:, 1] = X[:, 1].round(0)
    w = slice(0, 45 + 10 * k)
    I = Instance(X[w], a.y[w], a.v[w], a.s[w], a.t[w], a.T)
    q = dataclasses.replace(q0, C=[.01, 1.][k % 2])
    b = BranchCut(I, q)
    i, j = np.triu_indices(I.N, 1)
    e = I.X[i] - I.X[j]
    e = e[np.abs(e).sum(1) > 0]
    an = np.unique(np.mod(np.arctan2(e[:, 1], e[:, 0]) + np.pi / 2, np.pi).round(12))
    an = np.r_[an, an + np.pi]
    mid = (an + np.r_[an[1:], an[0] + 2 * np.pi]) / 2
    ops = min(b.ex.operational(I.X @ [np.cos(x), np.sin(x)])[0] for x in mid)
    tot = min(b.ex(np.array([np.cos(x), np.sin(x)])) for x in mid)
    r = b.solve(tlim=60, gap=1e-4, start=np.ones(2), small=small)
    good = ops + b.R0 <= r["obj"] + 1e-6 and r["lb"] <= tot + 1e-6 and r["obj"] <= tot * (1 + 2e-4) + 1e-6
    z = b.decisions()[0]
    return good, (f"lanes {lanes} (standard {int(z[:b.n].sum() - z[b.n:].sum()) if lanes == 2 else 0}, urgent {int(z[-b.n:].sum())}) groups {small == 0} N {I.N} orders {len(mid)} enumeration: at least {ops + b.R0:.4f}, at most {tot:.4f} "
                  + str({x: round(float(r[x]), 4) for x in ("relax", "root", "lb", "obj", "nodes", "time", "sep", "cap", "opt")}))


def test():
    from concurrent.futures import ProcessPoolExecutor
    good = True
    with ProcessPoolExecutor(4) as ex:
        for ok, text in ex.map(check, [(k, l, g) for l in (1, 2) for g in (300, 0) for k in range(6)]):
            print(text, "ok" if ok else "ERROR", flush=True)
            good = good and ok
    return good


if __name__ == "__main__":
    sys.exit(0 if test() else 1)

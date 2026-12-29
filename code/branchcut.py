"""Branch and cut for SQOPE with linear scores, in the space of the decisions of the cases.

The coefficients of the score and the big-M constraints are not in the master problem. They are replaced by
    separability cuts   sum_S (1 - z_i) + sum_D z_i + sum_J u_j >= 1, if a point of conv(S) and a point of conv(D)
                        only differ in the features J,
    capacity cuts       kappa r >= Lambda(W') + sum_t p_t (W_t - W'_t),
    optimality cuts     for the learning term, from the routing constraints that are active for the best score.
Gurobi manages the tree. The cuts are separated here, in the root and in the nodes.

    python branchcut.py             check against enumeration in small instances with two features
    python branchcut.py test groups the same check with the separation in groups
    python branchcut.py run         results/branchcut.csv, comparison with the conic model in MOSEK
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


class Separator:
    """min sum (1-z_i) p_i + sum z_i d_i + sum u_j |m_j|, with p, d in the simplex and X'p - X'd = m."""

    def __init__(s, X, sparse, tol):
        s.X, s.sparse, s.tol = X, sparse, tol
        n, k = X.shape
        s.m = gp.Model(env=environment())
        s.m.Params.Method = 0
        s.p, s.d = s.m.addMVar(n), s.m.addMVar(n)
        s.m.addConstr(s.p.sum() == 1)
        s.m.addConstr(s.d.sum() == 1)
        if sparse:
            s.a, s.b = s.m.addMVar(k), s.m.addMVar(k)
            s.eq = s.m.addConstr(X.T @ s.p - X.T @ s.d - s.a + s.b == 0)
        else:
            s.eq = s.m.addConstr(X.T @ s.p - X.T @ s.d == 0)
        s.last = None

    def cut(s, z, u=None, pert=0., force=None):
        """(S, D, J), its violation, and the direction of the dual solution. force = (side, case, weight)."""
        s.p.Obj, s.d.Obj = 1 - z + pert, z + pert
        if s.sparse:
            s.a.Obj = s.b.Obj = u + 1e-6
        if s.last is not None:
            s.last.LB = 0.
            s.last = None
        if force:
            s.last = (s.p, s.d)[force[0]][int(force[1])]
            s.last.LB = force[2]
        s.m.optimize()
        if s.m.Status != GRB.OPTIMAL:
            return None
        p, d = s.p.X, s.d.X
        S, D = np.flatnonzero(p > 1e-8), np.flatnonzero(d > 1e-8)
        both = np.intersect1d(S, D)
        if len(both):                                   # the same case cannot be on both sides
            return None
        r = np.abs(s.X[S].T @ (p[S] / p[S].sum()) - s.X[D].T @ (d[D] / d[D].sum()))
        J = np.flatnonzero(r > s.tol / (2 * len(r))) if s.sparse else np.zeros(0, int)
        if np.delete(r, J).sum() >= s.tol:              # numerical check of the certificate
            return None
        v = 1 - (1 - z[S]).sum() - z[D].sum() - (u[J].sum() if len(J) else 0.)
        return (tuple(S), tuple(D), tuple(J)), v, -s.eq.Pi


class BranchCut:
    def __init__(s, I, q, threads=2, lps=32, seed=0, size=8):
        """I: instance, q: parameters (single lane), threads: for Gurobi and for the separation."""
        assert not q.urgent_lane
        s.I, s.q, s.threads, s.lps, s.rng = I, q, threads, lps, np.random.default_rng(seed)
        s.ex = DirectionOracle(I, q)
        X = I.X.round(9)
        s.U, inv = np.unique(X, axis=0, return_inverse=True)       # cases with the same features: one decision
        s.inv = inv = inv.ravel()
        s.n, s.T = len(s.U), I.T
        s.a = np.bincount(inv, np.where(I.y == 1, I.v, -q.c_fa * I.w), s.n)
        s.cst = float(I.v[I.y == 1].sum())
        s.A = np.zeros((s.T, s.n))
        np.add.at(s.A, (I.t, inv), I.s)
        s.K = q.K if q.K is not None and q.K < I.p else None
        s.tol = q.eps / s.ex.Bn                                     # |beta_j| <= Bn and margin eps
        s.seps = [Separator(s.U, s.K is not None, s.tol) for _ in range(threads)]
        s.pool = ThreadPoolExecutor(threads)
        s.env1, s.env, s.envs = environment(), environment(threads), [environment() for _ in range(threads)]
        s.gsize = size * (I.p + 2)                                  # cases of the groups of the separation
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
        z = np.zeros(s.n)
        z[s.inv] = pol.route(s.I.X)[0]
        return z, pol

    # ---------------------------------------------------------------- separation
    def separate(s, z, u=None, lps=None):
        z = np.clip(z, 0, 1)
        lps, jobs = lps or s.lps, []
        frac = np.flatnonzero((z > 1e-4) & (z < 1 - 1e-4))
        for k in range(lps):
            if k == 0:
                jobs.append((1e-6, None))
                continue
            pert = s.rng.uniform(size=s.n) * s.rng.choice([.02, .3])
            i = s.rng.choice(frac) if len(frac) and s.rng.random() < .7 else s.rng.integers(s.n)
            jobs.append((pert, (int(s.rng.random() < z[i]) ^ 1 if s.rng.random() < .8 else s.rng.integers(2), i, s.rng.choice([.2, .5, .9]))))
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
        rng, X, z = np.random.default_rng(seed), s.U[g], z[g]
        n, k = X.shape
        m = gp.Model(env=env)
        m.Params.Method = 0
        a, b = m.addMVar(n, obj=1 - z + .02 * rng.uniform(size=n)), m.addMVar(n, obj=z + .02 * rng.uniform(size=n))
        m.addConstr(a.sum() == 1); m.addConstr(b.sum() == 1)
        if u is None:
            m.addConstr(X.T @ a - X.T @ b == 0)
        else:
            e, f = m.addMVar(k, obj=u + 1e-6), m.addMVar(k, obj=u + 1e-6)
            m.addConstr(X.T @ a - X.T @ b - e + f == 0)
        out, both = [], 0
        while both < 40:
            m.optimize()
            if m.Status != GRB.OPTIMAL or m.ObjVal > .6:
                break
            x, y = a.X, b.X
            S, D = np.flatnonzero(x > 1e-8), np.flatnonzero(y > 1e-8)
            c = np.intersect1d(S, D)
            if len(c):                                   # the same case cannot be on both sides
                (a if rng.random() < .5 else b)[int(c[0])].UB = 0
                both += 1
                continue
            r = np.abs(X[S].T @ (x[S] / x[S].sum()) - X[D].T @ (y[D] / y[D].sum()))
            J = np.flatnonzero(r > s.tol / (2 * k)) if u is not None else np.zeros(0, int)
            v = (1 - z[S]).sum() + z[D].sum() + (u[J].sum() if len(J) else 0)
            if np.delete(r, J).sum() < s.tol and v < 1 - 1e-3:
                out.append((tuple(np.sort(g[S])), tuple(np.sort(g[D])), tuple(J)))
            for i in np.r_[S, D]:
                a[int(i)].UB = b[int(i)].UB = 0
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

    def cap_cut(s, z, r):
        L, p = capacity(s.A @ z, s.q.theta, s.q.robust)
        if s.q.kappa * r >= L - 1e-5 * (1 + L):
            return None
        g = p @ s.A
        k = np.flatnonzero(g > 1e-12)
        return s.q.kappa * s.r - gp.LinExpr(g[k], [s.z[i] for i in k]) >= L - g @ z

    # ---------------------------------------------------------------- learning term for given decisions
    def learn(s, z, u=None):
        """min R(beta, beta0) with the routing z. Returns the value, the cases of the active constraints and
        beta, or None and a separability cut if no score has these decisions."""
        I, q = s.I, s.q
        J = np.arange(I.p) if u is None else np.flatnonzero(u > .5)
        one, zero = np.flatnonzero(z > .5), np.flatnonzero(z < .5)
        B = s.ex.Bn
        if len(one) and len(zero):
            m = gp.Model(env=s.env1)
            p, d, e = m.addMVar(len(one)), m.addMVar(len(zero)), m.addMVar(len(J), obj=1.)
            m.addConstr(p.sum() == 1); m.addConstr(d.sum() == 1)
            D = s.U[one][:, J].T @ p - s.U[zero][:, J].T @ d
            m.addConstr(e >= D); m.addConstr(e >= -D)
            m.optimize()
            if m.ObjVal < s.tol * (1 + 1e-6):
                S, D = one[p.X > 1e-9], zero[d.X > 1e-9]
                return None, (tuple(S), tuple(D), tuple(np.setdiff1d(np.arange(I.p), J)) if u is not None else ()), None
        m = gp.Model(env=s.env)
        b, b0, nu = m.addMVar(len(J), lb=-B, ub=B), m.addMVar(1, lb=-GRB.INFINITY), m.addMVar(1, lb=-GRB.INFINITY)
        xi = m.addMVar(I.N, obj=q.C)
        y = I.y.astype(float)
        m.addConstr(xi + (y[:, None] * I.X[:, J]) @ b + y[:, None] @ b0 >= 1)
        c1 = m.addConstr(s.U[one][:, J] @ b - np.ones((len(one), 1)) @ nu >= 0) if len(one) else None
        c0 = m.addConstr(s.U[zero][:, J] @ b - np.ones((len(zero), 1)) @ nu <= -q.eps) if len(zero) else None
        m.setObjective(.5 * (b @ b) + q.C * xi.sum())
        m.optimize()
        act = [k[np.abs(c.Pi) > 1e-9] for k, c in ((one, c1), (zero, c0)) if c is not None]
        beta = np.zeros(I.p); beta[J] = b.X
        return m.ObjVal, np.concatenate(act).astype(int) if act else np.zeros(0, int), beta

    # ---------------------------------------------------------------- algorithm
    def solve(s, start=None, tlim=300., root=.5, gap=1e-3, log=False, sep=True, heur=True, node=8, par=(), small=300):
        """start: initial direction. root: largest fraction of the time in the root.
        small: with fewer cases, the separation does not use groups."""
        q, t0 = s.q, time.time()
        if start is not None:
            s.policy(start)
        s.start = s.best
        m = s.m = gp.Model(env=environment(s.threads))
        s.z = m.addVars(s.n, ub=1.)
        zv = [s.z[i] for i in range(s.n)]
        m.setAttr("Obj", zv, list(-s.a))
        s.r = m.addVar(obj=q.h * s.T)
        s.th = m.addVar(lb=s.R0, obj=1.)
        s.u = None
        if s.K is not None:
            s.u = m.addVars(s.I.p, ub=1.)
            m.addConstr(s.u.sum() <= s.K)
        uv = [s.u[j] for j in range(s.I.p)] if s.u else None
        m.ObjCon = s.cst
        m.addConstr(q.kappa * s.r >= gp.LinExpr(s.A.mean(0), zv))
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
            c = s.cap_cut(z, r)
            if c is not None:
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
            if c is None and not new:
                break
            if len(trace) % 20 == 0:                                 # remove the cuts that are not active
                m.optimize()
                for k in [k for k, v in active.items() if v.Slack < -.2]:
                    m.remove(active.pop(k))
        s.trace, s.root = trace, m.ObjVal
        s.troot = time.time() - t0
        info = lambda lb, nodes: dict(obj=s.best, start=s.start, lb=min(lb, s.best), gap=100 * max(0, 1 - lb / s.best), root=s.root,
                                      root_gap=100 * max(0, 1 - s.root / s.best), relax=trace[0][1], nodes=nodes, time=time.time() - t0,
                                      root_time=s.troot, n=s.n, **s.stat)
        if s.root >= s.best * (1 - gap):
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
                    c = s.cap_cut(z, r)
                    if c is not None:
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
                    c = s.cap_cut(z, r)
                    if c is not None:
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


def test():
    """Instances with two features: all the orders of the cases are enumerated."""
    import synthetic
    q0 = dataclasses.replace(synthetic.setting().par, h=5)
    for k in range(6):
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
        r = b.solve(tlim=60, gap=1e-4, start=np.ones(2), small=[300, 0][len(sys.argv) > 2])
        print(k, "N", I.N, "orders", len(mid), "enumeration: at least %.4f, at most %.4f" % (ops + b.R0, tot),
              {x: round(r[x], 4) for x in ("relax", "root", "lb", "obj", "nodes", "time", "sep", "cap", "opt")},
              "ok" if ops + b.R0 <= r["obj"] + 1e-6 and r["lb"] <= tot + 1e-6 and r["obj"] <= tot * (1 + 2e-4) + 1e-6 else "ERROR", flush=True)


def one(a):
    """One instance (its first T shifts) and one method, from the same initial policy."""
    import ieee, nyc, synthetic
    from sqope import solve_sqope
    data, k, C, T, method, tl = a
    if data == "synthetic":
        I, st = synthetic.generate(1000 + k, 1, 1)[0], synthetic.setting()
    elif data == "nyc":
        I, st = nyc.instance(k, 250)[0], nyc.setting()
    else:
        I, _, lv = ieee.instance(k, "amount")
        st = ieee.setting(lv)
    I = M.window(I, 0, T) if T < I.T else I
    q = dataclasses.replace(st.par, C=C)
    np.random.seed(0)
    h = M.fit_sqope(I, C, st, q, 1500)
    row = dict(data=data, k=k, T=I.T, N=I.N, p=I.p, C=C, method=method, limit=tl)
    if method == "MOSEK":
        p = solve_sqope(I, dataclasses.replace(q, norm_bound=h.info["norm_bound"], time_limit=tl, threads=2), warm=h)
        o = min(h.info["obj"], p.info["obj"])
        lb = min(p.info["bound"], o)
        return dict(row, obj=o, start=h.info["obj"], lb=lb, gap=100 * (1 - lb / o), nodes=p.info["nodes"], time=p.info["wall_time"])
    r = BranchCut(I, q).solve(h.beta / np.linalg.norm(h.beta), tl, sep=method != "no separability cuts", heur=method != "no dual directions",
                           small=10**9 if method == "no groups" else 300)
    return dict(row, **r)


def run(tl=120., full=300., workers=2):
    import pandas as pd
    from concurrent.futures import ProcessPoolExecutor
    R = os.path.join(HERE, "..", "results", "")
    pick = lambda f: pd.read_csv(R + f).query("method == 'SQOPE'")
    S, Y, F = pick("synthetic.csv").query("scenario == 'both'"), pick("nyc_2016_2019.csv").query("first_day == 250"), pick("ieee.csv").query("times == 'amount'")
    base = [("synthetic", int(r.instance), float(r.C)) for r in S.itertuples() if r.instance < 3]
    base += [("nyc", str(r.boro), float(r.C)) for r in Y.itertuples() if str(r.boro) in "125"]
    base += [("ieee", int(r.first_day), float(r.C)) for r in list(F.itertuples())[:3]]
    jobs = [(*b, T, m, tl if T < 90 else full) for T in (5, 10, 20, 999) for b in base for m in ("branch and cut", "MOSEK")]
    jobs += [(*b, 10, m, tl) for b in base for m in ("no separability cuts", "no dual directions")]
    jobs += [(*b, 20, "no groups", tl) for b in base]
    rows = []
    with ProcessPoolExecutor(workers) as ex:
        for x in ex.map(one, jobs):
            rows.append(x)
            pd.DataFrame(rows).to_csv(R + "branchcut.csv", index=False)


if __name__ == "__main__":
    run() if sys.argv[1:] == ["run"] else test()

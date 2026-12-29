"""The big-M model of SQOPE in Gurobi, to separate the effect of the formulation from that of the solver.

It is the model of sqope.solve_sqope with the same constants. The exponential cones are replaced by their linearizations,
which are added when they are violated (the capacity cuts of branchcut.py). Gurobi uses its own cuts and heuristics.
"""
import time

import gurobipy as gp
import numpy as np
from branchcut import capacity, environment
from gurobipy import GRB


def solve_bigm(I, q, warm, tlim=300., threads=2, gap=1e-3):
    """Returns the bound, the objective value and the coefficients of the best solution (None if there is none)."""
    t0 = time.time()
    N, p, T, B = I.N, I.p, I.T, float(q.norm_bound)
    xn = np.linalg.norm(I.X, axis=1)
    Sm = B * xn.max() + 1
    Mi = B * xn + Sm
    m = gp.Model(env=environment(threads))
    b, b0 = m.addMVar(p, lb=-B, ub=B), m.addMVar(1, lb=-Sm, ub=Sm)
    xi, r = m.addMVar(N), m.addMVar(1, vtype=GRB.INTEGER)
    y, pos, one = I.y.astype(float), I.y == 1, np.ones((N, 1))
    m.addConstr(xi + (y[:, None] * I.X) @ b + y[:, None] @ b0 >= 1)
    lanes = [(q.theta, 1 - q.delta, warm.tau_S)]
    if q.urgent_lane:
        lanes.append((q.theta_U if q.b_U is not None else None, q.delta, warm.tau_U))
    A = np.zeros((T, N))
    A[I.t, np.arange(N)] = I.s * (1 + q.work_margin)
    c = min(1., B / max(np.linalg.norm(warm.beta), 1e-12))
    zs, gs = [], []
    for l, ((theta, d, tau), route) in enumerate(zip(lanes, warm.route(I.X))):
        z = m.addMVar(N, vtype=GRB.BINARY)
        g = m.addMVar(1, lb=-Sm, ub=Sm)
        m.addConstr(I.X @ b - one @ g - Mi * z >= -Mi)
        m.addConstr(I.X @ b - one @ g - (Mi + q.eps) * z <= -q.eps)
        if l:
            m.addConstr(z <= zs[0]); m.addConstr(g >= gs[0])
        z.Start, g.Start = route.astype(float), float(np.clip(c * (tau - warm.beta0), -Sm, Sm))
        zs.append(z); gs.append(g)
    m.addConstr(A.mean(0) @ zs[0] <= q.kappa * r)
    if q.K is not None and q.K < p:
        u = m.addMVar(p, vtype=GRB.BINARY)
        m.addConstr(b <= B * u); m.addConstr(b >= -B * u); m.addConstr(u.sum() <= q.K)
        u.Start = (warm.beta != 0).astype(float)
    b.Start, b0.Start, r.Start = c * warm.beta, float(np.clip(c * warm.beta0, -Sm, Sm)), warm.r
    m.setObjective(.5 * (b @ b) + q.C * xi.sum() + q.h * T * r.sum() + float(I.v[pos].sum())
                   + sum(np.where(pos, -d * I.v, q.c_fa * I.w if l == 0 else 0.) @ z for l, (z, (_, d, _)) in enumerate(zip(zs, lanes))))
    m.Params.LazyConstraints, m.Params.MIPGap, m.Params.IntFeasTol = 1, gap, 1e-6
    m.Params.TimeLimit = max(1., tlim - (time.time() - t0))
    err = []

    def call(m, where):
        node = where == GRB.Callback.MIPNODE and m.cbGet(GRB.Callback.MIPNODE_STATUS) == GRB.OPTIMAL
        if not node and where != GRB.Callback.MIPSOL:
            return
        try:
            get = m.cbGetNodeRel if node else m.cbGetSolution
            rv = float(get(r)[0])
            for z, (theta, _, _) in zip(zs, lanes):
                if theta is not None:
                    x = np.clip(get(z), 0, 1)
                    L, w = capacity(A @ x, theta, q.robust)
                    if q.kappa * rv < L - 1e-5 * (1 + L):
                        a = w @ A
                        m.cbLazy(q.kappa * r[0] - a @ z >= L - a @ x)
        except Exception as e:
            err.append(e); m.terminate()
    m.optimize(call)
    if err:
        raise err[0]
    good = m.SolCount > 0
    return dict(lb=m.ObjBound, obj=m.ObjVal if good else np.inf, beta=b.X if good else None, nodes=int(m.NodeCount), time=time.time() - t0)

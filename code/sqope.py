"""SQOPE: Score-based Queue-aware Optimization for Prioritized Escalation.

Linear version of the mixed-integer exponential-cone model (SQOPE-MIEC) of the paper,
solved with MOSEK Fusion, plus the out-of-sample evaluation and the benchmark methods.

Notation follows the paper:
    cases i in N, shifts t in T, features x_i in R^p, labels y_i in {-1, 1},
    values v_i (loss if a positive is not reviewed), review times s_i (hours), shift t_i,
    kappa = hours of work per reviewer per shift.
Decisions: beta, beta0 (score f(x) = beta'x + beta0), thresholds tau_S <= tau_U, reviewers r.
Constraints:
    routing (big-M with margin eps), sparsity ||beta||_0 <= K, hinge + rotated cone,
    Kingman exponential cones for the total backlog and the urgent lane, stability cuts.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
try:                                  # MOSEK is only needed to solve the conic model (solve_sqope)
    import mosek.fusion as mf
    Expr, Domain, Matrix = mf.Expr, mf.Domain, mf.Matrix
except ImportError:
    mf = None


# ----------------------------------------------------------------------------- data
@dataclass
class Instance:
    """A set of historical cases.

    X : (N, p) features (already standardized).
    y : (N,) labels in {-1, 1}.
    v : (N,) loss if case i is a positive and it is not reviewed (ignored for negatives).
    s : (N,) review time in hours.
    t : (N,) shift index in {0, ..., T-1}.
    T : number of shifts.
    w : (N,) weight of each case in the false-alert cost (1 by default). After stratified
        sampling of negatives, w = 1 / sampling rate, so that the cost is unbiased.
    """
    X: np.ndarray
    y: np.ndarray
    v: np.ndarray
    s: np.ndarray
    t: np.ndarray
    T: int
    w: Optional[np.ndarray] = None
    name: str = "instance"
    feature_names: Optional[list] = None

    def __post_init__(self):
        self.X = np.asarray(self.X, float)
        self.y = np.asarray(self.y, int)
        assert set(np.unique(self.y)) <= {-1, 1}, "labels must be in {-1, 1}"
        self.v = np.asarray(self.v, float)
        self.s = np.asarray(self.s, float)
        self.t = np.asarray(self.t, int)
        if self.w is None:
            self.w = np.ones(len(self.y))
        assert self.t.min() >= 0 and self.t.max() < self.T

    @property
    def N(self):
        return len(self.y)

    @property
    def p(self):
        return self.X.shape[1]

    def work_matrix(self):
        """Sparse (T x N) matrix A with A[t_i, i] = s_i, so that W = A z."""
        return self.t, np.arange(self.N), self.s

    def subset(self, idx, name=None):
        return Instance(self.X[idx], self.y[idx], self.v[idx], self.s[idx], self.t[idx], self.T,
                        self.w[idx], name or self.name, self.feature_names)


@dataclass
class Params:
    """Parameters of the organization and of the model (see the notation table of the paper)."""
    kappa: float = 8.0            # hours per reviewer per shift
    h: float = 100.0              # cost of one reviewer per shift (the h of the paper is h * T)
    c_fa: float = 5.0             # cost of a false alert
    delta: float = 0.5            # fraction of v_i lost in the standard lane
    C: float = 1.0                # weight of the hinge loss
    K: Optional[int] = None       # max number of features (None = no sparsity constraint)
    b: float = 8.0                # total backlog limit (hours)
    alpha: float = 0.05           # P(B >= b) <= alpha
    b_U: Optional[float] = 2.0    # urgent backlog limit (None = no urgent constraint)
    alpha_U: float = 0.01
    eps: float = 1e-3             # routing margin
    norm_bound: Optional[float] = None  # bound on ||beta||_2 (None = 3 x norm of a plain SVM)
    warm_start: bool = True         # start from a feasible policy
    search_time: float = 10.0       # seconds of direction search for the start (0 = best SVM only)
    polish: bool = True             # re-optimize thresholds and staffing with the learned score fixed
    r_max: Optional[int] = None
    r_fixed: Optional[int] = None   # fix the staffing level (for frontiers)
    tail_control: bool = True       # False = SQOPE without tail control (stability only)
    robust: float = 0.5             # rho in [0, 1): protects against any future distribution of the
                                    # shifts with density <= 1/(1-rho) w.r.t. the training shifts
    work_margin: float = 0.0        # the work of every shift is inflated by this fraction
    stability_cuts: bool = True
    urgent_lane: bool = True        # False = single lane (tau_U = +inf)
    time_limit: float = 120.0
    mip_gap: float = 1e-4
    threads: int = 0
    outer_approx: bool = True       # conic relaxations by outer approximation (LPs)
    int_tol: float = 1e-6           # integrality tolerance of the solver
    verbose: bool = False

    @property
    def theta(self):
        return math.log(1.0 / self.alpha) / self.b

    @property
    def theta_U(self):
        return math.log(1.0 / self.alpha_U) / self.b_U


@dataclass
class Policy:
    """A routing and staffing policy. scorer maps an (n, p) feature matrix to scores."""
    scorer: Callable[[np.ndarray], np.ndarray]
    tau_S: float
    tau_U: float
    r: int
    beta: Optional[np.ndarray] = None
    beta0: Optional[float] = None
    info: dict = field(default_factory=dict)

    def route(self, X):
        f = self.scorer(X)
        z = f >= self.tau_S
        zU = f >= self.tau_U
        return z, zU & z


def linear_scorer(beta, beta0):
    beta = np.asarray(beta, float)
    return lambda X: np.asarray(X, float) @ beta + beta0


# ----------------------------------------------------------------------------- bounds
def fit_svm(inst: Instance, C=1.0, cost_sensitive=False, K=None):
    """Linear SVM (hinge loss, balanced classes). If K is given, only the K coefficients with
    the largest absolute value are kept and the SVM is refitted on those features."""
    from sklearn.svm import LinearSVC
    sw = None
    if cost_sensitive:
        sw = np.where(inst.y == 1, inst.v / max(inst.v[inst.y == 1].mean(), 1e-9), 1.0)

    def fit(cols):
        m = LinearSVC(C=C, loss="hinge", dual=True, max_iter=200000, class_weight="balanced")
        m.fit(inst.X[:, cols], inst.y, sample_weight=sw)
        b = np.zeros(inst.p)
        b[cols] = m.coef_.ravel()
        return b, float(m.intercept_[0])

    b, b0 = fit(np.arange(inst.p))
    if K is not None and K < inst.p:
        b, b0 = fit(np.sort(np.argsort(-np.abs(b))[:K]))
    return b, b0


def default_norm_bound(inst: Instance, par: Params):
    """Bound on ||beta||_2: a multiple of the norm of a plain SVM on the same data (the unit
    margin of the hinge loss fixes the scale of the score). It is a constraint of the model."""
    if par.norm_bound is not None:
        return float(par.norm_bound)
    b, _ = fit_svm(inst, par.C)
    return max(1.0, 3.0 * float(np.linalg.norm(b)))


# ----------------------------------------------------------------------------- model
def solve_sqope(inst: Instance, par: Params, fixed_scores: Optional[np.ndarray] = None,
                scorer: Optional[Callable] = None, warm: Optional[Policy] = None,
                cuts=()) -> Policy:
    """Solve the SQOPE model (linear score) on inst.

    If fixed_scores is given (with the scorer that produced them), the score is not learned:
    only the thresholds and the staffing are optimized (benchmarks B2-B4, "score, then queue").
    cuts: separability inequalities (S, D, J), sum_S (1 - z) + sum_D z + sum_J u >= 1, where the
    elements of S and D are i for z_i and N + i for zU_i.
    """
    if mf is None:
        raise ImportError('solve_sqope needs MOSEK (python -m pip install mosek, with a license)')
    N, p, T = inst.N, inst.p, inst.T
    pos, neg = inst.y == 1, inst.y == -1
    learn = fixed_scores is None
    with mf.Model("SQOPE") as M:
        if par.verbose:
            import sys
            M.setLogHandler(sys.stdout)
        M.setSolverParam("mioMaxTime", float(par.time_limit))
        M.setSolverParam("mioTolRelGap", float(par.mip_gap))
        if par.threads:
            M.setSolverParam("numThreads", int(par.threads))
        M.acceptedSolutionStatus(mf.AccSolutionStatus.Feasible)
        M.setSolverParam("mioConstructSol", "on")   # complete a warm start from integer values
        M.setSolverParam("mioTolAbsRelaxInt", par.int_tol)
        M.setSolverParam("mioConicOuterApproximation", "on" if par.outer_approx else "off")

        # ---- staffing
        work_total = float(inst.s.sum())
        r_max = par.r_max or max(1, int(math.ceil(3 * work_total / (T * par.kappa))) + 1)
        if par.r_fixed is not None:
            r = M.variable("r", 1, Domain.integral(Domain.inRange(par.r_fixed, par.r_fixed)))
        else:
            r = M.variable("r", 1, Domain.integral(Domain.inRange(0.0, float(r_max))))

        # ---- score
        # Routing uses g_i = beta'x_i - gamma, with gamma = tau - beta0 (the intercept only
        # enters the hinge loss). With ||beta||_2 <= Bn, |beta'x_i| <= Bn ||x_i||_2.
        onesN = Matrix.dense(N, 1, 1.0)
        if learn:
            Bn = default_norm_bound(inst, par)
            xn = np.linalg.norm(inst.X, axis=1)
            Smax = Bn * float(xn.max()) + 1.0
            beta = M.variable("beta", p, Domain.inRange(-Bn, Bn))
            beta0 = M.variable("beta0", 1, Domain.inRange(-Smax, Smax))
            lin = Expr.mul(Matrix.dense(inst.X), beta)
            score = Expr.add(lin, Expr.mul(onesN, beta0))
            route_base = lin
            Mi = Bn * xn + Smax
        else:
            fs = np.asarray(fixed_scores, float)
            Smax = float(np.abs(fs).max()) + 1.0
            route_base = Expr.constTerm(fs)
            Mi = np.abs(fs) + Smax
        gamS = M.variable("gammaS", 1, Domain.inRange(-Smax, Smax))
        gamU = M.variable("gammaU", 1, Domain.inRange(-Smax, Smax))

        # ---- routing variables and constraints (big-M constraints)
        z = M.variable("z", N, Domain.binary())
        zU = M.variable("zU", N, Domain.binary())

        def routing(zz, gam, tag):
            g = Expr.sub(route_base, Expr.mul(onesN, gam))
            # g >= -M (1 - z)  <=>  g + M - M z >= 0
            M.constraint(f"route1_{tag}", Expr.sub(g, Expr.mulElm(Mi, zz)),
                         Domain.greaterThan(-Mi))
            # g <= (M + eps) z - eps
            M.constraint(f"route2_{tag}", Expr.sub(g, Expr.mulElm(Mi + par.eps, zz)),
                         Domain.lessThan(-par.eps * np.ones(N)))

        routing(z, gamS, "S")
        if par.urgent_lane:
            routing(zU, gamU, "U")
            M.constraint("lanes", Expr.sub(zU, z), Domain.lessThan(0.0))
            M.constraint("tau_order", Expr.sub(gamS, gamU), Domain.lessThan(0.0))
        else:
            M.constraint("noU", zU, Domain.equalsTo(0.0))

        # ---- sparsity (at most K features) and learning term
        obj_terms = []
        if learn:
            if par.K is not None and par.K < p:
                u = M.variable("u", p, Domain.binary())
                M.constraint("sp1", Expr.sub(beta, Expr.mul(Bn, u)), Domain.lessThan(0.0))
                M.constraint("sp2", Expr.add(beta, Expr.mul(Bn, u)), Domain.greaterThan(0.0))
                M.constraint("card", Expr.sum(u), Domain.lessThan(float(par.K)))
            xi = M.variable("xi", N, Domain.greaterThan(0.0))
            # xi_i + y_i * score_i >= 1
            M.constraint("hinge", Expr.add(xi, Expr.mulElm(inst.y.astype(float), score)),
                         Domain.greaterThan(1.0))
            q = M.variable("q", 1, Domain.inRange(0.0, 0.5 * Bn ** 2))
            M.constraint("norm", Expr.vstack(q, Expr.constTerm(1, 1.0), beta),
                         Domain.inRotatedQCone())
            obj_terms += [Expr.sum(q), Expr.mul(par.C, Expr.sum(xi))]

        # ---- separability inequalities (optional, they strengthen the relaxation)
        if learn and len(cuts):
            sparse = par.K is not None and par.K < p
            ri, ci, va = [], [], []
            for k, (S, D, J) in enumerate(cuts):
                idx = [*S, *D, *(2 * N + j for j in J)]
                ri += [k] * len(idx); ci += [int(i) for i in idx]; va += [-1.0] * len(S) + [1.0] * (len(D) + len(J))
            x = Expr.vstack([z.asExpr(), zU.asExpr()] + ([u.asExpr()] if sparse else []))
            G = Matrix.sparse(len(cuts), 2 * N + (p if sparse else 0), ri, ci, va)
            M.constraint("separability", Expr.mul(G, x), Domain.greaterThan([1.0 - len(S) for S, _, _ in cuts]))

        # ---- work per shift
        rows, cols, vals = inst.work_matrix()
        A = Matrix.sparse(T, N, rows.astype(np.int32), cols.astype(np.int32),
                          vals * (1 + par.work_margin))
        W = Expr.mul(A, z)
        WU = Expr.mul(A, zU)
        cap = Expr.mul(Matrix.dense(T, 1, par.kappa), r)

        def robust_mean(om, tag):
            # mean of omega <= 1, or, with rho > 0, its worst case over the densities bounded by
            # 1/(1-rho), which is the conditional value-at-risk: eta + sum (om-eta)^+ /((1-rho)T) <= 1
            if par.robust <= 0:
                M.constraint("ksum" + tag, Expr.sum(om), Domain.lessThan(float(T)))
                return
            eta = M.variable("eta" + tag, 1, Domain.greaterThan(0.0))
            ex = M.variable("exc" + tag, T, Domain.greaterThan(0.0))
            M.constraint("cvar1" + tag, Expr.sub(Expr.add(ex, Expr.mul(Matrix.dense(T, 1, 1.0), eta)), om),
                         Domain.greaterThan(0.0))
            M.constraint("cvar2" + tag, Expr.add(Expr.sum(eta), Expr.mul(1 / ((1 - par.robust) * T), Expr.sum(ex))),
                         Domain.lessThan(1.0))

        # ---- service-level constraints (exponential cones)
        if par.tail_control:
            om = M.variable("omega", T, Domain.greaterThan(0.0))
            M.constraint("kexp", Expr.hstack(om, Expr.constTerm(T, 1.0),
                                             Expr.mul(par.theta, Expr.sub(W, cap))),
                         Domain.inPExpCone())
            robust_mean(om, "S")
            if par.urgent_lane and par.b_U is not None:
                omU = M.variable("omegaU", T, Domain.greaterThan(0.0))
                M.constraint("kexpU", Expr.hstack(omU, Expr.constTerm(T, 1.0),
                                                  Expr.mul(par.theta_U, Expr.sub(WU, cap))),
                             Domain.inPExpCone())
                robust_mean(omU, "U")
        if par.stability_cuts or not par.tail_control:
            M.constraint("stab", Expr.sub(Expr.sum(W), Expr.mul(T * par.kappa, r)),
                         Domain.lessThan(0.0))

        # ---- objective: L(pi) + R(beta, beta0)
        vpos = np.where(pos, inst.v, 0.0)
        wneg = np.where(neg, inst.w, 0.0)
        const = float(vpos.sum())
        L = Expr.add([Expr.constTerm(const),
                      Expr.dot(-(1 - par.delta) * vpos, z),
                      Expr.dot(-par.delta * vpos, zU),
                      Expr.dot(par.c_fa * wneg, z),
                      Expr.mul(par.h * T, Expr.sum(r))])   # staffing cost of the T shifts
        # check: v(1-z) + delta v (z - zU) = v - (1-delta) v z - delta v zU
        M.objective("cost", mf.ObjectiveSense.Minimize, Expr.add([L] + obj_terms))

        # ---- warm start (a feasible policy, e.g. the sequential SVM solution)
        if learn and warm is None and par.warm_start:
            if par.search_time > 0:
                from search import direction_search
                warm = direction_search(inst, par, time_limit=par.search_time)
            else:
                warm = sequential_start(inst, par)
        if warm is not None:
            zw, zUw = warm.route(inst.X)
            if not par.urgent_lane:
                zUw = np.zeros(N, bool)
            z.setLevel(zw.astype(float))
            zU.setLevel(zUw.astype(float))
            r.setLevel([float(warm.r)])
            if learn and warm.beta is not None:
                c = min(1.0, Bn / max(np.linalg.norm(warm.beta), 1e-12))
                bw, b0w = c * warm.beta, c * warm.beta0
                tSw = c * warm.tau_S
                tUw = c * warm.tau_U if np.isfinite(warm.tau_U) else Smax + b0w
                beta.setLevel(bw)
                beta0.setLevel([float(np.clip(b0w, -Smax, Smax))])
                gamS.setLevel([float(np.clip(tSw - b0w, -Smax, Smax))])
                gamU.setLevel([float(np.clip(tUw - b0w, -Smax, Smax))])
                if par.K is not None and par.K < p:
                    u.setLevel((np.abs(bw) > 0).astype(float))
                f = inst.X @ bw + b0w
                xi.setLevel(np.maximum(0, 1 - inst.y * f))
                q.setLevel([0.5 * float(bw @ bw)])

        t0 = time.time()
        M.solve()
        wall = time.time() - t0
        status = str(M.getPrimalSolutionStatus())
        info = dict(status=status, wall_time=wall,
                    obj=M.primalObjValue() if "Undefined" not in status else np.nan,
                    bound=M.getSolverDoubleInfo("mioObjBound"),
                    gap=M.getSolverDoubleInfo("mioObjRelGap"),
                    nodes=M.getSolverIntInfo("mioNumBranch"),
                    N=N, p=p, T=T, learned=learn,
                    start_obj=warm.info.get("obj") if warm is not None else None)
        if "Undefined" in status:
            raise RuntimeError(f"no feasible solution found ({status})")
        rv = int(round(r.level()[0]))
        gS, gU = float(gamS.level()[0]), float(gamU.level()[0])
        if learn:
            b, b0 = np.array(beta.level()), float(beta0.level()[0])
            b[np.abs(b) < 1e-9] = 0.0
            tS, tU = gS + b0, gU + b0
            if not par.urgent_lane:
                tU = np.inf
            pol = Policy(linear_scorer(b, b0), tS, tU, rv, b, b0, info)
        else:
            tU = gU if par.urgent_lane else np.inf
            pol = Policy(scorer, gS, tU, rv, info=info)
        # consistency check: the routing of the policy equals the binary variables
        zp, zUp = pol.route(inst.X)
        info["routing_mismatch"] = int((zp != (np.array(z.level()) > 0.5)).sum()
                                       + (zUp != (np.array(zU.level()) > 0.5)).sum())
    if learn and par.polish:
        # Polishing: with the learned score fixed, the thresholds and the staffing are
        # re-optimized exactly. This removes the effect of the integrality tolerances on the
        # routing, and it can only improve the operational cost of the learned score.
        import dataclasses
        sc = pol.scorer
        pp = thresholds_by_enumeration(sc(inst.X), inst, par, sc)
        info["polished_operational_obj"] = pp.info["obj"]
        pol = Policy(sc, pp.tau_S, pp.tau_U, pp.r, pol.beta, pol.beta0, info)
    return pol


# ----------------------------------------------------------------------------- fixed score
def _logmeanexp(a, axis=-1):
    m = a.max(axis=axis, keepdims=True)
    return (m + np.log(np.mean(np.exp(a - m), axis=axis, keepdims=True))).squeeze(axis)


def log_worst_mean(a, rho=0.0):
    """log of the largest mean of exp(a) over the distributions with density <= 1/(1-rho) with
    respect to the uniform one on the last axis (rho = 0: log of the plain mean)."""
    if rho <= 0:
        return _logmeanexp(a)
    a = -np.sort(-np.asarray(a, float), axis=-1)
    m = (1 - rho) * a.shape[-1]
    if m <= 1:
        return a[..., 0]
    w = np.clip(m - np.arange(a.shape[-1]), 0, 1) / m
    top = w > 0
    a0 = a[..., :1]
    return a0[..., 0] + np.log((np.exp(a[..., top] - a0) * w[top]).sum(-1))


def min_staff(W, theta, kappa, rho=0.0):
    """Smallest integer r with (1/T) sum_t exp(theta (W_t - kappa r)) <= 1, for each row of W.

    The condition is equivalent to kappa r >= (1/theta) log mean_t exp(theta W_t), which also
    implies the stability condition mean_t W_t <= kappa r."""
    need = log_worst_mean(theta * np.asarray(W, float), rho) / theta
    return np.maximum(0, np.ceil(need / kappa - 1e-12)).astype(int)


def thresholds_by_enumeration(scores, inst: Instance, par: Params, scorer=None) -> Policy:
    """Exact solution of the SQOPE model when the score is fixed.

    The cases are sorted by score. Every policy is then a pair of cut positions j <= k
    (the j best cases go to the urgent lane, the k best are reviewed), and for each cut the
    smallest feasible staffing level has a closed form (min_staff). All pairs are enumerated,
    so the result is optimal, ties in the scores being respected."""
    f = np.asarray(scores, float)
    N, T = inst.N, inst.T
    o = np.argsort(-f, kind="stable")
    fs = f[o]
    pos = (inst.y[o] == 1)
    vpos = np.where(pos, inst.v[o], 0.0)
    wneg = np.where(~pos, inst.w[o], 0.0)
    # cut positions where the score changes (a threshold cannot split tied scores)
    cuts = np.concatenate([[0], np.where(np.diff(fs) < 0)[0] + 1, [N]])
    # work per shift of the k best cases, for every cut k
    onehot = np.zeros((N, T))
    onehot[np.arange(N), inst.t[o]] = inst.s[o]
    Wc = np.vstack([np.zeros(T), np.cumsum(onehot, axis=0)])[cuts]       # (ncut, T)
    Wc *= 1 + par.work_margin
    cv = np.concatenate([[0.0], np.cumsum(vpos)])[cuts]
    cw = np.concatenate([[0.0], np.cumsum(wneg)])[cuts]
    const = vpos.sum()
    if par.tail_control:
        rS = min_staff(Wc, par.theta, par.kappa, par.robust)
    else:
        rS = np.maximum(0, np.ceil(Wc.mean(1) / par.kappa - 1e-12)).astype(int)
    use_U = par.urgent_lane
    if use_U and par.tail_control and par.b_U is not None:
        rU = min_staff(Wc, par.theta_U, par.kappa, par.robust)
    else:
        rU = np.zeros(len(cuts), int)
    # cost(k, j) = const - (1-delta) cv[k] - delta cv[j] + c_fa cw[k] + h T max(rS[k], rU[j])
    A = -(1 - par.delta) * cv + par.c_fa * cw
    Bj = -par.delta * cv if use_U else np.zeros(len(cuts))
    best = (np.inf, 0, 0, 0)
    for a in range(len(cuts)):
        js = np.arange(a + 1) if use_U else np.array([0])
        r = np.maximum(rS[a], rU[js])
        if par.r_fixed is not None:
            ok = r <= par.r_fixed
            if not ok.any():
                continue
            r = np.full(len(js), par.r_fixed)
            cost = A[a] + Bj[js] + par.h * T * r
            cost[~ok] = np.inf
        else:
            cost = A[a] + Bj[js] + par.h * T * r
        b = int(np.argmin(cost))
        if cost[b] < best[0]:
            best = (float(cost[b]), a, int(js[b]), int(r[b]))
    obj, a, jb, rv = best
    k, j = cuts[a], cuts[jb]

    def tau_at(k):
        if k == 0:
            return fs[0] + 1.0
        if k == N:
            return fs[-1] - 1.0
        return 0.5 * (fs[k - 1] + fs[k])
    tS = tau_at(k)
    tU = tau_at(j) if use_U else np.inf
    return Policy(scorer, float(tS), float(tU), rv,
                  info=dict(obj=obj + const, reviewed=int(k), urgent=int(j), exact=True))


# ----------------------------------------------------------------------------- evaluation
def lindley(W, cap, B0=0.0):
    """End-of-shift backlogs B_{t+1} = (B_t + W_t - cap)^+."""
    B = np.empty(len(W))
    b = B0
    for k, w in enumerate(W):
        b = max(0.0, b + w - cap)
        B[k] = b
    return B


def shift_work(inst: Instance, z):
    return np.bincount(inst.t, weights=inst.s * z, minlength=inst.T)


def evaluate(pol: Policy, inst: Instance, par: Params) -> dict:
    """Out-of-sample metrics of a policy on an instance (typically the test period)."""
    z, zU = pol.route(inst.X)
    pos, neg = inst.y == 1, inst.y == -1
    W, WU = shift_work(inst, z), shift_work(inst, zU)
    cap = par.kappa * pol.r
    B, BU = lindley(W, cap), lindley(WU, cap)
    v = inst.v
    lost = float(v[pos & ~z].sum())
    delayed = float(v[pos & z & ~zU].sum())
    caught_urgent = float(v[pos & zU].sum())
    fa = float(inst.w[neg & z].sum())
    theta = par.theta
    mgf = float(np.mean(np.exp(np.clip(theta * (W - cap), -700, 700))))
    return dict(
        r=pol.r, reviewed=int(z.sum()), urgent=int(zU.sum()),
        positives=int(pos.sum()), positives_reviewed=int((pos & z).sum()),
        value_total=float(v[pos].sum()), value_caught=float(v[pos & z].sum()),
        value_urgent=caught_urgent, value_lost=lost, false_alerts=fa,
        cost_per_shift=(lost + par.delta * delayed + par.c_fa * fa) / inst.T + par.h * pol.r,
        work_mean=float(W.mean()), work_max=float(W.max()), capacity=cap,
        P_B_ge_b=float((B >= par.b).mean()),
        P_BU_ge_bU=float((BU >= par.b_U).mean()) if par.b_U else np.nan,
        B_max=float(B.max()), B_mean=float(B.mean()),
        kingman_mgf=mgf, kingman_ok=mgf <= 1 + 1e-9,
    )


def stationary_tail(W, cap, bs, n_steps=200_000, burn=1_000, rng=None):
    """P(B_inf >= b) for iid shifts drawn from the empirical distribution of W (bootstrap)."""
    rng = np.random.default_rng(rng)
    Ws = rng.choice(np.asarray(W, float), size=n_steps + burn, replace=True)
    B = lindley(Ws, cap)[burn:]
    return np.array([(B >= b).mean() for b in np.atleast_1d(bs)])


# ----------------------------------------------------------------------------- benchmarks
def svm_scorer(inst: Instance, C=1.0, cost_sensitive=False, K=None):
    """Plain (B2) or value-weighted (B3) linear SVM, trained on the instance."""
    b, b0 = fit_svm(inst, C, cost_sensitive, K)
    return linear_scorer(b, b0)


def sequential_start(inst: Instance, par: Params) -> Policy:
    """Feasible starting policy for SQOPE: SVM with at most K features, then thresholds and
    staffing optimized with the score fixed (method B2)."""
    best = None
    for cs in (False, True):
        b, b0 = fit_svm(inst, par.C, cs, par.K)
        # rescale so that ||beta|| respects the norm bound of the model
        c = min(1.0, default_norm_bound(inst, par) / max(np.linalg.norm(b), 1e-12))
        b, b0 = c * b, c * b0
        sc = linear_scorer(b, b0)
        p2 = thresholds_by_enumeration(sc(inst.X), inst, par, sc)
        total = p2.info["obj"] + learning_term(b, b0, inst, par)
        if best is None or total < best[0]:
            best = (total, Policy(sc, p2.tau_S, p2.tau_U, p2.r, b, b0,
                                  dict(method="sequential start", cost_sensitive=cs, obj=total)))
    return best[1]


def learning_term(beta, beta0, inst: Instance, par: Params):
    """R(beta, beta0) = 0.5 ||beta||^2 + C sum_i max(0, 1 - y_i f(x_i))."""
    f = inst.X @ beta + beta0
    return 0.5 * float(beta @ beta) + par.C * float(np.maximum(0, 1 - inst.y * f).sum())


def boosting_scorer(inst: Instance, seed=0):
    """Gradient-boosted trees (B4). Uses xgboost if installed, else sklearn."""
    try:
        import xgboost as xgb
        clf = xgb.XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05,
                                subsample=0.8, random_state=seed, eval_metric="logloss")
    except ImportError:
        from sklearn.ensemble import HistGradientBoostingClassifier
        clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                             class_weight="balanced", random_state=seed)
    clf.fit(inst.X, (inst.y == 1).astype(int))

    def f(X):
        pr = np.clip(clf.predict_proba(np.asarray(X, float))[:, 1], 1e-9, 1 - 1e-9)
        return np.log(pr / (1 - pr))
    return f


def risk_only(inst: Instance, par: Params, scorer, r: int) -> Policy:
    """B1: review the highest scores until the average capacity kappa*r per shift is filled."""
    f = scorer(inst.X)
    order = np.argsort(-f)
    cum = np.cumsum(inst.s[order])
    k = int(np.searchsorted(cum, inst.T * par.kappa * r, side="right"))
    tau = f[order][k - 1] if k > 0 else np.inf
    return Policy(scorer, float(tau), np.inf, int(r), info=dict(method="B1"))


def score_then_queue(inst: Instance, par: Params, scorer) -> Policy:
    """B2-B4: score fixed, thresholds and staffing optimized exactly with the same constraints."""
    return thresholds_by_enumeration(scorer(inst.X), inst, par, scorer)

"""Numerical check of Theorem 3 on 200 random problems with a finite set of types of cases and a
given number of reviewers. The optimal policies are computed with MOSEK, and they have to review
the types in decreasing order of net value divided by congestion."""
import numpy as np
import mosek.fusion as mf

E, D = mf.Expr, mf.Domain


def optimal(a, S, theta, cap):
    """max a'q s.t. (1/T) sum_t exp(theta ((S q)_t - cap)) <= 1, 0 <= q <= 1."""
    T, n = S.shape
    with mf.Model() as M:
        q, w = M.variable(n, D.inRange(0., 1.)), M.variable(T)
        work = E.mul(mf.Matrix.dense(S), q)
        M.constraint(E.hstack(w, E.constTerm(T, 1.), E.mul(theta, E.sub(work, cap))), D.inPExpCone())
        M.constraint(E.sum(w), D.lessThan(float(T)))
        M.objective(mf.ObjectiveSense.Maximize, E.dot(a, q))
        M.solve()
        return np.array(q.level())


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    violations = 0
    for k in range(200):
        n, T = 12, 60
        cnt = rng.poisson(1.5, (T, n)).astype(float)
        if k % 4 >= 2:
            cnt[rng.random(T) < .15, :3] += 8                    # bursts of the first three types
        cnt[0] += 1
        nx = cnt.sum(0)
        s = np.full(n, .5) if k % 2 == 0 else rng.uniform(.2, 1.5, n)
        S, A = cnt * s, rng.uniform(-1, 6, n)
        theta, cap = rng.uniform(.1, 1.), .5 * S.sum(1).mean()
        q = optimal(nx * A, S, theta, cap)
        omega = np.exp(theta * (S @ q - cap))
        index = A / ((S * omega[:, None]).sum(0) / nx)
        yes, no = q > 1 - 1e-5, q < 1e-5
        lo = index[yes].min() if yes.any() else np.inf
        hi = index[no].max() if no.any() else -np.inf
        violations += max(0, hi - lo) > 1e-4 * max(abs(hi), 1e-9)
    print("violations of the order of Theorem 3:", violations, "of 200")

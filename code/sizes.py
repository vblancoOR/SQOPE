"""Sizes of the instances and of the model (SQOPE-MIEC) with the robust condition, one lane and no
limit on the number of features (table of sizes)."""
import os

from methods import Setting                              # sets one thread per process
import ieee
import nyc
import numpy as np
import pandas as pd
import synthetic


def row(data, tr, te):
    n = np.bincount(tr.t, minlength=tr.T)
    N, p, T = tr.N, tr.p, tr.T
    return {"data": data, "N": N, "N_test": te.N, "positives": (tr.y == 1).mean(), "p": p, "T": T, "T_test": te.T,
            "cases per shift": n.mean(), "busiest shift": n.max(), "binary": N, "integer": 1,
            "continuous": p + N + 2 * T + 4, "linear constraints": 3 * N + T + 2, "exponential cones": T,
            "second-order cone": p + 2}


if __name__ == "__main__":
    R = [row("synthetic", *synthetic.generate(1000 + k, *s)) for s in synthetic.SCENARIOS.values() for k in range(40)]
    R += [row("nyc", *nyc.instance(b, a)) for b in nyc.BOROUGHS for a in nyc.FIRST_DAYS]
    if os.path.exists(os.path.join(ieee.DATA, "train_transaction.csv")):
        R += [row("ieee", *ieee.instance(a)[:2]) for a in ieee.FIRST_DAYS]
    g = pd.DataFrame(R).groupby("data", sort=False)
    out = g.mean()
    out["busiest shift"], out["smallest N"], out["largest N"] = g["busiest shift"].max(), g.N.min(), g.N.max()
    print(out.round(2).T.to_string())

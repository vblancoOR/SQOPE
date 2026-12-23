"""Diagnosis with the historical data: ratio between the largest and the smallest average weight of
the types of cases (Theorem 3), for a policy that reviews 60% of the work of every shift."""
import os

from methods import Setting                              # sets one thread per process
import ieee
import nyc
import numpy as np
import pandas as pd
import synthetic


def weights(t, s, T, theta):
    W = .6 * np.bincount(t, s, T)
    w = np.exp(theta * (W - W.mean()))
    return (w / w.mean())[t]


def ratio(types, w, most_frequent=None):
    g = pd.DataFrame({"c": np.asarray(types), "w": w}).groupby("c").w.agg(["mean", "size"])
    g = g[g["size"] >= 100]
    if most_frequent:
        g = g.nlargest(most_frequent, "size")
    return g["mean"].max() / g["mean"].min()


if __name__ == "__main__":
    for name, sc in synthetic.SCENARIOS.items():
        o = []
        for k in range(40):
            tr, _ = synthetic.generate(1000 + k, *sc)
            w = weights(tr.t, tr.s, tr.T, np.log(20) / 4)
            c = tr.X[:, 2] > np.median(tr.X[:, 2]) + 1.5
            o.append(w[c].mean() / w[~c].mean())
        print(f"synthetic, {name}: {np.median(o):.1f}")
    d, _ = nyc.prepare()
    o = {}
    for b in nyc.BOROUGHS:
        for a in nyc.FIRST_DAYS:
            z = d[(d.boro == b) & (d.t >= a) & (d.t < a + 120)]
            o[b, a] = ratio(z.complaint_category, weights((z.t - a).values, 1. + z.na.values, 120, np.log(20) / 20), 5)
    o = pd.Series(o)
    print(f"building complaints: {o.median():.2f}, Staten Island {o['5'].median():.2f}")
    if os.path.exists(os.path.join(ieee.DATA, "train_transaction.csv")):
        d = ieee.prepare()[0]
        prod, amount = [], []
        for a in ieee.FIRST_DAYS:
            z = d[(d.day >= a) & (d.day < a + 30)]
            w = weights((z.sec // 28800 - 3 * a).astype(int).values, np.full(len(z), .25), 90, np.log(20) / 8)
            prod.append(ratio(z.ProductCD, w))
            amount.append(ratio(pd.qcut(z.TransactionAmt, 4, labels=False, duplicates="drop"), w))
        print(f"fraud: product {np.median(prod):.1f}, amount {np.median(amount):.1f}")

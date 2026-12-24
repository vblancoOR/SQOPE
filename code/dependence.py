"""Dependence between the shifts of the real data (Assumption A3): median correlation of the work of all
the cases in consecutive shifts and in shifts separated by one period (one day or five working days), and
percentage of test shifts at the limit of the backlog, observed and with independent shifts."""
import os

import ieee
import nyc
import numpy as np
import pandas as pd


def correlation(W, lag):
    return np.corrcoef(W[:-lag], W[lag:])[0, 1]


def report(name, works, period):
    c = np.median([[correlation(W, 1), correlation(W, period)] for W in works], axis=0)
    print(f"{name}: consecutive shifts {c[0]:.2f}, shifts separated by {period} {c[1]:.2f}")


if __name__ == "__main__":
    d = nyc.prepare()[0]
    works = []
    for b in nyc.BOROUGHS:
        for a in nyc.FIRST_DAYS:
            z = d[(d.boro == b) & (d.t >= a) & (d.t < a + 120)]
            works.append(np.bincount((z.t - a).values, 1. + z.na.values, 120))
    report("building complaints", works, 5)
    if os.path.exists(os.path.join(ieee.DATA, "train_transaction.csv")):
        d = ieee.prepare()[0]
        works = []
        for a in ieee.FIRST_DAYS:
            z = d[(d.day >= a) & (d.day < a + 30)]
            works.append(np.bincount((z.sec // 28800 - 3 * a).astype(int), minlength=90).astype(float))
        report("fraud", works, 3)
    v = pd.read_csv(os.path.join(os.path.dirname(__file__), "..", "results", "validity.csv"))
    v = v[(v.method == "SQOPE") & (v.rho == .5) & (v.alpha == .05) & (v.b_factor == 1)]
    print((100 * v.groupby("data")[["limit_test", "independent_test"]].mean()).round(1))

"""E-commerce fraud (IEEE-CIS). The data cannot be redistributed: download train_transaction.csv from
https://www.kaggle.com/c/ieee-fraud-detection (after accepting its rules) and copy it to data/.

The review team receives the alerts of a monitoring system, emulated with boosted trees trained
with the first 30 days. An instance has 30 days for training and the next 15 for test, with shifts
of 8 hours. The review times are simulated.

    python ieee.py [processes]
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

from methods import METHODS, Setting, review_factor, run_instance, summary      # sets one thread per process
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sqope import Instance, Params

HERE = os.path.dirname(os.path.abspath(__file__))
DATA, RES = os.path.join(HERE, "..", "data"), os.path.join(HERE, "..", "results")
FIRST_DAYS = list(range(30, 151, 15))[:8]                # first training day of each instance


def prepare(share=.04):
    """Alerts of the monitoring system and their features. Stored in data/cache."""
    cache = os.path.join(DATA, "cache", "ieee_alerts.pkl")
    if os.path.exists(cache):
        return pd.read_pickle(cache)
    path = os.path.join(DATA, "train_transaction.csv")
    if not os.path.exists(path):
        sys.exit("data/train_transaction.csv not found. See data/README.md.")
    d = pd.read_csv(path).sort_values("TransactionDT", kind="stable").reset_index(drop=True).copy()
    d["sec"] = d.TransactionDT - d.TransactionDT.min() // 86400 * 86400
    d["day"] = d.sec // 86400
    num = [c for c in d.select_dtypes("number").columns
           if c not in ("TransactionID", "isFraud", "TransactionDT", "sec", "day")]
    for c in ("ProductCD", "card4", "card6"):
        d[c + "_c"] = d[c].astype("category").cat.codes
        num.append(c + "_c")
    M = d[num].astype("float32").values
    # threshold with the scores of days 20-29 (model of days 0-19), final model with days 0-29
    tr, first = (d.day < 30).values, (d.day < 20).values
    boost = lambda m: HistGradientBoostingClassifier(max_iter=200, learning_rate=.06, random_state=0).fit(M[m], d.isFraud[m])
    thr = np.quantile(boost(first).decision_function(M[tr & ~first]), 1 - share)
    d["score"] = boost(tr).decision_function(M)
    key = d.card1.astype(str) + "_" + d.addr1.fillna(-1).astype(str)
    t = d.sec.values
    for sec, n in ((3600, "h1"), (86400, "h24")):        # recent transactions of the card
        o = np.zeros(len(d))
        for ix in d.groupby(key).indices.values():
            o[ix] = np.arange(len(ix)) - np.searchsorted(t[ix], t[ix] - sec)
        d["card_" + n] = np.log1p(o)
    X = pd.DataFrame({
        "score": d.score, "log_amount": np.log(d.TransactionAmt), "card_h1": d.card_h1, "card_h24": d.card_h24,
        "log_C1": np.log1p(d.C1), "log_C13": np.log1p(d.C13), "log_D1": np.log1p(d.D1.clip(lower=0).fillna(0)),
        "credit": (d.card6 == "credit") * 1., "addr_missing": d.addr1.isna() * 1.,
        "email_missing": d.P_emaildomain.isna() * 1., "gmail": (d.P_emaildomain == "gmail.com") * 1.,
        "anonymous": (d.P_emaildomain == "anonymous.com") * 1.})
    for c in "CHRS":
        X["prod_" + c] = (d.ProductCD == c) * 1.
    k = ((d.day >= 30) & (d.score >= thr)).values
    out = (d.loc[k, ["sec", "day", "isFraud", "TransactionAmt", "ProductCD"]].reset_index(drop=True),
           X[k].reset_index(drop=True))
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    pd.to_pickle(out, cache)
    return out


def instance(first_day, times="amount", L=30, L_test=15):
    d, X = prepare()[:2]
    v = d.TransactionAmt.values
    g = np.random.default_rng(7)
    if times == "amount":                                # 3 minutes + a term that grows with the amount
        x = np.log1p(v / np.median(v))
        s = .05 + .2 * x * review_factor(g, len(v)) / x.mean()
    else:
        s = np.full(len(v), .25)
    t = (d.sec // 28800).values
    out, mu = [], None
    for a, days in ((first_day, L), (first_day + L, L_test)):
        m = (t >= 3 * a) & (t < 3 * (a + days))
        x = X.values[m].astype(float)
        if mu is None:
            mu, sd = x.mean(0), x.std(0)
            sd[sd < 1e-9] = 1
        out.append(Instance((x - mu) / sd, np.where(d.isFraud.values[m] == 1, 1, -1), v[m], s[m],
                            t[m] - 3 * a, 3 * days, feature_names=list(X.columns)))
    j = list(X.columns).index("log_amount")
    return out[0], out[1], (j, sd[j])


def setting(log_value):
    par = Params(kappa=2, h=80, c_fa=5, delta=0, K=None, b=8, alpha=.05, robust=.5, b_U=None, urgent_lane=False)
    return Setting(par, evals_selection=1500, log_value=log_value)


def job(a):
    first_day, times, methods = a
    tr, te, log_value = instance(first_day, times)
    return [dict(times=times, first_day=first_day, **r) for r in run_instance(tr, te, setting(log_value), methods)]


if __name__ == "__main__":
    prepare()
    jobs = [(a, k, METHODS) for k in ("amount", "constant") for a in FIRST_DAYS]
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else None) as ex:
        df = pd.DataFrame([r for o in ex.map(job, jobs) for r in o])
    df.to_csv(os.path.join(RES, "ieee.csv"), index=False)
    for k, d in df.groupby("times"):
        print(f"\nreview times: {k}\n", summary(d, "first_day").to_string())

"""Building complaints of New York City (DOB Complaints Received, NYC Open Data).

An instance is a borough and a test period of 120 working days, with the previous 120 days for
training. Positives: complaints that end with a violation, with value 1. Review time: 2 visits if
the inspectors did not get access, 1 otherwise. Only information known on arrival is used in the
features (the history of the building and of its zip code uses inspections made before that date).

    python nyc.py [processes] [2016_2019 | 2022_2025]
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

from methods import Setting, run_instance, summary      # sets one thread per process
import numpy as np
import pandas as pd
from sqope import Instance, Params

HERE = os.path.dirname(os.path.abspath(__file__))
DATA, RES = os.path.join(HERE, "..", "data"), os.path.join(HERE, "..", "results")
BOROUGHS = {"1": "Manhattan", "2": "Bronx", "3": "Brooklyn", "4": "Queens", "5": "Staten Island"}
FIRST_DAYS = [130, 250, 370, 490, 610, 730]              # first training day of each instance
COMPARED = ["SVM", "gradient boosting", "net value", "net value per hour", "congestion index", "SQOPE"]

# disposition codes of the inspections: violation, no violation, and no access after two attempts
VIOLATION = {"A1", "A2", "A3", "A4", "A6", "A8", "A9", "AA", "AB", "AC", "B1", "B2", "H3", "H4", "L1", "L2",
             "L3", "V3", "K5", "K6", "ND", "P3", "RH", "RI", "RK", "R5", "V2"}
NO_VIOLATION = {"I2", "R1", "V1"}
NO_ACCESS = {"C2", "C4", "C7", "C8"}
# categories opened by the agency itself, which are not complaints of the public
AGENCY = {"7G", "6V", "1X", "1Y", "1Z", "1V", "1W", "1U", "7F", "7K", "8A", "6X", "6Y", "6Z", "6A", "6B", "6C",
          "6D", "4K", "4L", "4M", "4N", "4P", "4S", "4E", "4G", "4J", "4H", "4B", "2E", "2F", "2P", "2L", "3B",
          "3C", "3H", "5F", "5J", "7N", "7L", "7A", "1K", "1G"}


def prepare(period="2016_2019"):
    """Cases (t, y, na, boro, ...) and features. The result is stored in data/cache."""
    cache = os.path.join(DATA, "cache", f"nyc_{period}.pkl")
    if os.path.exists(cache):
        return pd.read_pickle(cache)
    d = pd.read_csv(os.path.join(DATA, f"nyc_dob_{period}.csv.gz"), dtype=str)
    for c in ("date_entered", "inspection_date"):
        d[c] = pd.to_datetime(d[c], format="%m/%d/%Y", errors="coerce")
    code = d.disposition_code
    d["y"], d["na"] = code.isin(VIOLATION).astype(int), code.isin(NO_ACCESS).astype(int)
    d = d[code.isin(VIOLATION | NO_VIOLATION | NO_ACCESS) & ~d.complaint_category.isin(AGENCY)
          & (d.date_entered != "2023-06-14")             # a bulk upload, not real arrivals
          & d.inspection_date.notna()].sort_values("date_entered")
    d["boro"] = d.community_board.str[0]
    d = d[d.boro.isin(list(BOROUGHS))]
    d["zip"] = d.zip_code.str.strip()
    d = d.reset_index(drop=True)
    # history of the building (365 days) and of the zip code (180 days)
    entered = d.date_entered.values.astype("datetime64[D]").astype(int)
    known = np.maximum(d.inspection_date.values.astype("datetime64[D]").astype(int), entered)
    for key, days in (("bin", 365), ("zip", 180)):
        out = np.zeros((len(d), 4))                      # complaints, violations, no access, inspections
        for g, ix in d.groupby(key).indices.items():
            if key == "bin" and len(set(str(g))) <= 2:   # generic building numbers
                continue
            o = ix[np.argsort(known[ix])]
            ks = known[o]
            cy, cn = np.r_[0, np.cumsum(d.y.values[o])], np.r_[0, np.cumsum(d.na.values[o])]
            a = np.searchsorted(ks, entered[ix] - days)
            z = np.maximum(np.searchsorted(ks, entered[ix]), a)
            es = np.sort(entered[ix])
            out[ix, 0] = np.searchsorted(es, entered[ix]) - np.searchsorted(es, entered[ix] - days)
            out[ix, 1], out[ix, 2], out[ix, 3] = cy[z] - cy[a], cn[z] - cn[a], z - a
        if key == "bin":
            for j, n in enumerate(["b_n", "b_viol", "b_noacc"]):
                d[n] = np.log1p(out[:, j])
        else:
            d["z_viol"] = (out[:, 1] + 2.5) / (out[:, 3] + 10)
            d["z_noacc"] = (out[:, 2] + 1.5) / (out[:, 3] + 10)
            d["z_n"] = np.log1p(out[:, 0])
    # shifts: working days (the complaints of the weekend are assigned to Monday)
    wd = d.date_entered.dt.dayofweek
    day = d.date_entered + pd.to_timedelta(np.where(wd >= 5, 7 - wd, 0), unit="D")
    d["t"] = np.searchsorted(np.sort(day.unique()), day.values)
    top = d.complaint_category.value_counts().index[:22]
    X = pd.get_dummies(d.complaint_category.where(d.complaint_category.isin(top), "other"), prefix="c").astype(float)
    X = pd.concat([X, d[["b_n", "b_viol", "b_noacc", "z_viol", "z_noacc", "z_n"]]], axis=1)
    out = d[["t", "y", "na", "boro", "complaint_category", "date_entered"]], X
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    pd.to_pickle(out, cache)
    return out


def instance(boro, first_day, period="2016_2019", L=120):
    d, X = prepare(period)
    out, mu = [], None
    for a in (first_day, first_day + L):
        m = ((d.boro == boro) & (d.t >= a) & (d.t < a + L)).values
        x = X.values[m]
        if mu is None:
            mu, sd = x.mean(0), x.std(0)
            sd[sd < 1e-9] = 1
        out.append(Instance((x - mu) / sd, np.where(d.y[m] == 1, 1, -1), np.ones(m.sum()),
                            1. + d.na[m].values, d.t[m].values - a, L, feature_names=list(X.columns)))
    return out


def setting():
    par = Params(kappa=5., h=.9, c_fa=0., delta=0., K=None, b=20., alpha=.05, robust=.5, b_U=None,
                 urgent_lane=False)
    return Setting(par, logit_iter=3000, poisson_alpha=1e-2, poisson_iter=1000, boosting_iter=150,
                   grid={"SVM": [.01, .1], "SQOPE": [.001, .01, .1], "rules": [.01, .1, 1]},
                   evals_selection=1500)


def job(a):
    boro, first_day, period, methods = a
    tr, te = instance(boro, first_day, period)
    return [dict(boro=boro, first_day=first_day, **r) for r in run_instance(tr, te, setting(), methods)]


if __name__ == "__main__":
    period = sys.argv[2] if len(sys.argv) > 2 else "2016_2019"
    days = prepare(period)[0].t.max() + 1
    jobs = [(b, t, period, COMPARED) for b in BOROUGHS for t in range(130, days - 240, 120)]
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else None) as ex:
        df = pd.DataFrame([r for o in ex.map(job, jobs) for r in o])
    df.to_csv(os.path.join(RES, f"nyc_{period}.csv"), index=False)
    print(len(jobs), "instances\n", summary(df, ["boro", "first_day"]).to_string())

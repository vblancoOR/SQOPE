"""SQOPE solved with MOSEK, started from the local search: base cases of the paper, service levels,
managerial trade-offs (size of the team, staffing cost, number of features, bursts), computational
performance, and two review lanes. The parameter C is the one selected in the base case. Rows are saved as they finish, and
the finished ones are skipped.

    python tradeoffs.py [processes]
    python tradeoffs.py check [processes]          # license, and some results of the paper
"""
import dataclasses
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

from methods import assess, fit, misses_service, run_instance, save, solve_from, window     # sets one thread per process
import ieee
import nyc
import synthetic
import numpy as np
import pandas as pd
from sqope import Instance, solve_sqope

RES = nyc.RES
FILES = {k: os.path.join(RES, k + ".csv") for k in ("mosek_real", "mosek_synthetic", "bursts", "performance", "lanes")}
RULES = ["net value per hour", "congestion index"]
SECONDS = float(os.environ.get("SQOPE_SECONDS", 3600))    # time limit of MOSEK for each model, with 2 threads
EVALS_K = 60000          # sparse scores need a longer search (also used with all the features, K = 99)
SIZES = [4, 6, 8, 10, 20, 30, 90]                        # training shifts in the performance experiment


def result(pol, te, par, h):
    """Test results of a policy, also at an equal service level, and information of the solver."""
    e = assess(pol, te, par)
    p, i, r = pol[0], pol[0].info, pol[0].r
    out = dict(r=r, cost=e["cost_per_shift"], loss=e["cost_per_shift"] - h * r, limit=e["P_B_ge_b"],
               reviewed=e["reviewed"] / te.T, positives=e["positives_reviewed"] / te.T, work=e["work_mean"],
               value_found=e["value_caught"] / e["value_total"],
               features=np.nan if p.beta is None else np.count_nonzero(p.beta), objective=i["obj"])
    for k in ("start_obj", "mosek_obj", "bound", "gap", "nodes", "mosek_time"):
        out[k] = i.get(k, np.nan)
    if par.r_fixed is None:
        while misses_service(e, par):
            p.r += 1
            e = assess(pol, te, par)
    out["r_equal"], out["cost_equal"] = p.r, e["cost_per_shift"]
    p.r = r
    return out


def job(a, seconds=SECONDS):
    data, group, first_day, change, level, method, C, r_base = a
    np.random.seed(0)
    if data == "nyc":
        tr, te = nyc.instance(str(group), first_day)
        st = nyc.setting()
    else:
        tr, te, log_value = ieee.instance(first_day, "constant" if data == "ieee-constant" else "amount")
        st = ieee.setting(log_value)
    st = dataclasses.replace(st, mosek_time=seconds)
    par, evals = st.par, None
    if change == "team":
        par = dataclasses.replace(par, r_fixed=max(1, int(level * r_base + .5)))
    elif change == "h":
        par = dataclasses.replace(par, h=level * par.h)
    elif change == "K":
        par, evals = dataclasses.replace(par, K=int(level)), EVALS_K
    elif change == "rho":
        par = dataclasses.replace(par, robust=level)
    elif change == "alpha":
        par = dataclasses.replace(par, alpha=level)
    elif change == "b":
        par = dataclasses.replace(par, b=level * par.b)
    pol = fit(method, tr, C, st, par, evals)
    w = assess(pol, tr, par)
    return [dict(data=data, group=group, first_day=first_day, change=change, level=level, method=method, C=C,
                 seconds=seconds, N=tr.N, limit_train=w["P_B_ge_b"], work_train=w["work_mean"], **result(pol, te, par, par.h))]


def job_synthetic(a):
    scenario, k, C = a
    np.random.seed(0)
    tr, te = synthetic.generate(1000 + k, *synthetic.SCENARIOS[scenario])
    st = dataclasses.replace(synthetic.setting(), mosek_time=SECONDS)
    pol = fit("SQOPE", tr, C, st)
    return [dict(scenario=scenario, instance=k, method="SQOPE", C=C, seconds=SECONDS, N=tr.N, **result(pol, te, st.par, st.par.h))]


def job_bursts(a):
    q, k = a
    tr, te = synthetic.generate(1000 + k, 1, 1, q=q)
    W = np.bincount(tr.t, tr.s, tr.T)                    # work of all the cases, per shift
    st = dataclasses.replace(synthetic.setting(), mosek_time=SECONDS)
    return [dict(q=q, instance=k, seconds=SECONDS, work_mean=W.mean(), work_sd=W.std(), **r)
            for r in run_instance(tr, te, st, ["net value", *RULES, "SQOPE"])]


def job_performance(a, seconds=SECONDS):
    """Solution of the model in instances of increasing size, with and without the start."""
    k, T, p, K, start = a
    np.random.seed(0)
    tr = window(synthetic.generate(1000 + k, 1, 1)[0], 0, T)
    if p > tr.p:                                         # features without information
        X = np.hstack([tr.X, np.random.default_rng(k).normal(size=(tr.N, p - tr.p))])
        tr = Instance(X, tr.y, tr.v, tr.s, tr.t, tr.T, tr.w)
    st = synthetic.setting()
    par = dataclasses.replace(st.par, C=.1, K=K or None)
    t0 = time.time()
    s = fit("SQOPE", tr, .1, st, par)[0]
    q = dataclasses.replace(par, time_limit=seconds, threads=st.mosek_threads, warm_start=False, polish=False,
                            norm_bound=s.info["norm_bound"])
    t1 = time.time()
    row = dict(instance=k, T=T, p=p, K=K, start=start, seconds=seconds, N=tr.N, search_obj=s.info["obj"], search_time=t1 - t0)
    try:
        i = solve_sqope(tr, q, warm=s if start else None).info
        row.update(mosek_obj=i["obj"], bound=i["bound"], gap=i["gap"], nodes=i["nodes"], time=i["wall_time"])
    except RuntimeError:                                 # no feasible solution within the time limit
        row.update(mosek_obj=np.nan, bound=np.nan, gap=np.nan, nodes=np.nan, time=time.time() - t1)
    return [row]


def lanes_setting(st):
    """Parameters with two lanes: the limit of the urgent lane is a quarter of the total one, and a
    positive in the standard lane loses 20% of its value."""
    return dataclasses.replace(st.par, urgent_lane=True, delta=.2, b_U=st.par.b / 4, alpha_U=.05)


def fit_lanes(version, method, inst, C, st, final=True):
    """A method with two lanes, or with one lane in which all the cases are urgent or standard."""
    two = lanes_setting(st)
    par = {"two lanes": two, "all standard": dataclasses.replace(two, urgent_lane=False),
           "all urgent": dataclasses.replace(st.par, b=two.b_U, alpha=two.alpha_U, delta=0.)}[version]
    f = fit(method, inst, C, st, par, None if final else st.evals_selection, final)
    if version == "all urgent":
        f[0].tau_U = f[0].tau_S
    return f


def job_lanes(a, seconds=SECONDS):
    """Complete protocol with two lanes. All the versions are evaluated with the same cost and limits."""
    data, group, k, version, method = a
    np.random.seed(0)
    if data == "nyc":
        (tr, te), st = nyc.instance(str(group), k), nyc.setting()
    else:
        (tr, te), st = synthetic.generate(1000 + k, 1, 1), synthetic.setting()
    st, two, cut = dataclasses.replace(st, mosek_time=seconds), lanes_setting(st), 2 * tr.T // 3
    first, val = window(tr, 0, cut), window(tr, cut, tr.T)
    Cs = st.grid_of(method)
    cost = [assess(fit_lanes(version, method, first, C, st, False), val, two)["cost_per_shift"] for C in Cs]
    C = Cs[int(np.argmin(cost))]
    pol = fit_lanes(version, method, tr, C, st)
    w, e = assess(pol, tr, two), assess(pol, te, two)
    return [dict(data=data, group=group, first_day=k, version=version, method=method, C=C, seconds=seconds, N=tr.N,
                 cost_train=w["cost_per_shift"], limit_train=w["P_B_ge_b"], limit_urgent_train=w["P_BU_ge_bU"],
                 urgent=e["urgent"] / te.T, limit_urgent=e["P_BU_ge_bU"], value_urgent=e["value_urgent"] / e["value_total"],
                 **result(pol, te, two, two.h))]


def lanes_jobs():
    instances = [("synthetic", 0, k) for k in range(40)] + [("nyc", int(b), a) for b in nyc.BOROUGHS for a in nyc.FIRST_DAYS]
    versions = [("two lanes", "SQOPE"), ("all urgent", "SQOPE"), ("all standard", "SQOPE"),
                *(("two lanes", m) for m in ("net value", *RULES))]
    return [(*i, *v) for v in versions for i in instances]


def run(ex, function, jobs, file):
    print(time.strftime("%d %b %H:%M"), os.path.basename(file), len(jobs), "runs are missing", flush=True)
    for n, k in enumerate(as_completed([ex.submit(function, j) for j in jobs]), 1):
        save(file, k.result())
        if n % 20 == 0 or n == len(jobs):
            print(time.strftime("%d %b %H:%M"), f"{n} of {len(jobs)}", flush=True)


def discard_unbounded():
    """Remove (once, with a copy in results/unbounded) the rows computed before the review times were bounded.
    The building data and the fraud data with constant times did not change."""
    old = os.path.join(RES, "unbounded")
    if os.path.exists(old):
        return
    os.makedirs(old + ".tmp", exist_ok=True)
    for k, file in FILES.items():
        copy = os.path.join(old + ".tmp", k + ".csv")
        if os.path.exists(file) and not os.path.exists(copy):
            shutil.copy(file, copy + ".part")
            os.replace(copy + ".part", copy)
        if os.path.exists(copy) and os.path.getsize(copy):
            d = pd.read_csv(copy)
            keep = d[d.data.isin(["nyc", "ieee-constant"])] if "data" in d else d[:0]
            print(k, len(keep), "of", len(d), "rows are kept", flush=True)
            if len(keep):
                keep.to_csv(file + ".tmp", index=False)
                os.replace(file + ".tmp", file)
            elif os.path.exists(file):
                os.remove(file)
    os.replace(old + ".tmp", old)


def key(values):
    return tuple(str(float(x)) if isinstance(x, (int, float, np.number)) else str(x) for x in values)


def missing(file, columns, jobs):
    """Jobs (their first elements are the columns) that are not in the file with this time limit."""
    done = set()
    if os.path.exists(file) and os.path.getsize(file):
        done = {key(r) for r in pd.read_csv(file).query("seconds == @SECONDS")[columns].itertuples(index=False)}
    return [j for j in jobs if key(j[:len(columns)]) not in done]


def base_cases():
    """Results of the paper, with the parameter C selected for each method."""
    base = pd.read_csv(os.path.join(RES, "nyc_2016_2019.csv")).assign(data="nyc").rename(columns={"boro": "group"})
    if os.path.exists(os.path.join(ieee.DATA, "train_transaction.csv")):
        ieee.prepare()
        f = pd.read_csv(os.path.join(RES, "ieee.csv")).assign(group=0)
        base = pd.concat([f.assign(data=f.times.map({"amount": "ieee", "constant": "ieee-constant"})), base])
    return base


def real_jobs():
    base = base_cases()
    team = base[base.method == "SQOPE"].set_index(["data", "group", "first_day"]).r
    out = []
    for change, levels, methods in (
            ("base", [1.], ["SQOPE"]), ("team", [1., .5, .75, 1.25, 1.5], ["SQOPE", *RULES]),
            ("h", [.5, 2.], ["SQOPE", *RULES]), ("rho", [0., .25, .75, .9], ["SQOPE"]),
            ("alpha", [.01, .1], ["SQOPE"]), ("b", [.5, 2.], ["SQOPE"]), ("K", [3., 5., 10., 99.], ["SQOPE"])):
        out += [(b.data, int(b.group), int(b.first_day), change, x, m, b.C, int(team[b.data, b.group, b.first_day]))
                for x in levels for m in methods for b in base[base.method == m].itertuples()
                if change == "base" or b.data != "ieee-constant"]
    return out


def performance_jobs():
    out = [(k, T, 5, 0, s) for T in SIZES for s in (1, 0) for k in range(5)]
    return out + [(k, 6, p, 0, 1) for p in (10, 20) for k in range(5)] + [(k, 6, 5, K, 1) for K in (2, 3) for k in range(5)]


def check(processes):
    """The license, a small model solved to optimality, and some results of the paper."""
    row = job_performance((0, 4, 5, 0, 0), 60.)[0]
    print("MOSEK, small model:", {k: round(row[k], 2) for k in ("N", "mosek_obj", "bound", "search_obj", "time")})
    good = row["gap"] < 1e-3
    b = base_cases()
    b = b[((b.data == "nyc") & (b.first_day == 370) & b.method.isin(RULES))
          | ((b.data == "nyc") & (b.first_day == 130) & (b.group == 5) & (b.method == "SQOPE"))
          | ((b.data == "ieee") & (b.first_day == 135) & b.method.isin([*RULES, "SQOPE"]))]
    jobs = [(x.data, x.group, x.first_day, "base", 1., x.method, x.C, 0) for x in b.itertuples()]
    with ProcessPoolExecutor(processes) as ex:
        new = [r[0]["cost"] for r in ex.map(job, jobs, [0.] * len(jobs))]        # only the search
    b = b.assign(here=new)[["data", "group", "first_day", "method", "cost", "here"]]
    print(b.to_string(index=False))
    gap = ((b.here - b.cost).abs() / b.cost).max()
    print(f"Largest relative difference with the paper: {gap:.1e}")
    good = good and gap < 1e-6
    print("CHECK PASSED" if good else "CHECK FAILED: this computer does not give the expected results")
    sys.exit(0 if good else 1)


if __name__ == "__main__":
    nyc.prepare()                                        # the caches are written before the processes start
    if sys.argv[1:2] == ["check"]:
        check(int(sys.argv[2]) if len(sys.argv) > 2 else None)
    discard_unbounded()
    real, F = real_jobs(), FILES
    s = pd.read_csv(os.path.join(RES, "synthetic.csv"))
    syn = [(x.scenario, int(x.instance), x.C) for x in s[s.method == "SQOPE"].itertuples()]
    columns = ["data", "group", "first_day", "change", "level", "method"]
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else None) as ex:
        run(ex, job, missing(F["mosek_real"], columns, [j for j in real if j[3] == "base"]), F["mosek_real"])
        run(ex, job_synthetic, missing(F["mosek_synthetic"], ["scenario", "instance"], syn), F["mosek_synthetic"])
        run(ex, job_performance, missing(F["performance"], ["instance", "T", "p", "K", "start"], performance_jobs()),
            F["performance"])
        run(ex, job, missing(F["mosek_real"], columns, real), F["mosek_real"])
        run(ex, job_bursts, missing(F["bursts"], ["q", "instance"], [(q, k) for q in (.3, .15, .075) for k in range(40)]),
            F["bursts"])
        run(ex, job_lanes, missing(F["lanes"], ["data", "group", "first_day", "version", "method"], lanes_jobs()), F["lanes"])

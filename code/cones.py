"""Branch and bound on the direction of the score, for scores with few features and a single lane.

A node is a simplicial cone of directions. Inside a cone most of the cases are surely reviewed or
surely dismissed for each threshold, and the rest are partially ordered, which gives the bounds.
cones.c is compiled the first time (it needs a C compiler).

    python cones.py [test]      check against the enumeration of all the orders in small instances
    python cones.py run         results/cones.csv
    python cones.py mosek       results/cones_mosek.csv, comparison with MOSEK with two features
"""
import ctypes as ct
import dataclasses
import itertools
import os
import subprocess
import sys
import tempfile

import methods as M
import numpy as np
from gradient import WIDTHS, Smooth, fit_gradient
from search import DirectionOracle
from sklearn.svm import SVC
from sqope import Instance

HERE = os.path.dirname(os.path.abspath(__file__))
SRC, LIB = os.path.join(HERE, "cones.c"), os.path.join(tempfile.gettempdir(), f"sqope_cones_{os.getuid()}.so")
if not os.path.exists(LIB) or os.path.getmtime(LIB) < os.path.getmtime(SRC):
    tmp = f"{LIB}.{os.getpid()}"
    subprocess.run(["cc", "-O3", "-march=native", "-ffp-contract=fast", "-shared", "-fPIC", "-o", tmp, SRC, "-lpthread", "-lm"], check=True)
    os.replace(tmp, LIB)
lib = ct.CDLL(LIB)
D, I_ = ct.POINTER(ct.c_double), ct.POINTER(ct.c_int)
EV=ct.CFUNCTYPE(ct.c_double,D,I_); lib.solve.restype=ct.c_double
f8=lambda a:np.ascontiguousarray(a,float); pd_=lambda a:a.ctypes.data_as(D)
class BB:
    def __init__(s,I,q):
        s.I,s.q=I,q; F=Smooth(I,q); s.a=f8(F.a); s.w=f8(F.s); s.t=I.t.astype(np.int32); s.cst=F.const; s.m=(1-q.robust)*I.T
        s.ex=DirectionOracle(I,q)
        c=SVC(C=q.C,kernel="linear",tol=1e-4,cache_size=500).fit(I.X,I.y); ya=np.zeros(I.N); ya[c.support_]=c.dual_coef_[0]
        ya*=np.sign(np.sum(ya*I.y)); al=ya*I.y; assert abs(ya.sum())<1e-6*(1+al.sum()) and al.min()>=-1e-9 and al.max()<=q.C*(1+1e-9)
        s.sa=np.array([al.sum()]); s.Q=(I.X.T@ya)[None]
    def solve(s,UB,gap=1e-3,tlim=50,K=None,every=200,times=(),thr=1):
        P=s.I.p; K=K or P; s.best=(UB,None)
        def ev(d,c):
            v=np.zeros(P); v[[c[i] for i in range(K)]]=[d[i] for i in range(K)]; f=s.ex(v)
            if f<s.best[0]: s.best=(f,v)
            return f
        sup=list(itertools.combinations(range(P),K)); sg=[np.diag(e) for e in itertools.product([1.,-1.],repeat=K)]
        cones=f8([x for _ in sup for x in sg]); cols=np.array([c for c in sup for _ in sg],np.int32)
        I,q=s.I,s.q; o=np.argsort(I.t,kind="stable"); L=[s.group(I.X[:,c],o) for c in sup]; c_=ct.c_double
        cat=lambda k,t:np.ascontiguousarray(np.concatenate([l[k] for l in L]),t); ip=lambda a:a.ctypes.data_as(I_)
        n=np.array([len(l[1]) for l in L],np.int32); nz=np.array([len(l[3]) for l in L],np.int32); s.sizes=n
        X,a,ptr,t,w=cat(0,float),cat(1,float),cat(2,np.int32),cat(3,np.int32),cat(4,float); cs=np.repeat(np.arange(len(sup)),len(sg)).astype(np.int32)
        X0,y0=f8(I.X.T.ravel()),f8(I.y); out=np.zeros(4); Q=f8(s.Q); tr=f8(np.c_[list(times) or [1e18],np.full(len(times) or 1,np.nan)]); cb=EV(ev)
        lb=lib.solve(len(sup),ip(n),ip(nz),pd_(X),pd_(a),ip(ptr),ip(t),pd_(w),K,I.T,c_(q.theta),c_(q.kappa),c_(q.h*I.T),c_(s.cst),c_(s.m),
            pd_(s.sa),pd_(Q),len(s.sa),pd_(cones),len(cones),ip(cs),c_(UB),c_(gap),c_(tlim),cb,every,pd_(out),pd_(tr),len(tr),thr,P,ip(cols),I.N,pd_(X0),pd_(y0),int((I.y==1).sum()),c_(q.C))
        return dict(lb=lb,ub=out[0],gap=1-lb/out[0],nodes=int(out[1]),open=int(out[2]),time=out[3],trace=tr)
    def group(s,X,o):
        """cases with the same features: one decision, with their total cost and their work in each shift"""
        U,inv=np.unique(X.round(9),axis=0,return_inverse=True); inv=inv.ravel(); n=len(U); T=s.I.T
        key,k=np.unique(inv.astype(np.int64)*T+s.I.t,return_inverse=True); w=np.bincount(k.ravel(),s.w)
        return U.T.ravel(),np.bincount(inv,s.a,n),np.searchsorted(key//T,np.arange(n+1)),key%T,w
def start(I,st,C,par=None,ev=3000):
    par=par or st.par
    g=min((fit_gradient(I,C,w,par,M.starting_points(I,st,par)) for w in WIDTHS),key=lambda p:p.info["obj"])
    return M.direction_search(I,dataclasses.replace(par,C=C),time_limit=1e9,seed=0,starts=[g.beta/np.linalg.norm(g.beta)],max_evals=ev)


def one(a):
    import ieee, nyc, synthetic
    data,k,C,K,thr,tl=a
    if data=="syn": tr,te=synthetic.generate(1000+k,1,1);st=synthetic.setting()
    elif data=="nyc": tr,te=nyc.instance(*k);st=nyc.setting()
    else: tr,te,lv=ieee.instance(k,"amount");st=ieee.setting(lv)
    q=dataclasses.replace(st.par,C=C,K=K if K<tr.p else None); np.random.seed(0)
    h=start(tr,st,C) if K>=tr.p else M.fit_sqope(tr,C,st,q,1500)
    B=BB(tr,q); r=B.solve(h.info["obj"],5e-3,tl,K=min(K,tr.p),thr=thr,times=[1,10,30,60,120]); U=r["ub"]
    pol=h if B.best[1] is None else B.ex.policy(B.best[1])
    c=M.assess((pol,None),te,st.par)
    return dict(data=data,k=str(k),N=tr.N,p=tr.p,K=K,C=C,start=h.info["obj"],obj=U,gap=100*r["gap"],nodes=r["nodes"],time=r["time"],g1=100*(1-r["trace"][0,1]/U),g10=100*(1-r["trace"][1,1]/U),test=c["cost_per_shift"],limit=c["P_B_ge_b"],feat=str([tr.feature_names[j] for j in np.flatnonzero(pol.beta)] if tr.feature_names else ""))


def run():
    import pandas as pd
    from concurrent.futures import ProcessPoolExecutor
    R = os.path.join(HERE, '..', 'results', '')
    f=lambda d:d[d.method=="SQOPE"]; N=f(pd.read_csv(R+"nyc_2016_2019.csv"));I=f(pd.read_csv(R+"ieee.csv")).query("times=='amount'");S=f(pd.read_csv(R+"synthetic.csv")).query("scenario=='both'")
    J=[("nyc",(str(r.boro),r.first_day),float(r.C),2,1,30) for r in N.itertuples()]+[("ieee",r.first_day,float(r.C),2,1,30) for r in I.itertuples()]
    J2=[("nyc",(str(r.boro),r.first_day),float(r.C),3,2,60) for r in N.itertuples() if r.first_day==250]+[("ieee",r.first_day,float(r.C),3,2,60) for r in I.itertuples() if r.first_day in(30,60)]
    J3=[("syn",r.instance,float(r.C),5,2,120) for r in S.itertuples() if r.instance<4]
    rows=[]
    for jobs,w in((J,4),(J2,2),(J3,2)):
        with ProcessPoolExecutor(w) as ex:
            for x in ex.map(one,jobs): rows.append(x); pd.DataFrame(rows).to_csv(R+"cones.csv",index=False)


def one_mosek(a):
    """two features, the same start, time limit and threads for MOSEK and for the cones"""
    import ieee, nyc
    from sqope import solve_sqope
    data,k,C,tl=a
    if data=="nyc": tr,te=nyc.instance(*k);st=nyc.setting()
    else: tr,te,lv=ieee.instance(k,"amount");st=ieee.setting(lv)
    q=dataclasses.replace(st.par,C=C,K=2); np.random.seed(0); h=M.fit_sqope(tr,C,st,q,1500)
    r=BB(tr,q).solve(h.info["obj"],5e-3,tl,K=2,thr=2)
    p=solve_sqope(tr,dataclasses.replace(q,norm_bound=h.info["norm_bound"],time_limit=tl,threads=2),warm=h)
    o=min(h.info["obj"],p.info["obj"])
    return dict(data=data,k=str(k),N=tr.N,C=C,limit=tl,start=h.info["obj"],obj=r["ub"],gap=100*r["gap"],time=r["time"],
        mosek_obj=o,mosek_bound=p.info["bound"],mosek_gap=100*(1-p.info["bound"]/o),mosek_nodes=p.info["nodes"],mosek_time=p.info["wall_time"])


def mosek(tl=300.):
    import pandas as pd
    from concurrent.futures import ProcessPoolExecutor
    R=os.path.join(HERE,'..','results',''); c=pd.read_csv(R+"cones.csv"); c=c[(c.K==3)]
    J=[(r.data,eval(r.k),float(r.C),tl) for r in c.itertuples()]; rows=[]
    with ProcessPoolExecutor(2) as ex:
        for x in ex.map(one_mosek,J): rows.append(x); pd.DataFrame(rows).to_csv(R+"cones_mosek.csv",index=False)


def test():
    import synthetic
    q = dataclasses.replace(synthetic.setting().par, C=1.)
    for k in range(4):
        a=M.window(synthetic.generate(1000+k,1,1)[0],0,6); XX=a.X[:,[0,2]].copy(); XX[:,1]=XX[:,1].round(0) if k%2==0 else XX[:,1]; I=Instance(XX,a.y,a.v,a.s,a.t,a.T); I.X=I.X; qq=dataclasses.replace(q,h=5,C=[.01,1.][k%2])
        b=BB(I,qq); ii=0;i,j=np.triu_indices(I.N,1); e=I.X[i]-I.X[j]; e=e[np.abs(e).sum(1)>0]; an=np.sort(np.mod(np.arctan2(e[:,1],e[:,0])+np.pi/2,np.pi)); an=np.r_[an,an+np.pi]; mid=(an+np.r_[an[1:],an[0]+2*np.pi])/2
        mid=mid if len(mid)<30000 else mid[::len(mid)//30000+1]
        ops=[b.ex.operational(I.X@[np.cos(x),np.sin(x)])[0] for x in mid]; tot=min(b.ex(np.array([np.cos(x),np.sin(x)])) for x in mid)
        r=b.solve(tot*1.2,1e-3,5,every=1); print("N",I.N,"angles",len(mid),"enumeration %.3f"%tot,"bb lb %.3f ub %.3f"%(r["lb"],r["ub"]),{k:r[k] for k in("nodes","open","time")},"ok",r["lb"]<=tot+1e-6)


if __name__ == "__main__":
    {"run": run, "mosek": mosek}.get(sys.argv[1] if len(sys.argv) > 1 else "", test)()

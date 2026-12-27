// Branch and bound on the direction of the score. A node is a simplicial cone of directions.
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <time.h>
#include <pthread.h>
#include <unistd.h>
#define PM 32
typedef double (*eval_t)(const double*,const int*);
typedef struct {double lb,cI; double*u,*W; int n; int*A; int c[8]; int su,bi,bj; double R;} Node;
typedef struct {int N,p,T; const double*X,*a,*s; const int*t,*ptr; double th,ka,hT,cst,m; double*lo,*hi; double target,Rl,width; double *dp; double tl,th_; double*pw; int*ch; double*D,*cen; int*ord; } G;
static double now(){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+1e-9*t.tv_nsec;}
// continuous staffing; if pr!=NULL also the weights of the shifts (gradient in W times kappa)
static double kth(double*v,int n,int k);
static double staff(const G*g,const double*W,double*pr){
  int T=g->T,k=(int)ceil(g->m-1e-12); double v[T],m=g->m; memcpy(v,W,T*sizeof(double));
  double cut=kth(v,T,T-k), mx=0; int ab=0,eq=0; for(int i=0;i<T;i++){if(W[i]>mx)mx=W[i]; ab+=W[i]>cut; eq+=W[i]==cut;}
  double we=(m-ab)/eq, e=0, th=g->th; double x[T];
  for(int i=0;i<T;i++) x[i]=0;
  for(int i=0;i<T;i++) if(W[i]>=cut) x[i]=(W[i]>cut?1:we)*exp(th*(W[i]-mx));
  for(int i=0;i<T;i++) e+=x[i];
  if(pr) for(int i=0;i<T;i++) pr[i]=x[i]/e;
  return (mx+log(e/m)/th)/g->ka;}
// lower bound of the operational cost: cost cI and work WI of the sure cases, ambiguous list A
static double bound(G*g,double cI,const double*WI,const int*A,int n){
  int T=g->T; double W1[T],pr[T],Wm[T]; memcpy(W1,WI,T*sizeof(double)); double ca=0;
  {int c=-1;double run=0,b=0; for(int j=0;j<n;j++){int i=A[j]; if(g->ch[i]!=c){ca+=b;c=g->ch[i];run=b=0;} run+=g->a[i]; if(run<b)b=run;} ca+=b;}
  for(int j=0;j<n;j++){int i=A[j]; if(g->a[i]<0){ for(int e=g->ptr[i];e<g->ptr[i+1];e++)W1[g->t[e]]+=g->s[e];}}
  double rl=staff(g,WI,NULL), rh=staff(g,W1,NULL);
  int r0=(int)ceil(rl-1e-9), r1=(int)ceil(rh-1e-9); if(r0<0)r0=0; if(r1<r0)r1=r0;
  double best=g->hT*r1+cI+ca;                 // enough reviewers for all the useful ambiguous cases
  if(r1==r0) return best+g->cst;
  if(g->hT*r0+cI+ca+g->cst>=g->target-g->Rl) return g->hT*r0+cI+ca+g->cst;
  for(int f=0;f<3;f++){}                      
  double*pw=g->pw; double lbr[64]; int nr=r1-r0; if(nr>64){nr=64;} for(int k=0;k<nr;k++) lbr[k]=g->hT*(r0+k)+cI+ca;
  static const double mu[]={.25,.5,1,2,4};
  for(int c=0;c<2;c++){ double fr=c?.75:.35;
    for(int i=0;i<T;i++) Wm[i]=WI[i]+fr*(W1[i]-WI[i]);
    double rm=staff(g,Wm,pr), k0=rm; for(int i=0;i<T;i++) k0-=pr[i]*Wm[i]/g->ka;
    double wI=0; for(int i=0;i<T;i++) wI+=pr[i]*WI[i]/g->ka;
    for(int j=0;j<n;j++){int i=A[j]; {double y=0; for(int e=g->ptr[i];e<g->ptr[i+1];e++)y+=pr[g->t[e]]*g->s[e]; pw[j]=y/g->ka;}}
    for(int q=0;q<5;q++){ double M=mu[q]*g->hT, z=0;
      {int c=-1;double run=0,b=0; for(int j=0;j<n;j++){int i=A[j]; if(g->ch[i]!=c){z+=b;c=g->ch[i];run=b=0;} run+=g->a[i]+M*pw[j]; if(run<b)b=run;} z+=b;}
      double b=cI+z+M*(k0+wI);
      for(int k=0;k<nr;k++){double x=b+(g->hT-M)*(r0+k); if(x>lbr[k]) lbr[k]=x;}
    }}
  for(int k=0;k<nr;k++) if(lbr[k]<best) best=lbr[k];
  if(r1-r0>64){double x=g->hT*(r0+64)+cI+ca; if(x<best)best=x;}
  return best+g->cst;}
// exact cost of the best cut when the open cases are completely ordered
static double ordered(G*g,double cI,const double*WI,const int*A,int n){
  int T=g->T; double W[T],c=cI,best; memcpy(W,WI,T*8); best=c+g->hT*fmax(0,ceil(staff(g,W,NULL)-1e-9));
  for(int j=0;j<n;j++){int i=A[j]; c+=g->a[i]; for(int e=g->ptr[i];e<g->ptr[i+1];e++)W[g->t[e]]+=g->s[e];
    if(c<best){double v=c+g->hT*fmax(0,ceil(staff(g,W,NULL)-1e-9)); if(v<best)best=v;}}
  return best+g->cst;}
// thresholds: the interval with the worst bound is split in two, until it is not useful
typedef struct {double ta,tb,cI,b; int n,done; double*W; int*A;} Leaf;
#define LM 160
int BUD=60;
static double rec(G*g,double cI,const double*WI,const int*A,int n,int budget){
  Leaf L[LM]; int nl=1,T=g->T; double cut=g->target-g->Rl;
  L[0]=(Leaf){-INFINITY,INFINITY,cI,0,n,0,malloc(T*8),malloc((n+1)*sizeof(int))}; memcpy(L[0].W,WI,T*8); memcpy(L[0].A,A,n*sizeof(int)); L[0].b=bound(g,cI,WI,A,n);
  double out;
  for(;;){ int w=-1; double mb=INFINITY; for(int k=0;k<nl;k++) if(L[k].b<mb){mb=L[k].b;w=k;}
    out=mb; if(mb>=cut||nl+1>=LM||nl>budget) break;
    if(L[w].done){ // the worst one cannot be improved: refine others only to fix more cases
      break;}
    Leaf*q=L+w; if(q->n&&g->ch[q->A[0]]==g->ch[q->A[q->n-1]]){double v=ordered(g,q->cI,q->W,q->A,q->n); q->b=fmax(q->b,v);q->done=1;continue;}
    double mn=INFINITY,mx=-INFINITY,wd=0; for(int k=0;k<q->n;k++){int i=q->A[k];double l=g->lo[i],h=g->hi[i],c=.5*(l+h);wd+=h-l;if(c<mn)mn=c;if(c>mx)mx=c;}
    double l=q->ta,h=q->tb; if(q->n)wd/=q->n; if(q->n<2){q->done=1;continue;}
    if(h-l<.35*wd){q->done=1;continue;}
    if(l<mn)l=mn; if(h>mx)h=mx; double tm=.5*(l+h); if(!(tm>q->ta&&tm<q->tb)||h-l<1e-11){q->done=1;continue;}
    Leaf c[2]; for(int e=0;e<2;e++){double x=e?tm:q->ta,y=e?q->tb:tm; c[e]=(Leaf){x,y,q->cI,0,0,0,malloc(T*8),malloc((q->n+1)*sizeof(int))}; memcpy(c[e].W,q->W,T*8);
      for(int k=0;k<q->n;k++){int i=q->A[k]; if(g->lo[i]>=y){c[e].cI+=g->a[i];for(int z=g->ptr[i];z<g->ptr[i+1];z++)c[e].W[g->t[z]]+=g->s[z];} else if(g->hi[i]>=x)c[e].A[c[e].n++]=i;}
      c[e].b=fmax(q->b,bound(g,c[e].cI,c[e].W,c[e].A,c[e].n));}
    free(q->W);free(q->A); L[w]=c[0]; L[nl++]=c[1]; }
  for(int k=0;k<nl;k++){ if(L[k].b<cut){if(L[k].ta<g->tl)g->tl=L[k].ta; if(L[k].tb>g->th_)g->th_=L[k].tb;} free(L[k].W);free(L[k].A);}
  return out;}
// bound of a node over its open cases. The cases that are surely in or out at all the surviving thresholds are fixed.
typedef struct {double c;int k;} CK; static int cmpc(const void*a,const void*b){double x=((CK*)a)->c,y=((CK*)b)->c;return x<y?1:x>y?-1:0;}
#define TRY 16
int nochain=0,nofix=0; static void chains(G*g,Node*x){ if(nochain){for(int i=0;i<x->n;i++)g->ch[x->A[i]]=i;return;} int n=x->n,p=g->p; CK*o=malloc((n+1)*sizeof(CK)); int*last=malloc((n+1)*sizeof(int)),*cid=malloc((n+1)*sizeof(int)),*cnt=calloc(n+2,sizeof(int)); int act[TRY],na=0,nc=0;
  for(int i=0;i<n;i++){double c=0;for(int k=0;k<p;k++)c+=g->D[k*(size_t)n+i];o[i]=(CK){c,i};} qsort(o,n,sizeof(CK),cmpc);
  for(int q=0;q<n;q++){int i=o[q].k,f=-1; for(int e=0;e<na;e++){int l=last[act[e]],ok=1; for(int k=0;k<p;k++)if(g->D[k*(size_t)n+l]<g->D[k*(size_t)n+i]-1e-11){ok=0;break;} if(ok){f=e;break;}}
    int c; if(f>=0)c=act[f]; else {c=nc++; if(na<TRY)f=na++; else f=TRY-1;} for(int e=f;e>0;e--)act[e]=act[e-1]; act[0]=c; last[c]=i; cid[q]=c; cnt[c+1]++;}
  for(int c=0;c<nc;c++)cnt[c+1]+=cnt[c]; int*B=malloc((n+1)*sizeof(int)); for(int q=0;q<n;q++){int i=x->A[o[q].k]; g->ch[i]=cid[q]; B[cnt[cid[q]]++]=i;}
  memcpy(x->A,B,n*sizeof(int)); free(B);free(o);free(last);free(cid);free(cnt);}
int SPREAD=1;
static double lbL(G*g,Node*x,int fix){
  int n=x->n,p=g->p,*A=x->A; double*lo=g->lo,*hi=g->hi,*d=g->dp,*c=g->dp+g->N;
  double*l2=c+g->N,*h2=l2+g->N;
  for(int i=0;i<n;i++){l2[i]=INFINITY;h2[i]=-INFINITY;}
  for(int k=0;k<p;k++){const double*v=x->u+k*p; memset(d,0,n*sizeof(double));
    for(int j=0;j<p;j++){double e=v[j]; if(e==0)continue; const double*q=g->X+(size_t)j*g->N; for(int i=0;i<n;i++)d[i]+=e*q[A[i]];}
    memcpy(g->D+k*(size_t)n,d,n*8);
    for(int i=0;i<n;i++){l2[i]=d[i]<l2[i]?d[i]:l2[i];h2[i]=d[i]>h2[i]?d[i]:h2[i];}}
  double w=0; for(int i=0;i<n;i++){w+=h2[i]-l2[i]; lo[A[i]]=l2[i]-1e-12; hi[A[i]]=h2[i]+1e-12;} g->width=n?w/n:0;
  g->tl=INFINITY;g->th_=-INFINITY;
  int*o0=g->ord; memcpy(o0,A,n*sizeof(int)); chains(g,x); A=x->A; double v=rec(g,x->cI,x->W,A,n,p==1?LM:BUD);
  if(SPREAD&&p>1&&g->tl<=g->th_){ // edge with the largest change of the scores of the open cases near the surviving thresholds
    double E[PM][PM]; memset(E,0,sizeof E); for(int j=0;j<n;j++){ int i=o0[j]; if(lo[i]>=g->th_||hi[i]<g->tl)continue; double wt=fabs(g->a[i]); for(int a=0;a<p;a++)for(int b=a+1;b<p;b++)E[a][b]+=wt*fabs(g->D[a*(size_t)n+j]-g->D[b*(size_t)n+j]);}
    double b=-1; for(int a=0;a<p;a++)for(int c=a+1;c<p;c++)if(E[a][c]>b){b=E[a][c];x->bi=a;x->bj=c;} }
  if(!nofix&&fix&&g->tl<=g->th_){int k=0; for(int j=0;j<n;j++){int i=A[j]; if(lo[i]>=g->th_){x->cI+=g->a[i];for(int e=g->ptr[i];e<g->ptr[i+1];e++)x->W[g->t[e]]+=g->s[e];} else if(hi[i]>=g->tl)A[k++]=i;} x->n=k; x->A=realloc(A,(k?k:1)*sizeof(int));}
  return v;}
// max over beta in the cone of q'beta - |beta|^2/2 (coordinate ascent)
static double conj(const double*u,const double*q,int p){
  double l[PM]={0},b[PM]={0},v=0,old=-1;
  for(int it=0;it<2000;it++){ for(int k=0;k<p;k++){double gk=0,n2=0; for(int j=0;j<p;j++){gk+=(q[j]-b[j])*u[k*p+j];n2+=u[k*p+j]*u[k*p+j];}
      double nl=fmax(0,l[k]+gk/n2),d=nl-l[k]; l[k]=nl; for(int j=0;j<p;j++)b[j]+=d*u[k*p+j];}
    v=0; for(int j=0;j<p;j++)v+=q[j]*b[j]-.5*b[j]*b[j]; if(v-old<1e-9*(1+fabs(v)))break; old=v;}
  // valid upper bound also without convergence: q-b-eta*e is moved into the polar cone, with e'u_k>=1
  double e[PM]={0},mn=INFINITY,eta=0,o=0; for(int k=0;k<p;k++)for(int j=0;j<p;j++)e[j]+=u[k*p+j];
  for(int k=0;k<p;k++){double z=0;for(int j=0;j<p;j++)z+=e[j]*u[k*p+j]; if(z<mn)mn=z;} if(mn<=1e-9){double z=0;for(int j=0;j<p;j++)z+=q[j]*q[j];return .5*z;}
  for(int k=0;k<p;k++){double z=0;for(int j=0;j<p;j++)z+=(q[j]-b[j])*u[k*p+j]; if(z>eta)eta=z;}
  for(int j=0;j<p;j++){double z=b[j]+eta*e[j]/mn;o+=z*z;} return .5*o*(1+1e-12);}

// nq dual solutions of the training problem: sa[k]=sum alpha, Q[k]=sum alpha y x
static double lbR(const double*u,const int*c,const double*sa,const double*Q,int nq,int p,int P){double b=0;for(int k=0;k<nq;k++){double qq[PM];for(int j=0;j<p;j++)qq[j]=Q[k*P+c[j]];double v=sa[k]-conj(u,qq,p); if(v>b)b=v;}return b;}

static Node*mk(int p,int T,int n){Node*x=malloc(sizeof(Node));x->u=malloc(p*p*8);x->W=malloc(T*8);x->A=malloc((n?n:1)*sizeof(int));x->n=n;return x;}
static void del(Node*x){free(x->u);free(x->W);free(x->A);free(x);}
// k-th smallest (0-based) of v (modified)
static double kth(double*v,int n,int k){int l=0,h=n-1;while(l<h){double x=v[(l+h)/2];int i=l,j=h;while(i<=j){while(v[i]<x)i++;while(v[j]>x)j--;if(i<=j){double t=v[i];v[i]=v[j];v[j]=t;i++;j--;}}if(k<=j)h=j;else if(k>=i)l=i;else break;}return v[k];}
// bound of the learning term in a cone, with the dual solution of the training problem on its central ray
typedef struct {int N,np; const double*X,*y; double C; double*g,*v,*w;} Tr;
static double rayR(Tr*r,const double*u,const int*c,int p){
  int N=r->N; double d[PM]={0},z=0; for(int k=0;k<p;k++)for(int j=0;j<p;j++)d[j]+=u[k*p+j]; for(int j=0;j<p;j++)z+=d[j]*d[j]; z=sqrt(z); if(z<1e-9)return 0; for(int j=0;j<p;j++)d[j]/=z;
  double*g=r->g; memset(g,0,N*8); for(int j=0;j<p;j++){const double*x=r->X+(size_t)c[j]*N;for(int i=0;i<N;i++)g[i]+=d[j]*x[i];}
  double lo=0,hi=-1,cc=0,best=-INFINITY,bq[PM]={0},bs=0; double*v=r->v,*w=r->w;
  for(int it=0;it<14;it++){ // active cases for the scale cc: exactly balanced, so the dual solution is feasible
    for(int i=0;i<N;i++)w[i]=v[i]=r->y[i]-cc*g[i]+i*1e-13; double b=kth(w,N,r->np-1); double qd=0;int na=0;
    for(int i=0;i<N;i++){int ac=r->y[i]>0?v[i]>b:v[i]<=b; if(ac){qd+=r->y[i]*g[i];na++;}}
    qd*=r->C; double val=r->C*na-.5*fmax(qd,0)*fmax(qd,0);
    if(val>best){best=val;bs=r->C*na; for(int j=0;j<p;j++){const double*x=r->X+(size_t)c[j]*N;double e=0;for(int i=0;i<N;i++){int ac=r->y[i]>0?v[i]>b:v[i]<=b;if(ac)e+=r->y[i]*x[i];}bq[j]=e*r->C;}}
    if(qd>cc)lo=cc;else hi=cc; if(hi==0)break; if(hi<0)cc=it?cc*4:fmin(qd,.1);else cc=.5*(lo+hi);}
  return bs-conj(u,bq,p);}
static void push(Node***h,int*n,int*cap,Node*x){if(*n==*cap){*cap=*cap?2**cap:1024;*h=realloc(*h,*cap*sizeof(Node*));}
  int i=(*n)++; while(i&&(*h)[(i-1)/2]->lb>x->lb){(*h)[i]=(*h)[(i-1)/2];i=(i-1)/2;}(*h)[i]=x;}
static Node*pop(Node**h,int*n){Node*r=h[0],*x=h[--*n];int i=0;for(;;){int c=2*i+1;if(c>=*n)break;if(c+1<*n&&h[c+1]->lb<h[c]->lb)c++;if(h[c]->lb>=x->lb)break;h[i]=h[c];i=c;}if(*n)h[i]=x;return r;}
typedef struct {const double*X,*a,*s; const int*t,*ptr; int n;} Sup;
typedef struct {G g; Sup*sup; const int*cs; int Nmax; const double*sa,*Q; int nq,P; Tr tr0; const int*cols; double UB,gap,tlim,t0,pruned; eval_t ev; int every; Node**h; int n,cap; long nodes; int busy,stop; double*trace; int ntr,tr; const double*cones; int nc,ic; pthread_mutex_t mu,ev_mu; double work[64];} S;
double dbg[PM],dbgF=-1; int dbgbad=0;
static int inside(const double*u,int p){double M[PM][PM+1];for(int i=0;i<p;i++){for(int k=0;k<p;k++)M[i][k]=u[k*p+i];M[i][p]=dbg[i];}
 for(int c=0;c<p;c++){int r=c;for(int i=c;i<p;i++)if(fabs(M[i][c])>fabs(M[r][c]))r=i; if(fabs(M[r][c])<1e-14)return 0; for(int j=0;j<=p;j++){double t=M[c][j];M[c][j]=M[r][j];M[r][j]=t;} for(int i=0;i<p;i++)if(i!=c){double f=M[i][c]/M[c][c];for(int j=c;j<=p;j++)M[i][j]-=f*M[c][j];}}
 for(int c=0;c<p;c++)if(M[c][p]/M[c][c]<-1e-9)return 0; return 1;}
static double tolS(S*s){return fmax(s->gap*fabs(s->UB),1e-9);}
static void proc(S*s,G*g,Tr*tr,Node*x,double par){ Sup*q=s->sup+x->su; g->X=q->X;g->a=q->a;g->s=q->s;g->t=q->t;g->ptr=q->ptr;g->N=q->n;
  pthread_mutex_lock(&s->mu); double UB=s->UB,tol=tolS(s); long id=++s->nodes; pthread_mutex_unlock(&s->mu);
  g->target=UB-tol; g->Rl=fmax(x->R,lbR(x->u,x->c,s->sa,s->Q,s->nq,g->p,s->P)); double L=lbL(g,x,1); double df=UB-tol-L-g->Rl; if(df>0&&L>-INFINITY&&df<.12*fabs(UB)){double q=rayR(tr,x->u,x->c,g->p); if(q>g->Rl)g->Rl=q;} x->R=g->Rl; x->lb=fmax(par,L+g->Rl); if(dbgF>0&&inside(x->u,g->p)&&x->lb>dbgF+1e-6&&x->lb>par){dbgbad++; if(dbgbad<6)printf("BAD L %.2f R %.2f parent %.2f value %.2f open %d\n",L,g->Rl,par,dbgF,x->n);}
  if(x->lb<UB-tol&&s->ev&&id%s->every==0){int p=g->p;double d[PM]={0},z=0;for(int k=0;k<p;k++)for(int j=0;j<p;j++)d[j]+=x->u[k*p+j];for(int j=0;j<p;j++)z+=d[j]*d[j];z=sqrt(z);
    if(z>1e-9){for(int j=0;j<p;j++)d[j]/=z; pthread_mutex_lock(&s->ev_mu); double f=s->ev(d,x->c); pthread_mutex_unlock(&s->ev_mu);
      pthread_mutex_lock(&s->mu); if(f<s->UB)s->UB=f; pthread_mutex_unlock(&s->mu);}}
  pthread_mutex_lock(&s->mu); if(g->p>1&&x->lb<s->UB-tolS(s))push(&s->h,&s->n,&s->cap,x); else {if(x->lb<s->pruned)s->pruned=x->lb; del(x);} pthread_mutex_unlock(&s->mu);}
static void*worker(void*arg){ void**aa=arg; S*s=aa[0]; int me=(int)(long)aa[1]; G g=s->g; int N=s->Nmax,p=g.p,T=g.T; g.lo=malloc(8*N);g.hi=malloc(8*N);g.dp=malloc(32*N);g.pw=malloc(8*N);g.ch=malloc(4*N);g.ord=malloc(4*N);g.D=malloc(8*(size_t)N*p); Tr tr=s->tr0; tr.g=malloc(8*tr.N);tr.v=malloc(8*tr.N);tr.w=malloc(8*tr.N);
  for(;;){ pthread_mutex_lock(&s->mu); s->work[me]=INFINITY;
    if(s->ic<s->nc){int c=s->ic++; s->busy++; s->work[me]=-INFINITY; pthread_mutex_unlock(&s->mu); N=s->sup[s->cs[c]].n; Node*x=mk(p,T,N); x->su=s->cs[c]; memcpy(x->u,s->cones+(size_t)c*p*p,p*p*8); memcpy(x->c,s->cols+(size_t)c*p,p*sizeof(int)); memset(x->W,0,T*8); x->cI=0; for(int i=0;i<N;i++)x->A[i]=i; x->R=0;x->bi=0;x->bj=1;proc(s,&g,&tr,x,-INFINITY);
      pthread_mutex_lock(&s->mu); s->work[me]=INFINITY; s->busy--; pthread_mutex_unlock(&s->mu); continue;}
    double el=now()-s->t0; double lb=s->n?s->h[0]->lb:INFINITY; for(int k=0;k<64;k++)if(s->work[k]<lb)lb=s->work[k];
    while(s->tr<s->ntr&&el>=s->trace[2*s->tr]){s->trace[2*s->tr+1]=lb;s->tr++;}
    if(el>s->tlim)s->stop=1;
    if(s->stop||(s->n==0&&s->busy==0)||(s->n&&lb>=s->UB-tolS(s))){pthread_mutex_unlock(&s->mu);break;}
    if(s->n==0){pthread_mutex_unlock(&s->mu);usleep(50);continue;}
    Node*x=pop(s->h,&s->n); s->busy++; s->work[me]=x->lb; pthread_mutex_unlock(&s->mu);
    int bi=0,bj=1;double bd=2;for(int i=0;i<p;i++)for(int j=i+1;j<p;j++){double d=0;for(int k=0;k<p;k++)d+=x->u[i*p+k]*x->u[j*p+k];if(d<bd){bd=d;bi=i;bj=j;}} if(SPREAD){bi=x->bi;bj=x->bj;}
    double mid[PM],z=0;for(int k=0;k<p;k++){mid[k]=x->u[bi*p+k]+x->u[bj*p+k];z+=mid[k]*mid[k];}z=sqrt(z);for(int k=0;k<p;k++)mid[k]/=z;
    double par=x->lb; Node*y=mk(p,T,x->n);memcpy(y->u,x->u,p*p*8);memcpy(y->W,x->W,T*8);memcpy(y->A,x->A,x->n*sizeof(int));y->cI=x->cI;memcpy(y->c,x->c,sizeof x->c);y->su=x->su;y->bi=x->bi;y->bj=x->bj;
    memcpy(y->u+bi*p,mid,p*8);memcpy(x->u+bj*p,mid,p*8);
    y->R=x->R;proc(s,&g,&tr,x,par);proc(s,&g,&tr,y,par);
    pthread_mutex_lock(&s->mu); s->work[me]=INFINITY; s->busy--; pthread_mutex_unlock(&s->mu);}
  free(g.lo);free(g.hi);free(g.dp);free(g.pw);free(g.ch);free(g.ord);free(g.D);free(tr.g);free(tr.v);free(tr.w);return NULL;}
double solve(int ns,const int*n,const int*nnz,const double*X,const double*a,const int*ptr,const int*t,const double*s_,int p,int T,double th,double ka,double hT,double cst,double m,
  const double*sa,const double*Q,int nq,const double*cones0,int nc,const int*cs,double UB,double gap,double tlim,eval_t ev,int every,double*out,double*trace,int ntr,int thr,int P,const int*cols,int N0,const double*X0,const double*y0,int np,double C0){
  S s; memset(&s,0,sizeof s); s.g=(G){0,p,T,NULL,NULL,NULL,NULL,NULL,th,ka,hT,cst,m}; s.sup=malloc(ns*sizeof(Sup)); s.cs=cs;
  for(int k=0;k<ns;k++){s.sup[k]=(Sup){X,a,s_,t,ptr,n[k]};if(n[k]>s.Nmax)s.Nmax=n[k];X+=(size_t)n[k]*p;a+=n[k];ptr+=n[k]+1;t+=nnz[k];s_+=nnz[k];}
  s.tr0=(Tr){N0,np,X0,y0,C0};s.sa=sa;s.P=P;s.cols=cols;s.Q=Q;s.nq=nq;s.UB=UB;s.gap=gap;s.tlim=tlim;s.t0=now();s.pruned=INFINITY;s.ev=ev;s.every=every;s.trace=trace;s.ntr=ntr;s.cones=cones0;s.nc=nc;
  for(int k=0;k<64;k++)s.work[k]=INFINITY; pthread_mutex_init(&s.mu,0);pthread_mutex_init(&s.ev_mu,0);
  pthread_t th_[64]; void*ar[64][2]; pthread_attr_t at;pthread_attr_init(&at);pthread_attr_setstacksize(&at,16<<20);
  for(int k=0;k<thr;k++){ar[k][0]=&s;ar[k][1]=(void*)(long)k;pthread_create(&th_[k],&at,worker,ar[k]);} for(int k=0;k<thr;k++)pthread_join(th_[k],0);
  double lb=s.n?s.h[0]->lb:INFINITY; if(s.ic<nc)lb=-INFINITY; double c=s.UB-tolS(&s); if(lb>c)lb=c; if(s.pruned<lb)lb=s.pruned;
  out[0]=s.UB;out[1]=s.nodes;out[2]=s.n;out[3]=now()-s.t0; for(int i=0;i<s.n;i++)del(s.h[i]);free(s.h);free(s.sup);return lb;}
double t_staff(int T,double m,double th,double ka,const double*W,double*pr){G g;memset(&g,0,sizeof g);g.T=T;g.m=m;g.th=th;g.ka=ka;return staff(&g,W,pr);}

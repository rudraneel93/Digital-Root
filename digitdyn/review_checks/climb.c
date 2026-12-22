// Independent climb checker for the half-line maps gbar_sigma (base b).
// Follows each start until it goes negative or closes a cycle (Brent), returns orbit max.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef long long ll;
static int B;
static inline ll sb(ll x){ll t=0;while(x){t+=x%B;x/=B;}return t;}
static inline ll g(ll x,ll sig){return (x&1)? x+sig+sb(x) : x-sig-sb(x);}
static ll climb(ll x0,ll sig){
  ll mx=x0, tort=x0, hare=x0; long pw=1,lam=1;
  if(x0<0) return -1;
  for(;;){
    hare=g(hare,sig); if(hare<0) return mx; if(hare>mx) mx=hare;
    if(hare==tort) return mx;
    if(pw==lam){tort=hare;pw*=2;lam=0;}
    lam++;
  }
}
int main(int argc,char**argv){
  B=atoi(argv[1]); const char*mode=argv[2];
  if(!strcmp(mode,"range")){ // base mode s0 s1 e0 e1 : max over sigma in[s0,s1], x0 in [e0,e1)
    ll s0=atoll(argv[3]),s1=atoll(argv[4]),e0=atoll(argv[5]),e1=atoll(argv[6]);
    ll best=-1,bs=-1,bx=-1;
    for(ll sg=s0;sg<=s1;sg++){ll m=-1,mxx=-1;
      for(ll x=e0;x<e1;x++){ll c=climb(x,sg); if(c>m){m=c;mxx=x;}}
      if(argc>7) printf("sigma=%lld max=%lld at x0=%lld\n",sg,m,mxx);
      if(m>best){best=m;bs=sg;bx=mxx;}}
    printf("RANGE b=%d sigma[%lld,%lld] x0[%lld,%lld): max=%lld at sigma=%lld x0=%lld\n",B,s0,s1,e0,e1,best,bs,bx);
  } else if(!strcmp(mode,"theta")){ // smallest sigma with some x<sigma+(b-1)L+1 reaching >= b^L
    int L=atoi(argv[3]); ll M=1; for(int i=0;i<L;i++) M*=B;
    for(ll sg=0;;sg++){ll E=sg+(ll)(B-1)*L+1; for(ll x=0;x<E;x++) if(climb(x,sg)>=M){
        printf("theta b=%d L=%d: first failing sigma=%lld (x0=%lld)\n",B,L,sg,x); return 0;}}
  } else if(!strcmp(mode,"ratio")){ // max of climb/(sig+1)^2 over sig in [s0,s1], x<=sig+W
    ll s0=atoll(argv[3]),s1=atoll(argv[4]),W=atoll(argv[5]); double best=0; ll bs=0,bx=0,bm=0;
    for(ll sg=s0;sg<=s1;sg++) for(ll x=0;x<=sg+W;x++){ll c=climb(x,sg); double r=(double)c/((double)(sg+1)*(sg+1)); if(r>best){best=r;bs=sg;bx=x;bm=c;}}
    printf("RATIO b=%d sigma[%lld,%lld] x<=sigma+%lld: max ratio %.6f (climb %lld at sigma=%lld x0=%lld)\n",B,s0,s1,W,best,bm,bs,bx);
  }
  return 0;
}

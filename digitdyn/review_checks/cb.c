// sup over sigma<=S, x0<=X of climb/(sigma+x0+1)^2, base b  (orbit max of half-line map)
#include <stdio.h>
#include <stdlib.h>
typedef long long ll; static int B;
static inline ll sb(ll x){ll t=0;while(x){t+=x%B;x/=B;}return t;}
static inline ll g(ll x,ll s){return (x&1)?x+s+sb(x):x-s-sb(x);}
static ll climb(ll x0,ll sig){ll mx=x0,t=x0,h=x0;long pw=1,lam=1;for(;;){h=g(h,sig);if(h<0)return mx;if(h>mx)mx=h;if(h==t)return mx;if(pw==lam){t=h;pw*=2;lam=0;}lam++;}}
int main(int c,char**v){B=atoi(v[1]);ll S=atoll(v[2]),X=atoll(v[3]);double best=0;ll bs=0,bx=0,bm=0;
 for(ll s=0;s<=S;s++)for(ll x=0;x<=X;x++){ll m=climb(x,s);double r=(double)m/((double)(s+x+1)*(s+x+1));if(r>best){best=r;bs=s;bx=x;bm=m;}}
 printf("b=%d sigma<=%lld x0<=%lld: sup ratio %.4f (climb %lld at sigma=%lld x0=%lld)\n",B,S,X,best,bm,bs,bx);}

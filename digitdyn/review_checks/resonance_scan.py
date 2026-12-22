# Items 4 and 6: exact T(D)/10^D vs resonance approximation R(D)
import numpy as np, sys
from fractions import Fraction
def s(n):
    t=0
    while n: t+=n%10; n//=10
    return t
def PD(D):
    p=np.zeros(9*D+1); p[0]=1.0
    for _ in range(D):
        q=np.zeros_like(p)
        for d in range(10): q[d:]+=p[:len(p)-d]
        p=q/10
    return p
def rho(t):
    K=s(t)//9; dig=[int(c) for c in str(t)[::-1]]
    # state: prob[c][k], k capped at K+1
    P=np.zeros((2,K+2)); 
    # units column: a0 odd uniform
    for a0 in (1,3,5,7,9):
        c=1 if a0+dig[0]>=10 else 0; P[c][min(c,K+1)]+=0.2
    cols=dig[1:]+[0]*40
    for d in cols:
        Q=np.zeros_like(P)
        for c in (0,1):
            pc=(d+c)/10
            # carry out with prob pc -> k+1
            Q[1,1:]+=P[c,:-1]*pc; Q[1,K+1]+=P[c,K+1]*pc
            Q[0,:]+=P[c,:]*(1-pc)
        P=Q
    return P[0,K]+P[1,K]
_rho={}
def R(D):
    p=PD(D); tot=0.0
    for t in range(9,9*D+1,18):
        if p[t]<1e-30: continue
        if t not in _rho: _rho[t]=rho(t)
        tot+=p[t]*_rho[t]
    return tot/2
def exact(D):
    p=PD(D); tot=0.0
    for t in range(9,9*D+1,18):
        if p[t]<1e-25: continue
        K=s(t)//9; dig=[int(c) for c in str(t)[::-1]]; dig+= [0]*(D-len(dig))
        # A[c,k,sum]
        A=np.zeros((2,K+2,t+1))
        for a0 in (1,3,5,7,9):
            if a0>t: continue
            c=1 if a0+dig[0]>=10 else 0; A[c,min(c,K+1),a0]+=0.1
        for i in range(1,D):
            B=np.zeros_like(A); d=dig[i]
            for a in range(10):
                if a>t: break
                for c in (0,1):
                    src=A[c,:,:t+1-a]
                    if a+d+c>=10:
                        B[1,1:,a:]+=src[:-1]; B[1,K+1,a:]+=src[-1]
                    else:
                        B[0,:,a:]+=src
            A=B/10
        tot+=A[0,K,t]+A[1,K,t]
    return tot
if __name__=="__main__":
    lo,hi=int(sys.argv[1]),int(sys.argv[2])
    for D in range(lo,hi+1):
        e=exact(D); r=R(D); print(f"{D} {e:.9f} {r:.9f} {abs(e-r):.6e}",flush=True)

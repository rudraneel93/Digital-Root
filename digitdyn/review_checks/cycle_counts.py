# Item 3: full Z(D) (all cycles of f with every term < 10^D) vs prefix sum Z_L(D)
from math import comb
def s(n):
    t=0
    while n: t+=n%10; n//=10
    return t
f=lambda n: n+s(n) if n&1 else n-s(n)
def Z(D):
    N=10**D; state={}  # 0 unvisited,1 in progress,2 done
    cyc=0
    for n0 in range(N):
        if n0 in state: continue
        path=[];x=n0
        while x not in state:
            state[x]=1; path.append(x); x=f(x)
        if state[x]==1:  # new cycle
            i=path.index(x); c=path[i:]
            if max(c)<N: cyc+=1
        for y in path: state[y]=2
    return cyc
def cL(L,sig):
    M=10**L; g=lambda x: x+sig+s(x) if x&1 else x-sig-s(x)
    state=[0]*M; cnt=0
    for x0 in range(M):
        if state[x0]: continue
        path=[];x=x0
        while 0<=x<M and not state[x]:
            state[x]=1;path.append(x);x=g(x)
        if 0<=x<M and state[x]==1: cnt+=1
        for y in path: state[y]=2
    return cnt
def Ndig(d,sig):
    return sum((-1)**j*comb(d,j)*comb(sig-10*j+d-1,d-1) for j in range(0,sig//10+1)) if d>0 else int(sig==0)
for D in (5,6):
    L=3
    ZL=sum(cL(L,sg)*Ndig(D-L,sg) for sg in range(0,9*(D-L)+1))
    z=Z(D); print(f"D={D} L={L}: full Z={z}  prefix Z_L={ZL}  missed={z-ZL}")

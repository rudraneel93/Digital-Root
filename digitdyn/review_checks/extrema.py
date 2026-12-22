import numpy as np, math
from resonance_scan import rho
# incremental P_D and normalised resonance F(D)=sqrt(log10 D)*R(D)
Dmax=2500; p=np.zeros(9*Dmax+1); p[0]=1.0; F={}; rc={}
for D in range(1,Dmax+1):
    q=np.zeros_like(p)
    for d in range(10): q[d:]+=p[:len(p)-d]
    p=q/10
    if D<100: continue
    tot=0.0
    for t in range(9,9*D+1,18):
        if p[t]<1e-30: continue
        if t not in rc: rc[t]=rho(t)
        tot+=p[t]*rc[t]
    F[D]=math.sqrt(math.log10(D))*tot/2
Ds=sorted(F); ext=[]
for i in range(1,len(Ds)-1):
    a,b,c=F[Ds[i-1]],F[Ds[i]],F[Ds[i+1]]
    if b>a and b>c: ext.append((Ds[i],'max',b))
    if b<a and b<c: ext.append((Ds[i],'min',b))
for e in ext: print(e[0],e[1],f"{e[2]:.6f}")
print("consecutive ratios:")
for e1,e2 in zip(ext,ext[1:]):
    hi,lo=(e1,e2) if e1[1]=='max' else (e2,e1)
    print(f"{e1[0]}-{e2[0]}: {hi[2]/lo[2]:.5f}")

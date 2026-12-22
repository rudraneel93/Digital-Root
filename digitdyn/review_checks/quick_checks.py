def s(n,b=10):
    t=0
    while n: t+=n%b; n//=b
    return t
def gbar(x,sig,b=10):
    return x+sig+s(x,b) if x&1 else x-sig-s(x,b)
def orbit(x,sig,b=10,cap=10**12):
    seen=[];S=set()
    while x>=0 and x not in S and x<cap:
        seen.append(x);S.add(x);x=gbar(x,sig,b)
    return seen,x
# item 1
o,_=orbit(1,1); print("item1 base10 sigma=1 x0=1:",o,"max",max(o),"vs 9c, c10>",max(o)/9)
for m in [2,3,4,6]:
    b=2**m; o,_=orbit(1,1,b); print(f"  base {b}: max {max(o)} ; 2b-1={2*b-1}; ratio to 9: {max(o)/9:.2f}")
# item 5: sigma=69, L=3, x0=9
o,x=orbit(9,69); print("item5 orbit:",o[:16],"... first >=1000:",next(v for v in o if v>=1000))
# item 15: base 2, sigma=10, x0=3
o,_=orbit(3,10,2); print("item15 base2 sigma=10 x0=3 max",max(o),"1.19*121=",1.19*121)
# item 8
f=lambda n: n+s(n) if n&1 else n-s(n)
print("item8: f(279)=",f(279),"s=",s(279),s(297),"s(306)=",s(306),"f(306)=",f(306))
# item 9: odd a, s(a) odd, a+s(a) exactly one carry, but not on a 2-cycle
def carries(a,t):
    c=0;k=0
    while a or t or c:
        d=a%10+t%10+c; c=1 if d>=10 else 0; k+=c; a//=10;t//=10
    return k
bad=[a for a in range(1,2000,2) if s(a)%2==1 and carries(a,s(a))==1 and f(f(a))!=a]
print("item9 counterexamples (first 8):",bad[:8], "any multiple of 9 among them below 1e6?",
      any(a%9==0 for a in range(9,10**6,18) if s(a)%2==1 and carries(a,s(a))==1 and f(f(a))!=a))

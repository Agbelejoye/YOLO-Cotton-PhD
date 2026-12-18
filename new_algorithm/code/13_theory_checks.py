#!/usr/bin/env python3
# 13_theory_checks.py - numerical checks of new_algorithm/theory/theory.pdf   (RUN: /usr/bin/python3 ..., about 1-2 min)
#   Corollary 3.4: the K = 3 formula recovers Lambda exactly from the means, with false boxes present
#   Theorem 4.4:   simulated matching error <= bound (d px between two objects, p, tau, mu)
import numpy as np, itertools
from math import erfc,sqrt,exp,pi
rng=np.random.default_rng(0); sa,sp=14.9,5.5; mu=7e-6
def run(d,p,tau,mu,R=200000,ang=0.0):
    X=np.array([[0,0],[d*np.cos(ang),d*np.sin(ang)]]); S=np.array([sa,sp]); r=400.
    wrong=0
    nf=rng.poisson(mu*(2*r)**2,R)
    det=rng.random((R,2))<p; eps=rng.normal(size=(R,2,2))*S
    for a in range(R):
        B=[X[i]+eps[a,i] for i in range(2) if det[a,i]]
        if nf[a]: B+=list(rng.uniform(-r,r,(nf[a],2)))
        hit=False
        for b in B:
            q=(np.array(b)-X)/S; n=(q**2).sum(1)
            if n.argmin()==0 and n[0]<tau**2: hit=True;break
        wrong+=hit!=det[a,0]
    dl=np.linalg.norm((X[1]-X[0])/S); tail=.5*erfc(dl/2/sqrt(2))
    b=p*exp(-tau**2/2)+(1-p)*mu*pi*tau**2*sa*sp+tail
    return wrong/R,b
L,P,M=150,(.7,.5,.4),(30,40,40)
m={h:L*np.prod([q if a else 1-q for q,a in zip(P,h)])+(M[h.index(1)] if sum(h)==1 else 0) for h in itertools.product([0,1],repeat=3) if sum(h)}
a=m[1,1,1]; print("Cor 3.4: Lambda = %.6f (true %d)"%((a+m[1,1,0])*(a+m[1,0,1])*(a+m[0,1,1])/a**2,L))
for d,p,tau,m,ang in [(130,.6,3.35,mu,0),(30,.6,3.35,mu,0),(30,.3,2,mu,0),(20,.9,2,mu,np.pi/2),(130,.2,3.35,2e-4,0),(40,.5,1.5,1e-4,.5)]:
    e,b=run(d,p,tau,m,60000,ang); print(d,p,tau,m,"error %.4f bound %.4f"%(e,b),"OK" if e<=b+3*sqrt(max(e,1e-5)/60000) else "VIOLATED")

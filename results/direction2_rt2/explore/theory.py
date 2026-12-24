"""Static-curve theory check: drift of the CUSUM per audited win under a report curve v(u), honest opponents (K=3)."""
import numpy as np
from scipy.stats import norm
u=(np.arange(200000)+.5)/200000; r=.5; sd=(1-r*r)**.5
F0=lambda v:np.clip((v-.2)/.8,0,1); F2=lambda v:np.clip(v,0,1)**2; W=lambda v:F0(v)*F2(v)
q=lambda x:norm.ppf(np.clip(x,1e-6,1-1e-6))
def st(v):
    v=np.clip(v,0,1); w=W(v); # E[e | u, v] = r(Phi^-1(u)-Phi^-1(v))/sd ; F1 = uniform
    shift=r*(q(u)-q(v))/sd
    return dict(win=w.mean(), gain=(u*(w-W(u))).mean(), meanshift_on_wins=(w*shift).sum()/w.sum(), contrib=w*shift)
def c2(a,c,w,e,U0=.92,S=.03):
    m=np.arctanh(a)/2; k=(m*(1+np.tanh((c-1)/w))+np.arctanh(e))/(1+np.tanh((1-U0)/S))
    return np.tanh(m*np.tanh((c-u)/w)+m-k*(1+np.tanh((u-U0)/S)))
for n,v in dict(honest=u, dz03=norm.cdf(q(u)+.3), curve_nopull=u+np.tanh(np.arctanh(.16)/2*np.tanh((.8-u)/.105)+np.arctanh(.16)/2), hw2star=u+c2(.16,.8,.105,.02), e06=u+c2(.16,.8,.105,.06)).items():
    s=st(v); hi=u>.92; print(f"{n:13s} win={s['win']:.4f} own-gain(no susp)={s['gain']:.4f} mean e on wins={s['meanshift_on_wins']:+.4f}  from u>.92: {s['contrib'][hi].sum()/ (W(np.clip(v,0,1)).sum()):+.4f}")

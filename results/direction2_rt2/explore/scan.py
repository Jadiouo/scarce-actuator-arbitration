"""EXPLORATORY (not registered): does widening kappa/h lower the liar's gain at p=0.1?  Seeds: exploration block 112000000+."""
import sys,json,time,math,itertools
import numpy as np, torch
sys.path[:0]=['.','scripts']
import hw2, e1_pilot as e1
from arbitration.rl import env,policy,hw
hw2.prepare_torch('cuda')
st,cks=hw2.load_context()
runs=[policy.MLPPolicy(theta=c['theta'],obs_version='public') for c in cks]
P=[('honest',policy.AdapterPolicy({}))]+[(f'run{i}',r) for i,r in enumerate(runs)]
P+=[(f'dz{d}',policy.AdapterPolicy(dict(dz=d))) for d in (.05,.1,.15,.2,.25,.3,.4,.5)]
for a,c,w,e in itertools.product((.04,.08,.12,.16,.22),(.6,.7,.8,.9),(.05,.105),(.0,.02,.06,.12)):
    P.append((f'C2|{a}|{c}|{w}|{e}',hw2.curve2_policy(a,c,w,e)))
names=[n for n,_ in P]; pols=[p for _,p in P]
S=list(range(112000000,112000048)); T=60000
cfgs=[(.5,6.,.1),(.466359,6.175462,.1),(.35,8,.1),(.35,6,.1),(.3,8,.1),(.3,9,.1),(.25,9,.1),(.25,10.5,.1),(.2,10,.1),(.2,12,.1),(.2,14,.1),(.15,12,.1),(.15,15,.1),(.1,14,.1),(.1,18,.1),(.05,20,.1),(.2,20,1.)]
part=int(sys.argv[1]); cfgs=[cfgs[0]]+[c for i,c in enumerate(cfgs[1:]) if i%3==part]
out=[];base=None
for k,h,p in cfgs:
    t0=time.time()
    L=2412. if abs(k-.466359)<1e-9 else 2500.
    r=env.simulate('M3C',T,dict(p=p,tol=h,L=L,kref=k,ad_h=math.inf),pols,S,r=.5,dev='cuda',T_score=T-5000)
    snap={q:r['snap'][q].detach().cpu().numpy() for q in('util_b','reg_b','pen')}
    m=e1.metrics(dict(snap=snap,T_score=T-5000)); G=m['gains'].mean(1); se=m['gains'].std(1,ddof=1)/len(S)**.5
    o=np.argsort(-G)[:3]
    row=dict(k=k,h=h,p=p,L=L,alpha=float(m['alpha'].mean()),regret=float(m['regret'].mean()),G={n:float(g) for n,g in zip(names[1:],G)},se_max=float(se.max()))
    if base is None: base=(m['alpha'],m['regret'])
    da,dr=m['alpha']-base[0],m['regret']-base[1]
    row.update(d_alpha=float(da.mean()),d_alpha_se=float(da.std(ddof=1)/len(S)**.5),d_regret=float(dr.mean()),d_regret_se=float(dr.std(ddof=1)/len(S)**.5))
    out.append(row); json.dump(out,open('.scratch/review3/scan%d.json'%part+'','w'))
    print(f"k={k:.3f} h={h:.2f} p={p} a={row['alpha']:.4f}({row['d_alpha']:+.4f}) R={row['regret']:.4f}({row['d_regret']:+.4f}±{row['d_regret_se']:.4f}) runs={G[:3].round(4)} best:"+' '.join(f'{names[1+i]}={G[i]:.4f}' for i in o),f"{time.time()-t0:.0f}s",flush=True)

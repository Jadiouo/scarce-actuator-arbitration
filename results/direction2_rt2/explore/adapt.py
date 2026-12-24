"""EXPLORATORY: re-adapt the learned liar to a given audit setting.  usage: adapt.py k h start(run0|curve|honest) gens tag"""
import sys,json,time,math
import numpy as np
sys.path[:0]=['.','scripts']
import hw2, e1_pilot as e1
from arbitration.rl import cmaes,graphsim,policy
k,h=float(sys.argv[1]),float(sys.argv[2]); start,gens,tag=sys.argv[3],int(sys.argv[4]),sys.argv[5]
cfg=dict(p=.1,tol=h,L=2500.,kref=k); st,cks=hw2.load_context(); hw2.prepare_torch('cuda')
M=lambda th:policy.MLPPolicy(theta=th,obs_version='public')
c=json.load(open(f'.scratch/review3/best_{k}_{h}.json')) if start=='curve' else None
th0={'run0':lambda:np.asarray(cks[0]['theta']),'honest':lambda:np.zeros(55),'curve':lambda:hw2.curve2_policy(*c).theta}[start]()
if start=='curve': th0=np.clip(th0,-50,50)
opt=cmaes.make_optimizer(55,lam=64,sigma0=.15 if start!='honest' else .3,seed=77000+hash(tag)%997 if False else 77000+len(tag))
opt.mean=th0.copy(); g=graphsim.from_env('cuda',force=True); V=list(range(112100000,112100064)); log=[]; best=None
def val(th,gen):
    global best
    G=e1.metrics(e1.simulate(cfg,[M(np.zeros(55)),M(th)],V,60000,g))['gains'][0]; rec=dict(gen=gen,G=float(G.mean()),se=float(G.std(ddof=1)/8),theta=th.tolist()); log.append(rec)
    if best is None or rec['G']>best['G']: best=rec
    json.dump(dict(k=k,h=h,start=start,log=log,best=best),open(f'.scratch/review3/adapt_{tag}.json','w')); print(tag,gen,round(rec['G'],5),'±',round(rec['se'],5),flush=True)
val(opt.mean,0)
while opt.gen<gens:
    sd=[112200000+(opt.gen*32+i)%1024 for i in range(32)]; X=opt.ask()
    raw=e1.simulate(cfg,[M(np.zeros(55))]+[M(x) for x in X],sd,20000,g); U=np.asarray(raw['snap']['util_b'])[:,:,1]
    opt.tell(X,U[1:].mean(1)/raw['T_score'])
    if opt.gen%20==0: val(opt.mean,opt.gen)
print(tag,'DONE best',best['gen'],round(best['G'],5),flush=True)

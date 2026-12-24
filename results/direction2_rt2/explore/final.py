"""EXPLORATORY paired check on fresh seeds 112300000-112300255, T=100000, score 95000."""
import sys,json,math,numpy as np
sys.path[:0]=['.','scripts']
import hw2,e1_pilot as e1
from arbitration.rl import env,policy
hw2.prepare_torch('cuda'); st,cks=hw2.load_context(); M=lambda t:policy.MLPPolicy(theta=np.asarray(t),obs_version='public')
part=int(sys.argv[1]); S=list(range(112300000+part*64,112300064+part*64))
P={'honest':M(np.zeros(55))}
P.update({f'run{i}':M(c['theta']) for i,c in enumerate(cks)})
P.update({f'ad_{s}':M(json.load(open(f'.scratch/review3/adapt_k02h12_{s}.json'))['best']['theta']) for s in('run0','curve','honest')})
P.update(c1=hw2.curve2_policy(.16,.8,.105,.02),c2=hw2.curve2_policy(.08,.8,.105,.02),c3=hw2.curve2_policy(.12,.8,.105,.06))
import glob
for f in sorted(glob.glob('.scratch/review3/extra_*.json')): P[f.split('extra_')[1][:-5]]=M(json.load(open(f)))
out=dict(names=list(P))
for n,(k,h,L) in dict(orig=(.5,6.,2500.),paper=(.466359,6.175462,2412.),wide=(.2,12.,2500.)).items():
    r=env.simulate('M3C',100000,dict(p=.1,tol=h,L=L,kref=k,ad_h=math.inf),list(P.values()),S,r=.5,dev='cuda',T_score=95000)
    m=e1.metrics(dict(snap={q:r['snap'][q].detach().cpu().numpy() for q in('util_b','reg_b','pen')},T_score=95000))
    out[n]=dict(G=m['gains'].tolist(),a=m['alpha'].tolist(),R=m['regret'].tolist())
json.dump(out,open(f'.scratch/review3/final{part}.json','w')); print('ok',part)

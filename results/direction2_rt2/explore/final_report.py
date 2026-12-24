import json,numpy as np
D=[json.load(open(f'.scratch/review3/final{i}.json')) for i in range(4)]; N=D[0]['names'][1:]
c=lambda s,k,ax:np.concatenate([np.array(d[s][k]) for d in D],ax)
ms=lambda x:f"{x.mean():.4f} [{x.mean()-1.96*x.std(ddof=1)/len(x)**.5:.4f}, {x.mean()+1.96*x.std(ddof=1)/len(x)**.5:.4f}]"
G={s:c(s,'G',1) for s in('orig','paper','wide')}; print('n',G['orig'].shape)
for s in G: print(s,{n:round(float(g),4) for n,g in zip(N,G[s].mean(1))})
o=G['orig'].mean(1).argmax()
for s in('paper','wide'):
    b=G[s].mean(1).argmax(); print(s,'strongest',N[b],ms(G[s][b]),'reduction vs',N[o],ms(G['orig'][o]-G[s][b]),'dalpha',ms(c(s,'a',0)-c('orig','a',0)),'dR',ms(c(s,'R',0)-c('orig','R',0)))

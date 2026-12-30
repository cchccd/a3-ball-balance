from policy import *
import time,sys
rng=np.random.default_rng(73)
scale=np.array([1,.45,.09,.35,.04,.015])
mu=np.zeros((2,3,6));mu[:,1,1]=-.35;mu[0,1,5]=-.018
sd=np.broadcast_to(scale,mu.shape).copy()
N=80
best=0;t=time.time()
for i in range(65):
    T=[2.4,4,7,12,20][min(i//13,4)]
    if i%13==0:best=0
    w=mu+sd*rng.normal(size=(N,*mu.shape))
    w[0]=mu
    if i:w[1]=champ
    r=simulate(w,T)
    elite=w[r.argsort()[-12:]]
    mu=.22*mu+.78*elite.mean(0)
    sd=.35*sd+.65*elite.std(0).clip(scale*.035)
    if r.max()>best:
        best=r.max();champ=elite[-1].copy()
    np.save(f'g{i:02}.npy',champ)
    print(i,T,round(time.time()-t,2),round(r.mean(),4),round(best,4),flush=True)

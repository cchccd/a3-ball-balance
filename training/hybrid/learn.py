from net import *
rng=np.random.default_rng(2027)
K=6;M=22;n=K*M;D=5
state=np.tile(s0,(K,1));mem=np.zeros((K,6));coef=np.zeros((K,0,6));t0=time.time()
cum=np.zeros(K)
for j in range(300):
    s=state.repeat(M,0);u=mem.repeat(M,0)
    b=rng.normal(size=(n,6))*[.03,.026,.04,.035,.04,.03]
    b[::M]=0
    cost=75*(b*b).sum(1)+cum.repeat(M)*.88
    for k in range(40):
        i=j*D+k
        s,u,_,_=step(s,u,i,b if k<2*D else 0.)
        if k==D-1:S=s.copy();U=u.copy()
        pos=s[:,1]-.039*np.maximum(0,s[:,0]-.6)
        err=45*(pos**2+s[:,2]**2)+6*((s[:,27]-.039)**2+s[:,28]**2)+25*(s[:,5:7]**2).sum(1)+12*s[:,7]**2+25*(s[:,3]-2.24)**2
        ankle=s[:,1]-s[:,20]+.04-.78*(2*s[:,6]+.5*(s[:,8]+s[:,14]))-.40*(s[:,11]+s[:,17])*.5
        cost+=err+.20*(s[:,30:33]**2).sum(1)+28*(ankle+.005)**2
        if k==D-1:partial=cost.copy()
    idx=cost.argsort()[:K];state=S[idx];mem=U[idx];cum=partial[idx]
    coef=np.concatenate([coef[idx//M],b[idx,None,:]],1)
    if j%5==0:print(j,round(time.time()-t0,2),state[0,[0,1,2,3,7,20,21]].round(3),flush=True)
    if state[0,3]<2.1:break
np.savez('learned.npz',W=W,B=coef[0])

from stride import *
import time
base=np.load('glide.npz')
j0=8800
start0=base['s'][j0-1]
knots=[0,.16,.31,.45,.55,.76,.94,1.07,1.28,1.6,2.4]
mu=np.array([
[-.25,.50,-.25,0,0],
[-.55,1.,-.42,0,0],
[-.82,1.42,-.4,0,0],
[-.19,.27,-.14,0,0],
[-.08,.04,-.42,0,0],
[-.60,.8,-.25,0,0],
[-.44,.54,-.2,0,0],
[-.62,.96,-.42,0,0],
[-.43,.8,-.37,0,0],
[-.14,.28,-.14,0,0],
[-.14,.28,-.14,0,0],
])
def gen(w,T):
    t=np.arange(T)*.002
    i=np.searchsorted(knots,t,side='right')-1
    f=((t-np.array(knots)[i])/np.diff(knots)[i])[None,:,None]
    q=w[:,i]*(1-f)+w[:,i+1]*f
    a=np.zeros((len(w),T,12))
    for k in [0,6]:
        a[:,:,k]=q[:,:,0];a[:,:,k+1]=q[:,:,3]
        a[:,:,k+3:k+6]=q[:,:,[1,2,4]]
    return a
if __name__=='__main__':
    rng=np.random.default_rng(231)
    mu=np.load("first.npy");N=96;sd=np.broadcast_to([.21,.24,.19,.047,.055],mu.shape).copy()
    sd*=.18;sd[[0,9,10]]=0;best=-1e9
    for g in range(65):
        w=mu+sd*rng.normal(size=(N,*mu.shape))
        w[:, :,1]=w[:,:,1].clip(0,2.1)
        w[:,:,2]=w[:,:,2].clip(-.88,.48)
        w[0]=mu
        if g:w[1]=champ
        a=gen(w,1000)
        ss,_=rollout(m,pool,np.tile(start0,(N,1)),a,persistent_pool=True)
        s=ss[:,::20];z=s[:,:,3];x=s[:,:,1]-s[:,:,20]
        lean=(s[:,:,5:7]**2).sum(2)
        cost=5*np.maximum(.95+x[:,27:31],0).mean(1)+2*np.maximum(2.375-z[:,11:19].max(1),0)
        cost+=3*lean[:,8:27].mean(1)+.18*(s[:,12:28,30:33]**2).mean((1,2))
        cost+=((z[:,28:]-1.035)**2+2*lean[:,28:]+.06*(s[:,28:,27:29]**2).sum(2)).mean(1)*3
        cost+=1.3*((z[:,28:]<.8).mean(1))+.03*((w[:,1:9]-mu[None,1:9])**2).sum((1,2))
        cost+=.5*(s[:,33:,27:30]**2).mean((1,2))+.8*(s[:,33:,30:33]**2).mean((1,2))+.15*(s[:,29:34,29]**2).mean(1)
        score=-cost
        ids=score.argsort()[-12:];elite=w[ids];champ=elite[-1].copy()
        mu=.25*mu+.75*elite.mean(0)
        sd=.4*sd+.6*np.maximum(elite.std(0),np.array([.012,.012,.012,.003,.003])*(.2 if g>25 else 1))
        sd[[0,9,10]]=0
        if g%5==0:print(g,score.max().round(3),z[ids[-1],::5].round(2),x[ids[-1],25].round(2),flush=True)
        np.save('jump.npy',champ)

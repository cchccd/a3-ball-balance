from ball import *
import sys,time
m=make();pool=[mj.MjData(m) for _ in range(10)]
def gait(t,amp):
    u=np.tile(q,(len(t),1))
    for k in [0,6]:
        a=amp*np.maximum(0,(-1 if k else 1)*np.sin(2*np.pi*1.6*t))**2
        u[:,k]-=.5*a;u[:,k+3]+=a;u[:,k+4]-=.5*a
    return u
def ctrl(w):
    return np.tile(w@np.array([[1,0,0,0,-1,0],[0,1,0,0,0,-1],[0,0,0,0,1,0],[0,0,0,0,0,1]]),(1,2))
def run(amp,T,N=64,H=480,L=50):
    rng=np.random.default_rng(34);s=start(m);t0=time.time()
    hist=[];actions=[];prev=np.zeros(6)
    for i in range(int(T*500/L)):
        w=rng.normal(size=(N,6))*[.03,.026,.04,.03,.04,.035]+.25*prev
        w[:2]=[prev,np.zeros(6)]
        w=w.clip(-.18,.18)
        a=gait((i*L+np.arange(H))*.002,amp)[None]+ctrl(w[:,:4])[:,None,:]
        phase=np.cos((i*L+np.arange(H))*.002*2*np.pi*1.6)
        for k in [0,6]:
            offset=w[:,None,4:]*phase[None,:,None]*(1 if k==0 else -1)
            a[:,:,k:k+2]+=offset
            a[:,:,k+4:k+6]-=offset
        a[:,100:]=gait((i*L+np.arange(100,H))*.002,amp)
        for k in [0,6]:
            a[:,:,k]-=.017*phase*(1 if k==0 else -1)
            a[:,:,k+4]+=.017*phase*(1 if k==0 else -1)
        ss,_=rollout(m,pool,np.tile(s,(N,1)),a,persistent_pool=True)
        z=ss[:,39::20]
        dx=z[:,:,1:3]-z[:,:,20:22]+[.037,0]
        tilt=z[:,:,5:7]*2
        vel=z[:,:,27:29]-[.055,0]
        pos=z[:,:,1:3].copy()
        pos[:,:,0]-=np.minimum(.055*z[:,:,0],s[1]+.085)
        err=2*(dx**2).sum(2)+.55*(tilt**2).sum(2)+.65*(vel**2).sum(2)+.02*(z[:,:,45:47]**2).sum(2)+.35*(pos**2).sum(2)+4*(z[:,:,3]-2.24)**2
        cost=err.mean(1)+err[:,-1]+.08*((w-prev)**2).sum(1)+.02*(w**2).sum(1)
        j=cost.argmin();prev=w[j];s=ss[j,L-1].copy()
        hist.extend(ss[j,:L].copy());actions.extend(a[j,:L].copy())
        if i%10==0:print(i,round(time.time()-t0,2),np.round(s[[1,2,3,5,6,20,21]],3),flush=True)
        if s[3]<2:break
    np.savez(f'roll{amp}.npz',s=hist,a=actions)
if __name__=='__main__':run(float(sys.argv[1]),float(sys.argv[2]))

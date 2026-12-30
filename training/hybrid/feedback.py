from ball import *
m=mj.MjModel.from_xml_path('free.xml')
s0=start(m)
pool=[mj.MjData(m) for _ in range(10)]
L=20
def inputs(s):
    # forward and right in world coordinates
    return np.stack([s[:,1:3]-s[:,20:22]+[.04,0],s[:,27:29],s[:,45:47],s[:,[6,5]]*[2,-2],s[:,[31,30]]*[1,-1]],2)*np.array([1,-1])[None,:,None]
def actions(t,u):
    a=np.broadcast_to(q,(len(u),len(t),12)).copy()
    ph=t*2*np.pi*1.6
    for k in (0,6):
        sign=1 if k==0 else -1
        knee=.23*np.maximum(0,sign*np.sin(ph))**2
        hip=u[:,None,:2]+u[:,None,2:4]*sign*np.cos(ph)[None,:,None]
        a[:,:,k:k+2]+=hip
        a[:,:,k+4:k+6]+=u[:,None,4:6]-hip
        a[:,:,k]-=.5*knee;a[:,:,k+3]+=knee;a[:,:,k+4]-=.5*knee
    return a
def simulate(weights,T,record=False,velocity=None):
    n=len(weights);s=np.tile(s0,(n,1))
    if velocity is not None:s[:,27:29]=velocity
    u=np.zeros((n,6));score=np.zeros(n);alive=np.ones(n,bool)
    states=[];acts=[];logs=[]
    for i in range(round(T*500/L)):
        x=inputs(s)
        y=(weights[:,:,:,:5]*x[:,:,None,:]).sum(3)+weights[:,:,:,5]
        pos=s[:,1:3]*[1,-1]
        pos[:,0]-=.06*s[:,0]
        y+=(pos[:,:,None]*weights[:,:, :,6]).clip(-.05,.05)
        y=y.transpose(0,2,1).reshape(n,6).clip(-.12,.12)
        un=.55*u+.45*y
        t=(np.arange(L)+L*i)*.002
        a=actions(t,u)
        a+=(actions(t,un)-a)*(np.arange(1,L+1)/L)[None,:,None]
        ss=np.empty((n,L,51))
        ss[alive],_=rollout(m,pool,s[alive],a[alive],persistent_pool=True)
        ss[~alive]=s0
        if record:states.append(ss.copy());acts.append(a);logs.append(np.c_[x.reshape(n,-1),y])
        s=ss[:,-1].copy()
        alive&=(s[:,3]>2.13)&(np.abs(s[:,4])>.96)&(abs(s[:,2])<.35)
        err=24*((s[:,1]-s[:,0]*.06)**2+s[:,2]**2)+7*((s[:,27]-.06)**2+s[:,28]**2)+32*(s[:,5:8]**2).sum(1)+15*((un-u)**2).sum(1)+4*(un**2).sum(1)
        score+=alive*(.3+.7*np.exp(-err))
        u=un;s[~alive]=s0
        if not alive.any():break
    if record:return np.concatenate(states,1),np.concatenate(acts,1),np.array(logs)
    return score/round(T*500/L)

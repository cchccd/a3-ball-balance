from stride import *
import time,sys
W=np.load('h23.npy')[:,:,:6].copy();W*=.09;W[0,1,5]=-.019
p=np.load('prior.npz')
P,Q,V,R0,scale=[p[k] for k in ('p0','p1','p2','p3','scale')]
def neural(s,x):
    t=s[:,0]*3.2*np.pi
    obs=np.c_[x.reshape(len(s),-1),s[:,7],np.sin(t),np.cos(t)]
    h=np.tanh(((obs/scale)[:,None,:]*P).sum(-1)+Q)
    return ((h[:,None,:]*V).sum(-1)+R0)*.035
def step(s,u,i,b):
    x=inputs(s)
    y=(W[None,:,:,:5]*x[:,:,None,:]).sum(3)+W[None,:,:,5]
    y=y.transpose(0,2,1).reshape(-1,6)+b+.10*neural(s,x)
    un=.16*u+.84*y.clip(-.12,.12)
    t=(np.arange(L)+L*i)*.002
    a=actions(t,u)
    a+=(actions(t,un)-a)*(np.arange(1,L+1)/L)[None,:,None]
    ss,_=rollout(m,pool,s,a,persistent_pool=True)
    return ss[:,-1].copy(),un,ss,a

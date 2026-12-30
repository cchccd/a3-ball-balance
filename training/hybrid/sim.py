from pathlib import Path
import numpy as np, mujoco as mj
from mujoco.rollout import rollout
import os
os.chdir(Path(__file__).resolve().parent)
pose=np.tile([-.14,0,0,.28,-.14,0],2)
def model():
    m=mj.MjModel.from_xml_path('stand.xml')
    assert m.nu==12 and m.nv==18
    return m
def initial(m):
    d=mj.MjData(m); d.qpos[7:]=pose; mj.mj_forward(m,d)
    d.qpos[2]+=.01505-min(d.geom(f'{leg}_foot{i}_collision').xpos[2] for leg in ('left','right') for i in range(1,14))
    mj.mj_forward(m,d)
    return np.r_[0.,d.qpos,d.qvel]
def features(s):
    return np.stack([np.stack([s[:,1],2*s[:,6],s[:,20],s[:,24]],1),np.stack([-s[:,2],2*s[:,5],-s[:,21],s[:,23]],1)],1)
def targets(s,w):
    u=(w*features(s)[:,:,None,:]).sum(-1).clip(-.14,.14)
    a=np.broadcast_to(pose,(len(s),12)).copy()
    for i in [0,6]:
        a[:,i]+=u[:,0,0]; a[:,i+1]+=u[:,1,0]
        a[:,i+4]+=u[:,0,1]; a[:,i+5]+=u[:,1,1]
    return a
class Batch:
    def __init__(self,n):
        self.m=model();self.pool=[mj.MjData(self.m) for _ in range(min(n,10))]
        self.start=initial(self.m)
    def run(self,w,v,T=2,trace=False):
        n=len(v);s=np.tile(self.start,(n,1));s[:,20:22]=v
        history=[s.copy()];score=np.zeros(n);alive=np.ones(n,bool)
        for t in range(round(T*50)):
            a=targets(s,w)
            states,_=rollout(self.m,self.pool,s,np.repeat(a[:,None,:],10,axis=1),persistent_pool=True)
            s=states[:,-1].copy()
            alive&=(s[:,3]>.92)&(np.abs(s[:,4])>.96)&np.isfinite(s).all(1)
            err=60*(s[:,1:3]**2).sum(1)+180*(s[:,5:7]**2).sum(1)+.3*(s[:,20:22]**2).sum(1)+.4*((s[:,8:20]-pose)**2).sum(1)+.003*(s[:,26:]**2).sum(1)
            score+=np.where(alive,1+np.exp(-err),0)
            if trace:history.append(s.copy())
            s[~alive]=self.start
        return np.array(history) if trace else score/(T*100)
if __name__=='__main__':
    b=Batch(6);print(b.start)
    s=b.run(np.zeros((1,2,2,4)),[[0,0],[.1,0],[-.1,0],[.25,0],[-.25,0],[0,.25]],3,True)
    print(s[:,:,3].min(0),s[-1,:,1:4])

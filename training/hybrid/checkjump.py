from jump import *
a=gen(np.load('jump.npy')[None],1200)
ss,_=rollout(m,pool,start0[None],a,persistent_pool=True)
s=ss[0]
np.savez('finish.npz',s=np.vstack([base['s'][:j0],s]),a=np.vstack([base['a'][:j0],a[0]]))
print(s[::100,[0,1,2,3,5,6,20,21,29]].round(2))
d=mj.MjData(m)
last=None
for i,row in enumerate(s):
    d.qpos[:]=row[1:27];d.qvel[:]=row[27:];mj.mj_forward(m,d)
    contacts=set()
    for c in d.contact:
        names=[m.geom(g).name for g in c.geom]
        if set(names)=={'floor','sphere'}:continue
        contacts.add('/'.join([n.split('_')[0] for n in names]))
    if contacts!=last and i%5==0:
        print(round(row[0],2),contacts);last=contacts

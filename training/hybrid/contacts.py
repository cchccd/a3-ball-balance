from jump import *
s=np.load('finish.npz')['s']
d=mj.MjData(m)
floor=m.geom('floor').id;ball=m.geom('sphere').id
log=[]
for row in s[8800:]:
    d.qpos[:]=row[1:27];d.qvel[:]=row[27:];mj.mj_forward(m,d)
    cs=[c.geom for c in d.contact if set(c.geom)!={floor,ball}]
    log.append([row[0],any(ball in pair for pair in cs),any(floor in pair for pair in cs),row[3]])
l=np.array(log);print(l[l[:,1]>0][-1],l[l[:,2]>0][0],l[-1])
np.savetxt('landing.csv',l,delimiter=',',header='time,ball_contact,ground_contact,pelvis_z',comments='',fmt='%.5f')

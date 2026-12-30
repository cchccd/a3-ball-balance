from ball import *
import sys
def measure(file):
    m=mj.MjModel.from_xml_path('free.xml');d=mj.MjData(m)
    data=np.load(file);s=data['s'];a=data['a']
    feet=[[m.geom(f'{leg}_foot{i}_collision').id for i in range(1,14)] for leg in ['left','right']]
    sphere=m.geom('sphere').id
    stat=[]
    for j,row in enumerate(s):
        d.qpos[:]=row[1:27];d.qvel[:]=row[27:];d.ctrl[:]=a[j];mj.mj_forward(m,d)
        f=[0.,0.];force=np.zeros(6)
        for i,c in enumerate(d.contact):
            if sphere not in c.geom:continue
            other=sum(c.geom)-sphere
            for k in range(2):
                if other in feet[k]:
                    mj.mj_contactForce(m,d,i,force);f[k]+=force[0]
        gap=[np.linalg.norm(d.geom_xpos[idx]-d.geom_xpos[sphere],axis=1).min()-.615 for idx in feet]
        stat.append([row[0],*f,*gap,row[20],row[21],row[3],np.degrees(np.arccos(np.clip(d.xmat[1,8],-1,1)))])
    stat=np.array(stat)
    np.savetxt(file[:-4]+'.csv',stat,delimiter=',',header='s,L_N,R_N,L_gap_m,R_gap_m,ball_x,ball_y,pelvis_z,tilt_deg',comments='',fmt='%.6f')
    print(file,len(s)/500,'min max',stat.min(0).round(3),stat.max(0).round(3),'end',stat[-1].round(3))
    print('support',np.mean(stat[:,1:3].sum(1)>5))
    for k in [0,1]:
        times=np.where(stat[:,k+3]>.01)[0]
        print('clear swings',sum(len(seg)>=15 for seg in np.split(times,np.where(np.diff(times)>1)[0]+1)))
if __name__=='__main__':
    for file in sys.argv[1:]:measure(file)

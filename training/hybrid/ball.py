from sim import *
import xml.etree.ElementTree as E
R=.6
def make(mode='free'):
    root=E.parse('stand.xml').getroot()
    b=E.SubElement(root.find('worldbody'),'body',name='ball',pos=f'.04 0 {R}')
    if mode=='free': E.SubElement(b,'freejoint')
    if mode=='spin': E.SubElement(b,'joint',type='ball')
    E.SubElement(b,'geom',name='sphere',type='sphere',size=str(R),mass='35',contype='1',conaffinity='7',friction='1.3 .005 .0001',solref='.005 1',rgba='.085 .20 .245 1')
    for i in range(0):
        a=np.pi*i/6
        E.SubElement(b,'geom',type='ellipsoid',size='.166 .602 .602',euler=f'0 0 {a}',rgba='1 .75 .26 1',mass='0',**{'class':'visual'})
    E.SubElement(b,'geom',type='ellipsoid',size='.601 .601 .13',rgba='.36 .56 .58 1',mass='0',**{'class':'visual'})
    E.ElementTree(root).write(mode+'.xml')
    return mj.MjModel.from_xml_path(mode+'.xml')
q=np.array([-.25,-.055,0,.5,-.25,-.094,-.25,.055,0,.5,-.25,.094])
def start(m):
    d=mj.MjData(m);d.qpos[7:19]=q;mj.mj_forward(m,d)
    feet=np.array([d.geom(f'{leg}_foot{i}_collision').xpos for leg in ['left','right'] for i in range(1,14)])
    z=R+np.sqrt((R+.015)**2-((feet[:,:2]-[.04,0])**2).sum(1))
    d.qpos[2]+=max(z-feet[:,2])-.0002
    mj.mj_forward(m,d)
    return np.r_[0.,d.qpos,d.qvel]
if __name__=='__main__':
    m=make();s=start(m);print(s)
    d=mj.MjData(m);d.qpos[:]=s[1:27];d.ctrl[:]=q
    for i in range(16):
        mj.mj_forward(m,d);print(i,np.round(np.r_[d.qpos[:3],d.qpos[4:6],d.qpos[19:21],d.subtree_com[1,:2]],4),[m.geom(c.geom1).name for c in d.contact][:5]);mj.mj_step(m,d,50)

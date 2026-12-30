import xml.etree.ElementTree as ET
from pathlib import Path
import mujoco as mj,numpy as np
def build():
    root=ET.parse('original.xml').getroot()
    root.remove(root.find('include'))
    root.find('compiler').set('meshdir','../../assets/meshes')
    root.find('option').attrib.update(timestep='0.002',noslip_iterations='0',integrator='implicitfast')
    for k in ['equality','sensor','keyframe','tendon']:
        for el in root.findall(k): root.remove(el)
    act=root.find('actuator')
    for el in list(act)[12:]: act.remove(el)
    for i,e in enumerate(act):
        e.tag='position'
        e.attrib.update(kp=str([720,650,360,850,550,350][i%6]),kv=str([42,36,19,40,22,14][i%6]))
    keep={a.get('joint') for a in act}
    for b in root.iter('body'):
        for j in b.findall('joint'):
            if j.get('name') not in keep and j.get('type')!='free': b.remove(j)
            elif j.get('type')!='free': j.set('armature','0.06')
    w=root.find('worldbody')
    ET.SubElement(w,'geom',type='plane',size='0 0 .1',name='floor',contype='1',conaffinity='7',material='grid')
    ET.SubElement(w,'light',pos='1 -2 4',dir='-.2 .4 -1',diffuse='.65 .65 .65')
    a=root.find('asset')
    ET.SubElement(a,'texture',type='2d',name='tile',builtin='checker',rgb1='.17 .23 .29',rgb2='.20 .27 .33',width='512',height='512')
    ET.SubElement(a,'material',name='grid',texture='tile',texrepeat='2 2',texuniform='true')
    v=ET.SubElement(root,'visual')
    ET.SubElement(v,'global',offwidth='1280',offheight='1080')
    ET.SubElement(v,'headlight',ambient='.5 .5 .5',diffuse='.55 .55 .55')
    ET.SubElement(a,'texture',type='skybox',builtin='gradient',rgb1='.08 .14 .20',rgb2='.40 .54 .65',width='512',height='512')
    ET.ElementTree(root).write('stand.xml')
if __name__=='__main__':
    build()
    m=mj.MjModel.from_xml_path('stand.xml')
    d=mj.MjData(m);mj.mj_forward(m,d)
    print(m.nq,m.nu,m.body_mass.sum(),d.subtree_com[1],d.ncon)
    print([m.joint(i).name for i in range(m.njnt)])
    print(d.geom('left_foot5_collision').xpos)

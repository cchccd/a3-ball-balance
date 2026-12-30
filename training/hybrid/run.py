from net import *
def run(live=False,kick=0.,name='glide'):
    z=np.load('learned.npz')
    s=s0[None];u=np.zeros((1,6));S=[];A=[]
    if live:
        import mujoco.viewer
        d=mj.MjData(m);v=mujoco.viewer.launch_passive(m,d)
        v.cam.distance=4.9;v.cam.azimuth=137;v.cam.elevation=-10
        clock=time.perf_counter()
    for i in range(len(z['B'])*5):
        if i==250:s[0,27]+=kick
        s,u,ss,a=step(s,u,i,z['B'][i//5])
        S.extend(ss[0]);A.extend(a[0])
        if live:
            if not v.is_running():break
            d.qpos[:]=s[0,1:27];d.qvel[:]=s[0,27:];d.time=s[0,0]
            mj.mj_forward(m,d);v.cam.lookat[:]=[.045*d.time,0,1.52];v.sync()
            time.sleep(max(0,clock+d.time-time.perf_counter()))
        if s[0,3]<2.13:break
    if live:v.close()
    if name:np.savez(name+'.npz',s=S,a=A)
    print('kick',kick,'seconds, x travel, lateral',np.round(s[0,[0,20,21]]-[0,.04,0],5))
if __name__=='__main__':
    if '--live' in sys.argv:run(True,name=None)
    else:
        run()
        for k in [.005,-.005,.02,-.02]:run(kick=k,name=None)

import numpy as np
for name in ['roll0.25','ref','glide']:
    z=np.load(name+'.npz');s=z['s'];a=z['a']
    rms=lambda x:np.sqrt(np.mean(x*x))
    print(name,'meters',s[-1,20]-.04,'RMS target velocity, joint accel, base omega, base accel, peak tilt', np.round([rms(np.diff(a,axis=0)*500),rms(np.diff(s[:,33:45],axis=0)*500),rms(s[:,30:33]),rms(np.diff(s[:,27:30],axis=0)*500),np.rad2deg(np.arccos(1-2*(s[:,5]**2+s[:,6]**2))).max()],4))

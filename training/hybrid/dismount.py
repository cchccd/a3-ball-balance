from ballfilm import *
s=np.load('finish.npz')['s']
def ease(a):
    a=np.clip(a,0,1)
    return a*a*(3-2*a)
m.vis.rgba.haze[:]=[.18,.25,.31,1]
def shot(i):
    t=i/500
    jump=ease((t-16)/2.6)
    land=ease((t-18.2)/1.05)
    cam.distance=4.55+.37*jump-.92*land
    cam.elevation=-10+4*np.sin(.3*t)-4*land
    cam.azimuth=153-46*ease(t/17)
    cam.lookat[:]=[.04+.038*min(t,17)+.23*jump+.12*land,0,1.52-.58*land]
    im=frame(s[i]);dr=ImageDraw.Draw(im)
    dr.text((43,38),'A3 ULTRA',font=big,fill='white')
    dr.text((45,86),'MUJOCO   /   SIMULATION',font=small,fill='#bceae2')
    dr.text((44,653),'BALL WALK' if t<17.6 else ('DISMOUNT' if t<18.74 else 'LANDING'),font=mid,fill='white')
    dr.text((1228,666),f'{t:05.2f} s',font=mid,fill='white',anchor='rm')
    return im
g=ff.write_frames('../A3-Dismount-20s.mp4',(1280,720),fps=50,codec='libx264',quality=8,output_params=['-preset','veryfast','-movflags','+faststart'])
g.send(None)
for i in range(0,10000,10):
    im=shot(i)
    if i in [9100,9300,9750,9990]:im.resize((512,288)).save('../../work/frame%d.jpg'%i)
    g.send(im.tobytes())
g.close();r.close()
print(ff.count_frames_and_secs('../A3-Dismount-20s.mp4'))

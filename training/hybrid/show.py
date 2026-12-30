from ballfilm import *
import sys
name=sys.argv[1]
s=np.load(name+'.npz')['s']
m.vis.rgba.haze[:]=[.18,.25,.31,1]
def shot(i):
    t=i/500;frac=t/30
    cam.distance=4.53;cam.elevation=-12+6*np.sin(t*.17);cam.azimuth=154-52*frac
    cam.lookat[:]=[np.interp(t,np.arange(len(s))/500,s[:,1])*.27+.73*frac*s[-1,1]+.04,0,1.53]
    im=frame(s[i]);dr=ImageDraw.Draw(im)
    dr.text((46,49),'A3 ULTRA',font=big,fill='white')
    dr.text((48,98),'MUJOCO   /   POLICY  03',font=small,fill='#abe4de')
    dr.text((48,614),'BALL DISPLACEMENT',font=small,fill='#abe4de')
    dr.text((48,644),f"{s[i,20]-.04:+.2f} m",font=big,fill='white')
    dr.text((1225,659),f"{t:05.2f} s",font=mid,fill='white',anchor='rm')
    return im
if len(sys.argv)>2:shot(6600).resize((800,450)).save('../../work/show.png')
else:
    g=ff.write_frames('A3-Glide.mp4',(1280,720),fps=50,codec='libx264',quality=8,output_params=['-preset','veryfast','-movflags','+faststart'])
    g.send(None)
    for i in range(0,len(s),10):
        im=shot(i);g.send(im.tobytes())
        if i==6600:im.save('cover.png')
    g.close()
r.close()

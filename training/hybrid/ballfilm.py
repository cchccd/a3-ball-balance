from ball import *
from PIL import Image,ImageDraw,ImageFont
import imageio_ffmpeg as ff
m=mj.MjModel.from_xml_path('free.xml'); d=mj.MjData(m)
r=mj.Renderer(m,height=720,width=1280)
cam=mj.MjvCamera();cam.distance=4.95;cam.azimuth=139;cam.elevation=-9;cam.lookat[:]=[.05,0,1.52]
def frame(s):
    d.qpos[:]=s[1:27];mj.mj_forward(m,d)
    r.update_scene(d,camera=cam)
    return Image.fromarray(r.render())
font=lambda n:ImageFont.truetype('C:/Windows/Fonts/bahnschrift.ttf',n)
small,mid,big=font(21),font(29),font(37)
gold='#ffce6d';teal='#62f6d3'
def compose(s,v,origin):
    cam.distance=4.8;cam.azimuth=137;cam.elevation=-8;cam.lookat[:]=[origin+.85, .85,1.52]
    im=frame(s)
    cam.distance=1.17;cam.azimuth=168;cam.elevation=-6;cam.lookat[:]=[s[20],s[21],1.26]
    zoom=frame(s).crop((310,130,970,590)).resize((462,322))
    dr=ImageDraw.Draw(im)
    dr.rounded_rectangle((762,40,1248,680),16,fill='#0a1926')
    im.paste(zoom,(774,136))
    def label(x,y,t,f=small,c='white'):dr.text((x,y),t,font=f,fill=c,anchor='lm')
    label(788,75,'A3 ULTRA    /    MUJOCO',small,teal)
    label(788,109,'Stepping on a free ball',big)
    for i,side in enumerate(['LEFT','RIGHT']):
        x=790+i*225
        label(x,491,side+' FOOT',small,gold)
        label(x,530,f'{v[i+1]:.0f} N' if v[i+1]>5 else ('LIFT' if v[i+3]>.001 else 'UNLOADED'),mid,teal if v[i+1]>5 else 'white')
        dr.rectangle((x,556,x+195,562),fill='#284153')
        dr.rectangle((x,556,x+min(195,max(0,v[i+1]*.195)),562),fill=teal)
    label(790,599,'BALL TRAVEL  /  X',small,gold);label(1015,599,'TIME',small,gold)
    label(790,640,f'{s[20]-.04:+.3f} m',mid);label(1015,640,f'{s[0]:05.2f} s',mid)
    return im
if __name__=='__main__':
    import sys
    name=sys.argv[1]
    s=np.load(name+'.npz')['s'];v=np.loadtxt(name+'.csv',delimiter=',',skiprows=1)
    if len(sys.argv)>2:
        compose(s[86],v[86],.04).resize((800,450)).save('../../work/zoom.png')
    else:
        g=ff.write_frames(name+'.mp4',(1280,720),fps=25,codec='libx264',quality=8,output_params=['-preset','veryfast','-movflags','+faststart'])
        g.send(None)
        for i in range(0,len(s),20):
            im=compose(s[i],v[i],.04+.55*(s[i,20]-.04))
            if i==80: im.save(name+'.png')
            g.send(im.tobytes())
        g.close()
    r.close()

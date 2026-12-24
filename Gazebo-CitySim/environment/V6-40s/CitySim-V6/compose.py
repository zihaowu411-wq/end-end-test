"""Render a synchronized research video and a short contact excerpt per trial."""
from pathlib import Path
from functools import lru_cache
import json,math,sys,subprocess,os
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import matplotlib.ft2font
base=Path(__file__).resolve().parent
font=os.environ.get("C1_FONT",str(base/"scratch/video-font.ttf"))
glyphs=matplotlib.ft2font.FT2Font(font).get_charmap()
bg="#0c1521";panel="#132333";fg="#f2f6fb";gray="#abbdcd";blue="#65c0ff";red="#ff7869";mint="#68dfbf";amber="#ffc675"
@lru_cache(None)
def ff(size,num):
    if num:
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",size)
    obj=ImageFont.truetype(font,size)
    if hasattr(obj,"set_variation_by_axes"):
        try:obj.set_variation_by_axes([570])
        except OSError:pass
    return obj
@lru_cache(3000)
def glyph(s,sz,c,num):
    if not num:
        assert all(ord(k) in glyphs for k in s),''.join(k for k in s if ord(k) not in glyphs)
    f=ff(sz,num)
    x,y,r,b=f.getbbox(s)
    tile=Image.new("RGBA",(r-x+4,b-y+4),(0,0,0,0))
    ImageDraw.Draw(tile).text((2-x,2-y),s,font=f,fill=c)
    return tile
def txt(im,x,y,s,size=22,c=fg,num=False,right=False):
    tile=glyph(str(s),size,c,num)
    im.paste(tile,(int(x-tile.width if right else x),int(y-tile.height/2)),tile)
def enc(path):
    return subprocess.Popen(["ffmpeg","-v","error","-nostdin","-y","-f","rawvideo","-pix_fmt","rgb24","-s","1600x900","-r","20","-i","-","-an","-c:v","libx264","-threads","2","-preset","veryfast","-crf","18","-g","40","-pix_fmt","yuv420p","-movflags","+faststart",str(path)],stdin=subprocess.PIPE)
def done(proc):
    proc.stdin.close()
    assert proc.wait()==0

def render(i,folder,slug,preview=False):
    out=base/"videos"
    out.mkdir(exist_ok=True)
    d=json.loads((folder/"video.json").read_text())
    f,=base.glob(f"runs/frozen?/{i}.npz")
    rows=np.load(f)["rows"]
    n=len(rows)
    assert n==d['frames'] and d["max_camera_delta_ns"]==0
    front=np.memmap(folder/"front.rgb",mode="r",dtype="uint8",shape=(n,144,256,3))
    ext=np.memmap(folder/"outside.rgb",mode="r",dtype="uint8",shape=(n,576,1024,3))
    with np.load(base/"routes/val.npz") as db:
        yaw=db["starts"][i,2]
        params=db["params"][i]
    x,y=d["corner"]
    wall=d["mode"].startswith("building")
    surface="建筑外角" if wall else "路灯"
    assert d["collision"] and len(d["labels"])>0
    msgs=[" ".join(pair[1:]) for pair in d["labels"]]
    chassis=any("pursuer::chassis" in s for s in msgs)
    rotor=any("pursuer::rotor" in s for s in msgs)
    assert chassis or rotor
    contact=("机身撞墙" if chassis else "旋翼擦墙") if wall else ("机身撞杆" if chassis else "旋翼擦杆")
    if not d["focus_hit"]:contact="其他碰撞"
    title={"building_L":"建筑左转","building_R":"建筑右转","corner_R":"右绕转弯","corner_L":"左绕转弯","U_R":"右侧掉头","U_L":"左侧掉头"}[d["mode"]]
    # Same horizontal orientation as the external camera. Map has no perspective.
    q=yaw+params[2]*math.pi/2
    co,si=math.cos(q),math.sin(q)
    def xy(xx,yy):
        return ((xx-x)*si-(yy-y)*co,(xx-x)*co+(yy-y)*si)
    px,py=xy(rows[:,0],rows[:,1])
    tx,ty=xy(rows[:,4],rows[:,5])
    canvas=Image.new("RGB",(1600,900),bg)
    dc=ImageDraw.Draw(canvas)
    dc.rectangle([0,0,1599,5],fill=mint)
    txt(canvas,27,45,"CITYSIM  /  V6",27,mint,True)
    txt(canvas,282,45,title,33)
    txt(canvas,467,46,f"VAL {i:02d}    PPO 640",23,gray,True)
    kind={"law_office":"办公楼","thrift_shop":"商店","salon":"理发店"}.get(d["object_name"].rsplit("_",1)[0],"路灯")
    txt(canvas,822,45,kind,25,amber)
    txt(canvas,27,100,"外部相机",23,fg)
    txt(canvas,164,101,"GAZEBO   /   20 FPS",18,gray,True)
    txt(canvas,772,100,"追捕机",21,blue)
    txt(canvas,927,100,"目标机",21,red)
    for bx,color in [(753,blue),(908,red)]:
        dc.ellipse((bx-6,94,bx+6,106),fill=color)
    txt(canvas,1080,100,"前视画面",23)
    txt(canvas,1575,101,"RGB   256 x 144",19,gray,True,True)
    txt(canvas,1080,429,"俯视轨迹",22)
    txt(canvas,1575,429,"1 m / grid",18,gray,True,True)
    dc.rounded_rectangle((26,718,1574,823),13,fill=panel)
    for k,(lab,color) in enumerate([("飞行时间",gray),("两机间距",gray),("追捕机高度",blue),("目标机高度",red),("视线判定",gray),("跟踪状态",gray)]):
        txt(canvas,51+k*253,745,lab,19,color)
    txt(canvas,26,866,"0 s",18,gray,True)
    txt(canvas,1575,866,f"{n/20:.2f} s",18,gray,True,True)
    exposure=[int(255*(i/255)**.79) for i in range(256)]*3
    def image(k,slow=False,freeze=False):
        frame=canvas.copy()
        dr=ImageDraw.Draw(frame)
        mode="碰撞定格" if freeze else "末段慢放" if slow else "原速回放"
        txt(frame,1290,45,mode,24,amber if slow or freeze else fg)
        txt(frame,1574,45,"HOLD" if freeze else "0.25x" if slow else "1.00x",24,amber if slow or freeze else mint,True,True)
        frame.paste(Image.fromarray(ext[k]).point(exposure),(26,126))
        frame.paste(Image.fromarray(front[k]).resize((496,279),Image.Resampling.BILINEAR),(1078,126))
        mapim=Image.new("RGB",(496,252),panel)
        m=ImageDraw.Draw(mapim)
        scale=64
        cx=(px[k]+tx[k])/2;cy=(py[k]+ty[k])/2
        def pt(xp,yp):return (round(248+(xp-cx)*scale),round(126-(yp-cy)*scale))
        for a in range(-32,33):
            u,v=pt(a,a)
            if 0<=u<496:m.line((u,0,u,252),fill="#273e50")
            if 0<=v<252:m.line((0,v,496,v),fill="#273e50")
        for xs,ys,color in [(tx,ty,red),(px,py,blue)]:
            seq=[pt(xs[j],ys[j]) for j in range(max(0,k-120),k+1)]
            if len(seq)>1:m.line(seq,fill=color,width=3,joint="curve")
        corners=[(-1,-1),(1,-1),(1,1),(-1,1)]
        fx,fy=d["center"]
        hx,hy=d["half"]
        m.polygon([pt(*xy(fx+dx*hx,fy+dy*hy)) for dx,dy in corners],fill="#715530" if wall else amber,outline=amber,width=2)
        def body(off,col):
            xx,yy,a=rows[k,off:off+3]
            ca,sa=math.cos(a),math.sin(a)
            def pos(u,v):return pt(*xy(xx+u*ca-v*sa,yy+u*sa+v*ca))
            m.polygon([pos(dx*.235,dy*.235) for dx,dy in corners],fill=col)
            for u,v in [( .13,-.22),(-.13,.20),(.13,.22),(-.13,-.20)]:
                xx1,yy1=pos(u,v)
                m.ellipse((xx1-6,yy1-6,xx1+6,yy1+6),outline=col,width=2)
            m.line([pos(0,0),pos(.28,0)],fill=bg,width=3)
        body(4,red);body(0,blue)
        frame.paste(mapim,(1078,450))
        t=(k+1)/20
        for u,v in enumerate([t,rows[k,11],rows[k,3],rows[k,7]]):
            txt(frame,51+253*u,791,f"{v:.2f} "+("s" if u==0 else "m"),30,fg,True)
        occ=bool(rows[k,10]);visible=bool(rows[k,9])
        txt(frame,1063,791,"可见" if visible else "几何遮挡" if occ else "视野外",27,mint if visible else amber)
        txt(frame,1316,791,contact if k==n-1 else "转弯" if k+1>=d["turn"][0] else "跟踪",27,red if k==n-1 else fg)
        dr.rounded_rectangle((94,863,1460,869),3,fill="#273d50")
        start=94+1366*(d["turn"][0]-1)/n
        dr.rectangle((start,862,1460,870),fill="#78583b")
        dr.line((94,866,94+1366*(k+1)/n,866),fill=mint,width=6)
        dr.line((start,856,start,875),fill=amber,width=3)
        txt(frame,start-10,846,"入弯",15,amber,False,True)
        if k==n-1:
            dr.rounded_rectangle((46,144,253,204),10,fill="#a33422")
            txt(frame,63,174,contact,29)
            txt(frame,241,174,"END",21,fg,True,True)
        return frame
    image(n-1,freeze=True).save(folder/"preview.jpg",quality=90)
    if preview:return
    final=out/f"{slug}.mp4"
    main=enc(final)
    clip=enc(folder/"clip.mp4")
    for j in range(n):
        buf=image(j).tobytes()
        main.stdin.write(buf)
        if j>=n-100:clip.stdin.write(buf)
    buf=image(n-1,freeze=True).tobytes()
    for _ in range(24):
        main.stdin.write(buf)
        clip.stdin.write(buf)
    done(clip)
    for j in range(n-40,n):
        buf=image(j,slow=True).tobytes()
        for _ in range(4):main.stdin.write(buf)
    buf=image(n-1,freeze=True).tobytes()
    for _ in range(40):main.stdin.write(buf)
    done(main)
    (out/f"{slug}.json").write_text(json.dumps({**d,"frames_encoded":n+224,"clip_frames":124,"contact":contact},ensure_ascii=False,indent=2))
    print("encoded",final,n+224,flush=True)

if __name__=="__main__":
    render(int(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],"--preview" in sys.argv)

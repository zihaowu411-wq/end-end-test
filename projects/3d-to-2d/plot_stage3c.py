"""Make dual-view route sheets from preview_stage3c data with Matplotlib."""
import io, json, pathlib, zipfile, sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
import matplotlib.patches as mp
import numpy as np
from PIL import Image

INK='#142f48'
MUTED='#475f73'
TEAL='#007363'
GOLD='#99501b'
RED='#bf3930'
CJK=next((p for p in (pathlib.Path('C:/Windows/Fonts/msyh.ttc'),
    pathlib.Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')) if p.is_file()),None)
if CJK:
    fm.fontManager.addfont(str(CJK))
    family=fm.FontProperties(fname=str(CJK)).get_name()
else:
    family='DejaVu Sans'

def tr(zh,en):
    return zh if CJK else en

def poly(box,opening=False):
    x,y,w,l,h,*_=box
    if opening:l=1.0
    c,s=np.cos(h),np.sin(h)
    return (np.array([[-1,-1],[1,-1],[1,1],[-1,1]])*[w/2,l/2])@np.array([[c,s],[-s,c]])+[x,y]

def name(p,brief=False):
    def turn(q):
        return (tr('\u5de6','L') if q>0 else tr('\u53f3','R'))+str(round(abs(q)))+'\u00b0'
    if p['kind']=='line':return tr('\u76f4\u884c','Straight')
    if p['kind']=='arc':return turn(p['turns'][0])
    if brief:return tr('S \u5f2f','S-curve')
    return ('S   ' if not CJK else 'S \u5f2f   ')+ ' \u2192 '.join(map(turn,p['turns']))

def read(filename):
    if SOURCE.is_dir():return (SOURCE/filename).read_bytes()
    with zipfile.ZipFile(SOURCE) as src:return src.read(filename)

def page(seed,views,out):
    meta=json.loads(read(f'{seed}/layout.json'))
    xy=np.array(meta['xy'])
    t=meta['dt']
    paths=sorted((p for p in meta['portals'] if p['mode']=='through'),key=lambda p:p['entry'])
    n=len(paths)
    W,H=16.4,11.6
    fig=plt.figure(figsize=(W,H),facecolor='white')
    def box(x,y,w,h):return [x/W,y/H,w/W,h/H]
    def text(x,y,s,size=13,color=INK,bold=False,align='left'):
        fig.text(x/W,y/H,s,ha=align,va='center',color=color,fontsize=size,
                 fontweight='bold' if bold else 'normal',fontfamily=family)
    def rule(x,y,w,color='#bfd0d9'):
        fig.add_artist(plt.Line2D([x/W,(x+w)/W],[y/H,y/H],color=color,linewidth=1))
    text(.28,11.07,'3C',24,TEAL,True)
    text(1.,11.07,tr(f'\u6df7\u5408\u969c\u788d\u533a   /   \u5355\u5c40\u7a7f\u8fc7 {n} \u5ea7\u96a7\u9053',f'Mixed course   /   {n} tunnel passages'),21,INK,True)
    text(16.04,11.07,tr('\u79cd\u5b50','Seed')+f'  {seed:03}     \u00b7     40 \u00d7 40 m     \u00b7     {(len(xy)-1)*t:.0f} s',14,MUTED,False,'right')
    rule(.31,10.66,15.73)
    ax=fig.add_axes(box(.78,1.23,9.12,9.12),facecolor='#f5f8fa')
    ax.set(xlim=(-20,20),ylim=(-20,20),aspect='equal')
    ax.set_xticks(range(-20,21,5))
    ax.set_yticks(range(-20,21,5))
    ax.tick_params(labelsize=11.3,colors=MUTED,length=0,pad=7)
    ax.set_axisbelow(True)
    ax.grid(True,color='#dce5ea',linewidth=.78)
    for spine in ax.spines.values():spine.set_color('#aabec9')
    ax.set_ylabel('y (m)',color=MUTED,fontsize=11,labelpad=4)
    ax.text(.99,-.036,'x (m)',fontsize=11,ha='right',va='top',color=MUTED,transform=ax.transAxes,
            bbox=dict(facecolor='white',edgecolor='none',pad=0.2))
    def fill(v,color,z=2,edge='none',lw=0):
        ax.add_patch(mp.Polygon(v,facecolor=color,edgecolor=edge,lw=lw,zorder=z))
    obstacles=[]
    for solid in meta['solids']:
        fill(poly(solid),'#3b5368',2,INK,.55)
        obstacles.extend(poly(solid))
        obstacles.append(solid[:2])
    for p in meta['portals']:
        roofs=p['geometry'][2::3]
        for b in roofs:
            fill(poly(b),'#a2632a',2.2)
            obstacles.extend(poly(b))
        for b in roofs:
            fill(poly(b,True),'#ffe0a4',2.3)
        for b in (roofs[0],roofs[-1]):
            edge=poly(b)[[0,3] if b==roofs[0] else [1,2]]
            ax.plot(*edge.T,color=GOLD,lw=1.3,zorder=2.5)
    ax.plot(*xy.T,color='white',lw=5.5,zorder=3,solid_capstyle='round')
    cur=0
    for p in paths:
        a,b=p['entry'],p['exit']
        ax.plot(*xy[cur:a+1].T,lw=3.15,color=TEAL,zorder=4)
        ax.plot(*xy[a:b+1].T,lw=3.1,color=TEAL,zorder=4,linestyle=(0,(2.7,1.65)))
        cur=b
    ax.plot(*xy[cur:].T,lw=3.15,color=TEAL,zorder=4)
    # Direction arrows on open sections of the path.
    for start,stop in zip([0]+[p['exit'] for p in paths],[p['entry'] for p in paths]+[len(xy)-1]):
        ct=max(1,int(round((stop-start)/128)))
        for i in np.linspace(start,stop,2*ct+1,dtype=int)[1::2]:
            h=meta['yaw'][i]
            c,s=np.cos(h),np.sin(h)
            a=np.array([[.49,0],[-.35,.37],[-.19,0],[-.35,-.37]])@np.array([[c,s],[-s,c]])+xy[i]
            fill(a,TEAL,5,'white',.65)
    for pos,marker,clr in [(xy[0],'o',TEAL),(xy[-1],'s',RED)]:
        ax.scatter(*pos,s=147,c=clr,edgecolors='white',marker=marker,lw=1.6,zorder=6)
    occ=np.vstack((np.array(obstacles),xy[::6]))
    for j,p in enumerate(paths,1):
        line=np.asarray(p['line'])
        m=len(line)//2
        q=line[m]
        v=line[m+1]-line[m-1]
        alpha=np.arctan2(v[1],v[0])
        options=[]
        for side in [1,-1]:
            for da in (0.,-.55,.55,-.9,.9):
                a=alpha+side*np.pi/2+da
                u=np.array([np.cos(a),np.sin(a)])
                for radius in [1.9,2.4,2.9]:
                    z=q+radius*u
                    d=min(20-abs(z).max(),np.min(np.linalg.norm(occ-z,axis=1)))
                    options.append((min(d,1.5)-.25*(radius-1.9)-abs(da)*.38,z,u))
        _,z,u=max(options,key=lambda x:x[0])
        occ=np.vstack((occ,z))
        ax.plot(*np.vstack([q+.63*u,z]).T,color=INK,lw=1.1,zorder=5)
        ax.text(*z,str(j),ha='center',va='center',color='white',weight='bold',fontsize=11.5,
                bbox=dict(boxstyle='circle,pad=.25',edgecolor='white',facecolor=INK,lw=1.),zorder=7)
    art=fig.add_axes(box(.56,.12,9.46,.53),frameon=False)
    art.set(xlim=(0,10),ylim=(0,1))
    art.axis('off')
    def leg(x,s):
        art.text(x,.55,s,fontsize=11.3,color=INK,va='center',family=family)
    for x,c,mark,zh,en in [(.1,TEAL,'o','\u8d77\u70b9','Start'),(1.34,RED,'s','\u7ec8\u70b9','End')]:
        art.scatter(x,.55,c=c,marker=mark,s=80);leg(x+.20,tr(zh,en))
    art.add_patch(mp.Rectangle((2.45,.38),.29,.34,fc='#3b5368'))
    leg(2.88,tr('\u5b9e\u4f53\u969c\u788d','Solid'))
    art.add_patch(mp.Rectangle((4.26,.38),.4,.34,fc='#ffe0a4',ec='#a2632a',lw=1.6))
    leg(4.78,tr('\u96a7\u9053','Tunnel'))
    art.plot([5.99,6.41],[.55,.55],lw=3,color=TEAL)
    leg(6.53,tr('\u8f66\u5728\u6d1e\u5916','Outside'))
    art.plot([8.03,8.5],[.55,.55],lw=3,color=TEAL,ls=(0,(2,1)))
    leg(8.64,tr('\u8f66\u5728\u6d1e\u5185','Inside'))
    for (j,sign),top in zip(views,[9.92,5.82]):
        p=paths[j-1]
        text(10.39,top+.26,f'{j:02}   '+name(p),13,INK,True)
        text(16.04,top+.26,f"{p['length']:g} m",13,TEAL,True,'right')
        img=np.asarray(Image.open(io.BytesIO(read(f"{seed}/gate-{p['slot']}-{sign}.png"))))
        view=fig.add_axes(box(10.39,top-3.53125,5.65,3.53125))
        view.imshow(img,interpolation='antialiased')
        view.axis('off')
    text(10.39,1.91,tr('\u5c0f\u8f66\u7a7f\u8d8a\u987a\u5e8f','Passage order'),12,MUTED,True)
    text(16.04,1.91,tr('\u8fdb\u6d1e\u65f6\u95f4','Entry time'),11,MUTED,False,'right')
    rule(10.39,1.71,5.65)
    for j,p in enumerate(paths):
        text(10.39,1.48-.35*j, f"{j+1:02}     "+name(p),11.3)
        text(14.12,1.48-.35*j,f"{p['length']:g} m",11.3)
        text(16.04,1.48-.35*j,f"{p['entry']*t:.2f} s",11.3,TEAL,False,'right')
    fig.savefig(out/f"stage3C-{seed:03}.png",dpi=145,metadata={'Title':f'Gazebo 3C, seed {seed}',
        'Description':'Target route in metres and static Gazebo inspection cameras. No policy trajectory.'})
    plt.close(fig)

if __name__=='__main__':
    SOURCE=pathlib.Path(sys.argv[1]) if len(sys.argv)>1 else pathlib.Path('preview_inputs.zip')
    OUT=pathlib.Path(sys.argv[2]) if len(sys.argv)>2 else pathlib.Path('.')
    OUT.mkdir(parents=True,exist_ok=True)
    with plt.rc_context({'font.family':'DejaVu Sans','axes.unicode_minus':True}):
        if SOURCE.is_dir():
            names=[path.parent.name for path in SOURCE.glob("*/layout.json")]
        else:
            with zipfile.ZipFile(SOURCE) as f:
                names=[n.split('/')[0] for n in f.namelist() if n.endswith('/layout.json')]
        for seed in sorted(int(n) for n in names if n.isdigit()):
            page(seed,[(1,1),(2,-1)],OUT)


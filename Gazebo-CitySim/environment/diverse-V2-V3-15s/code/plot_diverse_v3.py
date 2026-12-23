from pathlib import Path
import hashlib,json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
run=Path("/root/autodl-tmp/citysim-b-dvat-official-parity-20261222")
source=run/"scenes-diverse-v3"/"train.npz"
manifest=json.loads((source.parent/"MANIFEST.json").read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(source)==manifest["files"]["train"]["sha256"]
dest=run/"figures-diverse-v3"
dest.mkdir(mode=0o700,exist_ok=False)
with np.load(source,allow_pickle=False) as d:
    modes=d["modes"].astype(str); poses=d["poses"]; seeds=d["seeds"]
figsize=(16,9); dpi=240
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":17,"axes.titlesize":19,"axes.labelsize":16,"axes.spines.top":False,"axes.spines.right":False,"figure.facecolor":"white","axes.facecolor":"white","axes.edgecolor":"#B9C9D8","grid.color":"#E1E8EE","grid.alpha":1,"grid.linestyle":"-"})
colors=["#193D69","#3074A5","#9B4C25","#39796B"]
def entry(h,s,z):
    ix=int(np.flatnonzero(np.all(modes==[h,s,z],axis=1))[0]); return ix,poses[ix],int(seeds[ix])
def local(p):
    q=p[:,:2]-p[0,:2]; a=p[0,2]; c=np.cos(a); s=np.sin(a); return q@np.array([[c,-s],[s,c]])
h=[("straight","Straight"),("small_turn","Small turn"),("large_turn","Large turn"),("smooth_curve","Smooth curve")]
z=[("level","Level"),("rise","Rising"),("descend","Descending"),("sinusoid","Sinusoidal")]
records=[]
def annotate(fig,heading,subtitle):
    fig.suptitle(heading,y=.98,color="#193D69",fontsize=28,fontweight="bold")
    fig.text(.5,.929,subtitle,color="#586B7B",fontsize=15,ha="center")
    fig.text(.5,.015,"Actual synthetic training records | 15 s each | illustrative examples, not flight or model results",ha="center",fontsize=13,color="#586B7B")
def save(fig,name):
    file=dest/name;fig.savefig(file,dpi=dpi,facecolor="white");plt.close(fig)
    with Image.open(file) as im: assert im.size==(3840,2160);im.verify()
    return {"file":str(file),"sha256":sha(file),"pixels":[3840,2160]}
fig,axs=plt.subplots(2,2,figsize=figsize,dpi=dpi)
entries=[entry(a,"constant","level") for a,b in h]
qall=[local(p) for i,p,s in entries]; lim=max(np.abs(np.concatenate(qall,axis=0)).max(),1)*1.1
for ax,(typ,title),(i,p,seed),q,c in zip(axs.ravel(),h,entries,qall,colors):
    ax.plot(q[:,0],q[:,1],color=c,lw=3)
    ax.scatter(*q[0],s=95,c=c,marker="o",zorder=4,label="Start")
    ax.scatter(*q[-1],s=95,c=c,marker="s",zorder=4,label="End")
    ax.set_title(f"{title} | train record {i}",loc="left",fontweight="bold",color="#193D69")
    ax.set(xlim=(-lim,lim),ylim=(-lim,lim),xlabel="Local X (m)",ylabel="Local Y (m)")
    ax.set_aspect("equal",adjustable="box");ax.grid(True);ax.legend(loc="upper left",frameon=False,fontsize=11)
    records.append({"figure":"horizontal","index":i,"seed":seed,"modes":list(modes[i])})
annotate(fig,"Horizontal motion modes","Plan view  /  centered at initial target position and aligned to initial heading  /  4 actual records")
fig.subplots_adjust(top=.875,bottom=.1,left=.06,right=.97,wspace=.1,hspace=.42)
result=[save(fig,"horizontal_modes_4K.png")]
fig,axs=plt.subplots(2,2,figsize=figsize,dpi=dpi)
tt=np.arange(301)*.05
entries=[entry("straight","constant",a) for a,b in z]
zlim=np.concatenate([p[:,3] for i,p,s in entries])
for ax,(typ,title),(i,p,seed),c in zip(axs.ravel(),z,entries,colors):
    ax.plot(tt,p[:,3],color=c,lw=3);ax.scatter(tt[[0,-1]],p[[0,-1],3],c=c,s=75,zorder=4)
    ax.annotate("Start",(0,p[0,3]),xytext=(6,8),textcoords="offset points",fontsize=11,color=c)
    ax.annotate("End",(15,p[-1,3]),xytext=(-6,8),ha="right",textcoords="offset points",fontsize=11,color=c)
    ax.set_title(f"{title} | train record {i}",loc="left",fontweight="bold",color="#193D69")
    ax.set(xlabel="Time (s)",ylabel="Height (m)",xlim=(-.2,15.2),ylim=(zlim.min()-.3,zlim.max()+.3))
    ax.grid(True)
    records.append({"figure":"altitude","index":i,"seed":seed,"modes":list(modes[i])})
annotate(fig,"Height variation modes","Vertical coordinate over time  /  common axis range  /  4 actual records")
fig.subplots_adjust(top=.875,bottom=.1,left=.075,right=.97,wspace=.22,hspace=.50)
result.append(save(fig,"height_modes_4K.png"))
fig=plt.figure(figsize=figsize,dpi=dpi)
for j,((hm,ht),(zm,zt),c) in enumerate(zip(h,z,colors),1):
    i,p,seed=entry(hm,"variable",zm);q=local(p)
    ax=fig.add_subplot(2,2,j,projection="3d")
    ax.plot(q[:,0],q[:,1],p[:,3],color=c,lw=3)
    ax.scatter(q[0,0],q[0,1],p[0,3],c=c,s=60,marker="o")
    ax.scatter(q[-1,0],q[-1,1],p[-1,3],c=c,s=60,marker="s")
    ax.set_title(f"{ht} + {zt} | train record {i}",fontsize=16,color="#193D69",fontweight="bold")
    ax.set(xlabel="Local X (m)",ylabel="Local Y (m)",zlabel="Height (m)")
    ax.view_init(elev=29,azim=-55);ax.tick_params(labelsize=10,pad=0)
    records.append({"figure":"3d","index":i,"seed":seed,"modes":list(modes[i])})
annotate(fig,"Three-dimensional path examples","Four actual variable-speed records  /  circles: start; squares: end")
fig.subplots_adjust(top=.89,bottom=.05,left=.05,right=.97,wspace=.1,hspace=.1)
result.append(save(fig,"three_dimensional_examples_4K.png"))
out={"source":str(source),"source_sha256":sha(source),"records":records,"files":result,"status":"PLOT_VERIFIED"}
(dest/"FIGURE_MANIFEST.json").write_text(json.dumps(out,indent=2)+"\n")
print(json.dumps(out),flush=True)

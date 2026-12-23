"""Rebuild the six real route overlays from the Gazebo nadir RGB image and bank."""
import json, numpy as np, csv, math
from pathlib import Path as P
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
import matplotlib.patheffects as pe
from PIL import Image
root=P(__file__).resolve().parent
out=root/'plots'
ids=json.loads((out/'selection.json').read_text())
bank=np.load(root/'scenes/train.npz')
d=bank['poses'][ids]; mode=bank['modes'][ids];t=np.arange(801)/20
cam=Image.open(out/'citysim_gazebo.png').convert('RGB')
cjk=FontProperties(fname=str(root/'tools/preview-cjk.ttf'))
bg='#0c1b28'; fg='#f4f7fb'; muted='#a7bed0'; grid='#314659'
colors=['#78ddff','#fede64','#ff9781','#ccadff','#5cf0b4','#ffacd7']
titles=['直线飞行','小角度转弯','大角度转弯','平滑弯道','连续转弯','S 形运动']
speed={'constant':'匀速','variable':'变速'}
height={'level':'定高','rise':'爬升','descend':'下降','sinusoid':'正弦起伏'}
length=np.linalg.norm(np.diff(d[:,:,:2],axis=1),axis=2).sum(1)
def label(fig,x,y,s,size=12,color=fg,weight='normal',align='left',zh=None):
 if zh is None:zh=any(ord(c)>255 for c in s)
 params={'fontproperties':cjk} if zh else {'fontfamily':'DejaVu Sans','fontweight':weight}
 return fig.text(x,y,s,ha=align,va='center',color=color,fontsize=size,**params)
def hline(fig,x,x1,y,c=grid):
 fig.add_artist(Line2D([x,x1],[y,y],lw=.75,color=c,transform=fig.transFigure))
def overlay(fig,rect,idx,wide):
 ax=fig.add_axes(rect)
 ax.set_axis_off();ax.set_facecolor(bg)
 if wide:xL,xR,yL,yR=-52,52,-52,52
 else:
  u=d[idx[0],:,:2];w,h=fig.get_size_inches();aspect=rect[2]*w/(rect[3]*h)
  cx,cy=.5*(u.min(0)+u.max(0));dx,dy=np.ptp(u,axis=0)
  span=max(dx+5.7,(dy+5.7)*aspect)
  xL,xR,yL,yR=cx-span/2,cx+span/2,cy-span/2/aspect,cy+span/2/aspect
  if xL< -52:xL,xR=-52,-52+span
  if xR>52:xL,xR=52-span,52
  if yL< -52:yL,yR=-52,-52+span/aspect
  if yR>52:yL,yR=52-span/aspect,52
 # Perspective projection. Convert all 801 world positions to the overhead camera plane.
 # Camera is at (0,0,640), ground extent 104 m, rows point south.
 f=cam.width/104
 a1,b1,a2,b2=map(round,[(xL+52)*f,(52-yR)*f,(xR+52)*f,(52-yL)*f])
 texture=cam.crop((a1,b1,a2,b2))
 ax.imshow(texture,origin='upper',extent=[a1/f-52,a2/f-52,52-b2/f,52-b1/f],interpolation='lanczos')
 ax.set_xlim(xL,xR);ax.set_ylim(yL,yR);ax.set_aspect('equal')
 for j in idx:
  col=colors[j];path=d[j];uv=path[:,:2]*(640/(640-path[:,3:4]))
  a,b=uv.T
  line=ax.plot(a,b,lw=2.95 if wide else 3.0,color=col,solid_capstyle='round',zorder=3)[0]
  line.set_path_effects([pe.Stroke(linewidth=5.7,foreground='#08111c',alpha=.94),pe.Normal()])
  for k in ([315,565] if wide else [102,303,505,699]):
   az=math.degrees(math.atan2(b[k+1]-b[k-1],a[k+1]-a[k-1]))
   ax.scatter(a[k],b[k],marker=(3,0,az-90),s=112 if wide else 135,fc=col,ec='#101c2a',lw=.85,zorder=4)
  ax.scatter(a[-1],b[-1],marker='s',s=61 if wide else 80,fc=col,ec='#0d1721',lw=1.5,zorder=6)
  ax.scatter(a[0],b[0],s=250 if wide else 304,fc=col,ec='#101c2a',linewidths=1.45,zorder=7)
  ax.text(a[0],b[0],str(j+1),c=bg,ha='center',va='center',weight='bold',fontsize=10,zorder=8)
  if not wide:
   for k in [200,400,600]:
    ax.scatter(a[k],b[k],s=43,fc='white',ec='#091924',lw=1.25,zorder=5)
    ax.annotate(str(k//20)+' s',(a[k],b[k]),xytext=((21 if k!=400 else -21),0) if abs(b[k+1]-b[k-1])>abs(a[k+1]-a[k-1]) else (0,13 if k!=400 else -16),textcoords='offset points',color='white',fontsize=9.5,ha='center',va='center',weight='bold',bbox=dict(facecolor=bg,edgecolor='none',pad=1.5,alpha=.85),zorder=8)
 sw=xR-xL;sh=yR-yL;xx=xL+sw*.045; yy=yL+sh*.052
 bar=10 if wide else 5
 ax.plot([xx,xx+bar],[yy,yy],color='white',lw=2.1,solid_capstyle='butt',path_effects=[pe.Stroke(linewidth=4,foreground=bg),pe.Normal()])
 ax.text(xx+bar/2,yy+sh*.016,f'{bar} m',color='white',fontsize=9.5,ha='center',va='bottom',weight='bold',path_effects=[pe.withStroke(linewidth=2,foreground=bg)])
 if wide:
  ax.text(xR-3,yR-4,'+Y',c='white',fontsize=9,weight='bold',ha='center',path_effects=[pe.withStroke(linewidth=2,foreground=bg)])
  ax.annotate('',(xR-3,yR-4.7),(xR-3,yR-9),arrowprops=dict(arrowstyle='-|>',color='white',lw=1.6))
 return ax
def altitude(fig,rect,i,small=False):
 a=fig.add_axes(rect,facecolor='none')
 col=colors[i];h=d[i,:,3]
 a.plot(t,h,c=col,lw=1.9)
 a.fill_between(t,1.7,h,color=col,alpha=.075)
 a.set_xlim(0,40);a.set_ylim(1.7,4.3)
 a.set_xticks([0,20,40] if small else [0,10,20,30,40])
 a.set_yticks([2,3,4]);a.grid(True,alpha=.65,color=grid,lw=.75)
 for k in a.spines:a.spines[k].set_visible(False)
 a.tick_params(axis='both',length=0,pad=2,labelsize=8 if small else 10,labelcolor=muted)
def save(fig,k):
 fig.savefig(out/(k+'.png'),dpi=200,facecolor=bg)
 fig.savefig(out/(k+'.pdf'),facecolor=bg,dpi=200)
 plt.close(fig)
fig=plt.figure(figsize=(16,11),facecolor=bg)
label(fig,.035,.952,'CitySim   /   目标无人机的 40 秒飞行路径',24)
label(fig,.963,.951,'V5     /     20 Hz     /     801 POSES',12,muted,'bold','right')
overlay(fig,[.035,.091,.565,.565*16/11],list(range(6)),True)
label(fig,.634,.900,'训练集样例',16)
label(fig,.964,.900,'水平路程    /    高度 (m) 随时间 (s) 变化',10.5,muted,align='right')
for i in range(6):
 y=.855-i*.126
 hline(fig,.634,.964,y+.011)
 label(fig,.636,y-.029,'0'+str(i+1),15,colors[i],'bold')
 label(fig,.664,y-.029,titles[i],14)
 label(fig,.636,y-.062,f"#{ids[i]:04d}   ·   {length[i]:.1f} m",10.5,fg,'bold')
 label(fig,.636,y-.091,speed[mode[i,1]]+'   /   '+height[mode[i,2]],10.5,muted)
 altitude(fig,[.786,y-.079,.17,.064],i,True)
label(fig,.035,.046,'编号圆点为起点，方块为终点，箭头表示前进方向。',11,muted)
label(fig,.964,.046,'Gazebo 正俯视渲染  /  六条路径分别运行',11,muted,align='right')
save(fig,'CitySim_V5_overview')
for pair in range(3):
 fig=plt.figure(figsize=(16,9.6),facecolor=bg)
 label(fig,.037,.945,'CitySim    /    '+['直线与小角度转弯','大角度转弯与平滑弯道','连续转弯与 S 形运动'][pair],23)
 label(fig,.961,.947,f'V5    /    40 s     +     20 Hz      /     0{pair+1}',12,muted,'bold','right')
 hline(fig,.037,.963,.896)
 for j in range(2):
  i=2*pair+j; x=.037+.475*j
  label(fig,x,.849,'0'+str(i+1),17,colors[i],'bold')
  label(fig,x+.031,.849,titles[i]+'   /   '+speed[mode[i,1]]+' · '+height[mode[i,2]],15)
  label(fig,x+.448,.85,f'#{ids[i]:04d}   /   {length[i]:.1f} m',12,muted,'bold','right')
  overlay(fig,[x,.369,.448,.43],[i],False)
  label(fig,x,.322,'高度 (m)',11,muted)
  label(fig,x+.447,.322,f'{min(d[i,:,3]):.2f} – {max(d[i,:,3]):.2f} m' if np.ptp(d[i,:,3])>0 else '3.00 m',11,colors[i],'bold','right')
  altitude(fig,[x+.017,.135,.422,.151],i)
 label(fig,.037,.048,'俯视图中，编号圆点为起点，浅色点标记 10、20、30 秒，方块为终点。',11,muted)
 label(fig,.962,.048,'水平路程按 XY 位置累加  /  高度曲线横轴为时间 (s)',11,muted,align='right')
 save(fig,f'CitySim_V5_pair{pair+1}')
with open(out/'six_routes.csv','w',newline='') as fp:
 w=csv.writer(fp);w.writerow(['label','train_id','time_s','x_m','y_m','z_m','yaw_rad'])
 for j in range(6):
  for k,(x,y,yaw,z) in enumerate(d[j]):w.writerow([j+1,ids[j],k/20,x,y,z,yaw])

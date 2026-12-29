import numpy as np
from pathlib import Path
from v6 import H,DT,BANK,SITES
T=np.arange(H+1)*DT

def route(site,q,sign,R,ang,ox,oy,v,t0,amp,period,mod=0.,phase=0.,lag=2.):
    if ang==90:
        return building(site,int(q),int(sign),R,ox,oy,v,t0,amp,period,mod,phase,lag)
    # Frenet arc length, inbound tangent along local +x. L/R turns are mirrored.
    a=np.deg2rad(ang)
    s=v*(T-t0)+mod*(np.sin(.52*T+phase)-np.sin(.52*t0+phase))/.52
    z=3.+amp*np.sin(2*np.pi*T/period)
    ca,sa=np.cos(q*np.pi/2),np.sin(q*np.pi/2)
    def trace(u):
        b=np.clip(u/R,0.,a)
        e=np.maximum(0.,u-a*R)
        # The side-street trajectory uses an opposite arc to align with
        # the outbound road. Only the FIRST arc counts as the hazard window.
        rc=2.10
        correction=max(0.,a-np.pi/2) if ang<170 else 0.
        heading=a-np.minimum(e/rc,correction)
        tail=np.maximum(0.,e-rc*correction)
        x=np.minimum(0.,u)+R*np.sin(b)+rc*(np.sin(a)-np.sin(heading))+tail*np.cos(heading)-ox
        y=sign*(-R*np.cos(b)+rc*(np.cos(heading)-np.cos(a))+tail*np.sin(heading)-oy)
        yaw=q*np.pi/2+sign*(b+heading-a)
        return np.column_stack([x*ca-y*sa+SITES[site][0],y*ca+x*sa+SITES[site][1],yaw,z])
    tgt=trace(s)
    ref=trace(s-lag)
    dx,dy=(tgt[:,:2]-ref[:,:2]).T
    ref[:,2]=np.unwrap(np.arctan2(dy,dx))
    win=[np.searchsorted(s,0.),np.searchsorted(s,a*R,side="right")-1]
    return tgt,ref,win

def actions(ref):
    dx,dy,da,dz=np.diff(ref,axis=0).T
    a=ref[:-1,2]+da/2
    scale=DT*np.sinc(da/(2*np.pi))
    f=(np.cos(a)*dx+np.sin(a)*dy)/scale
    l=(np.cos(a)*dy-np.sin(a)*dx)/scale
    return np.column_stack([f/.75-1,l,da/(DT*1.5),dz/(DT*.8)])

def write(split,items):
    BANK.mkdir(exist_ok=True)
    np.savez_compressed(BANK/(split+".npz"),**{k:[i[k] for i in items] for k in items[0]})


def building(site,q,sign,R,entry,exit,speed,t0,off,period,mod,phase,gap):
    width=2.08
    tau=1.95
    zoff=.05
    # Circular fillet at the convex corner of the quadrant x<=0, y>=0.
    a=R*np.pi/2
    s=speed*(T-t0)+mod*(np.sin(.50*T+phase)-np.sin(.50*t0+phase))/.50
    delta=T-t0-a/(speed*2)+zoff
    z=3.-.98*np.minimum(1,T/5)*np.cos(2*np.pi*(delta-2.2*np.tanh(delta/3.1))/period)
    def line(u):
        q=np.clip(u/R,0,np.pi/2)
        def ease(x):
            b=np.clip(x,0,1)
            return b*b*(3-2*b)
        x=np.minimum(u,0)+R*np.sin(q)+(width-R)*ease((u-a)/exit)
        y=np.maximum(u-a,0)-R*np.cos(q)-(width-R)*ease(-u/entry)
        return x,y
    x,y=line(s)
    u=s-gap
    xp,yp=line(u)
    d=off*np.exp(-((u-a/2)/tau)**2)
    xp+=d
    yp-=d
    f=np.array([(1,0),(0,1),(-1,0),(0,-1)][q])
    l=sign*np.array([-f[1],f[0]])
    corner=np.asarray(SITES[site])+3.75*(l-f)
    def orient(i,j):
        return (corner+np.outer(i,f)+np.outer(j,l)).T
    x,y=orient(x,y)
    xp,yp=orient(xp,yp)
    t=np.c_[x,y,np.unwrap(np.arctan2(np.gradient(y),np.gradient(x))),z]
    p=np.c_[xp,yp,np.unwrap(np.arctan2(y-yp,x-xp)),z]
    return t,p,[int(np.searchsorted(s,-entry)),int(np.searchsorted(s,a+exit)-1)]

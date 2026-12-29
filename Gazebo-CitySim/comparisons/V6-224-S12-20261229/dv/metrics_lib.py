import numpy as np
def paper_scores(x,y,z,dr=2.,half_angle=45.):
    x,y,z=[np.asarray(u,float) for u in (x,y,z)]
    rho=np.sqrt(x*x+y*y+z*z)
    el=np.degrees(np.arctan2(z,np.hypot(x,y)))
    az=np.degrees(np.arctan2(y,x))
    de=abs(rho-dr)
    valid=(abs(el)<half_angle)&(abs(az)<half_angle)&(de<.5)
    result=np.column_stack([1-abs(el)/half_angle,1-abs(az)/half_angle,1-2*de])*valid[:,None]
    return np.column_stack([result,result.mean(axis=1)])

import os, csv,json,math,statistics as st,sys
from pathlib import Path as P
from collections import Counter
D=P('results')
def ang(a):
 return np.degrees(np.arctan2(a[:,10],a[:,9])),np.degrees(np.arctan2(a[:,11],np.hypot(a[:,9],a[:,10])))
def scores(a,dr=2):
 return paper_scores(*a[:,9:12].T,dr=dr)
def rms(x):return float(np.sqrt(np.mean(x*x)))
def getpower(w):
 x=w-w.mean(axis=0)
 freq=np.fft.rfftfreq(len(x),.05)
 amp=abs(np.fft.rfft(x,axis=0))**2
 if len(x)%2==0:amp[-1]*=.5
 return freq,amp
def jitter(a):
 w=a[:,16:19]
 rot=np.degrees(np.linalg.norm(w,axis=1)*.05)
 stepchange=np.linalg.norm(np.diff(w,axis=0),axis=1)
 freq,poww=getpower(w)
 rate=poww[freq>=5].sum()/poww.sum()
 axes=poww[freq>=5].sum(axis=0)/poww.sum(axis=0)
 angle=np.degrees(2*np.arccos(np.minimum(1,abs(np.sum(a[1:,12:16]*a[:-1,12:16],axis=1)))))
 gap=np.linalg.norm(a[:,9:12],axis=1)
 az,el=ang(a)
 out=dict(rot_deg_avg=rot.mean(),rot_deg_max=rot.max(),rot_deg_p95=np.percentile(rot,95),domega_rms=rms(stepchange),frac_5hz=rate,
  az_mae_deg=abs(az).mean(),el_mae_deg=abs(el).mean(),rho_mae_m=abs(gap-2).mean(),rho_lo=np.mean(gap<=1.5),rho_hi=np.mean(gap>=2.5),
  dt_errors=np.sum(np.diff(a[:,1])!=50000000),rotation_recon_err=np.max(abs(angle-rot[1:])),thrust_delta_rms=rms(np.diff(a[:,19])))
 for i,key in enumerate(['x','y','z']):
  out['rate_'+key+'_rms']=rms(w[:,i])
  out['domega_'+key+'_rms']=rms(np.diff(w[:,i]))
  out['rate_'+key+'_flip']=np.mean(w[1:,i]*w[:-1,i]<0)
  out['rate_'+key+'_5hz']=axes[i]
  out['rate_'+key+'_peak']=freq[poww[:,i].argmax()]
 return {k:float(v) for k,v in out.items()}
def readcsv(filename):
 return list(csv.DictReader(x for x in open(filename) if not x.startswith('#')))
def savecsv(path,rows):
 with open(D/path,'w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]))
  w.writeheader();w.writerows(rows)
def js(out):
 return json.dumps(out,default=lambda x:x.item(),ensure_ascii=False,indent=2)

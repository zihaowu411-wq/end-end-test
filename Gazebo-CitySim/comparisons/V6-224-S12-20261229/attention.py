from features import *
import torch.nn.functional as F
def roi(q,im,dep,without,n,box):
 # target mask uses depth in the projected X3 bounding cylinder
 v,u=np.mgrid[:224,:224]+.5
 c=np.cos(q[3]);s=np.sin(q[3]);d=q[4:7]-q[:3]
 f=d[0]*c+d[1]*s-.27;l=-d[0]*s+d[1]*c
 finite=np.isfinite(dep)
 z=np.where(finite,dep,80.)
 ty=z*(112-u)/112;tz=z*(112-v)/112
 mask=finite&((z-f)**2+(ty-l)**2<.39**2)&(abs(tz-d[2])<.14)
 cen,half=box
 px=q[0]+(z+.27)*c-ty*s;py=q[1]+(z+.27)*s+ty*c
 obj=(abs(px-cen[0])<=half[0]+.16)&(abs(py-cen[1])<=half[1]+.16)
 change=np.max(abs(im.astype(float)-without),0)>9
 obj=obj&change&finite&~mask
 # Choose equal 16x16 patches for actor sensitivity. The control cannot overlap an object of interest.
 def counts(x):
  m=x.astype(int).cumsum(0).cumsum(1);m=np.pad(m,((1,0),(1,0)))
  return m[16:,16:]-m[16:,:-16]-m[:-16,16:]+m[:-16,:-16]
 cm,co=counts(mask),counts(obj)
 mx=cm-co*2;ox=co-cm*2
 patches=[]
 for vals in [mx,ox]:
  i,j=np.unravel_index(vals.argmax(),vals.shape);a=np.zeros_like(mask);a[i:i+16,j:j+16]=1;patches.append(a)
 trial=np.argwhere((counts(obj|mask|change)==0)&(counts(np.logical_or(*patches))==0)&(counts(finite)>=192))
 if not len(trial):trial=np.argwhere(counts(obj|mask)==0)
 bg=np.zeros_like(mask)
 if len(trial):
  i,j=trial[np.argmin(((trial-np.array([104,104]))**2).sum(1))];bg[i:i+16,j:j+16]=1
 patches.append(bg)
 ok=mask.sum()>=15 and obj.sum()>=15 and len(trial)>0 and mx.max()>=12 and ox.max()>=12
 return np.array(patches),np.array([mask,obj,bg]),ok
def pphistory(model,t,i):
 raw=np.memmap(f'rgb/val-{i}.dat',mode='c',dtype=np.uint8,shape=(len(t),3,224,224))
 x=torch.from_numpy(raw).cuda()
 with torch.no_grad():
  f=torch.cat([model.features_extractor(xx.float()/255.) for xx in x.split(96)])
  state=None;beg=0;states=[]
  for lead in [40,30,20,10]:
   end=len(t)-lead-2
   _,state=model.lstm_actor(f[beg:end,None],state)
   states.insert(0,state);beg=end
  h,c=[torch.cat(k,1) for k in zip(*states)]
 return h,c
def pred(model,k,x,state=None,grad=False):
 # x=(N,3 frames,C,H,W). Each intervention changes exactly these 3 frames.
 if k=='ppo':
  layer=model.features_extractor.network
  a=layer[:6](x.flatten(0,1).float()/255.)
  if grad:a.requires_grad_(True)
  feat=layer[6:](a).view(len(x),3,-1)
  with torch.backends.cudnn.flags(enabled=False):
   h,_=model.lstm_actor(feat.transpose(0,1).contiguous(),tuple(s.repeat_interleave(len(x)//4,dim=1) for s in state))
  act=ppact(model,h[-1])
 else:
  neck=model.features_extractor;enc=neck.encoder
  w=(pack(x.flatten(0,1)).float()/255.-neck.mean)/neck.std
  w=enc.maxpool(enc.relu(enc.bn1(enc.conv1(w))))
  a=enc.layer4(enc.layer3(enc.layer2(enc.layer1(w))))
  if grad:a.requires_grad_(True)
  vv=enc.avgpool(a).view(len(x),-1)
  act=torch.tanh(model.mu(model.latent_pi(vv)))
 if not grad:return act.detach().cpu().numpy()
 maps=[]
 for j in range(4):
  g=torch.autograd.grad(act[:,j].sum(),a,retain_graph=j<3)[0]
  z=torch.relu((a.detach()*g.mean((2,3),keepdim=True)).sum(1)).view(len(x),3,*a.shape[2:])[:,-1]
  maps.append(z/(z.mean((1,2),keepdim=True)+1e-10))
 heat=F.interpolate(torch.stack(maps,1).mean(1,keepdim=True),size=224,mode='bilinear',align_corners=False)
 # D-VAT encodes BGR bytes reshaped into three contiguous planes. Project saliency back through this permutation.
 if k!='ppo':
  heat=heat.expand(-1,3,-1,-1).reshape(len(x),224,224,3).mean(-1)[:,None]
 heat=heat/(heat.mean((2,3),keepdim=True)+1e-10)
 return act.detach().cpu().numpy(),heat[:,0].cpu().numpy()
def do(file,models):
 i=int(file.stem)
 with np.load(f'results/ppo-C-val/{i}.npz') as f:
  t=f['trace'];z=json.loads(str(f['summary']))
 with np.load('v6/routes/val.npz') as d:
  n,cen,half,corner=focus_box(z['site'],d['params'][i])
 with np.load(file) as f:
  x=f['images'];offsets=f['shifts'];hits=f['flags'];margin=float(f['margin']);poseerr=f['errors'].max()
 assert not hits.any()
 with np.load(f'depth/{i}.npz') as f:dep=f['depth'];org=f['rgb']
 masked=[];masks=[];usable=[];areas=[]
 for j,h in enumerate([10,20,30,40]):
  patches,areas0,ok=roi(t[-h],x[j,0,2],dep[j],x[j,1,2],n,(cen,half))
  blocks=np.repeat(x[j,:1],3,axis=0)
  fill=np.rint(x[j,0].mean((0,2,3))).astype(np.uint8)
  blocks=np.where(patches[:,None,None],fill[None,None,:,None,None],blocks)
  masked.append(blocks);masks.append(patches);usable.append(ok);areas.append(areas0)
 y=np.concatenate([x,np.array(masked)],1)
 raw=torch.from_numpy(y).cuda()
 h=pphistory(models['ppo'],t,i)
 o={'margin':margin,'poseerr':poseerr,'usable':usable,'masks':masks,'areas':areas,'kind':z['kind'],'focus_hit':z['focus_hit'],'shift':offsets,'depdiff':abs(x[:,0,-1].astype(float)-org).mean((1,2,3))}
 for key,m in models.items():
  acts=pred(m,key,raw.flatten(0,1),h).reshape(4,-1,4)
  a,heat=pred(m,key,raw[:,0].contiguous(),h,True)
  assert abs(a-acts[:,0]).max()<.005
  if key!='ppo':
   a0=infer(m,pack(raw[0,0]).cpu().numpy())/MAX_RATE
   assert abs(a0-acts[0,0]).max()<.005
  o[key+'_act']=acts;o[key+'_heat']=heat.astype('float16')
  o[key+'_sal']=(heat[:,None]*np.asarray(areas)).sum((2,3))/np.maximum(np.asarray(areas).sum((2,3)),1)
 return o
if __name__=='__main__':
 torch.backends.cudnn.allow_tf32=False
 models,_=make()
 out=P('attention');out.mkdir(exist_ok=True)
 while True:
  for f in sorted(P('counterfactual').glob('*.npz')):
   path=out/f.name
   if path.exists() or not (P('depth')/f.name).exists():continue
   d=do(f,models)
   with path.with_suffix('.part').open('wb') as fp:np.savez_compressed(fp,**d)
   path.with_suffix('.part').rename(path)
   print(path,sum(d['usable']),round(d['depdiff'].mean(),3))
   time.sleep(.25)
  if len(list(out.glob('*.npz')))==100:break
  time.sleep(6)

from cf import *
from design import route
from geometry import gaps
from monitor import read
vecs=['C','A','B','left','right','near','far','texture','repeat']
def faroff(par,cen,half,corner,t):
 a,b,w=route(int(par[0]),*par[1:])
 seq=np.vstack([a[:,[0,1,3,2]],b[:,[0,1,3,2]],t[:,:4]])
 if par[4]==90:
  opts=np.array([np.sign(np.subtract(cen,corner))*1.3])
 else:
  ang=np.arange(16)*np.pi/8
  opts=2.35*np.column_stack((np.cos(ang),np.sin(ang)))
 g=[gaps(seq,np.add(cen,j),half).min() for j in opts]
 return opts[np.argmax(g)],float(max(g))
def render(e,z,t,out):
 i=z['route'];par=e.bank['params'][i];n,cen,half,corner=focus_box(int(par[0]),par)
 assert n==z['focus']
 off,margin=faroff(par,cen,half,corner,t)
 assert margin>.5,(n,margin)
 results=[];errors=[];flags=[];shifts=[]
 for h in [10,20,30,40]:
  q=t[-h];c=np.cos(q[3]);s=np.sin(q[3]);l=np.array([-s,c]);f=np.array([c,s])
  d=np.array(corner)-q[:2]
  g=d/max(np.linalg.norm(d),1e-6)
  zero=[0.,0.,0.]
  def shift(unit,amt):
   for mag in np.arange(amt,.045,-.05):
    sh=unit*mag; center=np.array(cen)+sh
    if gaps(t[-h-2:-h+1,:4],center,half).min()>.02 and gaps(t[-h-2:-h+1,4:8],center,half).min()>.02:return [*sh,0.]
   return zero
  offsets=[zero,[0,0,-60],[*off,0.],shift(l,.5),shift(-l,.5),shift(-g,.35),shift(g,.65),zero,zero]
  shifts.append(offsets)
  stack=[]
  for k,d0 in enumerate(offsets):
   imgs=[]
   for j in range(-h-2,-h+1):
    im,err,hit=e.draw(n,t[j],d0,k==7)
    imgs.append(im);errors.append(err);flags.append(hit)
   stack.append(imgs)
  results.append(stack)
 # Reset original scene before any other route.
 assert max(errors)<.03,(i,max(errors))
 with out.with_suffix('.part').open('wb') as f:
  np.savez(f,images=np.array(results),errors=errors,flags=flags,shifts=shifts,conditions=vecs,margin=margin)
 out.with_suffix('.part').rename(out)
 print(i,z['kind'],round(margin,3),max(errors),sum(flags),flush=True)
if __name__=='__main__':
 k=int(sys.argv[1]);size=int(sys.argv[2]);folder=P('counterfactual');folder.mkdir(exist_ok=True)
 e=CF(P('sim/cf'+str(k)).resolve(),'val')
 try:
  order=ids()
  for z,t in sorted(read('ppo-C-val'),key=lambda r:order.index(r[0]['route']))[k::size]:
   path=folder/f"{z['route']}.npz"
   if not path.exists():render(e,z,t,path)
 finally:e.close()


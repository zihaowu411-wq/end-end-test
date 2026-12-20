import io,json,struct,hashlib,subprocess,zipfile
import xml.etree.ElementTree as E
from pathlib import Path
import numpy as np
r=Path('/root/autodl-tmp/ue5-3d-to-3d-v1.2')
root=r/'reports/cityenviron-x3-glb-probe-2'
root.mkdir()
raw=subprocess.check_output(['git','-C',str(r/'repo'),'show','5b6a0cb0f5051a41b47a9a203019937fb44b583b:projects/3d-to-3d/source/gazebo-tracking-92cf323.zip'])
assert hashlib.sha256(raw).hexdigest()=='3119884796a9b69784a7784e86e57892c08274f779205d5b9e05c0d5639ed710'
z=zipfile.ZipFile(io.BytesIO(raw))
pfx=next(n for n in z.namelist() if n.endswith('/x3/model.sdf')).rsplit('/',1)[0]+'/'
sdf=E.fromstring(z.read(pfx+'model.sdf'))
xyz=[]
for link in sdf.findall('.//link'):
    lpose=np.array(list(map(float,link.findtext('pose').split())))
    for vis in link.findall('visual'):
        path=vis.findtext('geometry/mesh/uri').replace('model://x3/','')
        scale=np.array(list(map(float,vis.findtext('geometry/mesh/scale').split())))
        vpose=np.array(list(map(float,vis.findtext('pose').split())))
        assert not np.any(lpose[3:]) and not np.any(vpose[3:])
        dae=E.fromstring(z.read(pfx+path))
        ns={'d':dae.tag.split('}')[0][1:]}
        axes=dae.findtext('d:asset/d:up_axis',namespaces=ns)
        assert axes in ('Z_UP','Y_UP'), axes
        u=dae.find('d:asset/d:unit',ns)
        unit=float(u.attrib['meter']) if u is not None else 1.0
        nodes=dae.findall('.//d:visual_scene/d:node',ns)
        assert len(nodes)==1
        node=nodes[0]
        matrix=node.findtext('d:matrix',namespaces=ns)
        trs=[x for x in node if x.tag.split('}')[-1] in ('rotate','translate','scale')]
        assert not trs, [x.text for x in trs]
        transform=np.array(list(map(float,matrix.split()))).reshape(4,4) if matrix else np.eye(4)
        assert np.linalg.det(transform[:3,:3])>0
        mesh=dae.find('.//d:mesh',ns)
        sid=mesh.find('d:vertices/d:input',ns).attrib['source'][1:]
        arr=mesh.find(f"d:source[@id='{sid}']/d:float_array",ns)
        verts=np.array(list(map(float,arr.text.split()))).reshape(-1,3)
        verts=(verts@transform[:3,:3].T+transform[:3,3])*unit
        if axes=='Y_UP':
            verts=verts[:,[0,2,1]].copy(); verts[:,1]*=-1
        verts=verts*scale+lpose[:3]+vpose[:3]
        for kind in ('triangles','polylist'):
            for faces in mesh.findall('d:'+kind,ns):
                offs={x.attrib['semantic']: int(x.attrib.get('offset','0')) for x in faces.findall('d:input',ns)}
                ind=np.array(list(map(int,faces.findtext('d:p',namespaces=ns).split()))).reshape(-1,max(offs.values())+1)[:,offs['VERTEX']]
                counts=([3]*int(faces.attrib['count'])) if kind=='triangles' else list(map(int,faces.findtext('d:vcount',namespaces=ns).split()))
                assert sum(counts)==len(ind)
                off=0
                for k in counts:
                    f=ind[off:off+k]; off+=k
                    for a in range(1,k-1):
                        xyz.extend(verts[f[[0,a,a+1]]])
v=np.array(xyz,dtype='<f4')
assert len(v)>6000
span=np.ptp(v,axis=0)
assert 0.25 < span[0] < 0.8 and 0.25 < span[1] < 0.8 and 0.06 < span[2] < 0.3,span
g=v[:,[0,2,1]].copy();g[:,2]*=-1
f=g.reshape(-1,3,3)
n=np.cross(f[:,1]-f[:,0],f[:,2]-f[:,0])
a=np.linalg.norm(n,axis=1)
keep=a>1e-10
g=f[keep].reshape(-1,3)
norm=np.repeat(n[keep]/a[keep,None],3,axis=0).astype('<f4')
pos=g.tobytes(); st=norm.tobytes(); both=pos+st
meta={'asset':{'version':'2.0','copyright':'X3 UAV: Open Robotics; Carlos Aguero and Cole Biesemeyer; CC BY 4.0. Geometry converted; material changed to red.'},'scene':0,'scenes':[{'nodes':[0]}],'nodes':[{'mesh':0}],'meshes':[{'primitives':[{'attributes':{'POSITION':0,'NORMAL':1},'material':0}]}],'materials':[{'doubleSided':True,'pbrMetallicRoughness':{'baseColorFactor':[0.8,0.012,0.012,1.0],'metallicFactor':0.0,'roughnessFactor':0.8}}],'buffers':[{'byteLength':len(both)}],'bufferViews':[{'buffer':0,'byteOffset':0,'byteLength':len(pos),'target':34962},{'buffer':0,'byteOffset':len(pos),'byteLength':len(st),'target':34962}],'accessors':[{'bufferView':0,'componentType':5126,'count':len(g),'type':'VEC3','min':g.min(0).tolist(),'max':g.max(0).tolist()},{'bufferView':1,'componentType':5126,'count':len(g),'type':'VEC3'}]}
js=json.dumps(meta,separators=(',',':')).encode();js+=b' '*(-len(js)%4)
glb=struct.pack('<4sII',b'glTF',2,28+len(js)+len(both))+struct.pack('<I4s',len(js),b'JSON')+js+struct.pack('<I4s',len(both),b'BIN\0')+both
(root/'x3-red.glb').write_bytes(glb)
result={'triangles':len(g)//3,'rig_span_m':span.tolist(),'sha256':hashlib.sha256(glb).hexdigest(),'visual_verified':False}
(root/'conversion.json').write_text(json.dumps(result,indent=2))
print(result,flush=True)

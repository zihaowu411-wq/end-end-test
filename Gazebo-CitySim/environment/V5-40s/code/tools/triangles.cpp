#include <gz/common/MeshManager.hh>
#include <gz/common/Mesh.hh>
#include <gz/common/SubMesh.hh>
#include <cstdio>
int main(int argc,char**argv){
if(argc!=2)return 1;
auto m=gz::common::MeshManager::Instance()->Load(argv[1]);
if(!m)return 3;
for(unsigned j=0;j<m->SubMeshCount();++j){
 auto s=m->SubMeshByIndex(j).lock();
 if(!s || s->SubMeshPrimitiveType()!=gz::common::SubMesh::TRIANGLES || s->IndexCount()%3)return 4;
 for(unsigned k=0;k<s->IndexCount();++k){
  auto v=s->Vertex(s->Index(k));double t[]={v.X(),v.Y(),v.Z()};
  if(fwrite(t,sizeof(double),3,stdout)!=3)return 5;
 }
}
return 0;}
#include <gz/common/MeshManager.hh>
#include <gz/common/Mesh.hh>
#include <iostream>
#include <iomanip>
int main(int argc,char**argv){std::cout<<std::setprecision(15);
for(int i=1;i<argc;i++){
auto m=gz::common::MeshManager::Instance()->Load(argv[i]);
if(!m)return 3;
auto v=m->Min(),w=m->Max();
std::cout<<"BOX "<<v.X()<<" "<<v.Y()<<" "<<v.Z()<<" "<<w.X()<<" "<<w.Y()<<" "<<w.Z()<<std::endl;
}
return 0;}
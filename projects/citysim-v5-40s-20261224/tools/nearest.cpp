#include <cmath>
#include <algorithm>
extern "C" void nearest(const double* p,int n,int frames,const double* b,int nb,double* out){
for(int i=0;i<n;i++){
 const double* r=p+i*frames*3;
 double best=1e30;
 int t=-1,j=-1;
 double lo[3]={1000,1000,1000}, hi[3]={-1000,-1000,-1000};
 for(int k=0;k<frames;k++) for(int c=0;c<3;c++){lo[c]=std::min(lo[c],r[3*k+c]);hi[c]=std::max(hi[c],r[3*k+c]);}
 for(int h=0;h<nb;h++){
  auto s=b+6*h;
  double lower=0;
  for(int c=0;c<3;c++){
   double v=std::max(0.,std::max(s[c]-hi[c],lo[c]-s[3+c]));lower+=v*v;
  }
  if(lower>best)continue;
  for(int k=0;k<frames;k++){
   double d=0.;
   for(int c=0;c<3;c++){double x=r[3*k+c];double y=std::max(0.,std::max(s[c]-x,x-s[c+3]));d+=y*y;}
   if(d<best){best=d;t=k;j=h;}
  }
 }
 out[3*i]=sqrt(best);out[3*i+1]=t;out[3*i+2]=j;
}
}
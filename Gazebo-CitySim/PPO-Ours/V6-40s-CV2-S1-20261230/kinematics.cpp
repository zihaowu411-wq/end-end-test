// Roll constant normalized commands for 10/20 ticks. CitySim: yaw-only X3.
// Contact proxy at control ticks, using the collision primitives, not pixels.
#include <algorithm>
#include <cmath>
using std::abs;
struct Box { double x,y,z,w,d,h; };
struct Body { double x,y,z,c,s; };
constexpr double rx[]={.13,-.13,.13,-.13}, ry[]={-.22,.2,.22,-.2};
static inline bool boxhit(double x,double y,double c,double s,double u,double v){
    return abs(x)<=u+.235*(abs(c)+abs(s)) && abs(y)<=v+.235*(abs(c)+abs(s))
        && abs(c*x+s*y)<=.235+u*abs(c)+v*abs(s)
        && abs(c*y-s*x)<=.235+u*abs(s)+v*abs(c);
}
static inline bool disk(double x,double y,double u,double v){
    double a=std::max(0.,abs(x)-u),b=std::max(0.,abs(y)-v);
    return a*a+b*b<=.01;
}
static inline bool bodyStatic(const Body &p,const Box &b){
    double x=p.x-b.x,y=p.y-b.y;
    if(abs(x)>b.w+.36 || abs(y)>b.d+.36 || abs(p.z-b.z)>b.h+.055)return false;
    if(boxhit(x,y,p.c,p.s,b.w,b.d))return true;
    if(abs(p.z+.023-b.z)<=b.h+.0025)
        for(int i=0;i<4;i++)
            if(disk(x+p.c*rx[i]-p.s*ry[i],y+p.s*rx[i]+p.c*ry[i],b.w,b.d))return true;
    return false;
}
static inline bool rotorbody(const Body &p,const Body &q){
    if(abs(p.z+.023-q.z)>.0575)return false;
    for(int i=0;i<4;i++){
        double x=p.x-q.x+p.c*rx[i]-p.s*ry[i],y=p.y-q.y+p.s*rx[i]+p.c*ry[i];
        if(disk(x*q.c+y*q.s,y*q.c-x*q.s,.235,.235))return true;
        if(abs(p.z-q.z)<=.005)for(int j=0;j<4;j++){
            double a=x-q.c*rx[j]+q.s*ry[j],b=y-q.s*rx[j]-q.c*ry[j];
            if(a*a+b*b<=.04)return true;
        }
    }
    return false;
}
static inline bool targethit(const Body&p,const Body&q){
    double x=p.x-q.x,y=p.y-q.y;
    if(abs(p.z-q.z)>.11 || x*x+y*y>.55)return false;
    return boxhit(q.c*x+q.s*y,q.c*y-q.s*x,q.c*p.c+q.s*p.s,q.c*p.s-q.s*p.c,.235,.235)
        ||rotorbody(p,q)||rotorbody(q,p);
}
static inline bool occluded(const Body&p,const Body&q,const Box&b){
    double a[]={p.x+.27*p.c,p.y+.27*p.s,p.z}, t[]={q.x,q.y,q.z},
        m[]={b.x,b.y,b.z},h[]={b.w,b.d,b.h};
    double lo=0,hi=1;
    for(int j=0;j<3;j++){
        double d=t[j]-a[j], o=a[j]-m[j];
        if(abs(d)<1e-12){ if(abs(o)>h[j])return false; continue;}
        double u=(-h[j]-o)/d,v=(h[j]-o)/d;
        lo=std::max(lo,std::min(u,v));hi=std::min(hi,std::max(u,v));
        if(lo>hi)return false;
    }
    return true;
}
extern "C" void labels(int n,int nb,const double *boxes,const double *states,const float *act,float *out){
    for(int b=0;b<n;b++){
        const double *st=states+b*85;
        Box local[256]; int m=0;
        for(int i=0;i<nb;i++){
            const double *v=boxes+i*6;
            if(abs(v[0]-st[0])<=v[3]+5 && abs(v[1]-st[1])<=v[4]+5)
                local[m++]={v[0],v[1],v[2],v[3],v[4],v[5]};
        }
        int avail=int(st[4]);
        for(int i=0;i<9;i++){
            auto a=act+4*(9*b+i); auto y=out+4*(9*b+i);
            double u=.75*(a[0]+1),v=a[1],w=1.5*a[2],r=.8*a[3];
            int accepted=0;bool hit=false,stopped=false;
            for(int k=1;k<=avail;k++){
                if(!stopped){
                    double dt=.05*k,h=w*dt/2,sc=dt*(abs(h)>1e-11?std::sin(h)/h:1);
                    double yaw=st[2]+2*h,c=std::cos(st[2]+h),s=std::sin(st[2]+h);
                    Body p={st[0]+sc*(u*c-v*s),st[1]+sc*(u*s+v*c),st[3]+dt*r,std::cos(yaw),std::sin(yaw)};
                    const double *f=st+5+(k-1)*4;
                    Body q={f[0],f[1],f[3],std::cos(f[2]),std::sin(f[2])};
                    hit=targethit(p,q);
                    for(int j=0;j<m&&!hit;j++)hit=bodyStatic(p,local[j]);
                    stopped=hit||abs(p.x)>49.5||abs(p.y)>49.5||p.z<1.3||p.z>4.7;
                    double x=q.x-p.x,dy=q.y-p.y,z=q.z-p.z,dd=x*x+dy*dy+z*z,dep=x*p.c+dy*p.s-.27;
                    bool good=!stopped && dd>=2.25&&dd<=6.25 && dep>0 &&
                        abs(dy*p.c-x*p.s)<=dep && abs(z)<=dep;
                    for(int j=0;j<m&&good;j++)good=!occluded(p,q,local[j]);
                    accepted+=good;
                }
                if(k==10||k==20){int j=k/10-1;y[j]=hit;y[j+2]=float(accepted)/k;}
            }
        }
    }
}

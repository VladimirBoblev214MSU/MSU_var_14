#pragma once
// Variant 14. Same analytic geometry and correction equation on CPU and GPU.
#ifndef __CUDACC_RTC__
#include <cmath>
#endif
#ifdef __CUDACC__
#define V14_FN __host__ __device__ inline
#else
#define V14_FN inline
#endif

namespace v14geo {
// In a quadrant of a disk of radius 3, either coordinate is a function
// of the other. The factored form also works close to a tangent.
V14_FN double edge(double t) {
    return sqrt(fmax(0.0,(3.0-t)*(3.0+t)));
}

// Area between an arc and its chord. The series avoids cancellation
// in angle - sin(angle) when the two intersections are close.
V14_FN double segment(double dx,double dy) {
    const double a=2.0*asin(sqrt(dx*dx+dy*dy)/6.0);
    if(a<0.1){
        const double z=a*a;
        return 4.5*a*z*(1.0/6.0-z*(1.0/120.0-z*(1.0/5040.0-z*(1.0/362880.0-z/39916800.0))));
    }
    return 4.5*(a-sin(a));
}

// Rectangle [l,r] x [b,t] in the first quadrant of the centred disk.
// The part left of edge(t) has full height. The rest is a trapezoid
// under the chord plus the circular segment above it.
V14_FN double quadrant(double l,double r,double b,double t) {
    if(r<=l || t<=b || l*l+b*b>=9.0) return 0.0;
    if(r*r+t*t<=9.0) return (r-l)*(t-b);
    const double xl=edge(t), xr=edge(b);
    const double a=fmax(l,xl), c=fmin(r,xr);
    const double strip=fmax(0.0,fmin(r,xl)-l)*(t-b);
    if(c<=a) return strip;
    const double ya=(a==xl && t<=3.0) ? t : edge(a);
    const double yc=(c==xr) ? b : edge(c);
    return strip+0.5*(c-a)*((ya-b)+(yc-b))+segment(c-a,ya-yc);
}

// Fold both axes about the disk centre. A straddling rectangle contributes
// one piece on each side of the corresponding axis.
V14_FN double band(double x0,double x1,double bottom,double top) {
    if(top<=bottom) return 0.0;
    const double z0=bottom-2.0,z1=top-2.0;
    const double l=fmax(0.0,x0);
    double s=0.0;
    if(z1>0.0) {
        const double b=fmax(0.0,z0);
        s+=quadrant(l,x1,b,z1);
        if(x0<0.0) s+=quadrant(0.0,-x0,b,z1);
    }
    if(z0<0.0) {
        const double b=fmax(0.0,-z1);
        s+=quadrant(l,x1,b,-z0);
        if(x0<0.0) s+=quadrant(0.0,-x0,b,-z0);
    }
    return s;
}
} // namespace v14geo

V14_FN double fraction(double x,double y,double hx,double hy) {
    // At y>=0 the nearer centre is (0,2). Reflect the lower half across
    // y=0 first. Thus overlapping disks are never counted twice.
    const double x0=fabs(x)-0.5*hx,x1=fabs(x)+0.5*hx;
    const double y0=fabs(y)-0.5*hy,y1=fabs(y)+0.5*hy;
    const double xmin=fmax(0.0,x0),lo=fmax(0.0,y0)-2.0,hi=y1-2.0;
    const double zmin=fmax(0.0,fmax(lo,-hi)),zmax=fmax(fabs(lo),fabs(hi));
    if(x1*x1+zmax*zmax<=9.0) return 1.0;
    if(xmin*xmin+zmin*zmin>=9.0) return 0.0;
    double area=v14geo::band(x0,x1,fmax(0.0,y0),y1);
    if(y0<0.0) area+=v14geo::band(x0,x1,0.0,-y0);
    return fmax(0.0,fmin(1.0,area/(hx*hy)));
}

// -Delta_h sin(x+y) = lambda_h sin(x+y), including boundary neighbours.
V14_FN double discrete_lambda(double hx,double hy) {
    const double a=2.0*sin(0.5*hx)/hx, b=2.0*sin(0.5*hy)/hy;
    return a*a+b*b;
}
V14_FN double extension14(int i,int j,double hx,double hy) {
    return sin((-4.0+i*hx)+(-6.0+j*hy));
}
V14_FN void coefficients(int i,int j,double hx,double hy,double lambda_h,
                         double penalty,double& q,double& rhs) {
    const double theta=fraction(-4.0+i*hx,-6.0+j*hy,hx,hy);
    q=(1.0-theta)*penalty;
    // v = w+s, w|boundary = 0. No extra boundary terms in this equation.
    rhs=theta-lambda_h*extension14(i,j,hx,hy);
}

V14_FN double stencil(const double *v,int k,int stride,double ax,double ay,double q) {
    double dx=(v[k+stride]-2.0*v[k]+v[k-stride])*ax;
    double dy=(v[k+1]-2.0*v[k]+v[k-1])*ay;
    return -dx-dy+q*v[k];
}
#undef V14_FN

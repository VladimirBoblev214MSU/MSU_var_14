#pragma once
#include "equation.hpp"

struct DeviceGrid {
    int m,n,nx,ny,i0,j0,pitch;
    double hx,hy,ax,ay,base,penalty,lambda_h;
};
struct Fields {
    double *q,*rhs,*w,*r,*z,*p,*ap;
};
struct Pair { double a,b; };

// Each warp writes one pair to global memory. All 32 lanes participate,
// including out-of-range lanes, whose partial values are zero.
__device__ inline void write_warp(Pair value,Pair *out) {
    for(int offset=16;offset>0;offset/=2) {
#if __CUDACC_VER_MAJOR__ >= 9
        value.a+=__shfl_down_sync(0xffffffffu,value.a,offset);
        value.b+=__shfl_down_sync(0xffffffffu,value.b,offset);
#else
        value.a+=__shfl_down(value.a,offset);
        value.b+=__shfl_down(value.b,offset);
#endif
    }
    const int tid=blockIdx.x*blockDim.x+threadIdx.x;
    if((tid&31)==0) out[tid/32]=value;
}
__global__ void sum_pairs(const Pair *in, int length, Pair *out) {
    const int tid=blockIdx.x*blockDim.x+threadIdx.x;
    Pair s={0,0};
    if(tid<length) s=in[tid];
    write_warp(s,out);
}

__global__ void build_grid(DeviceGrid g,Fields f) {
    for(int t=blockIdx.x*blockDim.x+threadIdx.x;t<g.nx*g.ny;t+=blockDim.x*gridDim.x){
        int i=t/g.ny, j=t-i*g.ny;
        int k=(i+1)*g.pitch+j+1;
        coefficients(i+g.i0,j+g.j0,g.hx,g.hy,g.lambda_h,g.penalty,f.q[k],f.rhs[k]);
    }
}

enum Operation { INITIAL_DOT, APPLY_DOT, UPDATE_DOT, TRUE_RESIDUAL };
template<int op>
__global__ void compute(DeviceGrid g,Fields f,double alpha,Pair *out) {
    Pair s={0,0};
    for(int t=blockIdx.x*blockDim.x+threadIdx.x;t<g.nx*g.ny;t+=blockDim.x*gridDim.x) {
        const int i=t/g.ny;
        const int k=t+2*i+g.pitch+1;
        if(op==INITIAL_DOT){
            f.r[k]=f.rhs[k];
            f.z[k]=f.r[k]/(g.base+f.q[k]);
            f.p[k]=f.z[k];
            s.a+=f.r[k]*f.z[k];
        } else if(op==APPLY_DOT) {
            double ap=stencil(f.p,k,g.pitch,g.ax,g.ay,f.q[k]);
            f.ap[k]=ap;
            s.a+=ap*f.p[k];
        } else if(op==UPDATE_DOT) {
            double change=alpha*f.p[k];
            f.w[k]+=change;
            double rk=f.r[k]-alpha*f.ap[k];
            f.r[k]=rk;
            double zk=rk/(g.base+f.q[k]);
            f.z[k]=zk;
            s.a+=change*change;
            s.b+=rk*zk;
        } else {
            double rr=f.rhs[k]-stencil(f.w,k,g.pitch,g.ax,g.ay,f.q[k]);
            s.a+=rr*rr;
            s.b+=f.rhs[k]*f.rhs[k];
        }
    }
    write_warp(s,out);
}

__global__ void update_p(DeviceGrid g,Fields f,double beta) {
    for(int t=blockIdx.x*blockDim.x+threadIdx.x;t<g.nx*g.ny;t+=blockDim.x*gridDim.x) {
        int k=t+2*(t/g.ny)+g.pitch+1;
        f.p[k]=f.z[k]+beta*f.p[k];
    }
}

template<bool unpack>
__global__ void boundary(DeviceGrid g,double *v,double *edge) {
    int t=blockIdx.x*blockDim.x+threadIdx.x;
    if(t>=2*(g.nx+g.ny)) return;
    int i,j;
    if(t<2*g.ny){
        i=t<g.ny ? (unpack?0:1) : (unpack?g.nx+1:g.nx);
        j=t%g.ny+1;
    } else {
        int h=t-2*g.ny;
        i=h%g.nx+1;
        j=h<g.nx ? (unpack?0:1) : (unpack?g.ny+1:g.ny);
    }
    if(unpack) v[i*g.pitch+j]=edge[t];
    else edge[t]=v[i*g.pitch+j];
}

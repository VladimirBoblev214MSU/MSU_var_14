#pragma once
// Shared-memory PCG cycle. All threads enter one team and visit work-sharing
// regions in the same order. Only 'single' sections change scalar state.
#if defined(_OPENMP) && !defined(USE_MPI)
#include "equation.hpp"
#include <algorithm>
#include <chrono>
#include <limits>
#include <stdexcept>
#include <omp.h>

struct OmpFields {
    int ni,nj,stride;
    double ax,ay,diagonal,area;
    const double *q,*rhs;
    double *w,*r,*z,*p,*ap,*backup;
};

struct OmpProgress {
    int it=0;
    double step=0,rho=0,J=0,scale=0;
    double apply=0,update=0,direction=0;
    bool restart=false,zero=false;
};

inline double team_clock(){
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// A supplied backup enables the optional energy guard in the teaching build.
template<bool energy_guard>
inline void omp_cycle(const OmpFields& g,OmpProgress& s,int expected,int limit,double delta,bool fixed){
    double pap=0,diff=0,rz=0,energy=0,mag=0,alpha=0,beta=0,start=0;
    bool stop=false;
    const char* error=nullptr;
    #pragma omp parallel
    {
        #pragma omp single
        {
            if(omp_get_num_threads()!=expected) error="OpenMP team size mismatch";
            if(s.rho==0) s.zero=true;
            else if(!(s.rho>0) || !std::isfinite(s.rho)) error="Invalid rho";
            stop=error || s.zero || s.it>=limit;
            start=team_clock();
        }
        while(!stop){
            #pragma omp for schedule(static) reduction(+:pap)
            for(int i=1;i<=g.ni;++i){
                double row=0;
                for(int j=1;j<=g.nj;++j){
                    int k=i*g.stride+j;
                    g.ap[k]=stencil(g.p,k,g.stride,g.ax,g.ay,g.q[k]);
                    row+=g.p[k]*g.ap[k];
                }
                pap+=row;
            }
            #pragma omp single
            {
                const double den=g.area*pap;
                if(!(den>0) || !std::isfinite(den)) error="Invalid (Ap,p)";
                else alpha=s.rho/den;
                if(!std::isfinite(alpha)) error="Invalid alpha";
                stop=error!=nullptr;
                diff=rz=energy=mag=0;
                const double t=team_clock(); s.apply+=t-start; start=t;
            }
            if(stop) break;
            #pragma omp for schedule(static) reduction(+:diff,rz,energy,mag)
            for(int i=1;i<=g.ni;++i){
                double d2=0,row=0,ej=0,sj=0;
                for(int j=1;j<=g.nj;++j){
                    const int k=i*g.stride+j;
                    const double d=alpha*g.p[k];
                    if(energy_guard) g.backup[k]=g.w[k];
                    g.w[k]+=d;
                    g.r[k]-=alpha*g.ap[k];
                    g.z[k]=g.r[k]/(g.diagonal+g.q[k]);
                    d2+=d*d;
                    row+=g.r[k]*g.z[k];
                    if(energy_guard){
                        const double term=(g.rhs[k]+g.r[k])*g.w[k];
                        ej+=term; sj+=std::abs(term);
                    }
                }
                diff+=d2; rz+=row; energy+=ej; mag+=sj;
            }
            #pragma omp single
            {
                ++s.it;
                const double step=std::sqrt(g.area*diff),next=g.area*rz;
                if(!std::isfinite(step) || !std::isfinite(next) || next<0) error="Invalid update";
                if(energy_guard){
                    const double J=-0.5*g.area*energy,scale=0.5*g.area*mag;
                    const double tol=32*std::numeric_limits<double>::epsilon()*
                        (g.ni+g.nj+4)*std::max(1.0,scale+s.scale);
                    if(!std::isfinite(J) || !std::isfinite(scale)) error="Invalid energy";
                    if(J>s.J+tol) s.restart=true;
                    else { s.J=J; s.scale=scale; }
                }
                if(!s.restart) s.step=step;
                s.zero=next==0;
                stop=error || s.restart || s.zero || s.it==limit || (!fixed && step<delta);
                if(!stop){
                    beta=next/s.rho;
                    if(!std::isfinite(beta)){error="Invalid beta"; stop=true;}
                    s.rho=next;
                }
                pap=0;
                const double t=team_clock(); s.update+=t-start; start=t;
            }
            if(stop) break;
            #pragma omp for schedule(static)
            for(int i=1;i<=g.ni;++i){
                for(int j=1;j<=g.nj;++j){
                    const int k=i*g.stride+j;
                    g.p[k]=g.z[k]+beta*g.p[k];
                }
            }
            #pragma omp single
            {
                const double t=team_clock(); s.direction+=t-start; start=t;
            }
        }
    }
    if(error) throw std::runtime_error(error);
    if(fixed && s.it!=limit) throw std::runtime_error("Premature termination");
}
#endif

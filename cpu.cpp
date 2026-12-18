#include "omp_cycle.hpp"
#include "pcg.hpp"
#include "equation.hpp"
#ifdef _OPENMP
#include <omp.h>
#endif

class Cpu {
    const Grid &g;
    World &world;
    Times &times;
    std::vector<double> q, rhs, w, r, z, p, ap, send, recv;
public:
    Cpu(const Grid &grid,World &comm,Times &timers)
        : g(grid),world(comm),times(timers),q(g.capacity()),rhs(g.capacity()),
          w(g.capacity()),r(g.capacity()),z(g.capacity()),p(g.capacity()),ap(g.capacity()),
          send(2*(g.nx+g.ny)),recv(send.size()) {
#ifdef _OPENMP
        omp_set_dynamic(0);
        #pragma omp parallel
        {
            #pragma omp single
            world.threads=omp_get_num_threads();
        }
#endif
    }
    std::size_t bytes() const { return 0; }

    void build() {
#ifdef _OPENMP
        #pragma omp parallel for schedule(static)
#endif
        for(int i=1;i<=g.nx;++i) {
            for(int j=1;j<=g.ny;++j) {
                const int k=g.index(i,j);
                coefficients(g.i0+i-1,g.j0+j-1,g.hx,g.hy,g.lambda_h,g.penalty,q[k],rhs[k]);
            }
        }
    }

    double initial() {
        double dot=0;
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) reduction(+:dot)
#endif
        for(int i=1;i<=g.nx;++i) {
            for(int j=1;j<=g.ny;++j) {
                const int k=g.index(i,j);
                r[k]=rhs[k]; // w is the correction, initially zero.
                z[k]=r[k]/(g.base+q[k]);
                p[k]=z[k];
                dot+=r[k]*z[k];
            }
        }
        return dot;
    }

    void exchange(bool solution) {
        if(world.size==1) return;
        std::vector<double> &v=solution ? w : p;
        const int n=g.ny, m=g.nx;
        double start=now();
        for(int j=1;j<=n;++j) {
            send[j-1]=v[g.index(1,j)];
            send[n+j-1]=v[g.index(m,j)];
        }
        for(int i=1;i<=m;++i) {
            send[2*n+i-1]=v[g.index(i,1)];
            send[2*n+m+i-1]=v[g.index(i,n)];
        }
        times.add(PACK,start);
        world.transfer(g,send.data(),recv.data(),times);
        start=now();
        for(int j=1;j<=n;++j) {
            v[g.index(0,j)]=recv[j-1];
            v[g.index(m+1,j)]=recv[n+j-1];
        }
        for(int i=1;i<=m;++i) {
            v[g.index(i,0)]=recv[2*n+i-1];
            v[g.index(i,n+1)]=recv[2*n+m+i-1];
        }
        times.add(UNPACK,start);
    }

#if defined(_OPENMP) && !defined(USE_MPI)
    void iterate_team(Result& result,const Options& o,int limit,double rho) {
        OmpFields fields={g.nx,g.ny,g.pitch,g.ax,g.ay,g.base,g.area,
                          q.data(),rhs.data(),w.data(),r.data(),z.data(),p.data(),ap.data(),nullptr};
        OmpProgress s;
        s.rho=rho;
        omp_cycle<false>(fields,s,world.threads,limit,o.delta,o.steps!=0);
        result.it=s.it;
        result.step=s.step;
        times.t[APPLY]+=s.apply;
        times.t[UPDATE]+=s.update;
        times.t[DIRECTION]+=s.direction;
    }
#else
    double apply() {
        const double start=now();
        double dot=0;
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) reduction(+:dot)
#endif
        for(int i=1;i<=g.nx;++i) {
            for(int j=1;j<=g.ny;++j) {
                const int k=g.index(i,j);
                ap[k]=stencil(p.data(),k,g.pitch,g.ax,g.ay,q[k]);
                dot+=ap[k]*p[k];
            }
        }
        times.add(APPLY,start);
        return dot;
    }

    void update(double alpha,double *pair) {
        const double start=now();
        double diff=0, dot=0;
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) reduction(+:diff,dot)
#endif
        for(int i=1;i<=g.nx;++i) {
            for(int j=1;j<=g.ny;++j) {
                const int k=g.index(i,j);
                const double change=alpha*p[k];
                w[k]+=change;
                r[k]-=alpha*ap[k];
                z[k]=r[k]/(g.base+q[k]);
                diff+=change*change;
                dot+=r[k]*z[k];
            }
        }
        pair[0]=diff; pair[1]=dot;
        times.add(UPDATE,start);
    }

    void direction(double beta) {
        const double start=now();
#ifdef _OPENMP
        #pragma omp parallel for schedule(static)
#endif
        for(int i=1;i<=g.nx;++i) {
            for(int j=1;j<=g.ny;++j) {
                const int k=g.index(i,j);
                p[k]=z[k]+beta*p[k];
            }
        }
        times.add(DIRECTION,start);
    }

#endif
    void check(double *norms) {
        double rr=0, bb=0;
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) reduction(+:rr,bb)
#endif
        for(int i=1;i<=g.nx;++i) {
            for(int j=1;j<=g.ny;++j) {
                const int k=g.index(i,j);
                const double residual=rhs[k]-stencil(w.data(),k,g.pitch,g.ax,g.ay,q[k]);
                rr+=residual*residual;
                bb+=rhs[k]*rhs[k];
            }
        }
        norms[0]=rr; norms[1]=bb;
    }
    void dump(const std::string &name) { write_field(name,g,world,w.data()); }
};

int main(int argc,char **argv) {
#if defined(USE_MPI) && defined(_OPENMP)
    const char *label="hybrid";
#elif defined(USE_MPI)
    const char *label="mpi";
#elif defined(_OPENMP)
    const char *label="openmp";
#else
    const char *label="serial";
#endif
    return execute<Cpu>(argc,argv,label);
}

#pragma once
#include "grid.hpp"
#include <chrono>
#include <vector>
#include <string>
#include <iostream>
#include <fstream>
#include <iomanip>
#include <stdexcept>
#ifdef USE_MPI
#define OMPI_SKIP_MPICXX 1
#define MPICH_SKIP_MPICXX 1
#include <mpi.h>
#endif

inline double now() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

enum Phase { STARTUP, COEFF, INITIAL, PACK, TO_HOST, HALO, TO_GPU, UNPACK, APPLY,
             UPDATE, DIRECTION, REDUCE, COLLECTIVE, ITERATE, CHECK, SAVE, RELEASE,
             WALL, WORLD_INIT, SETUP, ALLOC_INIT, SYNC, INITIAL_LOCAL, CHECK_LOCAL,
             GPU_COEFF, GPU_INITIAL, GPU_CHECK, PHASES };
struct Times {
    double t[PHASES];
    Times() : t{} {}
    void add(Phase p, double start) { t[p] += now()-start; }
};

struct World {
    int rank, size, cx, cy, threads;
    Shape shape;
#ifdef USE_MPI
    MPI_Comm cart;
    int left,right,down,up;
#endif
    World(int &argc, char **&argv) : rank(0),size(1),cx(0),cy(0),threads(1) {
#ifdef USE_MPI
        int level=0;
        MPI_Init_thread(&argc,&argv,MPI_THREAD_FUNNELED,&level);
        if (level<MPI_THREAD_FUNNELED) MPI_Abort(MPI_COMM_WORLD,1);
        MPI_Comm_size(MPI_COMM_WORLD,&size);
        MPI_Comm_rank(MPI_COMM_WORLD,&rank);
#else
        (void)argc; (void)argv;
#endif
    }
    void setup(int m,int n) {
        shape=choose_grid(m,n,size);
#ifdef USE_MPI
        int dims[2]={shape.px,shape.py},periods[2]={0,0},coords[2];
        MPI_Cart_create(MPI_COMM_WORLD,2,dims,periods,0,&cart);
        MPI_Cart_coords(cart,rank,2,coords);
        cx=coords[0]; cy=coords[1];
        MPI_Cart_shift(cart,0,1,&left,&right);
        MPI_Cart_shift(cart,1,1,&down,&up);
#endif
    }
    void sync() const {
#ifdef USE_MPI
        MPI_Barrier(cart);
#endif
    }
    void sum(double *v,int count,Times &timing) const {
#ifdef USE_MPI
        if(size>1) {
            double start=now();
            MPI_Allreduce(MPI_IN_PLACE,v,count,MPI_DOUBLE,MPI_SUM,cart);
            timing.add(COLLECTIVE,start);
        }
#else
        (void)v; (void)count; (void)timing;
#endif
    }
    // Packed sides in order left, right, bottom, top. Receives at an
    // external edge leave zeros in the ghost layer (zero boundary for w).
    void transfer(const Grid &g,double *send,double *recv,Times &timing) const {
#ifdef USE_MPI
        const double start=now();
        const int n=g.ny, m=g.nx;
        MPI_Sendrecv(send,n,MPI_DOUBLE,left,100,recv+n,n,MPI_DOUBLE,right,100,cart,MPI_STATUS_IGNORE);
        MPI_Sendrecv(send+n,n,MPI_DOUBLE,right,101,recv,n,MPI_DOUBLE,left,101,cart,MPI_STATUS_IGNORE);
        MPI_Sendrecv(send+2*n,m,MPI_DOUBLE,down,200,recv+2*n+m,m,MPI_DOUBLE,up,200,cart,MPI_STATUS_IGNORE);
        MPI_Sendrecv(send+2*n+m,m,MPI_DOUBLE,up,201,recv+2*n,m,MPI_DOUBLE,down,201,cart,MPI_STATUS_IGNORE);
        timing.add(HALO,start);
#else
        (void)g; (void)send; (void)recv; (void)timing;
#endif
    }
    void maxima(Times &times) const {
#ifdef USE_MPI
        double tmp[PHASES];
        MPI_Reduce(times.t,tmp,PHASES,MPI_DOUBLE,MPI_MAX,0,cart);
        if(!rank) std::copy(tmp,tmp+PHASES,times.t);
#else
        (void)times;
#endif
    }
    void finish() {
#ifdef USE_MPI
        MPI_Comm_free(&cart);
        MPI_Finalize();
#endif
    }
};

// Rank files contain only owned, interior unknowns. i,j are global.
inline void write_field(const std::string &name,const Grid &g,const World &world,const double *w) {
    std::ofstream out((name+".rank"+std::to_string(world.rank)+".csv").c_str());
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out<<"i,j,u,w\n"<<std::setprecision(17);
    for(int i=1;i<=g.nx;++i)
        for(int j=1;j<=g.ny;++j)
            {
                const int gi=g.i0+i-1, gj=g.j0+j-1;
                const double corr=w[g.index(i,j)];
                out<<gi<<','<<gj<<','<<corr+extension14(gi,gj,g.hx,g.hy)<<','<<corr<<'\n';
            }
    out.close();
}

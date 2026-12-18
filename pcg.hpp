#pragma once
#include "parallel.hpp"
#include "run_csv.hpp"
#include <limits>
#include <memory>

struct Options {
    int m,n,steps;
    double delta;
    std::string dump;
    static int integer(const char *arg) {
        std::size_t consumed=0;
        int n=std::stoi(arg,&consumed);
        if(arg[consumed] || n<1) throw std::invalid_argument("Expected a positive integer");
        return n;
    }
    Options(int argc,char **argv) : m(80),n(80),steps(0),delta(1e-8) {
        if(argc<3) throw std::invalid_argument("Usage: solver M N [--delta D] [--steps K] [--dump prefix]");
        m=integer(argv[1]); n=integer(argv[2]);
        if(m<2 || n<2 || (1LL+m)*(1LL+n)>std::numeric_limits<int>::max())
            throw std::invalid_argument("Unsupported grid dimensions");
        for(int a=3;a<argc;a+=2) {
            std::string flag=argv[a];
            if(a+1>=argc) throw std::invalid_argument("Missing value for "+flag);
            if(flag=="--steps") steps=integer(argv[a+1]);
            else if(flag=="--delta"){
                std::size_t count=0;
                delta=std::stod(argv[a+1],&count);
                if(argv[a+1][count] || !(delta>0) || !std::isfinite(delta))
                    throw std::invalid_argument("Invalid delta");
            } else if(flag=="--dump") dump=argv[a+1];
            else throw std::invalid_argument("Unknown option "+flag);
        }
        if(steps>(m-1)*(n-1)) throw std::invalid_argument("Too many iterations");
    }
};

struct Result {
    int it;
    double step,residual,relative;
    bool converged;
    std::size_t bytes;
    Result() : it(0),step(0),residual(0),relative(0),converged(false),bytes(0) {}
};

// Both CPU and GPU backends return unweighted local sums, without halos.
// The global cell area is applied once, after communication (equation 8).
template<class Backend>
Result solve(Backend &b,const Options &o,const Grid &g,World &world,Times &times) {
    Result r;
    r.bytes=b.bytes();
    double start=now();
    b.build();
    times.add(COEFF,start);
    start=now();
    double rho=b.initial();
    times.add(INITIAL_LOCAL,start);
    world.sum(&rho,1,times);
    rho*=g.area;
    times.add(INITIAL,start);
    const int limit=o.steps ? o.steps : (o.m-1)*(o.n-1);
    start=now();
    world.sync();
    times.add(SYNC,start);
    start=now();
#if defined(_OPENMP) && !defined(USE_MPI)
    b.iterate_team(r,o,limit,rho);
#else
    while(r.it<limit) {
        if(!(rho>0) || !std::isfinite(rho)) throw std::runtime_error("Invalid preconditioned residual");
        b.exchange(false);
        double pap=b.apply();
        world.sum(&pap,1,times);
        pap*=g.area;
        if(!(pap>0) || !std::isfinite(pap)) throw std::runtime_error("Invalid (Ap,p)");
        const double alpha=rho/pap;
        double pair[2];
        b.update(alpha,pair);
        world.sum(pair,2,times);
        r.step=std::sqrt(g.area*pair[0]);
        ++r.it;
        if(!std::isfinite(r.step)) throw std::runtime_error("Non-finite PCG update");
        if(!o.steps && r.step<o.delta) break;
        if(r.it==limit) break;
        const double next=g.area*pair[1];
        b.direction(next/rho);
        rho=next;
    }
#endif
    times.add(ITERATE,start);
    r.converged=r.step<o.delta;
    start=now();
    b.exchange(true);
    double norms[2];
    const double localcheck=now();
    b.check(norms);
    times.add(CHECK_LOCAL,localcheck);
    world.sum(norms,2,times);
    r.residual=std::sqrt(g.area*norms[0]);
    r.relative=norms[1]>0 ? std::sqrt(norms[0]/norms[1]) : r.residual;
    if(!std::isfinite(r.relative) || !std::isfinite(r.residual)) throw std::runtime_error("Invalid residual");
    times.add(CHECK,start);
    if(!o.dump.empty()) {
        start=now();
        b.dump(o.dump);
        times.add(SAVE,start);
    }
    return r;
}

template<class Backend>
int execute(int argc,char **argv,const char *label) {
    const double begin=now();
    World world(argc,argv);
    Times times;
    times.add(WORLD_INIT,begin);
    const double setup_start=now();
    try {
        Options o(argc,argv);
        world.setup(o.m,o.n);
        Grid g(o.m,o.n,world.shape,world.cx,world.cy);
        std::string prefix=run_prefix(label);
#ifdef USE_MPI
        int length=int(prefix.size());
        MPI_Bcast(&length,1,MPI_INT,0,world.cart);
        prefix.resize(length);
        MPI_Bcast(&prefix[0],length,MPI_CHAR,0,world.cart);
#endif
        if(o.dump.empty() && !o.steps && o.m*o.n<=1000000 && !std::getenv("V14_SUMMARY_ONLY"))
            o.dump=prefix;
        times.add(SETUP,setup_start);
        const double alloc_start=now();
        std::unique_ptr<Backend> backend(new Backend(g,world,times));
        times.add(ALLOC_INIT,alloc_start);
        times.add(STARTUP,begin);
        Result r=solve(*backend,o,g,world,times);
        const double release=now();
        backend.reset();
        times.add(RELEASE,release);
        times.add(WALL,begin);
        world.maxima(times);
        const double close_start=now();
        world.finish();
        const double close_elapsed=now()-close_start;
        const double local_total=now()-begin;
#ifdef USE_MPI
        // No collectives after MPI_Finalize. The worker reads these per-rank times.
        std::ofstream end_file;
        end_file.exceptions(std::ios::failbit|std::ios::badbit);
        end_file.open((prefix+".end."+std::to_string(world.rank)+".csv").c_str());
        end_file<<"rank,finalize,total\n"<<std::setprecision(17)
                <<world.rank<<','<<close_elapsed<<','<<local_total<<'\n';
        end_file.close();
#endif
        if(world.rank==0) {
            const char *names[]={"startup","coeff","initial","pack","d2h","halo","h2d","unpack",
              "apply","update","direction","gpu_reduce","allreduce","iterate","check","save","release","wall",
              "world_init","setup","alloc_init","sync","initial_local","check_local",
              "gpu_coeff","gpu_initial","gpu_check"};
            static_assert(sizeof(names)/sizeof(names[0])==PHASES,"Incorrect phase list");
            std::ostringstream line;
            line<<std::setprecision(17)<<"V14 version="<<label<<" M="<<o.m<<" N="<<o.n
              <<" geometry=14 correction=1 ranks="<<world.size<<" threads="<<world.threads<<" px="<<world.shape.px<<" py="<<world.shape.py
              <<" mode="<<(o.steps?"fixed":"solve")<<" delta="<<o.delta<<" it="<<r.it<<" step="<<r.step
              <<" residual="<<r.residual<<" relative="<<r.relative<<" converged="<<r.converged
              <<" device_bytes_rank0="<<r.bytes;
            for(int i=0;i<PHASES;++i) line<<" "<<names[i]<<"="<<times.t[i];
            line<<" finalize_rank0="<<close_elapsed<<" total_rank0="<<local_total<<std::endl;
            std::cout<<line.str();
            save_run(prefix,line.str(),o.dump.empty()?"":o.dump+".rank{rank}.csv");
        }
        return (o.steps || r.converged) ? 0 : 2;
    } catch(const std::exception &e) {
        std::cerr<<"rank "<<world.rank<<": "<<e.what()<<std::endl;
#ifdef USE_MPI
        int done=0; MPI_Finalized(&done); if(!done) MPI_Abort(MPI_COMM_WORLD,3);
#endif
        return 3;
    }
}

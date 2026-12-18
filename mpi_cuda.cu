#include <cuda_runtime.h>
#include "pcg.hpp"
#include "kernels.cuh"
#include <cstring>

static void cuda_check(cudaError_t status) {
    if(status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

// Ranks on a host must use distinct physical devices, even when the
// scheduler presents a different CUDA_VISIBLE_DEVICES list to each rank.
static void select_device(const World &world) {
    MPI_Comm local;
    MPI_Comm_split_type(world.cart,MPI_COMM_TYPE_SHARED,world.rank,MPI_INFO_NULL,&local);
    int index=0, size=1, count=0;
    MPI_Comm_rank(local,&index);
    MPI_Comm_size(local,&size);
    cuda_check(cudaGetDeviceCount(&count));
    if(count==0 || (count>1 && index>=count)) throw std::runtime_error("Too few visible GPUs");
    int id=count==1 ? 0 : index;
    cuda_check(cudaSetDevice(id));
    char pci[32]={};
    cuda_check(cudaDeviceGetPCIBusId(pci,sizeof pci,id));
    std::vector<char> addresses(size*sizeof pci);
    MPI_Allgather(pci,sizeof pci,MPI_CHAR,addresses.data(),sizeof pci,MPI_CHAR,local);
    for(int r=0;r<index;++r)
        if(std::strcmp(pci,addresses.data()+r*sizeof pci)==0)
            throw std::runtime_error("Duplicate GPU assignment on host");
    cudaDeviceProp prop;
    cuda_check(cudaGetDeviceProperties(&prop,id));
    std::cout<<"GPU rank="<<world.rank<<" bus="<<pci<<" device="<<prop.name
             <<" total_bytes="<<prop.totalGlobalMem<<std::endl;
    MPI_Comm_free(&local);
}

class Gpu {
    const Grid &g;
    World &world;
    Times &times;
    DeviceGrid dg;
    Fields f;
    std::vector<double> send,recv;
    Pair *scratch[2];
    double *edge;
    int blocks;
    std::size_t reserved;
    cudaEvent_t begin,end;
    template<class T>
    void allocate(T *&ptr,std::size_t n) {
        cuda_check(cudaMalloc(reinterpret_cast<void**>(&ptr),n*sizeof(T)));
        reserved+=n*sizeof(T);
    }
    void start_kernel() { cuda_check(cudaEventRecord(begin)); }
    void stop_kernel(Phase phase) {
        cuda_check(cudaGetLastError());
        cuda_check(cudaEventRecord(end));
        cuda_check(cudaEventSynchronize(end));
        float ms=0;
        cuda_check(cudaEventElapsedTime(&ms,begin,end));
        // COEFF, INITIAL and CHECK also include the entire host-side call.
        if(phase==COEFF) phase=GPU_COEFF;
        else if(phase==INITIAL) phase=GPU_INITIAL;
        else if(phase==CHECK) phase=GPU_CHECK;
        times.t[phase]+=ms*0.001;
    }
    void copy(void *dst,const void *src,std::size_t bytes,cudaMemcpyKind kind) {
        double start=now();
        cuda_check(cudaMemcpy(dst,src,bytes,kind));
        times.add(kind==cudaMemcpyHostToDevice?TO_GPU:TO_HOST,start);
    }
    template<int op>
    Pair evaluate(Phase phase,double alpha=0) {
        start_kernel();
        compute<op><<<blocks,256>>>(dg,f,alpha,scratch[0]);
        stop_kernel(phase);
        int n=blocks*8, src=0;
        start_kernel();
        while(n>1) {
            // Last pass uses a single full warp, so the length reaches one.
            int threads=n<=32 ? 32 : 256;
            int grid=(n+threads-1)/threads;
            sum_pairs<<<grid,threads>>>(scratch[src],n,scratch[1-src]);
            cuda_check(cudaGetLastError());
            src=1-src;
            n=grid*(threads/32);
        }
        stop_kernel(REDUCE);
        Pair result;
        copy(&result,scratch[src],sizeof result,cudaMemcpyDeviceToHost);
        return result;
    }
public:
    Gpu(const Grid &grid,World &comm,Times &timers)
        :g(grid),world(comm),times(timers),
         dg{g.m,g.n,g.nx,g.ny,g.i0,g.j0,g.pitch,g.hx,g.hy,g.ax,g.ay,g.base,g.penalty,g.lambda_h},
         send(2*(g.nx+g.ny)),recv(send.size()),reserved(0) {
        select_device(world);
        blocks=std::min(8192,(g.nx*g.ny+255)/256);
        std::size_t free_mem,total;
        cuda_check(cudaMemGetInfo(&free_mem,&total));
        std::size_t need=7*g.capacity()*sizeof(double)+2*blocks*8*sizeof(Pair)+send.size()*sizeof(double);
        if(need>free_mem) throw std::runtime_error("Grid requires more device memory than available");
        allocate(f.q,g.capacity()); allocate(f.rhs,g.capacity());
        allocate(f.w,g.capacity()); allocate(f.r,g.capacity());
        allocate(f.z,g.capacity()); allocate(f.p,g.capacity()); allocate(f.ap,g.capacity());
        allocate(scratch[0],blocks*8); allocate(scratch[1],blocks*8);
        allocate(edge,send.size());
        cuda_check(cudaMemset(f.w,0,g.capacity()*sizeof(double)));
        cuda_check(cudaMemset(f.p,0,g.capacity()*sizeof(double)));
        cuda_check(cudaEventCreate(&begin)); cuda_check(cudaEventCreate(&end));
        cuda_check(cudaDeviceSynchronize());
    }
    std::size_t bytes() const { return reserved; }
    void build() {
        start_kernel();
        build_grid<<<blocks,256>>>(dg,f);
        stop_kernel(COEFF);
    }
    double initial() { return evaluate<INITIAL_DOT>(INITIAL).a; }
    double apply() { return evaluate<APPLY_DOT>(APPLY).a; }
    void update(double alpha,double *pair) {
        Pair sums=evaluate<UPDATE_DOT>(UPDATE,alpha);
        pair[0]=sums.a; pair[1]=sums.b;
    }
    void direction(double beta) {
        start_kernel();
        update_p<<<blocks,256>>>(dg,f,beta);
        stop_kernel(DIRECTION);
    }
    void check(double *norms) {
        Pair sums=evaluate<TRUE_RESIDUAL>(CHECK);
        norms[0]=sums.a; norms[1]=sums.b;
    }
    void exchange(bool solution) {
        if(world.size==1) return;
        double *v=solution ? f.w : f.p;
        int count=(send.size()+255)/256;
        start_kernel();
        boundary<false><<<count,256>>>(dg,v,edge);
        stop_kernel(PACK);
        copy(send.data(),edge,send.size()*sizeof(double),cudaMemcpyDeviceToHost);
        world.transfer(g,send.data(),recv.data(),times);
        copy(edge,recv.data(),recv.size()*sizeof(double),cudaMemcpyHostToDevice);
        start_kernel();
        boundary<true><<<count,256>>>(dg,v,edge);
        stop_kernel(UNPACK);
    }
    void dump(const std::string &name) {
        std::vector<double> w(g.capacity());
        copy(w.data(),f.w,g.capacity()*sizeof(double),cudaMemcpyDeviceToHost);
        write_field(name,g,world,w.data());
    }
    ~Gpu() {
        cudaFree(f.q); cudaFree(f.rhs); cudaFree(f.w); cudaFree(f.r);
        cudaFree(f.z); cudaFree(f.p); cudaFree(f.ap);
        cudaFree(edge); cudaFree(scratch[0]); cudaFree(scratch[1]);
        cudaEventDestroy(begin); cudaEventDestroy(end);
    }
};
int main(int argc,char **argv) { return execute<Gpu>(argc,argv,"cuda"); }

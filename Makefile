CXX = g++
MPICXX = mpicxx
HOST_COMP = mpicc
ARCH = sm_60
NVCC = nvcc
CUDA_HOME ?= $(abspath $(dir $(shell command -v $(NVCC)))/..)
CUDA_LIBDIR ?= $(CUDA_HOME)/lib64
CXXFLAGS = -O2 -std=c++11 -Wall -Wextra -ffp-contract=off
BASE = omp_cycle.hpp run_csv.hpp grid.hpp equation.hpp parallel.hpp pcg.hpp
.PHONY: all cpu cuda test
all: cpu cuda
cpu: build/serial build/openmp build/mpi build/hybrid build/check_grid
cuda: build/mpi_cuda_$(ARCH)
build:
	mkdir -p $@
build/check_grid: check_grid.cpp grid.hpp equation.hpp | build
	$(CXX) $(CXXFLAGS) $< -o $@
test: build/check_grid
	./build/check_grid
build/serial: cpu.cpp $(BASE) | build
	$(CXX) $(CXXFLAGS) $< -o $@
build/openmp: cpu.cpp $(BASE) | build
	$(CXX) $(CXXFLAGS) -fopenmp $< -o $@
build/mpi: cpu.cpp $(BASE) | build
	$(MPICXX) $(CXXFLAGS) -DUSE_MPI $< -o $@
build/hybrid: cpu.cpp $(BASE) | build
	$(MPICXX) $(CXXFLAGS) -DUSE_MPI -fopenmp $< -o $@
build/gpu_$(ARCH).o: mpi_cuda.cu kernels.cuh $(BASE) | build
	$(NVCC) -std=c++11 -O2 --fmad=false -arch=$(ARCH) -ccbin $(HOST_COMP) -DUSE_MPI -c $< -o $@
build/mpi_cuda_$(ARCH): build/gpu_$(ARCH).o
	$(MPICXX) $< -L$(CUDA_LIBDIR) -lcudart -o $@

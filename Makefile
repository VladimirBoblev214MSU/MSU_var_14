CXX = g++
CXXFLAGS = -O2 -std=c++11 -Wall -Wextra -ffp-contract=off
BASE = omp_cycle.hpp run_csv.hpp grid.hpp equation.hpp parallel.hpp pcg.hpp

.PHONY: all test
all: build/serial build/check_grid

build:
	mkdir -p $@

build/serial: cpu.cpp $(BASE) | build
	$(CXX) $(CXXFLAGS) $< -o $@

build/check_grid: check_grid.cpp grid.hpp equation.hpp | build
	$(CXX) $(CXXFLAGS) $< -o $@

test: build/check_grid
	./build/check_grid

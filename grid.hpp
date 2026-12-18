#pragma once
#include "equation.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>

// M and N count intervals. Only indices 1..M-1 and 1..N-1 are unknowns.
struct Axis {
    int cell, cells;  // closed geometric interval [cell,cell+cells]
    int first, count; // unique ownership [first,first+count)
};

inline Axis split_axis(int n, int blocks, int coord) {
    const int base = n / blocks, extra = n % blocks;
    const int start = coord * base + std::min(coord, extra);
    const int width = base + (coord < extra);
    const int first = std::max(1, start);
    return Axis{start, width, first, start + width - first};
}

struct Shape { int px, py; };

inline Shape choose_grid(int m, int n, int processes) {
    Shape best = {0, 0};
    double score = 1e100;
    for (int x = 1; x <= processes; ++x) {
        if (processes % x) continue;
        const int y = processes / x;
        if (x >= m || y >= n) continue;
        const int min_x = m/x + 1, max_x = min_x + (m%x != 0);
        const int min_y = n/y + 1, max_y = min_y + (n%y != 0);
        if (max_x > 2*min_y || max_y > 2*min_x) continue;
        const double candidate = std::abs(std::log((double(m)/x+1)/(double(n)/y+1)));
        if (candidate < score) {
            best = Shape{x,y};
            score = candidate;
        }
    }
    if (!best.px) throw std::invalid_argument("No admissible rectangular process grid");
    return best;
}

struct Grid {
    int m, n, nx, ny, i0, j0, pitch;
    double hx, hy, area, ax, ay, base, penalty, lambda_h;
    Grid(int M, int N, Shape shape, int cx, int cy) : m(M), n(N) {
        const Axis x = split_axis(m,shape.px,cx), y = split_axis(n,shape.py,cy);
        i0 = x.first;
        j0 = y.first;
        nx = x.count;
        ny = y.count;
        pitch = ny + 2;
        hx = 8.0/m;
        hy = 12.0/n;
        area = hx*hy;
        lambda_h = discrete_lambda(hx,hy);
        ax = 1.0/(hx*hx);
        ay = 1.0/(hy*hy);
        base = 2*(ax+ay);
        const double h = std::max(hx,hy);
        const double eps = h*h;
        penalty = 1.0/(eps*eps);
    }
    std::size_t capacity() const { return std::size_t(nx+2)*pitch; }
    int index(int i,int j) const { return i*pitch+j; }
};

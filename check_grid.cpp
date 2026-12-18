#include "grid.hpp"
#include "equation.hpp"
#include <iostream>
#include <vector>
#include <cassert>
#include <utility>

static void check(int m,int n,int size) {
    const Shape s=choose_grid(m,n,size);
    std::vector<int> owners((m-1)*(n-1),0), cells(m*n,0);
    int xmin=m+1, xmax=0, ymin=n+1, ymax=0;
    double sum=0;
    for (int r=0; r<size; ++r) {
        const Axis x=split_axis(m,s.px,r/s.py), y=split_axis(n,s.py,r%s.py);
        const Grid g(m,n,s,r/s.py,r%s.py);
        assert(g.nx>0 && g.ny>0);
        assert(x.cells+1<=2*(y.cells+1) && y.cells+1<=2*(x.cells+1));
        xmin=std::min(xmin,x.cells); xmax=std::max(xmax,x.cells);
        ymin=std::min(ymin,y.cells); ymax=std::max(ymax,y.cells);
        for (int i=x.cell; i<x.cell+x.cells; ++i)
            for (int j=y.cell; j<y.cell+y.cells; ++j) ++cells.at(i*n+j);
        for (int i=g.i0; i<g.i0+g.nx; ++i)
            for (int j=g.j0; j<g.j0+g.ny; ++j) {
                ++owners.at((i-1)*(n-1)+j-1);
                sum += 1.0;
            }
    }
    assert(xmax-xmin<=1 && ymax-ymin<=1);
    for (int value:cells) assert(value==1);
    for (int value:owners) assert(value==1);
    double norm=std::sqrt((8.0/m)*(12.0/n)*sum);
    assert(std::abs(norm-std::sqrt(96.0*(m-1)*(n-1)/m/n))<1e-12);
    std::cout<<m<<","<<n<<","<<size<<","<<s.px<<","<<s.py<<","<<owners.size()<<","<<norm<<",PASS\n";
}

int main(){
    std::cout<<"M,N,processes,px,py,unknowns,norm_ones,status\n";
    for (int p:{1,2,4}) check(80,80,p);
    for (int p:{1,2,4,8,16,20}) check(400,600,p);
    for (int p:{1,2,4,8,16,20,32}) check(800,1200,p);
    check(8,9,4);
    check(23,29,6);
    // Area of a quadrant, reflection at y=0 and the overlap of the two disks.
    const double pi=std::acos(-1.0);
    assert(std::abs(v14geo::quadrant(0,3,0,3)-9*pi/4)<1e-13);
    assert(fraction(0,0,0.2,0.3)==1.0);
    assert(fraction(3.5,2,1.0,1.0)==0.0);
    const double exact=18*pi-18*std::acos(2.0/3)+4*std::sqrt(5.0);
    for(const auto dims:{std::make_pair(8,9),{20,20},{23,29},{80,80},{400,600},{800,1200}}){
        int m=dims.first,n=dims.second;
        double hx=8.0/m,hy=12.0/n;
        long double total=0;
        for(int i=1;i<m;++i) for(int j=1;j<n;++j){
            double x=-4+i*hx,y=-6+j*hy;
            const double a=fraction(x,y,hx,hy);
            assert(a>=0 && a<=1);
            assert(a==fraction(-x,-y,hx,hy));
            total+=a;
        }
        assert(std::abs(double(total*hx*hy)-exact)<1e-10);
    }
}

#pragma once
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <stdexcept>
#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

inline std::string run_prefix(const char *label) {
#ifdef _WIN32
    int pid=_getpid();
#else
    int pid=getpid();
#endif
    std::ostringstream s;
    s<<label<<"_"<<std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count()<<"_"<<pid;
    return s.str();
}

// Convert the same key=value record that is printed to stdout to two CSV rows.
inline void save_run(const std::string& prefix,const std::string& record,
                     const std::string& field) {
    std::istringstream input(record);
    std::string item;
    std::ostringstream header,values;
    header<<"run,job,field";
    const char* job=std::getenv("LSB_JOBID");
    values<<prefix<<','<<(job?job:"")<<",\"";
    for(char c:field){if(c=='"') values<<'"'; values<<c;}
    values<<'"';
    while(input>>item){
        std::size_t k=item.find('=');
        if(k==std::string::npos) continue;
        header<<','<<item.substr(0,k);
        values<<','<<item.substr(k+1);
    }
    const std::string path=prefix+".run.csv";
    std::ofstream out;
    out.exceptions(std::ios::failbit|std::ios::badbit);
    out.open(path.c_str());
    out<<header.str()<<'\n'<<values.str()<<'\n';
    out.close();
    std::cout<<"CSV "<<path<<std::endl;
}

#include "fused-gemm-esimd.hpp"
#include <random>
#include <vector>
#include <fstream>
#include <chrono>
#include <algorithm>
#include <iostream>
#include <cmath>
int main(int argc,char **argv) {
    if(argc!=2) return 2;
    sycl::queue q(sycl::gpu_selector_v,sycl::property::queue::in_order{});
    std::cerr<<q.get_device().get_info<sycl::info::device::name>()<<"\n";
    std::ofstream file(argv[1],std::ios::binary);
    std::mt19937 rnd(74);
    constexpr int E=32,B=32;
    const int banks=std::getenv("Q4_ROTATE") ? 8 : 1;
    for(auto shape : {std::pair{512,2048},std::pair{2048,512}}){
        int M=shape.first,K=shape.second,N=E*B,blocks=M*(K/256);
        size_t stride=blocks*sizeof(block_q6_K);
        std::vector<uint8_t> w(E*stride);
        for(auto &x:w)x=rnd();
        for(int i=0;i<E;i++)for(int b=0;b<blocks;b++){
            uint16_t scale=0x0800+(rnd()%2048);
            memcpy(&w[(i+1)*stride-2*blocks+2*b],&scale,2);
        }
        std::vector<sycl::half> in(N*K);
        for(auto &x:in)x=sycl::half((int(rnd()%2048)-1024)/1024.f);
        auto *weights=sycl::malloc_device<char>(banks*w.size(),q);
        auto *act=sycl::malloc_device<sycl::half>(N*K,q);
        auto *out=sycl::malloc_device<float>(N*M,q);
        auto *map=sycl::malloc_device<mmid_row_mapping>(N,q);
        auto *tiles=sycl::malloc_device<ggml_sycl_grouped_gemm_tile>(E,q);
        if(!weights||!act||!out||!tiles||!map)return 3;
        for(int i=0;i<banks;++i)q.memcpy(weights+i*w.size(),w.data(),w.size());
        q.memcpy(act,in.data(),N*K*2);
        for(int width:{1,2,3,4,0}){
            std::vector<ggml_sycl_grouped_gemm_tile> t;
            std::vector<mmid_row_mapping> routes;
            for(int i=0;i<E;i++){
                int n=width?width:(i%8==7?0:1+i%32);
                int first=routes.size();
                t.push_back({(i*7)%E,first,first+n});
                for(int j=0;j<n;j++){
                    int r=first+j;
                    routes.push_back({7-r%8,r/8});
                }
            }
            q.memcpy(tiles,t.data(),E*sizeof(t[0]));
            q.memcpy(map,routes.data(),routes.size()*sizeof(routes[0]));
            q.memset(out,0,N*M*4);
            ggml_sycl_grouped_gemm_rows dst{(char*)out,map,8,size_t(M*4),size_t(M*32)};
            unsigned call=0;
            auto invoke=[&](){
                if(!ggml_sycl_grouped_gemm_esimd<block_q6_K,sycl::half,16>(
                    weights+(call++%banks)*w.size(),stride,tiles,act,out,M,N,K,dst,true,E,&q))throw std::runtime_error("unsupported shape");
            };
            invoke(); q.wait_and_throw();
            // Bring GPU clocks up before the first timed batch of each shape.
            if(width==1)for(int batch=0;batch<40;batch++){
                for(int i=0;i<100;i++)invoke();
                q.wait_and_throw();
            }
            std::vector<double> times;
            for(int rep=0;rep<7;rep++){
                auto start=std::chrono::steady_clock::now();
                for(int j=0;j<20;j++)invoke();
                q.wait_and_throw();
                times.push_back(std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count()/20);
            }
            std::sort(times.begin(),times.end());
            std::vector<float> values(N*M);
            q.memcpy(values.data(),out,N*M*4).wait_and_throw();
            for(auto v:values)if(!std::isfinite(v))return 4;
            if(std::count_if(values.begin(),values.end(),[](float v){return v!=0;})<int(routes.size()*M*0.99))return 5;
            file.write((char*)values.data(),N*M*4);
            std::cout<<M<<" "<<K<<" "<<width<<" "<<routes.size()*M<<" "<<times[3]<<std::endl;
        }
        sycl::free(weights,q);sycl::free(act,q);sycl::free(out,q);sycl::free(map,q);sycl::free(tiles,q);
    }
    return file.good()?0:6;
}

#pragma once
#include "fused-gemm-esimd.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>
namespace {
constexpr int D=2048,H=512,E=96,B=32,TMAX=128;
constexpr size_t stride=D*H/256*sizeof(block_q6_K);
struct Work {
    sycl::queue &q;
    char *w;
    sycl::half *input,*packed;
    float *gate,*up,*output;
    ggml_sycl_grouped_gemm_tile *tiles;
    mmid_row_mapping *map;
    int first,count,tokens,experts,boundary=128;
    int *masked,*lut,*router;
    uint32_t *offsets;
    template<class T> T *alloc(size_t n){
        T *p=sycl::malloc_device<T>(n,q);
        if(!p)throw std::bad_alloc();
        return p;
    }
    Work(sycl::queue &stream,const std::vector<char>&weights):q(stream) {
        masked=alloc<int>(8*TMAX);lut=alloc<int>(256);router=alloc<int>(8*TMAX);
        offsets=alloc<uint32_t>(257);
        w=alloc<char>(weights.size());
        input=alloc<sycl::half>(TMAX*D);
        packed=alloc<sycl::half>(B*E*D);
        gate=alloc<float>(TMAX*8*H);up=alloc<float>(TMAX*8*H);
        output=alloc<float>(TMAX*8*D);
        tiles=alloc<ggml_sycl_grouped_gemm_tile>(E);
        map=alloc<mmid_row_mapping>(TMAX*8);
        q.memcpy(w,weights.data(),weights.size()).wait_and_throw();
    }
    ~Work(){
        for(void* p : std::vector<void*>{w,input,packed,gate,up,output,tiles,map,masked,lut,router,offsets})sycl::free(p,q);
    }
    void schedule(int n,int begin,int groups) {
        // Route slots are partitioned across fixed expert subsets, no duplicates
        // within a token. For longer inputs each expert has several routed rows.
        first=begin;count=groups;tokens=n;
        int per=std::min(n,E/8);
        experts=groups*per;
        std::vector<ggml_sycl_grouped_gemm_tile> tt;
        std::vector<mmid_row_mapping> mm;
        for(int g=0;g<groups;g++)for(int s=0;s<per;s++){
            int offset=mm.size();
            for(int i=s;i<n;i+=per)mm.push_back({i,g});
            tt.push_back({(begin+g)*per+s,offset,(int)mm.size()});
        }
        q.memcpy(map,mm.data(),mm.size()*sizeof(mm[0]));
        q.memcpy(tiles,tt.data(),tt.size()*sizeof(tt[0])).wait_and_throw();
    }
    void route(int side){
        const int split=boundary;
        int *raw=router,*dst=masked,*slot=lut;
        q.parallel_for(sycl::range<1>(tokens*8),[=](sycl::id<1> i){
            int e=raw[i];
            dst[i]=side<0 || (e>=split)==side ? slot[e] : -1;
        });
        if(!ggml_sycl_build_mmid_schedule(masked,32,E,8,tokens,experts,map,tiles,offsets,&q))
            throw std::runtime_error("no schedule");
    }
    template<bool down> void pack(){
        constexpr int K=down?H:D;
        int nt=experts,n=nt*B; [[maybe_unused]] int rows=tokens;
        auto *t=tiles;auto *r=map;auto *a=input;auto *p=packed;
        auto *g=gate;auto *u=up;
        q.parallel_for(sycl::range<2>(nt, K/2),[=](sycl::id<2> pos){
            const auto tile=t[pos[0]];
            int k=pos[1]*2;
            for(int i=tile.n0;i<tile.n1;i++){
                auto m=r[i];
#ifdef ONLINE_ROUTE
                int src=(down?m.i1+8*m.i2:m.i2)*K+k;
#else
                int src=(m.i1+(down?rows*m.i2:0))*K+k;
#endif
                int dst=k*n+(pos[0]*B+i-tile.n0)*2;
                for(int j=0;j<2;++j){
                    if constexpr(down){
                        float x=g[src+j];
                        p[dst+j]=sycl::half((x/(1.f+sycl::exp(-x)))*u[src+j]);
                    }else p[dst+j]=a[src+j];
                }
            }
        });
    }
    void gemm(int mat,int M,int K,float *dst){
#ifdef ONLINE_ROUTE
        ggml_sycl_grouped_gemm_rows layout{(char*)dst,map,8,size_t(M*4),size_t(8*M*4)};
#else
        ggml_sycl_grouped_gemm_rows layout{(char*)dst,map,tokens,size_t(M*4),size_t(tokens*M*4)};
#endif
        if(!ggml_sycl_grouped_gemm_esimd<block_q6_K,sycl::half,16>(
           w+mat*E*stride,stride,tiles,packed,dst,M,experts*B,K,layout,true,experts,&q))
            throw std::runtime_error("unsupported grouped shape");
    }
    void run(){
        pack<false>();gemm(0,H,D,gate);gemm(1,H,D,up);
        pack<true>();gemm(2,D,H,output);
    }
};
}

#pragma once
#include <immintrin.h>
#include <algorithm>
#include <vector>
#include <functional>
#include <cmath>
// The first 1024 entries give a lower bound on the final top-k cutoff.
// Retain that entire prefix and all potential challengers in input order.
template<class Candidate>
static bool compact_logits(std::vector<Candidate>& dst,const float* logits,int n,int k) {
    constexpr int prefix=1024;
    if(n<8192 || k<1 || k>128) return false;
    float scratch[prefix];
    for(int i=0;i<prefix;++i) {
        if(std::isnan(logits[i])) return false;
        scratch[i]=logits[i];
    }
    std::nth_element(scratch,scratch+k-1,scratch+prefix,std::greater<float>());
    float threshold=scratch[k-1];
    dst.clear();
    dst.reserve(8192);
    for(int i=0;i<prefix;++i) dst.push_back({i,logits[i],0.f});
    const __m512 cutoff=_mm512_set1_ps(threshold);
    int i=prefix;
    for(;i+16<=n;i+=16) {
        const auto v=_mm512_loadu_ps(logits+i);
        if(_mm512_cmp_ps_mask(v,v,_CMP_UNORD_Q)) return false;
        unsigned mask=_mm512_cmp_ps_mask(v,cutoff,_CMP_GE_OQ);
        while(mask) {
            int j=i+__builtin_ctz(mask);
            dst.push_back({j,logits[j],0.f});
            mask&=mask-1;
        }
    }
    for(;i<n;++i) {
        if(std::isnan(logits[i])) return false;
        if(logits[i]>=threshold) dst.push_back({i,logits[i],0.f});
    }
    return true;
}

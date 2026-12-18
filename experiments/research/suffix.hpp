#pragma once
#include <algorithm>
#include <cstddef>
// Only use this request's preceding tokens. Require agreement between
// equally long matches. A shorter candidate can veto a conflicting prefix.
template<class Tokens>
static int suffix_extend(const Tokens &history, int anchor, Tokens &out,
                         int minimum, int target) {
    const int size=static_cast<int>(history.size());
    const int used=static_cast<int>(out.size());
    const int need=target-used;
    const int limit=std::min(64,size+1+used);
    if(need<=0 || minimum>limit || minimum<=used || size<minimum+need)return 0;
    auto token=[&](int i){
        if(i<used)return int(out[used-1-i]);
        if(i==used)return anchor;
        return int(history[size+used-i]);
    };
    int best=minimum-1,source=-1;
    bool conflict=false;
    for(int end=size-1;end>=std::max(minimum,size-8192);--end){
        if(history[end-1]!=token(0))continue;
        int n=1;
        while(n<std::min(end,limit) && history[end-1-n]==token(n))++n;
        if(n<minimum || n<best)continue;
        if(n>best){
            best=n;
            source=end;
            conflict=false;
        }else{
            const int overlap=std::min(need,size-std::max(end,source));
            if(!std::equal(history.begin()+end,history.begin()+end+overlap,
                           history.begin()+source))conflict=true;
            if(size-source<need)source=end;
        }
    }
    if(source<0 || conflict || size-source<need)return 0;
    out.insert(out.end(),history.begin()+source,history.begin()+source+need);
    return best;
}

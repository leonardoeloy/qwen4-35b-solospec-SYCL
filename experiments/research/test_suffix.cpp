#include "suffix.hpp"
#include <cassert>
#include <vector>
int main(){
    using T=std::vector<int>;
    T history={1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,1,2,3,4};
    T out={6,7,8};
    assert(suffix_extend(history,5,out,8,11)==8);
    assert(out==T({6,7,8,9,10,11,12,13,14,15,16}));
    T a={6,7,8};
    assert(!suffix_extend(history,5,a,9,11));
    T dup=history;
    dup.insert(dup.begin(),history.begin(),history.begin()+16);
    assert(suffix_extend(dup,5,a,8,11)==8);
    dup[9]=999;
    a={6,7,8};
    assert(!suffix_extend(dup,5,a,8,11));
    assert(!suffix_extend(T{},5,a,8,11));
    assert(a==T({6,7,8}));
    history.insert(history.begin()+8,8500,0);
    assert(!suffix_extend(history,5,a,8,11));
}

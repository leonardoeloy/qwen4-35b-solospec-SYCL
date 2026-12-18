#include "compact.hpp"
#include <random>
#include <cassert>
#include <cstdio>
struct C { int id; float logit,p; };
int main(){
 std::mt19937 rand(71);
 for(int k:{1,10,20,40,128})for(int j=0;j<64;j++){
  std::vector<float> x(8192+rand()%200000);
  std::vector<C> a,b;
  for(int i=0;i<(int)x.size();i++){
    x[i]=j%4==0?float(rand()%17):j%4==1?float(i):j%4==2?-float(i):float(rand());
    if(j%7==0 && i%2==0)x[i]=-INFINITY;
    a.push_back({i,x[i],0});
  }
  assert(compact_logits(b,x.data(),x.size(),k));
  for(auto c:{&a,&b})std::partial_sort(c->begin(),c->begin()+k,c->end(),[](auto &l,auto &r){return l.logit>r.logit;});
  for(int i=0;i<k;i++)assert(a[i].id==b[i].id&&a[i].logit==b[i].logit);
  x.back()=NAN;
  assert(!compact_logits(b,x.data(),x.size(),k));
 }
 puts("320 exact comparisons and 320 NaN fallbacks passed");
}

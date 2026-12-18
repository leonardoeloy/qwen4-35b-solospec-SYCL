"""Keep intermediate activations in route order and clear only dropped routes."""
def patch(s):
    pairs=[
    ('        auto pack=[&](bool down){','''        static const int layout_mode=std::atoi(std::getenv("Q4_LAYOUT_MODE"));
        GGML_ASSERT(layout_mode>=1 && layout_mode<=3);
        const bool sorted=(layout_mode&1)!=0;
        auto pack=[&](bool down){'''),
    ('int src=(down?8*m.i2+m.i1:m.i2)*kdim+k;',
     'int src=(down?(sorted?row:8*m.i2+m.i1):m.i2)*kdim+k;'),
    ('(char*)dst,map,-8,','(char*)dst,(sorted && part!=2)?nullptr:map,-8,'),
    ('        q->memset(dst,0,elements*sizeof(float));','''        if(layout_mode&2){
            auto ids=(const char*)id->data;
            const size_t step=id->nb[1];
            q->parallel_for(sycl::range<2>(routes,64),[=](sycl::id<2> ix){
                int r=ix[0],lane=ix[1];
                unsigned e=((const int*)(ids+size_t(r/8)*step))[r%8];
                if(e>=256){
                    for(int k=lane;k<D;k+=64)dst[size_t(r)*D+k]=0.f;
                }
            });
        }else q->memset(dst,0,elements*sizeof(float));'''),
    ('q4_dense_prompt layer=%d n=%d\\n",layer,n','q4_layout%d layer=%d n=%d\\n",layout_mode,layer,n')]
    for old,new in pairs:
        assert s.count(old)==1,old
        s=s.replace(old,new)
    return s

"""Private Q8 projections. Only 8192 and 12288 row matrices are eligible."""
def full_rows(local):
    return next(rows for rows in (8192,12288) if any(rows*k//8==local for k in (3,4,5)))

def offsets(rows,parts):
    assert rows in (8192,12288) and parts in (3,4,5)
    local=rows*(8-parts)//8
    return local,local*2048,rows*2048+local*128

def patch(code):
    def change(old,new,count=1):
        nonlocal code
        assert code.count(old)==count,old
        code=code.replace(old,new)
    change('vx,2*nrows,bpr,row0','vx,(nrows==3072||nrows==4096||nrows==5120)?8192:12288,bpr,row0')
    change('const int half=hi/2;', '''static const int parts=std::atoi(std::getenv("Q4_ATTN_PARTS"));
        static const bool direct=std::getenv("Q4_ATTN_DIRECT")!=nullptr;
        GGML_ASSERT(parts>=3&&parts<=5);
        const int remote=hi*parts/8,local=hi-remote;''')
    change('size_t(half)*2048','size_t(remote)*2048')
    change('bank,a+quants,quants','bank,a+local*2048,quants')
    change('a+2*quants+scales','a+hi*2048+local*128')
    change('peer->memcpy(packed,q,pitch*n,ready);','''if(direct)peer->ext_oneapi_submit_barrier({ready});
        else peer->memcpy(packed,q,pitch*n,ready);''')
    change('float *dst,int ld,sycl::queue *queue','float *dst,int rows,int ld,sycl::queue *queue')
    change('dst,2048,half,n,pitch','dst,2048,rows,n,pitch',3)
    change('bank,packed,out+half,hi,peer','bank,direct?q:packed,out+local,remote,hi,peer')
    change('a,q,out,hi,stream','a,q,out,local,hi,stream')
    change('if(first){\n            // Verify','''static std::map<const char*,unsigned> checks;
        if(!(checks[a]&(1u<<n))){
            checks[a]|=1u<<n;
            // Verify''')
    change('std::fprintf(stderr,"q4_q8split verified',r'''std::fprintf(stderr,"q4_balance verified %s local=%d remote=%d direct=%d width=%ld\n",w->name,local,remote,int(direct),n);
            if(first)std::fprintf(stderr,"q4_q8split verified''')
    return code.replace('q4_split_esimd','q4_balance_esimd')

def dependency(code,header):
    """Attach the producer event to the peer kernel, avoiding a separate barrier."""
    start=header.index('static void xmx_mul_mat_launch_ks(')
    stop=header.index('\n}',start)
    f=header[start:stop]
    assert f.count('dpct::queue_ptr stream)')==1 and f.count('cgh.parallel_for(')==1
    f=f.replace('dpct::queue_ptr stream)','dpct::queue_ptr stream, const sycl::event *dep=nullptr)')
    f=f.replace('cgh.parallel_for(', 'if(dep)cgh.depends_on(*dep);\n        cgh.parallel_for(')
    code=code.replace('#include "esimd.hpp"','#include "q8dep.hpp"')
    code=code.replace('if(direct)peer->ext_oneapi_submit_barrier({ready});\n        else peer->memcpy','if(!direct)peer->memcpy')
    assert 'peer->ext_oneapi_submit_barrier' not in code and code.count('pitch,ld,0,queue);')==3
    code=code.replace('pitch,ld,0,queue);','pitch,ld,0,queue,(queue==peer && direct)?&ready:nullptr);')
    code=code.replace('q4_balance_esimd','q4_dep_esimd')
    return code,header[:start]+f+header[stop:]

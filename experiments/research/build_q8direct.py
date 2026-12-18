from pathlib import Path
import shlex,subprocess,sys
p=Path(__file__).resolve().parent
tree=p.parents[1]/'qwen4-35b-a3b'
sub=Path('ggml/src/ggml-sycl')
cwd=tree/'build-indexer'/sub
src=tree/'llama-indexer'/sub
obj=Path('CMakeFiles/ggml-sycl.dir')
flags=[]
for line in (cwd/obj/'flags.make').read_text().splitlines():
    if line.startswith('CXX_'):flags+=shlex.split(line.split(' = ')[1])
compiler=shlex.split((cwd/obj/'link.txt').read_text())[0]
bins=tree/'build-indexer/bin'
name='q8remote' if '--remote' in sys.argv else 'q8packed' if '--packed' in sys.argv else 'q8split' if '--split' in sys.argv else 'q8scale' if '--scale' in sys.argv else 'q8direct'
s=(p/'q8chunk.cpp').read_text()
s=s[:s.index('    if(w->type')] + (p/(('q8split' if name in ('q8packed','q8remote') else name)+'.inc')).read_text()+s[s.index('    orig(ctx,w,x,y,a,b,q,out,lo,hi,n,padded'):]
s=s.replace('#include <dlfcn.h>','#include "element_wise.hpp"\n#include "quants.hpp"\n#include "vecdotq.hpp"\n#define ggml_sycl_esimd q4_direct_esimd\n#include "esimd.hpp"\n#undef ggml_sycl_esimd\n#include <dlfcn.h>')
s=s[:s.index('// Dispatch')]+s[s.index('void ggml_sycl_op_mul_mat_vec_q'):]
out=p/'build'/name
if name=='q8packed':
    s=s.replace('auto back=peer->ext_oneapi_memcpy2d(out+half,hi*4,scratch,half*4,half*4,n);',
                '''auto temp=reference+12288*16;
        auto back=peer->memcpy(temp,scratch,n*half*4);''').replace('64,12288*16,*stream','64,(12288+6144)*16,*stream')
    s=s.replace('stream->ext_oneapi_submit_barrier({back});','''stream->parallel_for(sycl::range<1>(n*half),back,[=](sycl::id<1> ix){
            int j=ix[0];
            out[(j/half)*hi+half+j%half]=temp[j];
        });''')
    assert 'ext_oneapi_memcpy2d' not in s and 'auto temp=reference' in s
if name=='q8remote':
    s=s.replace('peer=new sycl::queue','''GGML_ASSERT(d.ext_oneapi_can_access_peer(stream->get_device()));
                d.ext_oneapi_enable_peer_access(stream->get_device());
                peer=new sycl::queue''')
    s=s.replace('packed,scratch,half,peer','packed,out+half,hi,peer')
    s=s.replace('auto back=peer->ext_oneapi_memcpy2d(out+half,hi*4,scratch,half*4,half*4,n);',
        'auto back=peer->ext_oneapi_get_last_event().value();')
    s=s.replace('auto ready=stream->ext_oneapi_submit_barrier();','auto ready=stream->ext_oneapi_get_last_event().value();')
    s=s.replace('static float *scratch=nullptr,*reference=nullptr;', 'static float *reference=nullptr;')
    s=s.replace('scratch=sycl::aligned_alloc_device<float>(64,6144*16,*peer);','').replace('packed&&scratch&&reference','packed&&reference')
    assert 'scratch' not in s and 'out+half,hi,peer' in s and 'ext_oneapi_memcpy2d' not in s
if name in ('q8split','q8packed','q8remote'):
    s=s.replace('q4_direct_esimd','q4_split_esimd').replace('void ggml_sycl_op_mul_mat_vec_q(','''#include <map>
#include <cstring>
namespace q4_split_esimd {
struct PrimaryRows : xmx_traits_q8_0<false> {
    static ESIMD_INLINE ctx make(const void *vx,int nrows,int bpr,int row0){
        // The primary retains both halves, including the complete quant
        // plane that precedes scales. The peer owns a compact half.
        return xmx_traits_q8_0<false>::make(vx,2*nrows,bpr,row0);
    }
};
}
void ggml_sycl_op_mul_mat_vec_q(''')
if name=='q8scale':
    header=(src/'esimd.hpp').read_text()
    begin=header.index('        simd<uint32_t, 16> blk =',header.index('struct xmx_traits_q8_0'))
    end=header.index('        return s;',begin)
    header=header[:begin]+"""        simd<uint32_t,64> pairs=xmx_load_t<4,false>(c.dh,xmx_pitch(c.bpr,16),c.h,sb*4,c.row0);
        simd<sycl::half,128> halves=pairs.template bit_cast_view<sycl::half>();
#pragma unroll
        for(int j=0;j<8;++j){
            simd<sycl::half,16> scale=halves.template select<16,2>((j/2)*32+(j%2));
            s.d.v[j]=convert<float>(scale);
        }
"""+header[end:]
    out.with_suffix('.hpp').write_text(header)
    s=s.replace('#include "esimd.hpp"','#include "q8scale.hpp"').replace('q4_direct_esimd','q4_scale_esimd')
if '--balance' in sys.argv:
    from attention_balance import patch
    assert name=='q8remote' and '--reduce' not in sys.argv and '--short' not in sys.argv
    out=p/'build/q8balance'
    s=patch(s)
    if '--dependency' in sys.argv:
        from attention_balance import dependency
        out=p/'build/q8dep'
        s,header=dependency(s,(src/'esimd.hpp').read_text())
        out.with_suffix('.hpp').write_text(header)
if '--reduce' in sys.argv:
    assert name=='q8remote'
    out=p/'build/q8reduce'
    header=(src/'esimd.hpp').read_text()
    start=header.index('    if constexpr (KS > 1) {\n        slm_block_store<float, NC * NT>')
    end=header.index('\n}\n\n// KS_MAX',start)
    header=header[:start]+(p/'q8_reduce.inc').read_text()+header[end:]
    out.with_suffix('.hpp').write_text(header)
    s=s.replace('#include "esimd.hpp"','#include "q8reduce.hpp"').replace('q4_split_esimd','q4_reduce_esimd')
    s=s.replace('padded==2048 &&','padded==2048 && uintptr_t(out)%16==0 &&')
    for width,maxsplit in [(4,32),(8,32),(16,16)]:
        old=f'xmx_mul_mat_launch_ks<T,{width},{maxsplit},false>'
        assert s.count(old)==1
        s=s.replace(old,f'xmx_mul_mat_launch_ks<T,{width},8,false>')
    s=s.replace('if(first){\n            // Verify', '''static std::map<const char*,unsigned> checked;
        const unsigned bit=1u<<n;
        if(!(checked[a]&bit)){
            checked[a]|=bit;
            // Verify''').replace('stderr,"q4_q8split verified','stderr,first ? "q4_q8split verified %s rows=%ld width=%ld\\n" : "q4_reduce verified')
    assert 'checked[a]' in s and 'uintptr_t(out)%16' in s
if '--short' in sys.argv:
    assert name=='q8remote'
    out=p/'build/q8short'
    s=s.replace('n==4||n==8','(n>=2&&n<=4)||n==8')
    s=s.replace('if(n==4)xmx_mul_mat_launch_ks', '''if(n==2)xmx_mul_mat_launch<T,2,false>(weight,nullptr,input,dst,2048,half,n,pitch,ld,0,queue);
            else if(n==3)xmx_mul_mat_launch<T,3,false>(weight,nullptr,input,dst,2048,half,n,pitch,ld,0,queue);
            else if(n==4)xmx_mul_mat_launch_ks''')
    s=s.replace('if(first){\n            // Verify', '''static std::map<const char*,unsigned> validated;
        const unsigned bit=n<4 ? 1u<<n : 1u;
        if(first || !(validated[a]&bit)){
            validated[a]|=bit;
            // Verify''').replace('stderr,"q4_q8split verified', 'stderr,first ? "q4_q8split verified %s rows=%ld width=%ld\\n" : "q4_extra verified')
    assert 'validated[a]' in s and 'q4_extra verified' in s
if '--output' in sys.argv:
    assert out==p/'build/q8remote'
    out=p/'build/q8out'
    s=s.replace('q4_split_esimd','q4_output_esimd').replace('2048','4096')
    s=s.replace('(hi==12288 || hi==8192)', '''hi==2048 && (std::strstr(w->name,".ssm_out.weight") ||
       std::strstr(w->name,".attn_output.weight"))''')
    s=s.replace('n==4||n==8||(n>8&&n<=16)','n==4||n==8||n==12')
    s=s.replace('if(first){\n            // Verify', '''static std::map<const char*,unsigned> checked;
        const unsigned bit=1u<<n;
        if(!(checked[a]&bit)){
            checked[a]|=bit;
            // Verify''').replace('q4_q8split verified','q4_output verified')
    assert 'checked[a]' in s and 'hi==2048' in s and 'pitch=4096/' in s
if '--local-output' in sys.argv:
    assert out==p/'build/q8out'
    from output_local import localize
    out=p/'build/q8localout'
    s,header=localize(s,(src/'esimd.hpp').read_text(),(p/'q8_reduce.inc').read_text())
    out.with_suffix('.hpp').write_text(header)
if '--middle' in sys.argv:
    from middle_widths import extend
    assert out.name=='q8short'
    out=p/'build/q8middle'
    s=extend(s)
out.with_suffix('.cpp').write_text(s)
subprocess.run([compiler,*flags,'-I',src,'-shared',out.with_suffix('.cpp'),'-L',bins,'-lggml-sycl','-lggml-base','-Wl,-rpath,'+str(bins),'-o',out.with_suffix('.tmp')],cwd=cwd,check=True)
out.with_suffix('.tmp').replace(out.with_suffix('.so'))

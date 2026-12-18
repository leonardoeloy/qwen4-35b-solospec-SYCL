from pathlib import Path
import subprocess,sys
p=Path(__file__).resolve().parent
s=(p/'ffn.hpp').read_text()
s=s[:s.index('    static int count=')]+(p/'ranked.inc').read_text()
s=s.replace('input=alloc<sycl::half>(12*D);','input=alloc<sycl::half>(12*D+2*Max);')
s=s[:s.index('float *dst,int begin,int end)')]+'''float *dst,int *route,int count){
        GGML_ASSERT(ggml_sycl_build_mmid_schedule(route,32,count,'''+s.split('ggml_sycl_build_mmid_schedule(ids,32,end-begin,')[1]
variant='ranked'
if '--fusion' in sys.argv or '--pull' in sys.argv:sys.argv.extend(['--routes','--scatter'])
if '--routes' in sys.argv or '--scatter' in sys.argv:sys.argv.append('--dense')
if '--dense' in sys.argv:sys.argv.append('--token')
if '--remote' in sys.argv:
    variant='remote'
    s=s.replace('peer=new Engine(sycl::queue(q.get_context(),d,', '''GGML_ASSERT(d.ext_oneapi_can_access_peer(q.get_device()));
            d.ext_oneapi_enable_peer_access(q.get_device());
            peer=new Engine(sycl::queue(q.get_context(),d,''')
    assert 'ext_oneapi_enable_peer_access' in s
    s=s[:s.index('    peer->run(nt,copy.weights,peer->output,received,count);')]+(p/'remote_write.inc').read_text()
if '--pair' in sys.argv or '--token' in sys.argv:
    assert variant=='ranked'
    variant='pair'
    decl=(p/'pair.inc').read_text().split('{',1)[0]+';'
    s='#include <set>\n'+s.replace('namespace q4private',decl+'\nnamespace q4private',1)
    s=s.replace('struct Engine {','struct Engine {\n    std::set<const char*> checked;')
    before='        pack<false>(nt);gemm(w[0],H,D,gate);gemm(w[1],H,D,up);'
    assert s.count(before)==1
    s=s.replace(before,(p/'pair_check.inc').read_text())
if '--token' in sys.argv:
    variant='token'
    s=s.replace('    Engine(sycl::queue stream):q(stream){',(p/'token_pack.inc').read_text()+
        '    Engine(sycl::queue stream):q(stream){ slots=alloc<int>(Max*16);')
    s=s.replace('const mmid_row_mapping *map,int nt','const int *slots,int nt')
    s=s.replace('packed,gate,up,map,nt','packed,gate,up,slots,nt')
    s=s.replace('        pack<false>(nt);','        pack_tokens(nt);')
    s=s.replace('            gemm(w[0],H,D,gate);','            pack<false>(nt);gemm(w[0],H,D,gate);')
    assert s.count('pack_tokens(nt);')==1 and s.count('pack<false>(nt);')==1
if '--dense' in sys.argv:
    variant='dense'
    decl=(p/'dense_down.inc').read_text().split('{',1)[0]+';'
    s=s.replace('namespace q4private',decl+'\nnamespace q4private',1)
    s=s.replace('template<bool down> void pack','template<bool down,bool dense=false> void pack')
    s=s.replace('int dst=k*nt*32+', 'int dst=dense?k*(nt+16)+2*j:k*nt*32+')
    before='        pack<true>(nt);gemm(w[2],D,H,dst);'
    assert s.count(before)==1
    s=s.replace(before,(p/'dense_check.inc').read_text())
if '--routes' in sys.argv:
    variant='routepack'
    old=(p/'token_pack.inc').read_text()
    schedule='        GGML_ASSERT(ggml_sycl_build_mmid_schedule(route,32,count,8,nt/8,nt,map,tiles,offsets,&q));'
    assert s.count(old)==1 and s.count(schedule)==1
    s=s.replace(old,(p/'route_pack.inc').read_text()).replace(schedule,'')
    s=s.replace('pack_tokens(nt);','pack_routes(nt,route,count);')
    # Regenerate the reference schedule before both independent checks.
    for pattern in ('            pack<false>(nt);','            pack<true>(nt);'):
        assert s.count(pattern)==1
        s=s.replace(pattern,'    '+schedule+'\n'+pattern)
    s=s.replace('        pack<true,true>(nt);','        if(check)pack_routes(nt,route,count);\n        pack<true,true>(nt);')
    log=next(l for l in s.splitlines() if 'q4_dense verified bank=' in l)
    s=s.replace(log,log+'\n'+log.replace('q4_dense','q4_routes'))
if '--scatter' in sys.argv:
    assert variant in ('dense','routepack')
    variant='scatter'
    init='peer=new Engine(sycl::queue(q.get_context(),d,'
    assert s.count(init)==1
    s=s.replace(init,'''GGML_ASSERT(d.ext_oneapi_can_access_peer(q.get_device()));
            d.ext_oneapi_enable_peer_access(q.get_device());
            '''+init)
    ref=(p/'remote_write.inc').read_text().split('    static bool checked[40]={};')[1]
    s=s[:s.index('    peer->run(nt,copy.weights,peer->output,received,count);')]+(p/'scatter.inc').read_text()+ref
if '--fusion' in sys.argv or '--pull' in sys.argv:
    from fusion import generate
    variant='pull' if '--pull' in sys.argv else 'fusion'
    s=generate(s,variant=='pull')
out=p/'build'/variant
out.mkdir(exist_ok=True)
(out/(variant+'.hpp')).write_text(s)
subprocess.run([sys.executable,p/'build_ffn.py','--'+variant],check=True)

from pathlib import Path
import shlex, subprocess, sys
p=Path(__file__).resolve().parent
tree=p.parents[1]/'qwen4-35b-a3b'
sub=Path('ggml/src/ggml-sycl')
cwd=tree/'build-indexer'/sub
src=tree/'llama-indexer'/sub
obj=Path('CMakeFiles/ggml-sycl.dir')
variant='promptdense' if '--promptdense' in sys.argv else 'promptpack' if '--promptpack' in sys.argv else 'stagger' if '--stagger' in sys.argv else 'prefilltrace' if '--prefilltrace' in sys.argv else 'weightedpost' if '--weightedpost' in sys.argv else 'weighted' if '--weighted' in sys.argv else 'hcpost' if '--hcpost' in sys.argv else 'pull' if '--pull' in sys.argv else 'fusion' if '--fusion' in sys.argv else 'wide16' if '--wide16' in sys.argv else 'poolmask' if '--poolmask' in sys.argv else 'scatter' if '--scatter' in sys.argv else 'routepack' if '--routepack' in sys.argv else 'dense' if '--dense' in sys.argv else 'token' if '--token' in sys.argv else 'pair' if '--pair' in sys.argv else 'remote' if '--remote' in sys.argv else 'ranked' if '--ranked' in sys.argv else 'ffn'
transpose='--transpose' in sys.argv
split_prompt='--split-prompt' in sys.argv
local='--local-pack' in sys.argv
dual='--dual-pack' in sys.argv or local
if transpose or dual:assert variant=='promptdense' and not (dual and transpose)
if split_prompt:assert variant=='promptdense' and not (dual or transpose)
gate='--replay-gate' in sys.argv
window='--window' in sys.argv
rolling='--rolling-conv' in sys.argv or window or gate
replay_conv='--replay-conv' in sys.argv or rolling
gather='--replay-gather' in sys.argv or replay_conv
if gather:assert variant=='promptdense' and not (dual or transpose or split_prompt)
out=p/'build'/('windowgate' if gate and window else 'gate' if gate else 'window' if window else 'rollingconv' if rolling else 'replayconv' if replay_conv else 'replaygather' if gather else 'splitprompt' if split_prompt else 'localpack' if local else 'dualpack' if dual else 'transpose' if transpose else variant)
if '--layout' in sys.argv:
    assert gate and window and out.name=='windowgate'
    out=p/'build/layout'
if '--route-stage' in sys.argv:
    assert out.name=='layout'
    out=p/'build/routestage'
if '--route-clear' in sys.argv:
    assert out.name=='layout'
    out=p/'build/routeclear'
if '--expert-clock' in sys.argv:
    assert out.name=='layout'
    out=p/'build/expertclock'
if '--long-fusion' in sys.argv:
    assert out.name=='layout'
    out=p/'build/longfusion'
if '--store' in sys.argv:
    assert out.name=='layout'
    out=p/'build/store'
if '--shared-gate' in sys.argv:
    assert out.name=='longfusion'
    out=p/'build/sharedgate'
if '--shared-round' in sys.argv:
    assert out.name=='sharedgate'
    out=p/'build/sharedround'
if '--peer-rows' in sys.argv:
    assert out.name=='sharedround'
    out=p/'build/peerrows'
if '--row-trace' in sys.argv:
    assert out.name=='sharedround'
    out=p/'build/rowtrace'
if '--stage-sample' in sys.argv:
    assert out.name=='sharedround'
    out=p/('build/promptsample' if '--prompt-sample' in sys.argv else 'build/stagesample')
out.mkdir(exist_ok=True)
file='ggml-sycl.cpp'
s=(src/file).read_text()
marker='static void ggml_backend_sycl_graph_compute_impl('
hook='        const int nodes_to_skip = ggml_sycl_fuse(*sycl_ctx, cgraph, i);'
assert s.count(marker)==s.count(hook)==1
s=s.replace(marker,f'#include "{variant}.hpp"\n'+marker).replace(hook,'''        if (node->op==GGML_OP_MUL_MAT_ID && q4_ffn(*sycl_ctx,cgraph,i)) {
            i+=3;
            continue;
        }
'''+hook)
if variant=='prefilltrace':
    (out/'prefilltrace.hpp').write_text((p/'build/pull/pull.hpp').read_text()+(p/'prefill_trace.inc').read_text())
    a=s.index(marker)
    b=s.index('    ggml_sycl_conv_window_match conv_window;',a)
    c=s.index('        ggml_tensor * node = cgraph->nodes[i];',b)
    s=s[:b]+'''    static FILE *out=nullptr;
    if(!out && sycl_ctx->device==1 && std::getenv("Q4_PREFILL_LOG"))
        out=std::fopen(std::getenv("Q4_PREFILL_LOG"),"a");
    FILE *inspect=sycl_ctx->device==1 && cgraph->n_nodes>0 && out && !access(std::getenv("Q4_ARM"),F_OK)?out:nullptr;
    if(inspect)std::fprintf(inspect,"graph %d\\n",cgraph->n_nodes);
'''+s[b:c]+'''        q4_prefill_guard guard{sycl_ctx,cgraph,i,inspect};
'''+s[c:]
if variant in ('weighted','hcpost','weightedpost','stagger','promptpack','promptdense'):
    header=(p/'build/pull/pull.hpp').read_text()
    if '--expert-clock' in sys.argv:
        from expert_clock import patch
        header=patch(header)
    if '--route-clear' in sys.argv:
        from route_clear import patch
        header=patch(header)
    if '--route-stage' in sys.argv:
        from route_stage import patch
        header=patch(header)
    if variant in ('promptpack','promptdense'):
        header=header.replace('n<2||n>12||ctx.device','n<2||n>512||ctx.device')
        pos=header.index('    static Engine *main=')
        pack=(p/'prompt_pack.inc').read_text()
        if variant=='promptdense':
            from dense_prompt import producer
            pack=producer(pack)
            if '--layout' in sys.argv:
                from prompt_layout import patch
                pack=patch(pack)
            if transpose:
                start=pack.index('        auto pack=')
                end=pack.index('        auto project=',start)
                pack=pack[:start]+(p/'prompt_transpose.inc').read_text()+pack[end:]
                pack=pack.replace('q4_dense_prompt layer','q4_transpose_prompt layer')
        header=header[:pos]+pack+header[pos:]
    if split_prompt:
        from split_prompt import patch
        header=patch(header)
    if dual:
        from dual_pack import patch,local_pack
        header=local_pack(header) if local else patch(header)
    if variant=='stagger':
        begin=header.index('    peer->q.ext_oneapi_submit_barrier({ready});')
        end=header.index('    q.parallel_for(sycl::range<1>(nt*D),back',begin)
        header=header[:begin]+(p/'stagger.inc').read_text()+header[end:]
    if '--store' in sys.argv:
        header+=(p/'replay_store.inc').read_text()
        s=s.replace(hook,'''        if(node->op==GGML_OP_CPY){
            int skip=q4_store(*sycl_ctx,cgraph,i);
            if(skip){i+=skip;continue;}
        }
'''+hook)
    if gate:
        header+=(p/'replay_gate.inc').read_text()
        s=s.replace(hook,'''        if(node->op==GGML_OP_RMS_NORM){
            int skip=q4_gate(*sycl_ctx,cgraph,i);
            if(skip){i+=skip;continue;}
        }
'''+hook)
    if window:
        header+=(p/'replay_window.inc').read_text()
        s=s.replace(hook,'''        if(node->op==GGML_OP_CONCAT){
            int skip=q4_window(*sycl_ctx,cgraph,i);
            if(skip){i+=skip;continue;}
        }
'''+hook)
    if replay_conv:
        if rolling:header+='\n#define Q4_ROLL_CONV 1\n'
        header+=(p/'replay_conv.inc').read_text()
        s=s.replace(hook,'''        if(node->op==GGML_OP_CONT && q4_replay_conv(*sycl_ctx,cgraph,i)){
            i+=2;
            continue;
        }
'''+hook)
    if gather:
        header+=(p/'replay_gather.inc').read_text()
        s=s.replace(hook,'''        if(node->op==GGML_OP_GET_ROWS){
            int skipped=q4_replay_gather(*sycl_ctx,cgraph,i);
            if(skipped){i+=skipped;continue;}
        }
'''+hook)
    if '--long-fusion' in sys.argv:
        header+="""
static bool q4_long_enabled(int bit){
    static const auto mode=std::getenv("Q4_LONG_FUSION");
    return mode && (std::atoi(mode)&bit);
}
#define Q4_LONG_FUSION
"""
    if variant!='hcpost':header+=(p/'weighted.inc').read_text()
    if variant!='weighted':header+=(p/'hcpost.inc').read_text()
    if '--shared-gate' in sys.argv:
        if '--shared-round' in sys.argv:header+='\n#define Q4_SHARED_ROUND\n'
        header+=(p/'shared_gate.inc').read_text()
        s=s.replace(hook,'''        if(node->op==GGML_OP_UNARY){
            int skip=q4_shared_gate(*sycl_ctx,cgraph,i);
            if(skip){i+=skip;continue;}
        }
'''+hook)
    if '--peer-rows' in sys.argv:
        from peer_rows import transform
        header=transform(header)
    (out/(variant+'.hpp')).write_text(header)
if variant in ('weighted','weightedpost','stagger','promptpack','promptdense'):
    s=s.replace(hook,'''        if(node->op==GGML_OP_MUL && q4_weighted(*sycl_ctx,cgraph,i)){
            i+=15;
            continue;
        }
'''+hook)
if variant in ('hcpost','weightedpost','stagger','promptpack','promptdense'):
    s=s.replace(hook,'''        if(node->op==GGML_OP_UNARY && q4_post(*sycl_ctx,cgraph,i)){
            i+=2;
            continue;
        }
'''+hook)
if variant=='wide16':
    header=(p/'build/dense/dense.hpp').read_text()
    for old,new in [('Max=96','Max=128'),('12*D','16*D'),('nt<=12*8','nt<=16*8'),('n>12','n>16'),
                    ('std::set<const char*> checked;', 'std::set<const char*> ordinary,full;'),
                    ('const bool check=checked.insert', 'auto &checked=nt==128?full:ordinary;\n        const bool check=checked.insert')]:
        assert header.count(old)==1,old
        header=header.replace(old,new)
    for label in ('pair','dense'):
        old='"q4_'+label+' verified bank='
        assert header.count(old)==1
        header=header.replace(old,'nt==128?"q4_'+label+'16 verified bank=%zu nt=%d\\n":'+old)
    (out/'wide16.hpp').write_text(header)
if variant=='poolmask':
    (out/'poolmask.hpp').write_text((p/'build/dense/dense.hpp').read_text())
    anchor='static void ggml_sycl_op_top_k('
    assert s.count(anchor)==1 and s.count('case GGML_OP_TOP_K:')==2
    s=s.replace(anchor,'#include <set>\n'+(p/'pool_mask.inc').read_text()+anchor)
    s=s.replace('case GGML_OP_TOP_K: {','case GGML_OP_TOP_K_MASK: return q4_mask_supported(op);\n        case GGML_OP_TOP_K: {')
    s=s.replace('case GGML_OP_TOP_K:\n','case GGML_OP_TOP_K_MASK: q4_mask(ctx,dst); break;\n        case GGML_OP_TOP_K:\n')
    assert s.count('case GGML_OP_TOP_K_MASK:')==2
if '--row-trace' in sys.argv:
    tag='        // Run the window and cache updates at the convolution.'
    assert s.count(tag)==1 and s.count(marker)==1
    s=s.replace(marker,(p/'row_trace.inc').read_text()+marker)
    s=s.replace(tag,'        static row_trace_probe probe; probe.step(*sycl_ctx,node,i);\n'+tag)
if '--stage-sample' in sys.argv:
    before='        if (node->op==GGML_OP_MUL_MAT_ID && q4_ffn'
    after='            int skip=q4_shared_gate(*sycl_ctx,cgraph,i);'
    assert s.count(before)==s.count(after)==1
    sampler=(p/'stage_sample.inc').read_text()
    if '--prompt-sample' in sys.argv:
        assert sampler.count('node->ne[1]==4')==2
        sampler=sampler.replace('node->ne[1]==4','node->ne[1]>128&&node->ne[1]<=512').replace('&&l%10==turn%10','')
    s=s.replace(marker,sampler+marker)
    s=s.replace(before,'        static q4_stage_sample sample; sample.step(*sycl_ctx,node);\n'+before)
    s=s.replace(after,after+'\n            if(skip)sample.end(*sycl_ctx);')
(out/file).write_text(s)
flags=[]
for line in (cwd/obj/'flags.make').read_text().splitlines():
    if line.startswith('CXX_'): flags+=shlex.split(line.split(' = ')[1])
cmd=shlex.split((cwd/obj/'link.txt').read_text())
subprocess.run([cmd[0],*flags,'-I',src,'-I',p,'-c',out/file,'-o',out/'ffn.o'],cwd=cwd,check=True)
cmd[cmd.index(str(obj/(file+'.o')))]=out/'ffn.o'
cmd[cmd.index(str(obj/'fused-gemm-esimd.cpp.o'))]=p/'build/reuse/kernel.o'
if variant=='promptdense':
    cmd[cmd.index(p/'build/reuse/kernel.o')]=p/'build/promptdense/kernel.o'
if variant=='promptpack':
    cmd[cmd.index(p/'build/reuse/kernel.o')]=p/'build/prompt-q6/kernel.o'
if variant in ('stagger','promptpack','promptdense'):
    cmd.insert(cmd.index(out/'ffn.o'),p/('build/shortexpert/pair.o' if '--peer-rows' in sys.argv or '--prompt-sample' in sys.argv or '--row-trace' in sys.argv else 'build/post-blocksteps/pair.o'))
if variant in ('routepack','scatter','poolmask','wide16','fusion','pull','hcpost','weighted','weightedpost','prefilltrace'):
    # Exactly the same dense and paired ESIMD kernels. Only SYCL routing changes.
    cmd.insert(cmd.index(out/'ffn.o'),p/'build/dense/pair.o')
if variant in ('pair','token','dense'):
    k=(p/'build/reuse/fused-gemm-esimd.cpp').read_text().split("// the weights' surfaces:")[0]
    if variant=='dense':
        down=k[k.index('template <typename block_q_t, int KS, typename T, bool AOS, typename A> struct grouped_gemm_esimd_kernel'):]
        down=down.replace('grouped_gemm_esimd_kernel','q4_dense_kernel')
        start=down.index('            // Each ESIMD work group')
        end=down.index('\n        }',start)
        down=down[:start]+'            run<1>(it);'+down[end:]
        down=down.replace('constexpr int BN = GGML_SYCL_GROUPED_GEMM_BN;', 'constexpr int BN = 16;')
        down=down.replace('const int b0 = t * BN;', 'const int b0 = tile.n0;')
        assert 'const int b0 = tile.n0;' in down
    k=k.replace('grouped_gemm_esimd_kernel','q4_pair_kernel')
    def change(a,b):
        global k
        assert k.count(a)==1,a
        k=k.replace(a,b)
    change('         dst_rows;','         dst_rows;\n    const char *up; char *up_out;')
    change('tiles[it.get_global_id(0) / (M / A::MR)]','tiles[(it.get_global_id(0)/2) / (M / A::MR)]')
    change('const int gid     = it.get_global_id(0);','const bool second=it.get_global_id(0)&1; const int gid=it.get_global_id(0)/2;')
    change('(const uint8_t *) src0_dd + (size_t) tile.expert','(const uint8_t *) (second?up:src0_dd) + (size_t) tile.expert')
    change('(dst_rows.base + (size_t) r1[c]', '((second?up_out:dst_rows.base) + (size_t) r1[c]')
    wrapper=(p/'pair.inc').read_text()
    if variant in ('token','dense'):
        # With the full input reused, every tile uses columns 0..15.
        # Precompute each tile's output slots once, outside the ESIMD loop.
        change('char *up_out;', 'char *up_out; const int *slots;')
        start=k.index('            // Each ESIMD work group')
        end=k.index('\n        }',start)
        k=k[:start]+'            run<1>(it);'+k[end:]
        change('const int b0 = t * BN;', 'const int b0 = 0;')
        start=k.index('        const int          ncols = tile.n1')
        end=k.index('        // One k step',start)
        k=k[:start]+'''        simd<int32_t,16> r1=block_load<int32_t,16>(slots + t*16,element_aligned_tag{});
'''+k[end:]
        change('if (dst_rows.map) {','if (slots) {')
        change('if (c >= ncols)', 'if (r1[c]<0)')
        change('i2[c] * dst_rows.nb2','c * dst_rows.nb2')
        wrapper=wrapper.replace('const mmid_row_mapping *map,int nt','const int *slots,int nt').replace(
            'const_cast<mmid_row_mapping*>(map)','nullptr').replace('512,nt*32,2048','512,16,2048').replace('up,(char*)u}', 'up,(char*)u,slots}')
    if variant=='dense':k+=down+(p/'dense_down.inc').read_text()
    (out/'pair.cpp').write_text(k+wrapper)
    subprocess.run([cmd[0],*flags,'-I',src,'-c',out/'pair.cpp','-o',out/'pair.o'],cwd=cwd,check=True)
    cmd.insert(cmd.index(out/'ffn.o'),out/'pair.o')
cmd[cmd.index('-o')+1]=out/'libggml-sycl.so.1.tmp'
subprocess.run([x for x in cmd if not str(x).startswith('-Wl,--dependency-file')],cwd=cwd,check=True)
(out/'libggml-sycl.so.1.tmp').replace(out/'libggml-sycl.so.1')

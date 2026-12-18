"""Resolve input/output aliasing for verifier MoE routing using private logits."""
from pathlib import Path
import shlex,subprocess,sys
p=Path(__file__).resolve().parent
tree=p.parents[1]/'qwen4-35b-a3b'
sub=Path('ggml/src/ggml-sycl')
cwd=tree/'build-indexer'/sub
src=tree/'llama-indexer'/sub
obj=Path('CMakeFiles/ggml-sycl.dir')
trace='--trace' in sys.argv
wide='--wide' in sys.argv
assert not (wide and trace)
out=p/'build'/('routetrace' if trace else 'routewide' if wide else 'routeconsistent')
out.mkdir(exist_ok=True)
s=(src/'topk-moe.cpp').read_text()
a=s.index('    } else if (!args.norm && !args.prob_bias) {')
s=s[:a]+r'''
        // The ordinary path already returned for safe non-aliasing graphs.
        // This no-bias normalization chain has exactly one external input.
        int layer=-1;
        const int n=logits->ne[1];
        if(ctx.device==1 && args.norm && !args.sigmoid && !args.scale &&
           n>=2 && n<=12 && logits->ne[0]==256 && ggml_nelements(logits)==256*n &&
           weights->ne[1]==8 && ggml_nelements(weights)==8*n &&
           sscanf(logits->name,"ffn_moe_logits-%d",&layer)==1 && layer>=0 && layer<40 &&
           ggml_can_fuse_subgraph(cgraph,i,ops.size(),ops.data(),out_nodes,2) &&
           ggml_sycl_should_use_topk_moe(node,weights,logits,ids)){
            uintptr_t w=(uintptr_t)weights->data,id=(uintptr_t)ids->data;
            if(w+ggml_nbytes(weights)>id && id+ggml_nbytes(ids)>w)return 0;
            ggml_sycl_pool_alloc<float> snapshot(ctx.pool(),256*n);
            ggml_tensor view=*logits;
            view.data=snapshot.get();
            ctx.stream()->memcpy(view.data,logits->data,256*n*sizeof(float));
            ggml_sycl_op_topk_moe(ctx,&view,weights,ids,clamp,scale,args);
            static bool seen[13][40]={};
            if(!seen[n][layer]){
                std::fprintf(stderr,"q4_route_snapshot width=%d layer=%d\n",n,layer);
                seen[n][layer]=true;
            }
            return (int)ops.size()-1;
        }
''' +s[a:]
if not trace:
    # Match the four-row graph. The last two layers already use the
    # unfused route at both widths. Keep all other widths untouched.
    s=s.replace('n>=2 && n<=12 && logits->ne[0]==256','n==8 && logits->ne[0]==256')
    s=s.replace('layer>=0 && layer<40 &&','layer>=0 && layer<38 &&')
    assert 'layer>=0 && layer<38 &&' in s and 'n==8 && logits->ne[0]==256' in s
if wide:
    s=s.replace('n==8 && logits->ne[0]==256','(n==8||n==12) && logits->ne[0]==256')
(out/'route.cpp').write_text('#include <cstdio>\n'+s)
flags=[]
for line in (cwd/obj/'flags.make').read_text().splitlines():
    if line.startswith('CXX_'):flags+=shlex.split(line.split(' = ')[1])
cmd=shlex.split((cwd/obj/'link.txt').read_text())
subprocess.run([cmd[0],*flags,'-I',src,'-c',out/'route.cpp','-o',out/'route.o'],cwd=cwd,check=True)
ffn=p/'build'/('rowtrace' if trace else 'sharedround')/'ffn.o'
for name,path in [('ggml-sycl.cpp',ffn),('fused-gemm-esimd.cpp',p/'build/promptdense/kernel.o'),('topk-moe.cpp',out/'route.o')]:
    cmd[cmd.index(str(obj/(name+'.o')))]=path
cmd.insert(cmd.index(ffn),p/'build/shortexpert/pair.o')
cmd[cmd.index('-o')+1]=out/'libggml-sycl.so.1.tmp'
subprocess.run([x for x in cmd if not str(x).startswith('-Wl,--dependency-file')],cwd=cwd,check=True)
(out/'libggml-sycl.so.1.tmp').replace(out/'libggml-sycl.so.1')

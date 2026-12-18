"""Private model graph for queries whose entire pool set fits in top-k."""
from pathlib import Path
import shlex,subprocess
P=Path(__file__).resolve().parent
root=P.parents[1]/'qwen4-35b-a3b'
cwd=root/'build-indexer/src'
obj=Path('CMakeFiles/llama.dir')
src=root/'llama-indexer/src/models/qwen4exp.cpp'
out=P/'build/allpools'
out.mkdir(exist_ok=True)
code=src.read_text()
marker='    ggml_tensor * pooled = kpool_cache.gather_pooled(inp_kpool->pool_cells);'
assert code.count(marker)==1
start=code.index('    ggml_tensor * q = build_lora_mm(model.layers[il].index_q_proj',code.index(marker))
end=code.index('    cb(top_k, "indexer_top_k", il);',start)
rank=code[start:end]
limit='    const int64_t n_top_pool = std::min<int64_t>(n_pool, hparams.indexer_top_k / kpool);'
assert rank.count(limit)==1
rank=rank.replace(limit,'').replace('ggml_tensor * score =','score =').replace('ggml_tensor * top_k =','top_k =')
code=code[:start]+limit+r'''
    ggml_tensor * score;
    ggml_tensor * top_k;
    if (n_pool > 0 && n_pool == n_top_pool && ubatch.n_seqs == 1) {
        // Keep the pool read and write dependencies and the QSA mask.
        ggml_build_forward_expand(gf, pooled);
        score=ggml_cast(ctx0, inp_kpool->pool_mask, GGML_TYPE_F32);
        auto ids=ggml_cast(ctx0,ggml_arange(ctx0,0,float(n_pool),1),GGML_TYPE_I32);
        top_k=ggml_repeat_4d(ctx0,ids,n_pool,n_tokens,1,1);
        static thread_local bool logged[2]={};
        const int draft=il>=40;
        if (!logged[draft]) {
            fprintf(stderr,"q4_allpools active draft=%d pools=%lld limit=%d\n",draft,(long long)n_pool,(int)(hparams.indexer_top_k/kpool));
            logged[draft]=true;
        }
    } else {
'''+rank+'    }\n'+code[end:]
(out/src.name).write_text(code)
unit,=[p for p in (cwd/obj/'Unity').glob('*.cxx') if str(src) in p.read_text()]
(out/unit.name).write_text(unit.read_text().replace(str(src),str(out/src.name)))
flags=[]
for line in (cwd/obj/'flags.make').read_text().splitlines():
    if line.startswith('CXX_'):flags+=shlex.split(line.split(' = ')[1])
cmd=shlex.split((cwd/obj/'link.txt').read_text())
subprocess.run([cmd[0],*flags,'-I',src.parent,'-c',out/unit.name,'-o',out/'graph.o'],cwd=cwd,check=True)
cmd[cmd.index(str(unit.relative_to(cwd))+'.o')]=out/'graph.o'
cmd[cmd.index('-o')+1]=out/'libllama.so.tmp'
subprocess.run([x for x in cmd if not str(x).startswith('-Wl,--dependency-file')],cwd=cwd,check=True)
(out/'libllama.so.tmp').replace(out/'libllama.so.1')

"""Test coalescing message spans while preserving final checkpoint geometry."""
import subprocess,shlex,sys
from pathlib import Path
p=Path(__file__).resolve().parent
root=p.parents[1]/'qwen4-35b-a3b'
sub=Path('tools/server')
src=root/'llama-indexer'/sub
cwd=root/'build-indexer'/sub
obj=Path('CMakeFiles/server-context.dir')
wide='--wide' in sys.argv
out=p/('build/wide' if wide else 'build/prefill')
out.mkdir(exist_ok=True,parents=True)
code=(src/'server-context.cpp').read_text()
if wide:
    # The last four prompt tokens normally run a second forward pass.
    # Merge them only if the preceding chunk already exceeds XMX width,
    # leaving the cached path and all long/chunked inputs unchanged.
    marker='bool do_checkpoint = params_base.n_ctx_checkpoints > 0;'
    assert code.count(marker)==1
    code='#include <cstdlib>\n'+code.replace(marker,marker+'''
                    const char * limit = std::getenv("GGML_SYCL_XMX_MAX_COLS");
                    const int max_cols = limit ? std::atoi(limit) : 80;
                    if (do_checkpoint && !slot.task->params.cache_prompt &&
                        !input_tokens.has_mtmd && slot.prompt.n_tokens() == 0 &&
                        slot.task->n_tokens() <= n_ubatch && max_cols > 0 &&
                        slot.task->n_tokens() > max_cols + 4) {
                        do_checkpoint = false;
                        SLT_INF(slot, "q4_wide_prefill n=%d\\n", (int)slot.task->n_tokens());
                    }''')
before='if (do_checkpoint && spans.is_user_start(slot.prompt.n_tokens()))'
assert code.count(before)==1
(out/'server-context.cpp').write_text(code.replace(before,'if (do_checkpoint && slot.task->params.cache_prompt && spans.is_user_start(slot.prompt.n_tokens()))'))
flags=[]
for line in (cwd/obj/'flags.make').read_text().splitlines():
    if line.startswith('CXX_'): flags+=shlex.split(line.split(' = ')[1])
link=shlex.split((cwd/'CMakeFiles/llama-server-impl.dir/link.txt').read_text())
def run(args):subprocess.run(args,cwd=cwd,check=True)
run([link[0],*flags,'-I',src,'-c',out/'server-context.cpp','-o',out/'server-context.cpp.o'])
link.insert(link.index('libserver-context.a'),out/'server-context.cpp.o')
link[link.index('-o')+1]=out/'libllama-server-impl.so'
run([x for x in link if not str(x).startswith('-Wl,--dependency-file')])

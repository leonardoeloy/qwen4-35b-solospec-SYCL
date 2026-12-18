from pathlib import Path
import subprocess,shlex
p=Path(__file__).resolve().parent
tree=p.parents[1]/'qwen4-35b-a3b'
sub=Path('ggml/src/ggml-sycl')
cwd=tree/'build-indexer'/sub
src=tree/'llama-indexer'/sub
obj=Path('CMakeFiles/ggml-sycl.dir')
file='fused-gemm-esimd.cpp'
code=(p/'build/reuse'/file).read_text()
def patch(a,b):
    global code
    assert code.count(a)==1,a
    code=code.replace(a,b)
patch('template <int MR, bool L2D> struct slice','template <int MR, bool L2D, bool Transpose=false> struct slice')
patch('return load_2d<uint32_t, W, MR>(', 'return load_2d<uint32_t, W, MR, 1, Transpose, false>(')
marker='                if (tile.n1 - tile.n0 <= A::NW) {'
patch(marker,'''                if constexpr (!AOS && A::MR==16 && std::is_same_v<T, sycl::half>) {
                    if (tile.n1-tile.n0<=4) {
                        skinny<4>(it);
                        return;
                    }
                }
'''+marker)
marker='    template<int NT> ESIMD_INLINE void run('
patch(marker,(p/'skinny.hpp').read_text()+marker)
import sys
out=p/'build/skinny'
if '--gate' in sys.argv:
    patch('if (tile.n1-tile.n0<=4)', 'if (M==512 && K==2048 && tile.n1-tile.n0<=3)')
    out=p/'build/skinny_gate'
out.mkdir(exist_ok=True)
(out/file).write_text(code)
flags=[]
for line in (cwd/obj/'flags.make').read_text().splitlines():
    if line.startswith('CXX_'): flags+=shlex.split(line.split(' = ')[1])
cmd=shlex.split((cwd/obj/'link.txt').read_text())
subprocess.run([cmd[0],*flags,'-I',src,'-c',out/file,'-o',out/'kernel.o'],cwd=cwd,check=True)
cmd[cmd.index(str(obj/(file+'.o')))]=out/'kernel.o'
cmd[cmd.index('-o')+1]=out/'libggml-sycl.so.1.tmp'
subprocess.run([x for x in cmd if not str(x).startswith('-Wl,--dependency-file')],cwd=cwd,check=True)
(out/'libggml-sycl.so.1.tmp').replace(out/'libggml-sycl.so.1')

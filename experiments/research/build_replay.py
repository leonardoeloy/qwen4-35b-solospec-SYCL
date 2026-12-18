from pathlib import Path
import shlex,subprocess,sys
p=Path(__file__).resolve().parent
tree=p.parents[1]/'qwen4-35b-a3b'
sub=Path('ggml/src/ggml-sycl')
cwd=tree/'build-indexer'/sub
src=tree/'llama-indexer'/sub
obj=Path('CMakeFiles/ggml-sycl.dir')
online='--online' in sys.argv
flags=['-DONLINE_ROUTE'] if online else []
for line in (cwd/obj/'flags.make').read_text().splitlines():
    if line.startswith('CXX_'):flags+=shlex.split(line.split(' = ')[1])
compiler=shlex.split((cwd/obj/'link.txt').read_text())[0]
bins=tree/'build-indexer/bin'
subprocess.run([compiler,*flags,'-I',src,p/'replay.cpp','-L',bins,'-lggml-sycl','-lggml-base','-Wl,-rpath,'+str(bins),'-o',p/('build/online' if online else 'build/replay')],cwd=cwd,check=True)

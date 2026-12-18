from pathlib import Path
import shlex,subprocess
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
subprocess.run([compiler,*flags,'-I',src,'-shared',p/'q8chunk.cpp','-L',bins,'-lggml-sycl','-lggml-base','-Wl,-rpath,'+str(bins),'-o',p/'build/q8chunk.so'],cwd=cwd,check=True)

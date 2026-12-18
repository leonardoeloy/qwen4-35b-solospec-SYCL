"""Link the Qwen worker separately, reusing a completed Unix Makefiles build."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess

root = Path(__file__).resolve().parents[1]
work = root / "work"
src = root / "runtime/src"
overlay = work / "overlay"
out = work / "release"
parser = argparse.ArgumentParser()
parser.add_argument("--base", type=Path, default=work / "build", help="existing matching CMake build")
args = parser.parse_args()
base = args.base.resolve()
bins = base / "bin"
dnnl = Path(os.environ["DNNL_ROOT"]).resolve()
if not (bins / "llama-server").is_file():
    raise SystemExit("Build the pinned llama-server first")
out.mkdir(exist_ok=True)
obj = work / "obj"
obj.mkdir(exist_ok=True)


class Target:
    def __init__(self, folder, name):
        self.cwd = base / folder
        self.folder = Path(folder)
        self.rel = Path("CMakeFiles") / (name + ".dir")
        self.meta = self.cwd / self.rel
        self.link = shlex.split((self.meta / "link.txt").read_text()) if (self.meta / "link.txt").exists() else []
        self.flags = []
        for line in (self.meta / "flags.make").read_text().splitlines():
            if line.startswith("CXX_"):
                self.flags.extend(shlex.split(line.split(" = ", 1)[1]))
        self.flags.extend(["-I", src, "-I", work / "llama" / folder])

    def compile(self, source, *flags):
        dest = obj / (source.name + ".o")
        subprocess.run([self.link[0], *self.flags, *flags, "-c", source, "-o", dest],
                       cwd=self.cwd, check=True)
        return dest

    def shared(self, name, changes, extra=()):
        cmd = [x for x in self.link if not x.startswith("-Wl,--dependency-file")]
        for file, flags in changes.items():
            pos = cmd.index(str(self.rel / (file + ".o")))
            cmd[pos] = self.compile(overlay / self.folder / file, *flags)
        for before, item in extra:
            cmd.insert(cmd.index(before), item)
        tmp = out / (name + ".tmp")
        cmd[cmd.index("-o")+1] = tmp
        subprocess.run(cmd, cwd=self.cwd, check=True)
        tmp.replace(out / name)


gpu = Target("ggml/src/ggml-sycl", "ggml-sycl")
gpu.shared("libggml-sycl.so.1", {"ggml-sycl.cpp": [], "fused-gemm-esimd.cpp": []},
           [(obj / "ggml-sycl.cpp.o", gpu.compile(src / "pair.cpp"))])
Target("common", "llama-common").shared("libllama-common.so.1",
    {"sampling.cpp": ["-mavx512f"], "speculative.cpp": []})
server = Target("tools/server", "llama-server-impl")
server.shared("router.so", {"server-models.cpp": []})
context = Target("tools/server", "server-context")
context.link = server.link
server.shared("libllama-server-impl.so", {},
              [("libserver-context.a", context.compile(overlay / "tools/server/server-context.cpp"))])
for name in ("q8direct", "q8short", "headshort", "vocab"):
    subprocess.run([gpu.link[0], *gpu.flags, "-shared", src / (name + ".cpp"),
                    "-L", bins, "-lggml-sycl", "-lggml-base", "-Wl,-rpath," + str(bins),
                    "-o", out / (name + ".so")], cwd=gpu.cwd, check=True)
subprocess.run(["gcc", "-O2", "-Wall", "-Werror", "-shared", "-fPIC",
                "-I", dnnl / "include", src / "deterministic.c", "-o", out / "deterministic.so",
                "-ldl", "-pthread"], check=True)
order = json.loads((root / "runtime/ranking.json").read_text())
if len(order) != 40 or any(sorted(row) != list(range(256)) for row in order):
    raise ValueError("Invalid expert ranking")
data = b"".join(map(bytes, order))
if hashlib.sha256(data).hexdigest() != "36533f2139572e5fa279c6dfc25a6350b6f2125a229d10bed87c5ab4159297dc":
    raise ValueError("Unexpected expert ranking")
(out / "order.bin").write_bytes(data)
(work / "base-path").write_text(str(base))

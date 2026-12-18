# Qwen4 on two Intel Arc Pro B70s

Single-request inference for Qwen4-35B-A3B UD-Q6_K_XL using a pinned llama.cpp SYCL build. The worker retains multi-token prediction (MTP), chooses proposal length dynamically and splits work between two GPUs. The router selects the optimized worker for one model alias. The target keeps its original weights.

On the December 18, 2026 restart test, the minimum measured speedup across the frozen benchmark was **1.84×**. The geometric mean decode speedup across five text tasks was **2.56×**. The research goal of 4× across workloads remains open. One 131,072-token slot was validated separately. The research scheduler is paused.

[![Watch the 53-second animation about adaptive MTP on two Intel Arc Pro B70 GPUs](docs/media/Qwen4-dual-B70.png)][animation]

[Watch the animation][animation] (53 seconds, silent, 1080p) to see how the draft length changes, how Qwen4 checks each proposal, and how the two GPUs share expert computations.

[animation]: https://raw.githubusercontent.com/leonardoeloy/qwen4-35b-solospec-SYCL/master/docs/media/Qwen4-dual-B70.mp4

| Workload | Baseline tokens/s | Optimized tokens/s | End-to-end speedup |
|---|---:|---:|---:|
| Original prose | 68.6 | 127.5 | 1.84× |
| Original code | 80.6 | 152.3 | 1.86× |
| Structured output | 106.4 | 301.5 | 2.42× |
| Edit | 110.8 | 370.0 | 2.89× |
| Copy | 114.2 | 375.1 | 2.79× |

The baseline was the same Q6 target with a Q8 MTP draft at depth three. The table uses greedy synthetic prompts. Tool workflows are measured separately. See [findings and limits](docs/findings.md) and [the archived lab notebook](docs/lab-notebook.md).

## Verify the recorded results

Run from the repository root with Python 3.11 or newer. The first command reads only the stored synthetic samples. The tests also use NumPy.

    python3 tools/check_evidence.py
    python3 -m unittest discover -s experiments/research -q

## Build on Linux

The tested system used two Intel Arc Pro B70 GPUs with peer access, an AVX-512F CPU, Intel oneAPI 2026.0 (icx and icpx), oneDNN 2026.1, and the Intel Level Zero driver. Check that both GPUs are visible with sycl-ls. The CPU hosts per-layer token embeddings. Allow room for about 51 GiB of input weights plus the source tree, object files, libraries and derived draft. Use a local path without spaces or colons. Install Git, GNU patch, Make, CMake, GCC, OpenSSL development headers and Python with venv support.

Use a clean checkout. Replace the two example paths below with your oneDNN installation and model directory. Keep this shell environment for both the build and server.

    source /opt/intel/oneapi/setvars.sh
    export DNNL_ROOT=/opt/intel/oneapi/dnnl/2026.1
    export LD_LIBRARY_PATH="$DNNL_ROOT/lib:${LD_LIBRARY_PATH:-}"
    export MODELS=/path/to/models
    python3 -m venv .venv
    source .venv/bin/activate
    python -m pip install numpy tqdm pyyaml requests
    bash tools/prepare.sh
    bash tools/base.sh
    python tools/build.py
    python tools/draft.py

Obtain the compatible files separately from [the Unsloth GGUF repository](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) and observe the model terms. Expected layout under MODELS follows.

    UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf
    UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf
    MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf

prepare.sh fetches the commit in runtime/upstream.commit, applies base.patch and prepares separate overlay files. LLAMA_REPO can point to a local clone. base.sh uses Unix Makefiles because the overlay linker consumes flags.make and link.txt. build.py creates isolated libraries in work/release. draft.py converts only the MTP output projection to Q4_0 and checks all other tensors. It refuses to overwrite an existing draft. Use a fresh work directory for a clean rebuild.

## Serve and compare

Use an idle pair of GPUs. Run one server at a time. The launcher binds to 127.0.0.1 on port 18081 by default without authentication. Keep it local. The alias is qwen4-35b-a3b-q6-sycl-128k. The router loads the model on demand. Neither launcher touches systemd.

1. Run `bash tools/serve.sh baseline`. In a second terminal in the repository, run `.venv/bin/python tools/benchmark.py work/control`.
2. After requests finish, exit the baseline server with Ctrl+C. Run `bash tools/serve.sh optimized`. In the second terminal run `.venv/bin/python tools/benchmark.py work/candidate --base work/control --audit --capacity`.
3. Read work/candidate/summary.json. Check both parity fields, tool correctness, audit counts, truncation and retrieval. Restart the optimized process and repeat with a new output directory to confirm. To roll back, drain the optimized server and launch baseline again.

Use PORT on the launcher and --port on the benchmark to change the port. The benchmark sends synthetic local requests, including simulated tool calls. It never contacts a real calendar or shopping service.

## What's included

- [Runtime](runtime) contains the deployable source overlay, expert ranking, learned stop data and launch presets.
- [Evidence](evidence) contains original measurements, selected aggregate fields for 354 trial records and the historical release checksums. Paths and builds affect binary hashes.
- [Experiments](experiments) preserves the pilot, kernel generators, diagnostics, search policy and tests. Host service control is disabled in the snapshot. The original logs, VM messaging integration, model files, credentials and machine-specific deployment configuration are excluded.
- [Recovery and future changes](docs/maintenance.md) describes how to protect the verified release.
- [Third-party notices](NOTICE.md) cover provenance. No independent license has been chosen for original contributions.

The packaged overlays were rebuilt against the existing matching CMake build. The six patched source files matched the deployed source, the worker loaded for a version check, and the generated draft matched its historical digest. The published performance numbers come from the original deployment. A clean-machine build and live run of this portable launcher remain unverified.

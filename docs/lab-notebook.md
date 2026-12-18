> Historical research log. Commands refer to the original lab. See the root README for portable use.

# Dual B70 Qwen4 research

## Production release on December 18, 2026

Release `37df153d7231` serves the existing Qwen4 alias using trial `cc2733dcd4a0` and adaptive MTP up to 11 tokens.

The baseline is production Q6 with Q8 MTP depth 3. base.jsonl and hold.jsonl contain three rounds each. Each cold configuration gets one warm-up, then sequential greedy requests with prompt cache disabled. The exploratory screen uses round zero. A minimum speed ratio of 1.10 with identical output triggers three rounds. A 4x minimum on those rounds triggers the alternate prompts. Ratios include both median decode tokens per second and inverse median request latency per task. Exact token and text checks are deliberately strict. The holdout agent baseline varies in JSON formatting across rounds, so an equivalent response can fail exact matching.

These short synthetic prompts cover original prose and code, structured task output, a rename and verbatim copying. The slot holds 131072 tokens. Long-context performance, tool execution, sampled quality, and real the agent gateway traffic need separate confirmation before any deployment. Logs and outputs live under trials/<config hash>. Re-running q4bench.py is unnecessary and will refuse to overwrite captured data.

## Verifier cost diagnostic

Compile with `g++ -O3 -shared -fPIC diagnostic.cpp -o diagnostic.so`. The dedicated `run.sh --probe` invocation injects that library into an isolated test server. It replaces the n-gram proposal function with replay of previously captured greedy output. It never replaces verification or sampling. Check `python3 probe_report.py` for acceptance and elapsed time. Only rows with full acceptance and identical output describe successful replay. These are engineering diagnostics, excluded from search ranking and pass criteria. Actual proposal generation costs extra. Requests that diverge cannot be used to estimate perfect acceptance. The 64-token setting is the longest tested, not an absolute limit.

## Warm controls and AVX-512

Trial a57c96b6b3e7 repeats production settings after restart. The first-pass minimum ratio was 0.911 and the warm minimum was 0.995. Compare cold candidates to the cold control for triage. Score final results against the original production captures. A parity-preserving screen reaching 1.02 on every cold-control ratio or 1.10 against the original screen earns warm repeats. The compact sampler gets warm repeats for measuring smaller changes when the cold-control minimum is at least 0.97. Only 4x warm results with parity qualify for held-out validation.

To build the private CPU sampler, source ../../qwen4-35b-a3b/native-env-indexer.sh and run `python3 build_sampler.py` in this directory. The launcher preloads the private library only for designated trials. Run `g++ -O3 -mavx512f test_compact.cpp -o build/test && build/test` to check candidate ordering and NaN fallback. The filter keeps the first 1024 candidates and every later logit at least as large as the kth-best prefix score. It falls back to full processing for unsupported sampling chains. This experiment targets the test host's AVX-512 CPU.

The first compact candidate (37e7920459d4) preserved all 15 warm outputs. Median per-case decode rates were 71.6 prose, 83.9 code, 114.4 task JSON, 112.9 edit and 116.0 copy tokens/s. The geometric mean ratio was 1.039 against the original production sample and 1.016 against the fresh warm control. The minimum wall or throughput ratio was 1.013 and 1.009 respectively. Small differences can be noise. No deployment.

## GPU profiling and Q6 specialization

Run `bash build_profile.sh` to build the PTI interposer against local intel-pti 0.17 and the matching SDK headers. The diagnostic service runs `run.sh --profile`. The profiler intercepts llama_process, synchronizes both target and draft calls individually and flushes PTI records. Read the raw kernels.tsv with trace_summary.py. Context 0 was the MTP draft (single GPU, first call with two tokens), context 1 the Q6 verifier (both GPUs, first call with 25 tokens). The profile used the compact sampler. The first eleven calls were excluded. Trace overhead makes elapsed times unusable for speed comparisons. Microseconds summed across execution units and devices can overlap.

Profile 0956273b3e21 found 9645 µs per four-token target call in 120 Q6 grouped ESIMD launches out of 24354 µs summed GPU work. The draft Q8 vector kernel accounted for 998 µs out of 1419 µs summed GPU work per one-token call. These are measured under instrumentation.

Source ../../qwen4-35b-a3b/native-env-indexer.sh and run `python3 build_narrow.py` to produce a private backend from the existing build objects. Only the grouped ESIMD translation unit is recompiled. The narrow variant retains the 32-column packed stride, routes, input precision, and accumulation order. For Q6, 16-wide 2D loads and unsplit K, tiles with at most 16 columns only compute the first DPAS column group. The other tiles use the original width. The service runs `run.sh --narrow` and checks the child process library mapping. Results are tested against the original baseline, restart control and compact-only variant. Each fixed trial is single use.

Trial 7ce4a2716b49 mapped the new backend in both processes, with all five screen outputs identical. Its geometric decode ratio against the compact-only screen was 0.996. The mapping check raised a Python NameError after the screen, so the screen score was recomputed from saved rows and no warm repeats ran. The missing import was fixed. The specialization stays off.

## Draft output quantization

Run `../.venv/bin/python make_head.py` once to produce build/draft-head-q4.gguf from the original Q8 MTP weights. Only output.weight changes, from 540344320 to 286064640 bytes. The script verifies all 31 remaining tensors by SHA-256 and compares shapes. The experiment leaves the production Q6 model and the original Q8 draft untouched. `python3 compare_drafts.py TRIAL_ID` compares the measured acceptance, output parity, wall time and throughput with the same sampler and Q8 draft.

Trial b41e09c2c8a7 combines the private AVX-512 sampler with the Q4_0 draft output projection. Three warm rounds preserved all 15 outputs. Geometric decode ratios were 1.091 vs original production, 1.067 vs restarted production, 1.050 vs sampler alone. Minimum ratios across wall and decode were 1.052, 1.053, 1.039 respectively. Prose acceptance went from 45.2% to 45.9%, code from 59.7% to 61.8%. Task JSON, editing and copying held steady. This is a small synthetic comparison. Sampled quality, long input, alternate workloads and tool use remain unverified. The search uses this candidate as a parent without promoting it to production.

## Adaptive drafting

Build the private compact sampler first, then run `python3 build_adaptive.py` with the same compiler environment. The private speculative decoder accumulates the product of the top draft candidate probabilities within each round. These probabilities are over the draft shortlist and are a heuristic. They do not establish that Qwen will agree. Stop when the product drops below the configured threshold after the first three proposals. Verify even the last paid-for proposal. The optional streak gate requires consecutive fully accepted rounds of at least three draft tokens before permitting longer drafts. Its counter resets on request start and rejection. Target verification stays unchanged. The test library logs draft lengths for diagnosis, adding some CPU overhead. Run `python3 draft_stats.py trials/TRIAL_ID` to inspect them.

Trial ed3700ae6a59 used a 0.60 threshold with a maximum of seven proposals. It failed exact output parity on prose and code. Agent JSON, editing and copying were exact at 161.5, 165.4 and 173.2 tokens/s in the first screen. This configuration was rejected.

The 0.98 cutoff with four fully accepted rounds (caf5a785a311) preserved prose, agent JSON, edits and copying. Code diverged at token 242, so the candidate was rejected. The search increases the streak requirement by two rounds on screen parity failure, stopping at ten. This is a general check on verifier decisions without inspecting the workload name or expected answers.

Trial e24917174bbd required six consecutive fully accepted rounds and a 0.98 cumulative threshold before continuing past three proposals, with an 11-token cap. All five screen outputs and all 15 warm outputs matched. The first screen minimum ratio was 0.972 against the original production sample. Three-round warm median ratios were as follows.

| Reference | Geometric decode | Minimum across wall and decode |
| --- | ---: | ---: |
| Production | 1.300 | 1.090 |
| Restarted production | 1.271 | 1.059 |
| Same sampler and Q4 head, fixed depth 3 | 1.192 | 0.988 |

The adaptive change itself improved structured output, copying and edits. Prose was 1.2% slower end to end than fixed depth three. The current comparison uses short greedy requests. It establishes neither 4x acceleration nor held-out parity. Run `python3 verify_adaptive.py e24917174bbd` to recompute from the recorded IDs, output text, elapsed times and server logs.

## Early termination and agent workflows

Trial 72a3cb561d78 (build_adaptive.py --early) permits one- and two-token drafts when cumulative draft confidence falls below 0.25. All 15 warm outputs matched. Geometric decode was 0.999x the preceding adaptive trial, including 1.002x for prose. The minimum latency or decode ratio against the previous adaptive trial was 0.987x. This is effectively tied. Acceptance logs include warmup and partially clipped drafts.

agentbench.py uses the chat API with three declared tools. Each request must choose one, construct the matching arguments and finish with a response containing the required facts after receiving synthetic data. Three repetitions of each of three cases produce 18 sequential model calls. No household actions run. The tool score is the minimum of the per-scenario median speed ratios for the first completed request, both calls combined and aggregate decode within the two sequential calls. The first-call metric is elapsed time to a complete tool request. It is not first-token latency. The results use fixed facts and do not establish open-ended answer quality. Qualifying candidates must pass these extra checks as well as the earlier five-case tests.

Trial c1a3c641c9e3 compared e24917174bbd with production using 18 sequential calls per configuration, cache reuse disabled. Both passed 9/9 scenarios. Schedule, chores and delivery median wall times changed from 1.336, 1.218, 1.331 seconds to 1.251, 1.226, 1.298. Minimum across first-call, total wall and decode was 0.988x. The candidate spent 696 to 704 ms per workflow on prompt processing alone. That exceeds each 4x end-to-end budget before generating any reply. Warm candidates reaching 1.08x on all primary ratios with exact outputs now run these agent checks before any possible acceptance.

## Matched tool cache test

Trial 16d6b1462acf interleaves cache-off and cache-on workflows. The first call always starts cold. Only the follow-up may reuse the tool call prefix. A preliminary production reuse trial passed 8/9 because a correct answer also tried to call another tool. The paired comparison explicitly sets tool_choice to none after a tool result in both arms. Each model passed all 18 paired workflows. Production cached 395, 377 and 387 tokens for scheduling, chores and delivery. Median total workflow time fell from 1316 to 1103 ms, 1212 to 1023 ms and 1332 to 1104 ms. With reuse enabled on both sides, the candidate took 1045, 1035 and 1099 ms, respectively. These request-specific gains are excluded from the global speedup. No deployment.

## Tensor splitting

Trial 56ffa521f698 changed only the parallelism policy from the e24917174bbd layer split to tensor split 32:10. Both GPUs loaded the model at 131072 tokens. All five screen outputs lost parity, including garbled code. The verifier accepted 0/759 code drafts and 1/756 prose drafts. The server logged a host fallback for hidden-state rows. The root cause remains undetermined. The candidate was rejected. The layer-split production router was restarted.

## Deferring draft state updates

Run `python3 build_adaptive.py --fuse` in the compiler environment to build the private MTP library. The dedicated trial runs a control screen, then enables deferral at the next request boundary. A contiguous verifier batch retains its target rows until the following draft call. Acceptance discards rejected rows. The surviving rows are submitted together with the new input for the first draft token. The token IDs, target hidden-state rows and positions stay aligned. This is limited to a single sequence with device rows and uncached requests. Cached sessions, interruptions and snapshots have not been validated. The variant is excluded from production and the search parent pool.

The q4_phase log measures host microseconds from draft completion to entry into the target-state processing routine, then time spent in that routine. Work moved to the next draft call still contributes to wall latency. These intervals do not measure GPU occupancy or synchronization time in isolation. The control runs first, so use three-round warm comparisons for throughput.

Trial 4a0b58c880a9 preserved all 15 warm outputs and passed all nine paired-turn tool tasks. Four-token host processing fell from 1054 to 19 microseconds median, but the new code delayed the work. Geometric decode changed by only 1.005x against the warm non-deferred variant. Prose wall ratio was 1.038 and editing throughput was 0.959. Against production, warm decode averaged 1.307x geometrically and the minimum primary ratio was 1.118. The minimum including agents was 0.988, driven by the chores round trip. Rejected for deployment.

## Parallel Q8 DFlash2

Use `bash fetch_dflash.sh` for a pinned and SHA-256 verified draft checkpoint. Run the isolated service with `run.sh --dflash2` as its command and set DFLASH_DEPTH between 1 and 7. These tests retain the Q6 target, SYCL0 draft placement, compact CPU sampler, greedy selection, 131072-token slot and uncached requests. Each configuration is single use.

Trial bb0ab07f724f at depth 7 reached 47.0 tokens/s for prose (119 of 929 draft tokens accepted) and 71.2 for code. Both outputs diverged. Trial fc624806ad37 at depth 3 reached 54.8 for prose and 80.5 for code. Prose diverged. Geometric decode ratios over the five workloads were 0.886 and 0.895 respectively against the first production round. Both failed screening. No deployment.

## Agent prompt processing

The PTI trace df2ad4005e59 with --prefill covers the start of the schedule workflow after prose generation. Recording ends at llama_process call 120. The 362-token input starts with 321-token and 37-token chunks and a four-token tail. Q6 grouped GEMM summed to 64.7 and 35.4 ms respectively for the first two chunks under instrumentation. See the server-context.cpp message boundary and checkpoint offsets. Different batch shapes can affect greedy selection.

Trial df8c56244fb5 disabled all context checkpoints in a private process with --unbroken. Tool prompt processing fell to 412–421 ms per two-turn workflow from 683–691 ms in production. All nine workflows passed. Prose and code differed in the screen. Rejected. The initial the internal reviewer report misaligned the supplemental draft lengths with agent warmup runs. Use the corrected draft_stats.py for this trial. The .jsonl data and scores are unaffected.

Source the Intel environment and run python3 build_prefill.py to compile the private server library. The --coalesce experiment suppresses checkpoint breaks at user message boundaries only on requests with cache_prompt=false. It preserves the final offset checkpoint rules. The server mapping and library hash are checked. Use python3 prefill.py 72cb1ff06ae4 to compare prompt and complete workflow times in milliseconds. Only uncached requests were timed. The timer shares a file lock with manually launched services. Parent selection prefers eligible warm results with tool evidence and ranks those by the lowest ratio across both suites. A pass is a research milestone requiring separate long-context and sampled validation before deployment.

Trial 72cb1ff06ae4 retained all 15 warm token sequences and passed nine tool workflows. Median schedule, chores and delivery took 1049, 1034 and 1127 ms compared with 1336, 1218 and 1331 ms for production. Primary geometric decode ratio was 1.285. The lowest ratio across all workloads was 1.012 on chores decode. This small difference can be noise. The 131072-token slot was verified. Production remains unchanged.

## XMX threshold and Q6 plane reuse

Trial bbfde7e054ad raised the XMX column limit from 80 to 512 on the coalesced server. All 15 primary outputs and nine workflows passed. The primary geometric mean was 1.305x production but the worst tool ratio was 0.833x. Tool prompt medians were 909–931 ms versus 505–510 ms for the parent. A private kernel build overlapped part of this run. Rejected.

For the Q6 experiment source the Intel environment and run python3 build_narrow.py --reuse. Run the private service with --reuse-planes. The kernel retains the two low nibble arrays and one high bit array across four K steps, reducing eight source-level plane reads to three. The row block is halved to limit register pressure. Stored weight precision and accumulation order are unchanged. The number of actual memory transactions depends on the compiler and caches. See prefill.budgets for per-phase medians against the entire two-call 4x wall budget. Phase medians are independent and need not sum to the median total.

Trial 58d3dae5ca7f loaded the private SYCL backend f397086f646206f58e5ed3d1f4ced05cdc2efe7c65da228d4ddd8ab59f41c845. All 15 warm primary outputs matched the production reference. Warm geometric decode was 1.364x production and 1.062x the coalesced parent. Median throughput was 82.0 prose, 97.5 code, 169.7 structured output, 145.6 edit, 177.9 copy tokens/s. All nine tool workflows passed. Median schedule, chores and delivery latency was 1034, 993 and 1118 ms. The overall minimum of 1.093x came from chores decode. No deployment. Further search first checks routing schedules 3 and 2 and deprioritizes wider XMX settings with measured tool regressions.

## Routing and loop unrolling

The Qwen4 GGUF metadata gives 256 experts and 8 used per token. With at most 1024 tokens per microbatch there are at most 8192 routes. The device shape bound is 64 times min(256, routes), so its unbounded flag cannot change this decision. Consequently scheduler 3 duplicates 1 and 2 duplicates 0 for these inputs. Search canonicalizes these pairs. Trial e9027a955683 disabled GPU scheduling. Warm geometric decode was 0.975x against GPU scheduling on 58d3dae5ca7f. All primary responses matched, and all nine tool scenarios passed. Workflow prompt medians rose to 527–537 ms. Retained device routing.

The build_narrow.py --quad variant uses the same weights, 16-row tiles and bit-plane reuse as --reuse. On Q6 with 2D loads and no K splitting, it unrolls the K loop in groups of four. The Q6 shape check requires a multiple of 256 weights, so all 32-weight steps fit complete groups of four. Test with run.sh --quad in the isolated service.

The search now tries 8, 16 and 32 rows per Q6 thread with both the original and four-step loop, keeping other settings at the selected parent. It compiles missing 8- and 32-row libraries under build/ before interrupting the production router. The linker writes to a temporary file. The serving process is checked again for idle state after compilation. Reproduce a build with python3 build_narrow.py --reuse --rows 8 or with --quad in place of --reuse.

Trial a3ce37ba5120 preserved all 15 warm responses and passed all nine tool workflows. The primary geometric decode was 1.368x production and 1.003x against 58d3dae5ca7f. Its overall minimum was 1.084x versus 1.093x for the parent. This is effectively tied within the limits of three repetitions. The search keeps the original loop for now.

Trial 5ec73604bf46 (8 rows) preserved 15/15 greedy outputs and 9/9 tool workflows. Primary geometric decode was 1.224x production and 0.898x the 16-row parent 58d3dae5ca7f. The overall floor fell to 0.990x. This variant is rejected.

## High confidence draft extension

Build with python3 build_adaptive.py --burst in the Intel environment. The private --burst service starts from 58d3dae5ca7f. Before six fully accepted blocks, it can extend the current draft past three proposals when their cumulative top candidate score reaches Q4_BURST (default 0.99999). Scores are draft sampler outputs, not calibrated probabilities of acceptance. The normal 0.98 cutoff and 11-token maximum still apply, and the target verifies all proposals. No prompt or task labels are used. Inspect tool_drafts.py for the number of proposals and acceptances for each workflow over the three rounds, plus the median time spent decoding both turns.

Trial 1339d2ea8890 (0.99999 threshold) preserved all 15 primary responses. Warm geometric decode was 1.386x and the minimum primary ratio was 1.189x vs production. All nine tool workflows passed their semantic checks. The overall minimum rose to 1.146x on chores decode. Delivery accepted 150/184 proposals vs 143/195 for the 16-row parent. The total number of generated delivery tokens changed from 204 to 195, so compare decode throughput as well as total time. The search now tries lowering the prefix threshold one step at a time until parity or tool validation fails, and tests a stricter threshold.

The --wide-prefill service uses build_prefill.py --wide to merge the four-token checkpoint tail when an uncached text prompt fits one microbatch and its preceding chunk is already wider than the XMX column limit. It preserves short-prompt batching and caching behavior by construction. Longer multi-batch prompts use the previous coalescing logic. The trial requires the new path to have run.

Trial da1a60ce1393 used the 0.99999 extension policy with selective prompt merging. Median workflow prompt costs were 438.1, 442.1 and 432.8 ms on schedule, chores and delivery vs 519.3, 522.0 and 514.5 ms with only message coalescing. The two-turn medians were 938.5, 889.9 and 977.9 ms. All nine scenarios passed and 15 warm primary responses matched the original production runs. Primary geometric decode was 1.388x. The 1.186x minimum across both suites came from chores decode, close to the 1.187x prose wall result. This is the best observed configuration as of this test. The 131072-token slot was verified but no full-length workload or held-out confirmation was run. The sample size is small and the time difference versus other recent runs can include system noise. Production was not changed.

## Tool reliability audit

Trial 2c45b5d45d8a lowered burst confidence to 0.9999. Code diverged and one chores response included an unwanted tool call after stating the correct facts. Rejected. Trial e2c66f6f34d9 reran the earlier 0.99999 leader da1a60ce1393 and production. Each ran 30 synthetic workflows in the same randomized order, five per scenario for each of two tool ID policies. Both passed 14/15 with ordinary IDs and 15/15 with constant IDs. Each failed one ordinary chores case by calling another tool. These counts do not establish that IDs caused the failures. No real actions were executed. The earlier 9/9 applies to the short screen only. A new 4x finalist must also pass all 30 repeatability checks. Keep the original tests and the repeated checks separate.

Trial 658d8b268ece profiled da1a60ce1393 with synchronized Intel PTI, beyond a warmup through the chores workflow and into prose. Chores passed. The first 11 of 120 calls were discarded. Twelve four-row target calls averaged 22.95 ms of summed GPU execution, including 7.64 ms grouped Q6. Two 12-row target calls averaged 43.68 ms, including 19.79 ms grouped Q6 and 5.44 ms reordered Q8 matvec. The two large target prompt batches of 351 and 455 tokens recorded 74.56 and 82.71 ms of grouped Q6 respectively. Per-kernel time may overlap. This diagnostic suggests checking the effect of capping drafts at seven. No inference speed claim follows from a trace.

Trial a70013e171f6 capped drafts at seven. It passed all 15 warm responses and nine workflow checks. Editing fell from 170 to 158 tokens/s and copying fell from 179 to 167. The minimum including workflows was 1.142x, so retain the 11-proposal cap. Run python3 step_budget.py da1a60ce1393 to inspect the leading configuration. It divides the reported decode time by logged draft rounds and estimates the round budget for both 4x throughput and wall time with acceptance and other costs held constant. These are engineering estimates, not scoring gates. Warm prose produced 2.39 tokens per round and took 29.26 ms per round, against a 7.90 ms allowance. Shortening the longest blocks did little for prose because they rarely occur.

## Transposed Q6 expert tiles

In the Intel compiler environment use python3 build_narrow.py --reuse, then python3 build_skinny.py to build the private library. For the service, run.sh --skinny uses the da1a60ce1393 configuration. The new path is limited to reordered Q6, 16 output rows, half precision activations, unsplit K and up to four routed columns. Transposed 2D loads feed a 4-repeat DPAS with output rows in its 16 lanes. Other tiles retain their earlier layout.

Trial 56b3f81c9dff passed the primary screen, 15 warm responses and nine tool checks. Warm primary geometric decode was 1.377x production and 0.992x the parent. Prose fell to 79.4 tokens/s and the overall minimum was 1.145x. Keep the parent. The isolated benchmark uses python3 build_tiles.py then python3 tiles.py while the router is idle. The two backends run in separate processes on GPU 1. Compare the full FP32 output buffers, including padding, for one through four columns plus mixed widths. The synthetic kernel test excludes graph construction, other layers, sampling and agent overhead.

Trial 4b95502f148f produced identical FP32 output hashes on both backends. The initial gate/up gains at 1–3 columns failed to reproduce. Trial d7b0383d78b2 restricted the optimization to M=512 K=2048 and at most three columns. It averaged two process medians in ABBA order but early timings varied. Trial fccd3cd86d44 added 4000 launches per projection shape before measurements. Gate/up throughput ratios were 0.916, 0.925 and 0.924, respectively. All three trials matched full buffers. Rejected both transposed layouts. Build the restricted variant with python3 build_skinny.py --gate and benchmark with python3 build_tiles.py and python3 tiles.py --gate. Each recorded trial is single use. Direct kernel timings are excluded from global speed scoring.

## Weight prefetch and automated kernel screening

Build the original 16-row reuse kernel, the tile benchmark and the private prefetch variant under the Intel environment. For example, python3 build_prefetch.py 4 requests the next Q6 low and high planes four 32-value K steps early with L1 and L2 cache hints. High bits are shared across two low-bit groups. Only aligned reordered tiles with 16 rows, 2D loads and one K split are eligible. Use python3 tiles.py --rotate --pf 4 to compare with the original. Revision 4 rotates through eight 26.25 MiB banks containing the same deterministic weights in separate device memory, with 4000 warmup launches per shape, two processes per backend and ABBA order. This changes the addresses without changing the numbers.

The timer probes distances 4, 2 and 1 with the live router left in place. A complete ten-case screen must produce identical output buffer hashes, at least 1.01x geometric throughput and no case below 0.97x to spend time on the full model. The reference is the 16-row reuse kernel. A qualifying lead is tested with the da1a60ce1393 settings in a later idle window. Isolated ratios do not contribute to global scores. Timers run only one trial per invocation.

Trial 8e90263c64d6 matched all buffers. Gate/up gains were 3.8–4.4% over the control for the tested widths. Down projection gains were 0.4–0.9% for one through four columns and 3.2% mixed.

Full-model trial 5eb4ccd9228c verified a 131072-token slot, matched all 15 warm responses and passed nine tool workflows. Geometric decode was 1.400x production and 1.009x the same model without prefetch. The overall minimum was 1.131x on chores decode. This did not beat the previous 1.186x minimum. No production changes.

Trial 9386d1a0b676 exercised the automatic screen with distance two. Matching hashes and a 1.006x geometric ratio meant the screen did not promote it. Screen runs now also capture the shared library SHA-256 values before each arm and check for changes within the ABBA run. Future full-model launches compare the selected binary with its recorded digest when available.

Trial 44de521a44f3 matched all buffers at distance one. Geometric throughput was 0.992x vs control. It did not qualify for a model run. The search continues from da1a60ce1393 without prefetch.

### Dual B70 expert replay, December 18

Trial 64624a2e5590 contains synthetic request routing traces from the private
server (`bash run.sh --routes`). Three identical projection schedules per
layer are sampled once. Draft layers may be present. The balanced fixture
in dual.cpp uses synthetic weights and an even four routes per device.
Trial 90a386bac9d8 compares fixed and online schedules at a 128/128 split.
Trial ee67354178ef tests 176/80, which would put 7.69 GiB of Q6 weights on
the peer across 40 layers. The peer reported 10.49 GiB free before the test.

Source ../../qwen4-35b-a3b/native-env-indexer.sh and run
`python3 build_replay.py --online`. Generate a local reordered layer with
`../../qwen38-vllm/.venv/bin/python layer_bank.py`. Run with
`ZE_AFFINITY_MASK=0,1 LD_PRELOAD=$PWD/build/reuse/libggml-sycl.so.1 Q4_BANK=$PWD/build/layer0.bin Q4_BOUNDARY=176 build/online trials/64624a2e5590/routes.txt`.
Never publish the extracted weight file. This replays 40 patterns per
width using synthetic inputs and reduction weights and the same layer-zero
weights for every pattern. Only the active weight subset is staged before
timing. Transfer of activations, routing, return transfer and reduction
are timed. The median paired ratios were 1.190, 1.420 and 1.271 for 4,
7 and 12 tokens with exact FP32 output. These are isolated FFN timings.
They do not qualify for global ranking.

### Full-model FFN tests

Trial fcc9e4c5cbbf confirmed a two-device context, adjacent expert gate,
up, SwiGLU and down nodes and 1024-byte top-k row strides. Build the
private backend with `python3 build_ffn.py` after the reuse kernel.
It targets a single fixed-model process with one slot and graphs disabled.
The worker owns scratch buffers and any mirrored weights until process exit.
For widths 2 through 12 the backend packs the input once, builds one
expert schedule per participating device, reuses it across all three
projections and combines activation with packing. It leaves weighting,
reduction, prefill outside those widths and single-token decode to ggml.

The timer uses the shared library digest to track this family separately.
The control (0) must exercise 40 layers and pass exact repeated output,
tool and slot checks before the search tries 80 mirrored experts per
layer, then 64 and 40. A failure blocks further splits of the same build.
The free-memory test reserves 2 GiB beyond the peer weights while production
is loaded. The private server also keeps all primary weights so fallback
paths need no reconstruction. Mirrors are copied once on first use during
warmup. These trials report steady-state speed. They exclude compilation
and mirror initialization. Run a single arm with `bash run.sh --ffn 80`
only if its result directory does not exist. The scheduled service also
handles restoration after a timeout.

The 0 control d7db4531088f produced 86.48 prose and 102.47 code tokens/s,
1.499x geometric decode, 15/15 identical warm completions and nine passing
tool workflows. The lowest ratio was 1.211x on chores decode.

Trial f6ee13b3acba mirrored 80 experts per layer on the second B70.
All 40 layers activated. In the 15 repeated text checks all responses
matched exactly with a 1.571x geometric decode ratio, including 90.94
prose and 107.45 code tokens/s. Two of nine synthetic tool workflows
called a tool again after reporting the correct facts. The run was
disqualified and the smaller mirror sizes are blocked for this build.

The search now follows an otherwise exact FFN candidate with a failed
tool check with separate stability audits for that candidate and its
zero-peer control. An audit never replaces the original score.
Trial 01cacd330d69 passed 15/15 with generated IDs and 13/15 with
constant IDs. Both failures were extra chores calls. The production
comparison used the previously recorded stability-base.jsonl sample
(14/15 generated, 15/15 constant). Small samples cannot establish that
the split caused this difference. No production change.

Trial cafe5626603c tested d7db4531088f again for reliability. It matched
production's counts (14/15 generated and 15/15 constant). Its 1.211x
minimum is a short-screen result only. Neither configuration passed all
30 checks. The next scheduled search returns to the other candidates.
Run `python3 test_ffn_search.py` for offline search policy checks and
`python3 status.py` to see the audit alongside each short screen.

### Q8 projection tests

The 658d8b268ece trace showed repeated Q8 matvec launches for 12 columns.
The SYCL dispatcher uses a short-row variant when K is below 1024 and
falls back to separate matvecs above eight columns. Trial cd6fe0b4ed3f
interposed the existing dispatcher for 9 to 16 columns and split them
into two contiguous blocks. Use `python3 build_q8chunk.py` in the Intel
environment. Warm geometric decode was 1.522x production and 1.015x
d7db4531088f. Its short screen minimum was 1.258x across tasks and tools.
All 15 warm outputs and nine tool workflows passed. A compiler job for
the next candidate overlapped part of this run. Treat timings as provisional.

`python3 build_q8direct.py` specializes the existing ESIMD XMX
implementation for K=256. Only one 256-element superblock contributes
to each row, so the shared-memory reduction is redundant. The Q8 quant
plane is wide enough for 2D loads even though the scale plane uses gathers.
`python3 build_q8direct.py --scale` targets K=2048 instead and reads 16
rows of paired half scales in one transposed 2D load. The launch reserves
eight lanes per tile, matching the eight superblocks. Both variants retain
the original weight and activation precision and fall back for other shapes.

Trial eb9425a2df83, single-launch K=256, matched 15/15 warm text
outputs and 9/9 workflows. It reached 86.70 prose and 103.29 code
tokens/s. The lowest median speedup was 1.260x on prose wall latency.
This is within 0.2% of the two-block screen, too small to rank reliably
from three runs. The Q8 search compares each binary hash to the fused
control, tests disjoint changes together only for passing variants and
orders separate 30-workflow audits by minimum speedup. Audits are
diagnostics, excluded from the throughput score.

Trial 1f7118d373fe, K=2048 scale tiling, reached 1.489x geometric
decode and matched all 15 primary texts. It failed two chores workflows
with extra calls. Excluded from combinations. No production changes.
The internal the internal reviewer notification uses thinking off only for acknowledging
the verified findings package. It does not change inference defaults.

Trial 22d013352eb2 reran eb9425a2df83 for tool stability. Original
IDs passed 15/15 and fixed IDs passed 14/15, with one extra chores
call. No deployment. The counterfactual in step_budget.acceptance_limits
holds round time and proposal widths fixed and assumes one bonus token
per round. Under these assumptions prose needs 8.31 tokens per round for
4x at current costs and even perfect acceptance permits only four.

### Ranked expert mirroring

The synchronized trace 777749892475 of eb9425a2df83 measured 20.88 ms
of summed GPU work for the four-row verifier, including 7.76 ms of Q6
grouped projections. Twelve rows used 35.22 ms, including 17.96 ms of
Q6 grouped projections. These diagnostic sums include overhead and
overlapping operations. They are excluded from throughput rankings.

Trial 3f13f8f57ba1 used eight separate synthetic prompts in placement.py
to count expert use per layer. The fit excludes long prompts and incomplete
groups, counts each expert once per verification round and ignores the
last (MTP) layer. There were 4040 four-row layer samples. The resulting
40 permutations are frozen in ranking.json. On the separate route trace
64624a2e5590 the mean fraction of distinct experts on the busier device
at width four was 0.682 for static placement, 0.655 for the 80 most active
experts per layer and 0.541 for ranking with a 50% offload cap rounded to
the nearest expert. At width 12 these fractions were 0.666, 0.609 and
0.595. These estimates omit launch costs and are not timing results.

Build with `python3 build_ranked.py` in the Intel compiler environment.
The ranked variant stages one device-local permutation and the peer
weights on first use. An eight-word bitset counts distinct experts. Every
row of each expert stays on one GPU. The peer receives activations and
its route IDs in a single transfer. The two independent schedules use
in-order streams, with return synchronization before combining outputs.
The primary retains the complete bank. Q8 direct remains active.

The search tries a 50% quota, then 45% and 55% if the first trial passes
the primary and tool screen and is within 3% of the Q8 control or faster.
It stops on text mismatch. Extra tool calls trigger a separate diagnostic
audit, without replacing the original score. Only verified trials qualify
for further work. Each run requires that the resident peer has space for
the mirrors plus a two-GiB reserve.

Trial 492c0fc38c3d with a 50% cap exercised all 40 target layers. It
matched all 15 repeated primary responses and 9/9 tool workflows.
Geometric decode increased 1.109x versus eb9425a2df83 and 1.678x versus
production. The minimum reached 1.358x on prose wall time. Median
throughput was 93.64 prose, 111.07 code, 212.66 structured output,
200.34 editing and 223.49 copying tokens/s. Measured prose time per
round fell from 27.49 to 25.45 ms. At current acceptance and overhead
the 4x budget is still 7.94 ms. An improvement of more than 5% in the
minimum triggers an early 30-workflow audit before adjacent quotas.

Stability trial d6b079e0e365 tested 492c0fc38c3d. All 30 workflows
passed including 15 original-ID and 15 fixed-ID runs. The previous
production reference passed 29 of 30. This is too small a sample to
infer a general reliability advantage. These scripts call only
synthetic read-only tools.

The separate `--full-context` diagnostic fills a 131072-token slot
with exactly 131008 tokens, leaves room for up to 48 generated tokens
and checks for truncation, evaluated token count and exact retrieval
of an archive key near the beginning. It does not contribute to speed.

Trial fccdb49ebf97 used the same ranked binary and placement as
492c0fc38c3d. The server evaluated all 131008 input tokens with zero
cache hits, reported no truncation and returned the exact archive key.
Input processing took 83.87 s (1562 input tokens/s), wall time 84.13 s.
The nine-token reply is too short to claim sustained long-context
generation speed. This verifies capacity and one retrieval, not general
accuracy over long documents.

### Attention row splitting

Trial e4b8042822cd tested the 45% expert quota. A warm code output
diverged at zero-based token 241 and a chores workflow failed. Rejected
despite 1.704x geometric decode. The 50% ranked policy remains the parent.

Build the attention interposer with `python3 build_q8direct.py --split`
or `python3 build_q8direct.py --packed` in the Intel compiler environment.
Both mirror the second half of the quant and scale planes of 30 Q8
attention gate projections with 12288 rows and ten Q projections with
8192 rows. K is 2048. The full primary plane layout remains unchanged.
Each layer verifies its first output against the original dispatch with
a byte comparison. Test servers are single-process, single-model and
single-slot. An additional 512 MiB is reserved for peer allocation.

Trial 1b14f12fd72b used SYCL 2D copies into the second half of each
output column. All 40 first-use byte checks, all five screen texts and
all nine tool tasks passed. Geometric decode fell to 0.319x production
and the lowest tool ratio was 0.279x. The private server was stopped
after the full initial screen, before warm repeats. The resulting
transport error in result.json is from stopping that test. The detailed
screen and tool timings are in the archived findings. The next dispatch
uses a contiguous copy followed by a local unpack. Further attention
tests with a geometric ratio below 0.85x skip warm repetitions.

The packed transfer trial 36a7120d9066 recovered 1.618x geometric
throughput on its first screen and passed all nine workflows, but
diverged on both prose and code. It was rejected without warm repeats.

### Direct peer writes

Both B70s reported peer access supported in peer_access.cpp. Build
with `python3 build_q8direct.py --remote` for attention. Transfer the
quantized right hand side once, then use the peer XMX kernel to write
its row range directly to the primary tensor. Synchronize before the
following operation. This eliminates output staging and unpacking.

Trial e244d1d300f9 passed all 40 first-use projection comparisons, 15
warm text checks and nine workflow checks. The minimum was 1.403x versus
production, and the geometric decode ratio was 1.709x. Throughput in
tokens/s was 96.83 prose, 115.19 code, 203.36 structured, 211.04 edit and
226.75 copy. The separate dbcd882d13b6 audit passed all 30 synthetic
workflows, with median wall times of 846, 803 and 862 ms respectively
for schedule, chores and delivery with server-generated IDs.

Use `python3 build_ranked.py --remote` to test direct expert scatter.
It writes disjoint routed rows into the GGML result on the primary,
checks against local execution on the first invocation of each layer
and handles skipped slots. The search tests these two changes separately
before combining them. Both must beat 492c0fc38c3d and pass their
30-workflow audit. A separate capacity run checks the strongest passing
configuration. None of these private backends are installed in production.

Expert scatter alone (f14cc6d33cd4) measured 1.393x minimum and 1.714x
geometric decode. All 15 warm replies matched, all nine initial workflows
passed and 52c580e871fb passed 30/30 on the independent workflow audit.
Combining both changes (2a7c24c31734) raised geometric decode to 1.744x
with 99.4 tokens/s on prose, but chores decode fell to 1.319x production.
This loses on the minimum and does not advance to the independent audit.

### Follow-up search

After the winning peer implementation passes the capacity check,
tune_verified changes one parameter at a time. It tests draft depth
7 vs 11, the number of consecutive fully accepted blocks needed to
extend proposals, cumulative probability, burst threshold and CPU
thread count. Depth plus one must fit the 12-row expert kernel. Each
change must raise the minimum ratio by over 1% and pass a fresh 30-case
audit and capacity check before it can seed the next axis. This margin
is a search heuristic and does not establish statistical significance.

A timing pass alone cannot stop the research loop. validation_state
requires a separate run with the matching configuration, a 131072-token
slot, all 131008 prompt tokens evaluated without truncation, exact key
retrieval and runtime checks. The capacity run does not count toward
the speed ratio. Run python3 test_ffn_search.py for offline policy tests.

Capacity run 932a4f86d944 on e244d1d300f9 confirmed 131008 evaluated
prompt tokens, zero reused tokens, no truncation and exact retrieval
in 84.199 seconds. The nine generated tokens are too few for a reliable
throughput comparison at this length.

### Dual GPU timeline and gate/up launch

Trial 891afa9bdf64 (depth seven) kept 15 warm responses exact and passed
the nine workflow checks. Minimum 1.338x on chores decode, geometric
decode 1.631x. Retain depth eleven.

Build with bash build_profile.sh and run bash run.sh --timeline in an
idle research window. Trial 1c0a74c5a295 recorded aggregate kernel
durations but the interval writer was missing. Corrected trial
cabab7da3c96 armed PTI interval capture only for prose. It discarded
calls 1 through 11 and recorded up to call 120. For 22 four-row target
calls, device activity averaged 15.69 and 7.03 ms, with 0.73 ms of
simultaneous recorded activity. Q6 grouped kernels accounted for
4.72 and 4.43 ms respectively. The mean span of 81.62 ms exceeds an
entire uninstrumented round. PTI changes submission timing significantly.
Do not extrapolate utilization from this trace or rank profiled speeds.

Use python3 build_ranked.py --pair under the native compiler environment.
The paired kernel assigns even workgroups to gate and odd to up with
the same packed input and routing schedule. Each output retains its own
weights, accumulation order and original layout. Both GPUs compare both
projections against independent launches on first use of each bank.
A failed bit comparison aborts the private server. Only results with
80 checks across the two devices are eligible.

Trial 73ffb6461ed9 passed 80 first-use comparisons, 15/15 exact
warm text replies and nine initial workflow checks. Minimum 1.452x
on prose wall time, geometric decode 1.739x. Worker monitoring started
at 94.067 s on the first launch and 6.911 s in the independent audit.
Audit 580b4ed07b3a passed 14/15 with ordinary tool IDs and 15/15 with
fixed IDs. One extra chores call disqualifies it. This symptom has also
occurred in production. These tests do not establish its cause.
No capacity test or promotion for the paired build.

### Shared token packing

Trial f7e4a0d0e4c3 extended drafts after four successful rounds. The
first code output diverged and search rejected it.

Build with python3 build_ranked.py --token. Instead of expanding each
token into one column per routed expert, store the input once in 16
columns shared by all gate/up projections on the same GPU. Qwen4's
top-eight routing has distinct experts within each token. A per-tile
map gives the destination slot for each column, or -1 when absent.
The 12-token limit leaves four spare columns. The down projection
keeps its per-expert inputs. Validation repacks using the original
layout and compares independent gate and up launches. The CPU layout
oracle covers widths 2 through 12 and shared, disjoint, random and
skipped routes. Run python3 -m unittest test_token_pack.

Trial 8bda12287fd6 passed 80 first-use checks, 15 identical text
responses and nine initial tool checks. The minimum was 1.475x
(prose wall time), geometric decode 1.823x. Warm tokens/s reached
102.0 prose, 121.3 code, 226.6 structured, 224.5 edit, 237.6 copy.
Mean work per prose round still requires substantial reduction. At
2.393 emitted tokens per round, the estimate is 7.933 ms for 4x,
compared with 23.358 ms measured. This is a planning estimate using
unchanged prompt overhead and acceptance.

Audit 8bcdb5c7350b passed 15/15 workflows with ordinary IDs and
15/15 with fixed IDs. Trial af865572fa55 evaluated all 131008 prompt
tokens without cache reuse or truncation and retrieved the correct
archive key. End-to-end time was 84.246 s. The response contained only
nine tokens. This verifies capacity and does not measure sustained
decode speed at 128K. No production change.

### Host timing

Build with bash build_clock.sh. The option --process-clock --token to
run.sh selects the shared-input build. process_clock.cpp times host
llama_process entry and return without synchronizing the devices.
clock_report.py uses intervals from one call entry to the next,
dropping incomplete rounds at request edges. The target interval
includes work through the next draft or state entry, and similarly
for draft and state. Device work can cross these boundaries. Each
prompt is measured once. The timing pass cannot qualify for ranking.

Trial 287176539780 preserved baseline token IDs on all five requests.
Mean host intervals in ms were as follows.

| Workload | Target | Draft | State | Round |
|---|---:|---:|---:|---:|
| Prose | 19.76 | 3.40 | 1.16 | 24.32 |
| Code | 19.86 | 3.38 | 1.16 | 24.40 |
| Structured | 26.54 | 7.18 | 1.51 | 35.22 |
| Edit | 28.33 | 7.99 | 1.59 | 37.91 |
| Copy | 27.36 | 9.22 | 1.80 | 38.38 |

The target interval alone exceeds the estimated whole round allowance
at current acceptance for every workload. Prioritize verifier work.

### Contiguous down projection

Build with python3 build_ranked.py --dense. The final expert projection
gets a different hidden state from each routed token. Store the SwiGLU
result in schedule order, using the route index as column. Each 16-column
DPAS load starts at tile.n0. Additional lanes can read the next tile
but are never stored to the output. A single guard of 16 columns protects
the final read. Width is nt + 16 instead of nt * 32, where nt is eight
times the number of tokens. This reduces the row pitch from 1024 to 48
columns at four tokens. Scratch allocation still supports the original
layout for reference checks. No equivalent reduction in compute is implied.

Each device compares its down projection to the original packing and
kernel for every layer on first use. The offline test covers all supported
input widths and checks that a 16-column load stays in the row even for
one active column at the end. Run python3 -m unittest test_dense_down.

The submission experiments request deferred Level Zero command lists or
disable copy-engine offload via the runtime environment on private launches.
Both keep a single inference stream. Treat results as comparisons of the
requested settings. A GPU trace would be required to confirm exactly
which operations changed engines.

Trial 146a51f03963 passed all 80 original gate/up comparisons, 80
down comparisons, 15 warm text checks and nine initial tool workflows.
The minimum was 1.510x on prose wall time. The geometric decode ratio
was 1.891x. Warm tokens/s were 104.5 prose, 124.6 code, 236.6 structured,
235.1 edit and 248.5 copy. The workflow minimum was 1.543x. Independent
audit 1330931dcff7 passed all 30 workflows. The four-token prose round
averaged 22.806 ms against a 7.950 ms estimated allowance at 4x.

Capacity run b52ed18db76b confirmed all 131008 prompt tokens evaluated
uncached in the 131072-token slot. Exact retrieval, no truncation,
84.211 seconds end to end. Nine reply tokens are insufficient for a
long-context throughput comparison.

### Command submission results

The deferred policy 1b6025dc5c36 preserved 15 text responses, but a
chores workflow failed and prose fell to 93.4 tokens/s. Its geometric
decode ratio was 1.696x. The compute-copy request aaa61b9dc7c0 reached
1.518x minimum and 1.902x geometric, below the required 1% improvement
over 146a51f03963. Neither policy was promoted.

Build with bash build_dispatch.sh and use run.sh --dispatch in an idle
research window. This instrumented diagnostic uses Level Zero callbacks
inside three separate workers. The first attempt 09163be644e2 missed
launches through the newer entry points. Trial e67a773dc1d1 included
the launch-with-arguments and launch-with-parameters callbacks. Across
25 four-row target calls per setting the medians were 3427 kernel launches
and 173 memory-copy calls. Default and compute-copy used immediate lists
and deferred used regular lists. The copy commands were all on lists with
group ordinal zero. This does not establish which physical engine handled
the transfers. No legacy ExecuteCommandLists callbacks fired, so these
measurements cannot determine actual submission batch sizes. All three
64-token prose responses matched production. Exclude all traced timing.

### Fused route scheduling

Build with python3 build_ranked.py --routes after --dense. The existing
dense/pair.o is reused for both projection kernels. The first workgroup
of the activation packing kernel handles up to 96 routes. Within each
expert, rows follow token and slot order. The first route for an expert
owns its tile and the others have empty tiles. The sort order among
experts is by ID for the dense input columns. The optimization targets
one fewer launch per GPU per layer. Independent reference checks rebuild
the original schedule before each projection on first use.

Trial 09f5977f2ab8 passed the first-use reference checks and preserved
all 15 warm responses and nine workflows. The minimum measured 1.514x
on delivery wall time and geometric decode reached 1.897x. Improvement
on the minimum was only 0.26%, so the scheduled search retained the
previous build. The --dispatch --fused-route-probe diagnostic 77c5ab24a442
measured 3347 immediate launches and 173 copies per four-row target call
(median of 25, exact 64-token prose). That confirms the expected 80
fewer launches vs e67a773dc1d1. No deployment.

### Q6 metadata and arithmetic

After building the dense variant, source the native compiler environment
and run python3 build_esimd.py with blockscale, steps, signed or blocksteps.
The private builds reuse dense/ffn.o and replace the paired and down ESIMD
kernels only. On the reordered 16-row Q6 layout, the scale plane has a
pitch of 128 bytes at K=2048 and 32 bytes at K=512. The blockscale variant
loads four scale words per row using a single transposed 2D load. The
steps variant specializes all eight 32-value steps in each 256-element
block to remove runtime scale selection. The signed variant converts
four packed six-bit codes to signed bytes before widening. The maximum
byte plus 96 is 159 so no carries cross byte boundaries. The combined
blocksteps build applies both the transposed read and fixed steps.

Each build keeps the ordinary kernels for first-use validation. The
benchmark checks gate/up and down outputs independently on both cards
for all 40 layers. Offline checks are in test_esimd.py.

| Trial | Change | Minimum | Geometric decode |
|---|---|---:|---:|
| ff2b91dc797c | Transpose scales | 1.507x | 1.873x |
| 40796fecbc00 | Fixed steps | 1.521x | 1.882x |
| b484bfa8a0fb | Signed bytes | 1.502x | 1.856x |
| 4044199484e4 | Transpose and fixed steps | 1.525x | 1.897x |

The combined build crossed the 1% promotion threshold, but trial
d25a8a132a4b passed 14/15 ordinary and 15/15 fixed-ID workflows.
An extra chores call disqualified it. No change to production. New
ESIMD winners passing the audit must also repeat the improvement after
a worker restart before going to capacity validation.

### Single-stream memory estimate

Level Zero Sysman returned ZE_RESULT_ERROR_NOT_AVAILABLE on both B70s
for zesMemoryGetBandwidth. The SYCL device query provided no maximum
bandwidth. The following diagnostic uses a separately measured read rate.

Compile read_probe.cpp with icpx -O3 -fsycl under the native environment
to build/read_probe. Generate the tensor size inventory with
`../.venv/bin/python memory_work.py >build/workload.json`. Pass
--stream-probe to run.sh for an idle maintenance run. Each device reads
512 MiB of pseudorandom data per pass into a vector XOR checksum. Four
output vectors are checked against independently computed CPU values.
Three warmups precede 15 device-timed passes per card.

Trial 09c8b94b0f4e recorded 587.68 and 588.08 GB/s. Using 51 historical
four-token rounds and the 80-expert mirror with a 50% quota, the target
layer weights selected per round averaged 4124.3 MB. The model assumes
one read per selected weight, simultaneous reads across the cards per
layer, then a target output projection on the peer and three MTP calls.
At the synthetic read rates the estimated times are 4.473, 0.919 and
1.901 ms respectively. The sum of 7.293 ms approaches the 7.950 ms
prose budget for 4x at current acceptance. This is a scenario estimate.
It ignores caching, device computation, state catch-up, embedding
lookups, activation transfers and synchronization. It cannot establish
actual traffic or a hard throughput ceiling.

## Draft vocabulary and confidence search

Source ../../qwen4-35b-a3b/native-env-indexer.sh and run
`python3 build_vocab.py` to build the private SYCL override. The search
keys each configuration by the binary digest. Only the Q4_0 MTP output
projection on device 0 has this shape in the pinned model pair. The Q6
target still scores the full vocabulary. For a single column, pack the
prefix and last 1024 rows once per private process. Preserve the separate
scale plane for reordered weights. Scatter the tail scores to the original
token IDs and mask skipped IDs with negative infinity. Compare every retained
float against the full draft projection on first use. A missing verification
marker fails the trial. This assumes one immutable draft model per process.
The prefix is a heuristic and can exclude useful tokens in any language.

Search 65536, 131072 and 196608 prefix rows. Only try smaller prefixes if
65536 passes the first parity screen. No promotion after any token drift,
even a comment-only change. The controller also probes early stops below
cumulative confidence 0.35, 0.55 and 0.75, and earlier extension of
confident blocks. The survival threshold still limits extensions.
Every new coordinate must clear the same repeat, workflow, independent
quality and context gates. The timer never deploys an experimental binary.

## Dense expert scatter

Run `python3 build_ranked.py --scatter` in the native compiler environment
after the dense build. This combines the dense down projection and
shared gate/up inputs with direct expert writes to the primary GPU.
The selected expert owns all the routed rows for that expert. After
both queues finish, the primary zeros skipped rows. This avoids a
return copy of 8 × 2048 × 4 bytes per token per layer, or 10 MiB per
four-token round across 40 layers. Actual interconnect traffic depends
on peer stores, cache lines and routing.

Each device first performs its pair and down checks on private scratch.
Those checks clear the whole destination and would race with the other
device if performed on the shared result. The joined output of each
layer is then compared byte for byte with all-primary execution.
A passing timing screen requires 80 pair, 80 down, 40 expert scatter and
40 attention checks. The search requires a separate workflow audit,
timing confirmation and full context probe before advancing.

Trial e2f6acdb5f16 reached 1.539x minimum. Audit c2ce02ca2e0b
passed 30/30 workflows. Confirmation c14dda10f0da preserved all
15 warm outputs with 1.540x minimum for text but 1.385x on chores
decode. Reject the combined scatter path. The 27-token first chores
turn took 166, 138 and 186 ms with 26, 23 and 30 drafts respectively.
The difference precedes insertion of the generated tool ID into the
second prompt. These measurements do not isolate the cause.
Production warmup now waits for the router health endpoint after a
connection refusal during restoration of the initial scatter trial.
The original model was warmed and all three handoffs acknowledged.

## Q6 thread geometry and register pressure

With the native compiler environment active and the dense backend
already built, run `python3 build_esimd.py MODE` for each mode.
These variants use the same packed input and K accumulation order.

| Mode | Rows per ESIMD thread | Requested registers |
|---|---:|---:|
| dense control | 16 | 256 |
| rows8 | 8 | 128 |
| grf128 | 16 | 128 |
| rows8wide | 8 | 256 |

The eight-row modes double the number of workgroups in both kernels.
One row group per thread reduces live accumulator state. It also
increases repeated reads of the packed inputs. The register request
is a compiler property. These tests measure end-to-end performance
without claiming a measured occupancy or spill count. The verifier
compares the two new kernels on both devices against separate
reference launches on the first use of each layer. Run
`python3 -m unittest test_esimd` to check launch geometry.

## Pooled attention mask

Run `python3 build_ffn.py --poolmask` with the native compiler
environment after the dense build. The private backend advertises
GGML_OP_TOP_K_MASK only for the contiguous 2D pooled layout with an
FP16 keep vector, FP32 scores and int32 selection arrays. Each query
row uses a workgroup-local bitmap. The group ignores invalid pools,
non-live scores and out-of-range cell IDs. It unions the selected
blocks with the independent tail before writing each output once.
This uses up to 16 KiB of local storage per group at 131072 cells.

On first use per device and size class, copy the inputs and compare
the first and last output rows against a host calculation. A missing
device check disqualifies a benchmark. The separate capacity gate
also requires a comparison above 65536 cells. Short warmups alone
cannot establish long-context coverage.

## Reproducibility and short pooled attention

The drift diagnostic replays a saved build in a fresh server with one
screen and three repeats, even when the first screen differs. The
first differing token is one-based. Zero means identical text and token
IDs and minus one means text-only drift. No diagnostic can supply a
speed ranking. Control d2a60ab1a6bc matched 20/20. Fused-mask replay
07e99a0db827 matched 12/20. Each prose run diverged at 13 and each code
run at 118. The sampled CPU mask comparisons do not establish equality
of the entire graph.

With the native compiler environment, run `python3 build_allpools.py`.
This relinks a private copy of the model graph. Each single-sequence
QSA layer still schedules writes for raw and pooled index keys. When
the padded pool count fits within the entire selection budget the
layer enumerates all pool IDs and derives visibility directly from the
pool mask. This keeps the original QSA attention and scatter path.
Otherwise the original ranking code runs. The earlier attempt to
return the ordinary dense attention path (33647406bb9d) hit a CPU
row-index bounds assertion on a 362-token tool prompt. It was retired. Normal Q6 verification and exact answer gates apply.
A marker emitted during construction of the maximum-size graph alone
does not demonstrate a successful full-context request.

## Attention trace and short-batch mask selection

Use `python3 build_attn_trace.py` under the native compiler environment.
This private preload synchronizes the stream and hashes logical tensor
rows without padding. The traces are diagnostics and never ranked.
The first two probes (2fc7395e8c08 and 0c49d9b124ee) began with prose
and both missed production at token 3. The current probe arms only
after the normal warmup, nine workflows, another warmup and code.
The control 666ffc77ad2b then reproduced all 48 tokens. Trial
85cf62decea6 diverged at token 13 and the fifth target attention call
had an identical mask fingerprint but a different input query and
output. The normalization trace includes graph-local node indices.
Fusion reorders some independent nodes. Do not interpret the first
ordinal mismatch as the cause of the output difference.

Use `python3 build_maskdecode.py` after building poolmask to create
a private model library. Q4_MASK_DEVICE bits 1 and 2 select target
and MTP respectively. Only graph batches of at most 12 tokens are
eligible, including short prompt fragments. Larger batches take the
original unfused graph. The controller checks the backend and model
library hashes and verifies that only the expected devices report
fused mask execution.

Short-batch target fusion alone (40bbd1e924cc) and fusion on both
devices (014f617c3129) diverged at code token 22 and prose token 11.
The draft-only variant 98fb04d9b37b matched 20/20, passed nine tool
workflows and reached 1.50885x minimum, effectively tied with the
1.50979x control. No promotion. These comparisons isolate sensitivity
to changes on the target path. They do not prove an incorrect mask.

## Verification width

Build the replay-only proposal function with
`g++ -O3 -shared -fPIC width_probe.cpp -o build/width_probe.so`
and the host clock with `bash build_clock.sh`. This diagnostic uses the
lookup preset and the private dual-GPU verifier without MTP. Saved
greedy tokens are proposed at widths 4, 8, 12, 16 and 32 including the
leading token. After any divergence proposals continue by position.
The requests use up to 128 generated tokens. The clock measures from
one llama_process entry to the next, including intervening host work.
The first two calls per request are excluded. Only adjacent calls at
the requested width qualify. A rollback can interrupt these intervals,
so sparse results and divergent responses do not support a perfect
acceptance estimate. Median time times four times the production
decode rate gives the number of tokens required per round. The
diagnostics have no score and cannot be promoted.

Use `python3 build_ffn.py --wide16` with the dense build present.
Increasing scratch capacity to 128 routes lets each of sixteen tokens
use eight experts with the existing 16-column kernels. The private
server validates ordinary and full-width gate/up and down independently.
Trial 35594f8ca0f1 passed 80 full-width checks for each projection group,
the initial five and 15 repeated text comparisons and nine workflows.
Real MTP with a maximum of 15 proposals reached 1.5073x minimum and
1.9018x geometric decode. Copy reached 262.2 tokens/s. Keep the
verified 12-row candidate.

the internal reviewer receives the summary, configuration, result and SHA-256 manifest
as plain files. Additional evidence is in evidence.tar.gz on the VM.
the test host keeps the original uncompressed evidence in the handoff archive.

Replay e65cba577cb4 versus 196cd8033186 reduced median 16-row
intervals from 57.13 to 39.36 ms on structured output, 58.58 to
40.57 on edits and 55.96 to 39.43 on copy. Five or six intervals
per workload, accepted in full. Prose and code diverged. At 39.43 ms
copy needs 18 emitted tokens per round to reach 4x production decode.
Even 16 accepted tokens would require shorter verification intervals.

## Q8 target vocabulary projection across both GPUs

Build `python3 build_headsplit.py` in the native environment after
the remote Q8 attention build. The 248320-row Q8 target output runs
on device 0. Mirror a suffix of 62080 or 93120 rows on device 1 and
send the packed activation once. Local quant and scale addressing
retains the full row pitch. The suffix uses compact planes. Both
queues write disjoint ranges of the original logits tensor. Wait on
the remote event before the caller can consume the output. Shapes
outside 4 and 8 through 16 columns fall through to standard dispatch.

Each width encountered compares every output byte to an independent
ordinary launch on first use. Require coverage of width 4 and a
longer proposal. The launch guard accounts for 2176 bytes per
mirrored row and reserves 160 MiB of free memory on GPU1. This
does not replace the uncached full-window capacity test.

Quarter split af61aed8fff8 reached a minimum of 1.5331x and geometric
decode of 1.8716x. All 20 texts and nine tool workflows passed. Audit
8cc7438ed821 scored 28/30 with one extra chores call in each ID mode.
Discarded. The 37.5% split 4697070df426 reached 1.5406x minimum and
1.8967x geometric decode. Both variants checked widths 4 and 8–12.

## Balancing expert coverage

Generate the optional search input from this directory with
`python3 -c "import placement,json,pathlib as p; print(json.dumps(placement.balanced_fit(p.Path('trials/3f13f8f57ba1/routes.txt'))),end='')" >build/balanced.json`.
The search hashes the ranking and verifies its 40 permutations at
load time. Each four-row calibration block gives three points per
distinct expert and ten additional points until half of its experts
can run remotely. Keep 80 copies per layer. Use the original frequency
ranking to break ties. No expected text or token outputs enter fitting.

On trace 64624a2e5590 the busier GPU's mean share of unique experts
at widths 4 and 12 fell from .5407/.5948 to .5388/.5858. This trace
informed a choice among weights 0, 1, 3 and 10. It is exploratory.
Redistributing the same 3200 slots by dynamic programming in blocks of
eight per layer to maximize calibration coverage worsened the estimates
to .5440/.6038. Only the fixed-budget greedy ranking advances to timing.

The 37.5% head split failed audit 2ed4fc84681a with 13/15 original
and 15/15 fixed ID cases. Both failures involved extra chores calls.
The synthetic baseline itself occasionally issues extra calls.
These findings disqualify the configurations under the strict acceptance
rule without demonstrating that the head split caused the failures.

Coordinate tuning now requires the speed margin again on a fresh
process before full-window evaluation. To stop the search at 4x,
validation_state requires a second successful run including holdout
and tool checks, followed by matching full-window evidence. The
confirmation carries the original configuration hash and cannot itself
request a recursive confirmation.

Trial 465128f6dd88 matched the screen and repeated outputs and passed
nine workflow checks. The minimum was 1.50788x, geometric decode
1.85728x, and edit throughput 216.02 tokens/s. The simulated improvement
did not translate to a higher minimum. Retain 146a51f03963.

## First mismatch ranks

Build with `python3 build_adaptive.py --burst --rank-trace` in the Intel
environment. Only run with synthetic data. This private build records
the top eight candidates at each position. Compare consecutive draft
starts to recover the number accepted. Check both start tokens and
every accepted prefix against the returned IDs. Exclude the last round
because the next correction is unavailable. No timings qualify.

In eb57ee5e36b7 all five responses matched production. Prose emitted
252 tokens over 106 complete rounds. Of 83 corrections, 33 ranked
second, 49 were within the first four and 61 within eight. Code emitted
250 over 87 rounds with 24, 31 and 41 such hits out of 50 corrections.
Adding one token per second-choice hit at fixed boundaries would move
prose from 2.377 to 2.689 tokens per round and code from 2.874 to
3.149. This ignores extra verification work and subsequent changes in
draft state. It is neither a tree benchmark nor a general upper bound.
Structured output and copy had zero corrections in complete rounds.
Depth cap seven in 8fc78de1875f diverged on repeated prose and dropped
copy to 222.65 tokens/s. Retain the eleven-token cap.

## Short attention verification

`python3 build_q8direct.py --remote --short` adds two and three
column XMX specializations to the private peer-write attention path.
Verify each new width on all 40 layers against ordinary dispatch
before allowing a timing result. A single long retrieval request
may finish without encountering both widths. The controller tries
early cumulative probability cutoffs of .55 and .75.

Trial f18886f86202 at .55 improved the minimum from 1.45894x
(40b9f8becc92) to 1.47893x. At .75, 753572500aac scored 1.44076x
against 1.44278x previously (15a9a1a3fa94), with the new minimum
on tool workflows. Both matched all 20 responses and nine workflows.
Both confirmed each added width on 40 layers. If both endpoints pass,
test .45 when .55 wins, otherwise .65. This selects the next trial
by end-to-end results including agents.

Trial c53b64d73d7a at .45 matched all twenty outputs and nine tool
workflows. Prose reached 105.29 tokens/s and primary minimum 1.51906x,
but tool latency limited the combined gain to 1.49882x. No promotion.

## Combined expert dispatch

After building the dense backend, build with
`python3 build_ranked.py --fusion` and `python3 build_ranked.py --pull`
inside the native compiler environment. Both use the routepack schedule
on each GPU and scatter results directly to disjoint rows. Workgroup
zero assigns expert IDs. Each subsequent 128-thread group converts
one segment of primary activations from float to half. No group
crosses a local barrier after a lane-dependent exit.

Fusion copies the activation and peer route IDs together. Pull instead
waits for the primary event and reads those buffers from the peer's
packing kernel. The return dependency in scatter prevents reuse until
both devices finish. The first invocation uses an explicit copy on
private scratch to validate both GEMMs, then exercises the combined
path against an all-primary result for each layer. These checks share
the converted inputs. Text and workflow tests still apply.

The two diagnostic passes use Level Zero callbacks on separate
processes and report command counts for four-row target calls only.
Compare with e67a773dc1d1 default (3427 immediate kernel launches and
173 copy commands). Fewer commands do not establish faster inference.

Trial 2d2ce3f989b4 (fusion) reached 1.52598x minimum on chores decode,
1.92035x geometric decode, 108.6/126.7/243.7/228.2/253.7 tokens/s
for prose/code/structured/edit/copy. Audit 794f88fec9f3 passed 30/30.
Restart d1d9adb9e8c1 reached 1.54952x minimum and 1.92260x geometric
decode. Both passed 20 text comparisons and 9 workflows. Editing was
slower than 146a51f03963 in both runs. Capacity 1c7a9c9bf9b0 evaluated
131008 uncached prompt tokens and retrieved the key in 84.303 s.
The conservative minimum is 1.526x, a 1.07% improvement in that
metric. No statistical significance implied. Production unchanged.

Trial 0a6feeb0e45c (pull) reached 1.56433x minimum on code wall time,
1.91671x geometric decode. Audit 1698a2676762 passed 30/30. Restart
eb9f7d4fc679 reached 1.56854x minimum and 1.93403x geometric decode.
Both passed 20 text comparisons and 9 workflow checks. Editing still
trailed 146a51f03963 at 223.36 and 232.3 tokens/s. Prose reached
108.9 tokens/s in both runs.

Build the optional graph inspector with
`g++ -O2 -shared -fPIC -I../../qwen4-35b-a3b/llama-indexer/ggml/include graph_inputs.cpp -ldl -o build/graph_inputs.so`.
Dispatch diagnostics for the combined kernels enable it when available.
Tensor labels represent object identity within one graph, excluding
addresses and data. Multiple quantized matrix consumers are candidates
for input reuse. They can have different layouts and may already be
fused. The graph is inspected before backend optimization.

Capacity 35406edf0af4 on pull retrieved the exact key in 84.396 s
after 131008 uncached tokens in a 131072-token slot. On 25 four-row
target calls, Level Zero diagnostics 013696ad3675 (fusion) and
3ad3d91528a8 (pull) measured median 3307 immediate kernel launches
each and respectively 133 and 93 copy commands. Both matched the
64-token prose prefix. The initial backend-level graph inspector
did not capture a full target graph. The revised hook observes
ggml_backend_sched_graph_compute_async before the backend split.

Scheduler trace 51fdbb1bb80d reproduced 3307 launches and 93 copies
with exact 64-token output. The 7044-node graph contained 410
four-column quantized matrix operations. 80 groups had a shared
activation, with 90 uses after the first. The 40 adjacent pairs are
shared expert gate/up. Check ggml_sycl_mul_mat_glu_fused before
attributing possible savings. No graph-edge count is a speed result.

## Hyperconnection residual

Build with `python3 build_ffn.py --hcpost` after building pull. This
private SYCL variant matches a single-use sigmoid and scale by two
feeding the identity-combination DSV4_HC_POST for short batches on
device 1. The sigmoid input is strided. Respect its actual row pitch.
Keep nontrivial overlaps, other shapes and prefill on original kernels.
Require exact bytes at each of 80 named residual sites on first use,
then run the normal text, tool and timing checks. An extra diagnostic
counts launches independently from the speed measurements.

With pull, 65536 draft rows (da48c9acdb5f) failed screen parity.
131072 (55afe4cce762) and 196608 (161ce9bbbd8e) preserved 20/20
texts and 9/9 tools. Their text floors were 1.58924x and 1.58793x
and geometric decode reached 1.98993x and 1.97357x. The combined
floors were only 1.55702x and 1.52029x due to agent performance.
No promotion for either vocabulary variant.

7c03392e2c52 eliminated two launches per site. All 80 sites matched
the original output on first use at width four. Level Zero probe
24629cb95856 confirmed 3147 launches and 93 copies per four-row call
versus 3307 launches and 93 copies for pull. All 20 text comparisons
and 9 workflows passed. Text minimum 1.58678x, geometric decode 1.94241x.
Chores decode limited the overall minimum to 1.49540x. No promotion.
The optional combination chooses the vocabulary with the best global
floor among variants that independently improve the text floor and
pass parity and agent checks. No duplicate command-count run for it.

Exploratory rule added after observing 404ef948461e. This paired
shortlist and residual experiment improved the floor by 0.69%, below
the 1% heuristic. For residual builds also investigate a positive
combined gain with >5% geometric decode improvement and higher median
throughput in every text case. Keep all correctness gates, require a
fresh qualifying process and full capacity validation. The global 4x
criterion remains unchanged. Treat this post-hoc selection as exploratory.

404ef948461e (hcpost + 131072 draft prefix) reached 1.57510x overall,
1.65049x text minimum, 2.05413x geometric decode. Audit f3ece5c19604
passed 14/15 original-ID and 15/15 fixed-ID checks. One chores reply
included an extra tool call. Restart 911cf455595d scored 1.60153x
overall, 1.64626x text minimum and 2.04573x geometric decode. Both
timing runs preserved 20 texts and nine workflows each. Audit failure
disqualifies the combination. No capacity test, deployment or change
to the verified incumbent 0a6feeb0e45c.

## Weighted expert output

Build with `python3 build_ffn.py --weighted` after pull. For 2–12
target rows, match the eight expert lanes, the eight strided views
and the seven left-associated sums. Check single-use intermediate
edges and exact contiguous shapes. Overlapping buffers use a separate
96 KiB scratch allocation and an in-order copy after reduction.
One work item per token/column loads eight values and their weights.
Disable contraction and reassociation. Compare first-use results
bytewise against separate multiplies and additions at all 40 layers.
Unsupported operations stay on ordinary dispatch.

Deferred submission 573769f08e06 reached 1.37757x. Disabling copy
offload af78678157be reached 1.57581x, below the 1% margin. Both
passed the 20 text comparisons and 9 workflow checks. Keep default
submission for the pull reference. Initial weighted reduction
1937136c1180 was ineligible because only layers 0–38 dispatched.

0dc6f185e61e confirmed the final layer shared an input allocation
with the output. The scratch path verified all 40 layers at width
four. 20/20 text responses and 9/9 workflows matched. Minimum 1.57010x,
text minimum 1.59039x, geometric decode 1.96736x. Probe 4dc557801806
counted 3147 immediate launches and 94 copies (25 target calls,
matching the 64-token prose prefix). That saves 160 launches and
adds one copy vs pull. Apply the same independent shortlist search
and broad-gain audit policy as for the residual kernel.

af8fb8fde8a6 combining weighted with a 131072-token draft prefix
initially reached 1.58099x overall and 2.02400x geometric decode.
4fb201fcd318 scored 30/30 in the independent workflow audit. Restart
83f0869bedbe matched all text at 2.06339x geometric decode but called
the chores tool an extra time. This invalidates the result. No
capacity or deployment qualification.

Build `python3 build_ffn.py --weightedpost` to include both the weighted
expert reduction and hyperconnection residual on pull. This requires
both sets of runtime checks and starts with the full draft vocabulary.

58e89e852b1e passed the 120 first-use checks, 20 texts and 9 workflows.
Geometric decode 1.99039x, text minimum 1.61762x, global minimum
1.56934x on chores wall time. Diagnostic 73e068feed75 captured
2987 immediate launches and 94 copies per four-row target call,
median of 25 calls, exact 64-token prose prefix. Compared to pull,
320 fewer kernel launches and one extra copy only coincided with a
0.32% increase in minimum speed. No promotion. Keep 0a6feeb0e45c.

## Chores repeatability diagnostics

Run `bash build_stop.sh` and `bash build_input.sh` to enable synthetic
diagnostics. The first interposer records the sampled token, strongest
other raw logit and EOG flags, with the first context as target. Two
builds each run 40 uncached two-turn chores loops in identical order,
20 each with generated and constant IDs. Compare rendered template
hashes, common output prefixes and scores at the modal stop position.
No tools execute. The second interposer captures actual target prefill
IDs for a separate 32-pair chat vs native completion comparison. Check
exact batch equality before comparing any scores. Traces contain
synthetic data only. Never load these libraries on production traffic.
Timing is excluded because tracing scans every target vocabulary.

ac7e4ee7f9ed (weighted shortlist af8fb8fde8a6) returned extra calls
in 2/40 second turns, one per ID policy. 50198e738e9a (pull
0a6feeb0e45c) had 3/40 extra calls, all in the fixed-ID arm. Each
build rendered only one unique prompt. The preferred token changed at
position 31 despite an identical 30-token prefix. Neither sampler
selected a lower-scoring token at those decisions. The previous
30/30 workflow audit on pull is limited to that sample.
d9668165749a confirmed all 32 pairs used the same 455 prefill IDs.
Chat chose the tool token three times at position 31, native replay
twice. First selected logits differed within every pair. Timing
excluded. Tool-call IDs alone cannot explain this behavior.

Build `python3 build_ffn.py --prefilltrace` for a synthetic-only
private backend hashing the last logical row (up to 32768 bytes) after
each primary GPU operation. Reuse the recorded synthetic prompt IDs
from d9668165749a. Copies force synchronization. No speed eligibility.

The 834685468dec trace observed divergence at the first 260-row
projection. In 776e8c0a8fe9 the preceding fingerprint covers all
four normalized streams for the last token. All three inputs agree
there, yet all three projection hashes differ. The selected scores
were 27.305737, 26.190771 and 25.793530. To test the reduction order
hypothesis, build with `bash build_deterministic.sh`. The controller
repeats this diagnostic with a private oneDNN attribute interceptor.
It requires the server to confirm activation.

Final timing candidates must now pass 20 trials per workflow per ID
policy (120 two-turn scenarios) on both initial and restarted runs.
A missing report, an extra call or a wrong answer blocks promotion.
This replaces the smaller finalist test. Historical screening results
retain their original sample counts.

a0de77e07421 requested deterministic oneDNN primitives. All three
selected logits were 25.29261. The first differing fingerprint moved
to the layer 3 indexer TOP_K. Other differences remain in 70 sampled
nodes in total. Uninstrumented c7384cc6aebc passed the primary 20/20
and 9/9 two-turn checks. Geometric decode reached 1.93313x and the
minimum was 1.55843x on chores wall time. Prose averaged 2.393 tokens
per round at 21.883 ms vs the estimated 7.959 ms allowance. Even
perfect acceptance at those same widths and costs would fall short.

The controller follows a successful deterministic audit with the
combined weighted reduction and fused residual kernels, using the
131072-row draft shortlist first screened on each kernel separately.
A failed combined variant leaves individual variants eligible to test.
No changes to the full target vocabulary or production environment.

3f1afc0ab7f3 passed 120/120 full two-turn workflows, including 40/40
chores, with zero extra calls. Median uncached workflow times in ms
for generated/fixed call IDs were 833.6/832.7 for schedule, 776.3/777.0
for chores and 799.6/798.7 for delivery. Limited to three synthetic
questions repeated on one fresh process. No general safety guarantee.

e63154a8fe8f verified the deterministic pull control in a fresh
131072-token slot. All 131008 synthetic tokens were evaluated with
no cache hits or truncation. Exact key retrieval took 84.820 s total.
This is a capacity check only. The 1.55843x result remains below 4x.

## Deterministic combined backend

ed55e29556ab combines the weighted expert reduction, fused residual
and 131072-row draft prefix. Text 20/20, workflows 9/9. Warm decode
116.60/135.93/264.49/252.05/274.53 tokens per second in prose, code,
structured output, edit and copy. Text geometric ratio 2.08065x.
Chores wall time limited the global result to 1.60884x.

After a complete reliability audit and long retrieval, collect warm
host intervals by verifier width. Report complete rounds only. The
median of the sum need not equal the sum of the medians. This is a
diagnostic and its measured throughput cannot qualify for promotion.

With the native environment active, build the weightedpost backend
first. Then use `python3 build_esimd.py ahead --weightedpost` and
`python3 build_esimd.py blocksteps --weightedpost`. The first variant
prefetches three 64-byte stripes per row for the following Q6 block.
Each hint covers 16 rows. Skip the final block. No second set of
decoded weights is retained. The second variant uses the transposed
scale read and eight fixed steps. Both retain the combined controller,
kernel checks and original target weights. Compare directly with
ed55e29556ab. Only improvements can trigger a new audit and restart.

a0288341ae1a passed 120/120 synthetic workflows. Median schedule,
chores and delivery times for generated tool IDs were 810.3, 758.4
and 775.2 ms. The fixed-ID arm recorded 810.7, 755.6 and 777.0 ms.
The independent speed trial estimated 20.438 ms per prose round,
compared with a 7.946 ms budget at unchanged proposal acceptance.

359504d1e56f processed 131008 uncached tokens in a 131072 slot,
retrieved the key exactly in 84.734 s total, and verified runtime
dispatch. No long-window throughput claim. f0bf29121075 preserved
all five token sequences. Complete prose and code rounds used width
four exclusively (107 and 88 samples). Median target intervals were
17.211 and 17.547 ms, respectively. Prose mean host intervals were
17.589 ms for target, 2.740 ms for draft generation and 1.167 ms for
state. These measurements include tracing overhead.

b439af9260a1 exercised prefetch for the next Q6 superblock with cached
L1/L2 hints and passed all gate/up and down checks, 20 texts and nine
workflows. Minimum 1.60234x vs 1.60884x on ed55e29556ab, geometric
decode 2.05083x vs 2.08065x. No improvement. Retain the control.

Build `python3 build_esimd.py four --weightedpost` after generating
the dense Q6 kernels. Based on the blocksteps build, short_q6.py emits
a separate pair and down kernel for up to four tokens (32 route slots).
An expert appears at most once in a token's eight distinct selections,
so it can receive at most four rows. The schedule's map uses i%8 for
the slot. Read this value directly. The short pair kernel loads four
slot indices. Both kernels emit four candidate output stores instead
of 16. DPAS inputs, accumulator order and the default wide kernels
are unchanged. First-use validation compares projection outputs with
ordinary grouped Q6 on each GPU.

Blocksteps fc1b9b6b0121 recorded 1.61633x minimum, 2.10100x geometric
decode. Audit d5b1d500a9a6 passed 120/120. Restart 470288e84005 recorded
1.62081x minimum and 2.10078x geometric decode. Both timings passed
20/20 text matches and nine synthetic workflows. The smaller minimum
is 0.47% above the combined reference, potentially within machine noise.

03d1256f57ba validated the blocksteps runtime with 131008 uncached
prompt tokens in a slot of 131072. No truncation. Exact retrieval
took 84.603 seconds. Four must exceed the smaller of the two audited
blocksteps timing results to continue to the reliability tests.

5f09d8f0ba43 matched 20 texts and nine workflows and reached 118.33
tokens/s for prose. The minimum of 1.61393x fell below blocksteps
1.61633x. No expansion or deployment of this variant. Production
remains the original Q6 MTP service.

## Per-kernel intervals and Q8 reduction

Build with `bash build_profile.sh`. Trial c41185e0801b on blocksteps
recorded kernel names on PTI hardware spans. The exclusive report
partitions time between first and last event per call. Concurrent
distinct labels are counted as overlap, including different kernels
on a single card. The device-level overlap report separately merges
all labels per PCI address. Across 22 four-row verifier calls, the
instrumented span averaged 69.25 ms including 52.00 ms with no
recorded work. PTI strongly affects submission. Neither those gaps
nor the 0.47 ms dual-device overlap estimate normal utilization.
The split Q8 projection showed 812 and 738 microseconds of exclusive
primary and peer work per call under instrumentation.

Build with `python3 build_q8direct.py --remote --reduce` in the Intel
environment. On aligned, reordered K=2048 attention projections, the
original split count is exactly eight. Assign each worker a separate
output column and another eight columns later if needed. Preserve
the eight additions in order and mask columns outside the true width.
Verify all rows on both cards at first use of each width. Any partial
layer coverage fails the trial. Comparison uses the same blocksteps
build, 131072-row draft prefix and original full target vocabulary.

7b89931268d2 recorded byte equality on 40 layers each at widths 4,
8, 9, 10, 11, 12 and 14. Matched 20 texts and nine workflows, but
the minimum fell to 1.61216x. No promotion.

## Alternating Q6 submissions

Run `python3 build_ffn.py --stagger` after building blocksteps with
--weightedpost. The backend uses the same pair.o as fc1b9b6b0121.
After validating independent scratch results, enqueue each stage on
both devices before submitting the next stage. The peer waits on the
primary input event. Each in-order queue owns its own scratch and
scatters disjoint outputs. The primary waits for the final peer event
before consumers can access those outputs. Require all 40 first-use
distributed comparisons before scoring.

efd1dc3dfdf3 passed 40 stagger checks and all 20 texts and nine
workflows. Minimum 1.60923x, geometric decode 2.10231x. No promotion.
Keep blocksteps as the experimental control. No production changes.

## Draft extension thresholds

16a2e9c83d91 permitted extending three proposals if cumulative confidence
was at least .85 and stopping thereafter below .65. The nine workflows
passed but code and prose first diverged at zero-based indices 113 and
12. No promotion. Run `python3 build_adaptive.py --burst --ladder` to
test stopping only after three, seven or eleven proposals, with the
same 11-proposal limit. The first extension uses the entry threshold
or the streak fallback. The second has its own cumulative score gate.
All tokens still pass through Q6 verification. No task labels are used.
At .95/.85 (af1dc81e1e93) and .995/.85 (e1c7913afd9d), code and prose
both diverged. Keep the original exact comparison.

ba36131d9096 at .9995/.85 preserved prose but diverged at code
token 242 (one-based, inside a comment). All nine workflows passed.
Rejected by parity. Separately, the control's median uncached chores
prefill cost was about 446 ms versus a whole-workflow 4x budget of
305 ms. The two prompts alone exceed the target.

## Q6 prompt projection

Run `python3 build_prompt_q6.py` in the compiler environment after
the reuse, weightedpost and post-blocksteps builds. Use transposed
scale loads for reordered 16-row Q6 2D loads with aligned pitch,
keeping the scalar gathers for other layouts. Unroll 8 steps of K in
the same order for the unsplit reordered Q6 implementation. This
changes the general grouped kernel including prompt processing and
short fallbacks. The dedicated paired and dense projection object
is identical to blocksteps. Require both 512 and 2048 K dispatches
with more than 256 tiles. Compare against fc1b9b6b0121.

f28ce374421d passed the 20 comparisons and nine workflows. Chores
prompt processing went from 445.8 to 442.4 ms, delivery from 436.9
to 433.1 ms and schedule from 442.5 to 439.4 ms. Minimum 1.62858x
on chores wall time. The audit 19979357113f passed 120/120.
The prompt gain is smaller than one percent and needs replication.

## Shared prompt routing

Build `python3 build_ffn.py --promptpack` after build_prompt_q6.py.
For 13 to 512 target tokens, build the expert schedule once for all
three grouped products. Convert the input only once for gate and up.
Convert the activated product directly into the packed down input.
Zero skipped routes. Reuse the private blocksteps and prompt kernels.
At two warmup lengths compare all down results with ordinary execution
of the four graph operations, byte for byte at all 40 layers. The
new projection eligibility guard retains the ordinary long path.

5f583e1e92d7 replicated f28ce374421d at 1.63301x minimum and
2.09918x geometric decode. Chores, delivery and schedule prefill took
439.6, 429.7 and 436.4 ms, respectively. All 20 text and nine
workflow checks passed. Use 1.62858x as the lower timing result.

7b450c662b3d verified dispatch of both grouped Q6 projection shapes.
The 131072 slot evaluated 131008 uncached tokens, no truncation and
exact key retrieval in 83.822 s. The timing applies to the archive
retrieval request only.

58d22e696e4c passed all 80 first-use FFN comparisons. Median prompt
costs fell to 418.0/409.0/413.5 ms for chores/delivery/schedule and
the global minimum increased to 1.68119x. Geometric decode 2.10382x.
All 20 text checks and nine workflows passed. Follow-up 33c68ecb144c
passed 120/120 two-turn workflows.

## Dense prompt layout

Run `python3 build_prompt_q6.py --dense` and then
`python3 build_ffn.py --promptdense` with the Intel environment.
Use the compact active route position for the packed column. The
schedule supplies the active count via offset 256. Pitch rounds up
to 16 columns plus a guard of 32 columns. For the paired private
producer/consumer only, ne1=-8 marks a dense schedule whose row
map already contains a slot in [0,8). Other layouts take the ordinary
tile-offset and modulo path. The two warmup checks still apply.

ba9b1ef5a49b replicated the 80 tensor checks, 20 matching texts
and nine workflows at 1.68388x global minimum. Chores prompt processing
again took 418.0 ms. Corrected draft_stats.py to skip two extra warmups
for these builds before mapping draft traces to benchmark records.
The original audit report generator stopped before handoff because
of this accounting mismatch. The corrected report arrived on the internal reviewer.

f96e792d1cf4 passed 80 FFN checks and evaluated all 131008 uncached
tokens in a 131072 slot. No truncation, exact retrieval, 83.939 s.
The unmodified long fallback processes the large chunks. Short and
medium workflow improvements do not imply a long-context speed gain.

1e8049bebd42 matched all 80 projection checks, 20 texts and nine
synthetic workflows. Minimum warm speedup 1.69302x (code wall time),
tool floor 1.71072x. Chores/delivery/schedule prompt medians 405.6,
395.1 and 404.9 ms. Warm decode geometric mean 2.10617x. At measured
acceptance the 4x wall budget requires 7.985 ms per round for code
and 8.057 ms for prose vs observed 20.784 and 20.242 ms (step_budget).
The compact layout cannot solve the remaining decode bottleneck.

Subsequent ladder candidates inherit the fastest prompt implementation
that passed the 120-workflow audit, independent restart and capacity
test. Rank by the lesser of the two floors. Skip thresholds already
known to diverge on the original decode path and require the inherited
parent's score to be exceeded before further validation.

8a9c3de1974f passed 60/60 generated and 60/60 fixed-ID tool flows.
fd38c6054b99 reproduced parity at 1.68750x (code wall), 1.70677x
minimum tool speed and 2.10094x geometric decode. The gain over
1.68119x is 0.38%, potentially noise. Do not promote on this evidence.

ac8c6fa46e43 retrieved the exact key without truncating any of
131008 uncached prompt tokens in a 131072 slot in 84.074 seconds.
Production restored. No 4x global result.

## Q6 scale offset

Build with python3 build_esimd.py foldbias --weightedpost in the Intel
environment after generating promptdense. Only pair.o changes, covering
both gate/up and down during verification. Use q*d - (32*d) with a
shared offset per 16 codes. The half mantissa times the int8 scale and
the six-bit code fits a float significand. Signed zero at q=32 can
differ before accumulation. Require byte equality for both paired
and down projections on both cards plus all output checks. The
reference is the validated compact layout, minimum 1.68750x.

73741c5f9926 kept exact text and passed nine workflows at 0.99995
entry, 0.85 continuation. Minimum was 1.66895x despite 2.14221x
geometric decode. The kernel build started during timing so a small
regression is inconclusive. Do not promote.

29b13ca51f59 with 0.60 continuation achieved 1.67046x global and
1.78518x on the slowest agent metric. No compiler overlap. Structured
output took 12 instead of 14 rounds and edits 21 instead of 23. Prose
and code took 107 and 89 rounds respectively, unchanged from 1e8049bebd42.

4bdf097269be matched 80 paired, 80 down and 80 prompt checks,
20 texts and 9/9 workflows. Minimum 1.67809x, geometric decode
2.09068x. No evidence of improvement over 1.68750x, no promotion.

## Deterministic target split and prompt transpose

Retry build_headsplit.py with 93120 suffix rows (37.5% of the full
248320 output), deterministic oneDNN and compact prompt packing.
1bc94884c6a9 verified widths 4,8,9,10,11,12. All 20 text and nine
workflow checks passed at 1.71718x minimum on chores wall. Warm rates
120.60/141.31/272.21/259.88/282.49 tokens/s (prose, code, structured,
edit, copy). Prompt processing alone still took 408 ms of the 304.5 ms
total budget on chores.

After building promptdense, run python3 build_ffn.py --promptdense
--transpose in the Intel environment. The new controller reuses the
original dense Q6 kernels. Instead of gathering input with neighboring
lanes reading different expert routes at a fixed feature, each group
loads 16 contiguous feature pairs from each of 16 routes. A padded
17-pair stride in local memory transposes that data. All lanes reach
the barrier even on a partial tile or an empty guard tile. Both
projections retain the same half conversion and column pitch.
Require two sets of 40 byte comparisons with the ordinary four-op
path under the new trace label. Inherit the output split only after
the split passes its independent audit, restart and retrieval.

389a7edf3f3a completed 120/120 two-turn checks without extra calls.
The transpose build overlapped part of this correctness-only audit.
953bcb2a7019 reproduced all checks on restart at 1.71078x minimum,
with 1.72247x on the slowest tool metric. Geometric text decode
2.14236x. Minimum remains code wall latency. No production change.

157a5d15e4fc passed exact retrieval on 131008 uncached tokens,
131072 slot, no truncation, 84.049 seconds. Verified minimum
1.71078x for the split. The speedup comes from the short workloads,
with no observed long retrieval acceleration.

53e106be4926 passed 80 prompt comparison checks, 20/20 text comparisons
and 9/9 two-turn tasks. Minimum 1.73056x on code wall time, tool minimum
1.73495x, text decode geometric mean 2.15333x. Chores, delivery and
scheduling prompt times were 402.1, 392.5, 401.0 ms. Improvements over
1bc94884c6a9 were 5.9, 2.5, 3.8 ms. Timings are warm. Initialization
was slower on first use. Decode kernels are unchanged from the split,
so differences in generated text speed could be timing variance.

9df0edd8ddd5 passed 120/120, zero extra calls. Audit median workflow
times improved by 2.3 to 4.5 ms vs 389a7edf3f3a. Restart 9d63f67fb42d
matched all 20 texts and nine workflows, but the chores median rose to
718.2 ms (1.69576x). Reject the transpose candidate at the restart gate.
No separate 128K run for this variant. Keep the deterministic 37.5%
output split as the research parent. All deployment settings unchanged.

## Shared setup for both B70s

Trial 13856d544fc6 combined the deterministic split with a 0.99995
draft entry threshold and 0.85 extension threshold. It preserved the
benchmark outputs and reached 2.20049x geometric decode, but its
minimum 1.70915x was just below the verified 1.71078x. No promotion.

Use python3 build_ffn.py --promptdense --dual-pack with the native
environment after building promptdense. dual_pack.py generates a single
submission to precompute both devices' tile, slot, and row maps and
transpose the common activation into each device's packed storage.
Two workgroups handle metadata, one per device. All other groups
uniformly exit before the first barrier. Keep the remote consumer
behind the producer event and protect scratch reuse with the existing
return dependency. Both independent first-use checks run before the
new producer and every layer compares the dual result to an all-local
GEMM. Require all forty new trace markers before scoring. This saves
two pack submissions per target layer by construction but increases
peer writes. Speed must be established with live requests.

26f034df7167 matched the 40 distributed comparisons, 80 paired,
80 down, 80 prompt checks, 20 texts and nine agent workflows. Prose
fell to 110.31 tokens/s and code to 131.45. Global minimum 1.59506x,
geometric decode 2.02867x. Reject. A four-token activation contains
16 KiB of half data. Writing a full packed slab takes 64 KiB plus
metadata. Timing alone does not identify which cost dominates.

Build with python3 build_ffn.py --promptdense --local-pack to keep
the primary schedule fused but leave peer conversion and packing on
the other card. Send only the compact activation and assigned routes
via the same peer pull as the verified baseline. Require complete
q4_local_pack coverage. The old pull markers cannot qualify.

2dce5054ac4f passed all 40 distributed checks and matched 20 texts
and nine workflows. Minimum 1.70042x on prose wall, geometric decode
2.11655x. Prose/code rounds took 20.229/20.620 ms vs dualpack
21.604/22.044 ms and split control 953bcb2a7019 19.831/20.384 ms.
Reject both variants at screening. Neither advanced to the full audit
or capacity phase. Retain the validated split and production service.

## Split prompt expert processing

Build with python3 build_ffn.py --promptdense --split-prompt after
building promptdense. The second B70 reuses its existing verifier
mirrors. For 13–512 tokens, split each selected expert by its rank,
send the input once to the other card, construct two device-local
schedules and compute disjoint FP32 rows. The final working variant
uses separate output allocations, scratch on input alias, an ordered
destination clear and a primary gather after both down projections.
The diagnostic one-shot SIGUSR2 watchdog in prompt_watch.inc applies
only in the isolated research library. Never deploy that hook. Longer chunks keep the
ordinary path. The reference still runs four ordinary graph operations
on every layer at two widths for exact output comparisons.

Start with the 48 most frequent mirrored experts on each layer.
After exactness and positive timing, use 24 if at least 45% of the
large warmup routes ran on the peer, otherwise 80. These are first-use
counts, not measured frequencies over all workload tokens. A separate
prompt marker and cap/count checks prevent silent fallback.

fe7e6ebc6fd9 (draft extension .60 on the deterministic output split)
passed the short suite at 1.71244x. Part of the split prompt compilation
overlapped this run. 71a1a3df451d passed 120/120. Restart abd8792a9250
was 1.71025x on code wall vs 1.71078x for the control, effectively
a tie and below the advancement gate. Tool minimum improved to 1.80445x
and scheduling took 685.0 ms vs 764.0 ms on the control restart.
No change to the global winner. Test the new prompt split on the
verified output split alone.

The direct peer projection in e413106f7706 timed out before the first
comparison. 22439e532879 used scratch on alias and moved the clear
before assignment, but stalled at peer projection. The worker was
stopped, causing HTTP 500. The diagnostic 0cb7b2ec60dd captured
__pthread_rwlock_wrlock inside libze_intel_gpu.so via
urEnqueueKernelLaunchWithArgsExp, in the peer down GEMM submission
following peer activation packing. Its watchdog exited 88. These trials
produced no timings. The next variant uses a persistent device-local
peer output and a primary gather of just the remote rows after join.

b6798116b5b7 and 5a10bcb52282 each passed 80 prefill comparisons,
20 text comparisons and nine workflows. Using 48 and 80 mirrored
experts gave 25.66% and 38.43% peer coverage on the long warmup.
Chores prompt times rose from 408 ms to 437.8 and 447.5 ms. Global
minimum 1.64690x and 1.63020x. Both rejected at screening. These
results do not isolate the individual cost of each transfer or kernel.
No deployment. Keep the verified 1.71078x output split as reference.

## Recurrent input snapshots

The four-row scheduler trace 51fdbb1bb80d shows three GET_ROWS
operations sharing rs_s_copy for each of 30 recurrent layers. Run
python3 build_ffn.py --promptdense --replay-gather with the Intel
environment after generating promptdense. The private controller
matches single-row contiguous F32 matrices with a common I32 index.
It skips only views, empty tensors and non-computing nodes between
the three reads. Keep the ordinary path if storage overlaps, dimensions
differ or the three cache names do not belong to the same layer.
The pending snapshot still precedes GDN. The cache update itself
is unchanged. The first use compares each copied buffer byte-for-byte
to the ordinary read. Require exactly the expected 30 layer IDs.
The intent is to replace 90 data gathers with 30 per eligible graph.
Only measured end-to-end speed can advance this variant.

cc9e99a30786 with draft continuation .97 reached 1.71250x minimum
and 2.20014x geometric decode. Audit 53429f0f99da passed 120/120.
Restart 73d90c2ed419 matched all 20 texts and nine workflows but
scored 1.70980x minimum on code latency, below 1.71078x for the
verified split. Tool minimum 1.80937x. Reject as a global improvement.

d4d9054ef041 passed 90 snapshot comparisons, 20 text checks and
nine workflows at 1.71834x minimum, 2.14965x geometric decode.
33cb1e51e421 passed the 120 workflow audit, no extra calls.
The search can combine the kernel with a previously audited draft
policy if both its timings exceed the reference agent minimum and
are within 1% or better globally. Select by the smaller of the two
agent floors. This is only an exploration rule. The new combination
must exceed the strongest confirmed control and pass all the same gates.

Restart 28e0bf2d49ce repeated exact comparisons and nine workflows
at 1.72548x global minimum and 2.1528x geometric text decode.
885b83980eae checked the 90 snapshot buffers and retrieved the exact
key with all 131008 prompt tokens uncached, 131072 slot, no truncation,
83.980 seconds. The conservative 1.71834x research floor is only
0.44% above 1.71078x. Timing noise may explain this difference.

e7c325076c18 paired the replay gather with the .97 draft continuation
selected by the complementary search. Exact text comparisons, nine
workflows, 1.80937x tool floor and 2.19787x geometric text decode.
Code wall time set the minimum at 1.71711x. The new combination did
not beat 1.71834x and did not advance. Production unchanged.

## Channels-first replay convolution

Source native-env-indexer.sh and run python3 build_ffn.py --promptdense
--replay-conv or substitute --rolling-conv. Both use the verified
snapshot gather. Match the single-use transpose materialization
followed by a four-tap F32 convolution and SiLU on the primary.
Leave cache writes in graph order. Check first use in each of 30
layers byte for byte against the original operations. The rolling
version assigns a channel to each thread and reuses the last three
samples. Exact input/output alias is safe in forward order for that
version. Partial overlap still requires a temporary buffer.

251668534999 matched 20 texts and nine agent tasks with 30/30 layer
checks. Two first-use shapes required a temporary output. Warm text
decode geometric mean 2.17202x. Chores set the floor at 1.71974x.

4d37ddf9ab84 passed the 120-workflow audit. Restart 273f0870a419
matched all texts and workflows at 1.72884x global and 2.17112x
geometric decode. e2984baa25ff retrieved the exact key at 131008
uncached tokens in a 131072 slot without truncation in 84.005 s.
Conservative minimum 1.71974x vs 1.71834x, within possible noise.
At current acceptance, step_budget.py 251668534999 gives 19.504 ms
per prose round vs 8.037 ms required. Even copying at full observed
acceptance needs 13.510 ms vs 31.296 ms. No production changes.

7a4a88c23e94 rolling history needed zero temporary outputs on the
30 checked layer shapes. 1.73440x minimum on code and 2.16923x text
decode geometric mean. 0f4d4750aece passed 120/120. Medians across
both ID modes for schedule, chores, delivery were 758.0, 703.1,
720.0 ms vs 759.3, 705.1, 722.4 ms for direct. Inclusive of both
modes, statistics.quantiles(n=20) p95 estimates rose from 767.1 to
777.4 and 730.5 to 736.4 ms on schedule and delivery. Small samples.
Restart c4e00fecb379 repeated all comparisons at 1.73522x on chores,
2.16888x geometric decode. Both runs had exact text and task parity.
6600ce5e9fb1 passed 131008 uncached tokens in a 131072 slot,
83.918 s, exact key and no truncation. Research floor 1.73440x.
The gain over snapshot gather is under 1%. Production unchanged.

## Reading both low-nibble blocks together

After the rolling build, run python3 build_esimd.py jointql --weightedpost
in the Intel environment. The private verifier reads 16 rows of 64
bytes instead of two 16-row reads of 32 bytes at each half of a
Q6 block. Split the resulting register view by row, retain the high
plane, scale and accumulation paths, and keep the prompt kernel.
This changes source-level load count. Byte traffic is unchanged.
The auto search checks the backend digest and both devices against
reference projections, and requires a gain over 7a4a88c23e94.

79ba5eb3cbd1 passed 80 paired and 80 down comparisons, all 20 text
responses and nine workflows. Global minimum 1.72603x on chores,
geometric text decode 2.15990x. Below rolling 1.73440x. Rejected
at screening without an audit, restart or 128K run. No deployment.

## Draft prefix bisection with rolling convolution

The older 65536-row screen lost parity. Start halfway to the
131072-row control with 98304 on the verified rolling backend.
The GGUF draft tokenizer shows no ASCII-only strings in the interval
[98304,131072) after replacing the GPT space and newline markers.
This is a heuristic for drafting. It does not predict acceptance
on multilingual workloads. Keep the 1024-row tail and the complete
248320-row target. If timing and parity are valid try 81920 next,
otherwise try 114688 after a non-error rejection. Every run must
beat the strongest verified parent to advance. Removing each group
of 16384 rows at 1152 bytes per row saves 18 MiB of packed draft
weights per step. No device bandwidth is inferred from this size.

5f7a1b502ec3 retained 99328 draft rows. Minimum 1.72852x on chores,
2.20437x geometric decode, 20/20 text and 9/9 tools. 1cda9f8a5e22
retained 82944. Code diverged at zero-based position 241 vs base
(token 1559 instead of 74574), so stop before warm repeats.

After both trials the search can combine a faster geometric decode
within 1% of the control floor with the audited continuation settings
that helped tools. Choose the fastest qualifying mean. Carry over
only burst, survival, second and ladder settings. Gate against the
strongest confirmed parent. cd9afa56df5b used the 98304 prefix and
.97 continuation and matched the 20 texts and nine workflows at
1.74283x minimum and 2.25553x geometric mean.

d742a45581d4 passed 120/120. Median workflow times across both ID
modes fell from 758.0 to 705.0 ms for schedule, 703.1 to 666.9 for
chores and 720.0 to 679.2 for delivery vs 0f4d4750aece. The p95
estimates fell to 707.7, 673.9 and 683.4 ms. c2a6ca354a5a passed
the restart checks with 1.74355x minimum on code, geometric decode
2.25287x, and 1.83284x tool minimum. Synthetic greedy workloads only.
b48a9e04fed1 retrieved the exact key at 131008 uncached tokens in
the 131072 slot without truncation, 84.049 s. Conservative minimum
1.74283x. Long-context speed unchanged. No production deployment.

## Combined recurrent history append

Source the Intel environment and run python3 build_ffn.py --promptdense
--window. Start from cd9afa56df5b. On the primary, match an 8192-channel
history and strided QKV view concatenated along dimension one, followed
by a cache write from a full view. With disjoint storage and no
intervening compute, write both outputs in one kernel. The later
convolution still reads the original graph buffer. Leave other cases
alone. Require both buffers equal to the unfused results on first use
at every one of 30 layers. At width four the eliminated copy would
otherwise read 6.56 MiB of intermediate windows per request round.
This is logical traffic, not an estimate of actual VRAM transactions.

81d1811e9487 checked 60 buffers and matched all 20 text comparisons
and nine workflows at 1.74917x minimum, 2.27584x geometric decode.
858033926913 passed 120/120. This audit overlapped the gate build.
Workflow medians changed by less than 2 ms and p95 estimates rose
2 to 9 ms. 044ce1e64241 independently reproduced the text and tool
checks at 1.76032x minimum and 2.27083x geometric decode.

7348bf742ee4 confirmed exact retrieval on 131008 uncached tokens in
a 131072 slot without truncation in 84.004 s. Research floor 1.74917x.
No production change.

## Recurrent output normalization and gating

Add --replay-gate to the window build command after the history
optimization passes capacity. Match single-use RMS normalization with
128 weights followed by a sigmoid on the strided Z view and a final
multiply. Assign one subgroup per 128-feature head, keep the float4
dot and warp reduction used in norm.cpp and apply sigmoid on the
12288-element QKVZ stride. First-use checks compare against the
fused RMS-weight path and separate sigmoid and multiplication, across
all 30 recurrent layers. Reject missing, repeated and malformed checks.

d79f2528626c matched all 30 gated outputs and 60 window buffers.
Global minimum 1.77757x on code, geometric decode 2.28930x, tool
minimum 1.83772x. dab2fea3a31f passed 120/120 two-turn workflows.
b07e278daffa confirmed 1.78232x on restart with all 20 texts and
nine workflows. 0a1afbe0043c retrieved the exact key with 131008
uncached tokens, 131072 slot, no truncation in 84.011 s. Capacity
only. No observed long-context gain or production deployment.

## Peer access and attention row budget

Build with python3 build_q8direct.py --remote --balance under
native-env-indexer.sh. Keep the 37.5% vocabulary output split and the
verified d79f2528626c backend fixed. First compare direct reads of
primary quantized inputs over the GPU link against a peer-local copy
at half the Q8 attention rows. Both await the primary producer event
and join the peer before releasing the input. Retain direct reads for
the 3/8 and 5/8 experiments only if fully verified faster. In each
case, copy the suffix of both Q8 planes at initialization. Local
scale offsets must reflect the full original matrix, while the peer
uses its compact row count. The six local sizes are unambiguous across
8192 and 12288 rows. Verify against original dispatch at first use
of each width on every layer. Keep other shapes on their normal path.

If direct peer input with an explicit readiness barrier fails,
build the alternate path by adding --dependency. This passes the
producer event directly to the peer XMX command group. The primary
still waits on the peer result before reusing the allocation. Only
run this diagnostic variant if the original has an execution error.

85aef0d85ea2 timed out before the first layer check with direct
reads and a separate SYCL barrier. No score. 364fc559efb2 and
09e3572d8e88 used copied inputs and 3/8 and 5/8 peer shares. Both
matched all 40 layers at widths 4, 8, 12, 14 plus all 20 texts and
nine workflows. Minimum 1.76360x and 1.75331x with geometric text
decode 2.28805x and 2.26371x. Both fell below the 1.77757x control.
No restart, audit or capacity run for those variants.

16d51c4c3061 also timed out without any attention comparisons. Its
last kernel marker was the K=256 four-column projection, as in the
barrier version. No proof of a particular driver fault. Retain
peer-local activation copies and equal row splits. No deployment.

## Accepted-round history with the fused verifier

The d79f2528626c policy permits a three-token proposal to extend if
its cumulative confidence reaches .99995, or .98 after six consecutive
fully accepted rounds. Keep both confidence thresholds, .97 at seven
and the 11-token cap, but test a streak of three. Probe one on valid
parity and workflow results, five on rejection. Never infer a speed
result from the number of longer drafts. Use the same 20 exact text
comparisons, nine workflows, independent 120-workflow check, restart
and 128K retrieval gates. The policy uses only local sequence state.

0d0ebb54c86f at three accepted rounds matched all 20 text and nine
workflow checks. Code used 87 vs 90 rounds, copy 14 vs 15 and prose
107 vs 107. Combined minimum 1.79280x on chores and geometric decode
2.30482x. 6c2e85d45a78 passed 120/120. Medians from this audit vs
dab2fea3a31f changed by -12.8 ms schedule, +11.6 ms chores and
+1.0 ms delivery. 906c17aaf61d repeated all comparisons at 1.81299x
minimum and 2.29835x geometric decode. 05087b8ab50f passed exact key
retrieval using 131008 uncached tokens in 131072, no truncation,
83.978 seconds. Retain the lower minimum. No deployment.

8efc02fc9632 at one accepted round diverged on prose token 115
and code token 118 (one-based). Rejected without warm repetitions.
When the two endpoints disagree on parity or workflow validity the
search tests the remaining integer midpoint against both confirmed
scores. Exceptions do not count as parity evidence.

fa3b07121688 at two accepted rounds passed 20 texts and nine workflows
at 1.80278x on prose wall time and 2.28452x geometric decode.
ed9ba7928fd8 passed 120/120 with zero extra tool calls. the internal reviewer notification
succeeded on retry. b1a75b0c8fa3 matched all checks on restart, 1.80426x
minimum, 2.29359x geometric decode. 85 code rounds, 107 prose, 14 copy.
593b0d8b1438 passed 131008 uncached tokens in the 131072 slot, exact
retrieval with no truncation in 84.018 s. No evidence of long-context
acceleration. Retain 1.80278x as the research floor. No deployment.

## Least-squares draft projection

Run OMP_NUM_THREADS=10 ../.venv/bin/python fit_head.py after the
original Q4 head is built. The private CPU fitter starts with the
Q4_0 block, tries both signs and three clipping points, and alternates
nearest-code assignment with a least-squares scale rounded to FP16.
Only a strict reduction in squared error can replace a block.
The Python driver independently decodes every block and compares
the other 31 tensor digests and shapes to the Q8 MTP source.
Training data and benchmark responses are never inputs. Before
launch the search verifies the full file digest and after launch
it requires the fitted model in the draft loading trace.

15,746,198 of 15,892,480 blocks improved. Sum of squared errors vs
the Q8 source fell from 1268.57266 to 1135.77736, ratio 0.895319.
The 1,752,526,304 byte GGUF is private. The Q6 target, 98304-row
draft prefix, 1024-row tail and two-round policy remain unchanged.

5505c6ca9f81 verified the fitted GGUF at load time. The nine agent
workflows passed. Code accepted 172/267 vs 169/275, but token 242
changed from 74574 to 1559. Different continuations confound the
acceptance comparison. Prose matched with 146/323 vs 147/320 accepted
and needed 108 rounds vs 107. Rejected on exact parity at screen.
No warm speed, audit, restart or 128K credit and no deployment.

## Verifier logit traffic

Build with `bash build_readback.sh`. The single-worker probe pairs
full F32 248320-wide host destinations with unique sampler reads by
address and transfer generation. Repeated reads count once. The
private trace includes memory addresses and stays on the host.
Only aggregate counts are sent to the internal reviewer. No copy is suppressed.
The CPU submission to first read interval includes outstanding GPU
work and synchronization. It cannot isolate PCIe transfer latency.

b6ae85da4e60 matched the leading screen on all five prefixes (128
tokens or early end). Used / copied rows were prose 128/198,
code 128/182, agent 115/121, edit 128/141 and copy 128/128.
Across the whole trace including warmup, the median submission to
first read interval at width four was 1.816 ms over 107 transfers.
Even eliminating that entire interval would leave most of a roughly
19 ms prose round. These diagnostics cannot qualify for promotion.

134a9db30510 requested experimental backend sampling with
LLAMA_ARG_BACKEND_SAMPLING=1. The worker inherited the setting.
No full raw rows were observed and all 627 tokens matched. Rates
for CPU vs backend in the same order were 101.76 vs 101.17,
136.74 vs 136.36, 278.26 vs 274.67, 257.82 vs 251.83 and 299.18
vs 293.98 tokens/s. These are single short instrumented runs.
No evidence of a gain, so keep compact CPU sampling. A zero trace
alone is insufficient to prove device placement or absence of
other transfers.

## Confidence cuts on the leading verifier

Run `python3 short_policy.py` to replay first and second proposal
confidence products on eb57ee5e36b7. Exclude the warmup and last
round of each request. With cutoff .35 the same histories would
have saved 23 proposals on prose and 10 on code while losing one
accepted token on prose. At .30 the estimates are 12 and 7 with
the same cost. Earlier histories cannot model downstream changes,
so these numbers only select experiments.

The controller combines the existing ladder with the dual-card
short Q8 attention kernels and checks both extra widths on all
40 layers. Use `python3 build_headsplit.py --short` under the same
native environment to enable the follow-up. Choose the stronger
of the two parity-passing cuts by minimum wall and decode ratios,
including agents. The new target projection splits 248320 rows
between cards at two and three positions as well. Check each
width byte for byte against the unmodified dispatch on first use.
Require both new widths in the short screen. The baseline long
retrieval test can encounter a subset of the widths.

Trials 54640d6b9682 (.35) and 4220018bbb1c (.30) passed all 20
responses and nine workflows. Their minimum gains were 1.78444x
and 1.80048x. Trial 78b2b5dbd6a7 extended the .30 policy with
a split target head. The result matched at widths 2, 3, 4, 8 and
12, with minimum 1.80226x. Prose reached 125.21 tokens/s vs
125.07 with .30 alone. The difference is too small to establish
a benefit and the minimum remained below fa3b07121688 at 1.80278x.
Do not advance to restart or capacity trials. Production unchanged.

## Splitting the recurrent and attention output projections

Run `python3 build_q8direct.py --remote --output` under the Intel
native environment. The private module is loaded ahead of the
existing input, vocabulary and K256 hooks. Only the Q8 reordered
4096 by 2048 ssm_out and attn_output tensors on device one at
widths 4, 8 and 12 qualify. All other operations pass through.
Retain the primary full quant and scale planes, mirror the last
1024 rows in compact form on the peer, copy quantized activations
after their producer and join peer writes before any successor.
Forty replicas cost 170 MiB. The controller adds this amount to
the headroom check and hashes the new module into the trial key.

Both halves preserve the original XMX reduction dimensions. The
first call per tensor per width compares all scores bytewise to
ordinary dispatch. The controller requires 30 distinct recurrent
layers and all 10 attention layers for each width. Full context
can encounter a subset of widths. Compare against fa3b07121688.

62a14c88f49e verified all 120 layer and width combinations. Exact
20 responses and nine workflows. Minimum 1.75924x on agents. Prose
124.47 tokens/s vs 125.18 for the reference. Reject the split.

For a single-card alternative, append `--local-output` to the
build command. K4096 divides into sixteen groups of 256. Each
worker writes a contribution for the whole output tile into
shared memory. After the barrier, assign one worker to each active
output column and add the sixteen contributions in the original
order. Specialize the shared memory allocation for sixteen workers.
Use the same width and byte checks. This path needs no peer replica.
The input projections and experts continue to use both cards.

82ae9fc04026 verified all 120 layer and width combinations and
matched all 20 responses and nine agent workflows. Warm text
minimum 1.81171x, geometric decode 2.29784x. Chores wall 1.78311x
limited the global result. All width checks had completed by the
end of the third request. This was before the chores measurement.
The small observed throughput changes do not establish a reliable
gain. Neither candidate advanced to the longer reliability and
capacity checks. Keep fa3b07121688 as research reference only.

## Host budgets and intermediate prompt layout

Trial f8c9c33bd846 recorded one uncached request per case against
fa3b07121688. All five token comparisons and three two-turn tool
checks passed. Host process intervals may include asynchronous work
submitted earlier. Prose averaged 16.51 ms for the target, 2.56 ms
for single-token drafts and 1.21 ms for draft state. Tool prompts
alone exceeded the full 4x wall limit in all three cases. Schedule
462.45 vs 334.09 ms, chores 416.39 vs 304.47 and delivery 397.99
vs 332.82. Negative decode budgets mean the remaining request stages
already exceeded the wall target. No diagnostic timing is ranked.

Use `python3 build_ffn.py --promptdense --window --replay-gate --layout`
in the native compiler environment. The layout mode controls two
independent changes on prompts of 13 to 512 tokens. Bit one suppresses
the intermediate output map for the gate and up projections, then
reads those buffers by schedule row when packing the down input.
The last projection restores original token and slot order. Bit two
uses the same expert validity condition as the device scheduler to
zero only dropped rows, respecting the token stride. The private
server verifies against the unmodified graph on all 40 layers at
both 14 and 338 tokens before ranking. All three modes require their
own trace tags, binary hashes and checks. The decode path is unchanged.

ff756924c437 (route order) scored 1.79646x minimum. f656a21a105e
(selective clear) scored 1.82190x, then passed 120/120 workflows
in 4553f55781b3. Fresh restart ebcd8474116e reached 1.81732x
minimum and 2.29167x geometric decode with 20/20 matching texts and
nine workflows. Median schedule, chores and delivery prompt times
were 393.94, 394.69 and 385.57 ms, down from 403.29, 404.48 and
394.29 on fa3b07121688. The incremental gain is small and subject
to noise. c0558c82fac5 retrieved the key exactly in 84.078 seconds
from 131008 uncached tokens without truncation. No long-context
speed claim. 72e1ceb68613 (both changes) reached 1.81279x, below
the confirmed selective clear minimum. Use 1.81732x for subsequent
research comparisons. Production is unchanged.

## Prepare primary routes while choosing expert placement

Append `--route-stage` to the layout build command. On the verifier
only, have the placement launch prepare both the original peer
input and the primary packed 16-column input. The placement workgroup
uses local storage to rank each active primary route, map duplicate
experts to their first occurrence and assign token slots. All 128
threads reach the barrier before unused lanes return. The peer and
the all-local reference keep the previous scheduling path. During
initial validation rebuild the primary input after independent
projection checks overwrite it. Compare distributed output to the
all-local path for each of 40 layers. Thereafter the primary skips
one pack_routes submission per layer on the short verifier path.
Use layout mode 2 from f656a21a105e, confirmed minimum 1.81732x.

055ad20aca2c verified all 40 distributed outputs but slowed the
minimum to 1.77040x. The primary preparation now precedes peer
work. The trial does not isolate how much this changed overlap.
Keep the earlier scheduling path.

## Clearing dropped verifier routes

Append `--route-clear` instead of `--route-stage` to the layout
build. For each of eight slots per token, the primary down pack
checks both route IDs. If both are negative the 256 packing lanes
each clear eight elements of the corresponding output row. Repeated
experts have only one active tile, so tile activity alone cannot
tell whether a slot is assigned. Peer writes and primary writes
are disjoint. Retain the peer event dependency with a barrier.
Compare against the all-primary reference at every layer.

906d374002fa checked all 40 distributed outputs, 20 matching texts
and nine workflows. Minimum 1.81330x on prose wall, geometric
decode 2.29978x. This is close to the 1.81732x reference but did
not clear it. No restart, long-context or deployment credit for
either variant. Production restored.

## Timing synchronization after expert projections

Append `--expert-clock` to the layout build command and use
`expert_report.py` through the search controller. This probe requires
native SYCL profiling tag support. All timestamps use the primary
queue clock. Sample just after the input producer, after the primary
down projection and after a barrier with the peer completion event.
Read timestamps from the previous round at the next layer zero.
This changes submission behavior and adds a barrier. The interval
includes synchronization and marker overhead, so it cannot establish
how long the peer kernel itself ran. Only complete 40-layer groups
are accepted. Each width needs at least four samples for reporting.

The trial requests 40, 45, 50, 55 and 60 percent of unique experts
for the peer, limited by the 80 resident mirrors. Observe prose and
copy at 96 tokens. A second phase disables profiling markers and
compares all five shares forward then backward on 128-token prose,
code and copying requests. The worker reads its control file at each
round in both phases. The measurements are diagnostics only. Require
the same token prefixes throughout, independent of the selected quota.

3d0b072050ed stopped at a prose mismatch while requesting 55%.
The revised diagnostic logs and excludes every affected quota
without aborting independent comparisons. On acd73b485766, all
40 requests matched. The first discrepancy was not reproduced.
At shares 40, 45, 50, 55 and 60 percent, the four-position median
primary intervals across 40 layers were 3.793, 3.580, 3.345, 3.231
and 3.032 ms. Join intervals were 0.172, 0.172, 0.198, 0.298
and 0.588 ms. The intervals are separately aggregated. Untraced
prose medians for 50 and 55 percent were 136.44 and 136.34 t/s.
No evidence for a large gain from redistribution alone. Refine to
52 percent without the profiler or control file, holding the other
settings at f656a21a105e. Require the quota in all 40 layer logs.

38fbb8392909 at 52 percent passed 20 text comparisons and nine
workflows at minimum 1.81949x. d4ecb486c9eb passed 120/120 without
extra calls. The independent restart 19394680cf4b reached 1.81571x,
below the 1.81732x reference. No capacity run or promotion for 52%.
Keep the 50% research setting. Production restored.

## Independent draft calibration

Run `python3 build_adaptive.py --burst --ladder --calibrate` to
record the first eight MTP probabilities for each proposed position.
The search uses the f656a21a105e target and policy. Synthetic requests
are separate from speed and quality cases. `draft_calibration.py`
uses 16 training requests and eight validation requests. It checks
anchor positions and accepted IDs against returned tokens and excludes
the unverified tail and every position after the first correction.
The raw synthetic traces stay on the test host. The handoff runs
`../.venv/bin/python fit_rerank.py trials/TRIAL` and includes aggregate
scores and fitted weights.

The regularized binary logistic fit compares only the top two proposals.
Features use score margins, depth, token ID ranges, frequency and suffix
matches over at most 128 previously generated tokens and the preceding
MTP distribution in the same round. The training labels exclude targets
outside both options. Validation counts those as misses for both. A
positive net on fixed histories is a hypothesis for live testing and
cannot establish an acceptance or throughput gain by itself.

b7c23655b962 yielded 3518 labeled training positions and 1795
validation positions. On training, 211 changes corrected 78 and broke
42. Validation made 124 changes, correcting 25 and breaking 41.
Net correct changes by validation prompt were -7, -4, 0, 2, -4, -3,
0, 0. The original top choice matched 1331/1795 (74.15%). The fitted
model matched 1315/1795 (73.26%). Even perfect selection between
the two candidates on those fixed prefixes would match 1491/1795
(83.06%). These are position counts, not predicted tokens per
second. Different choices change subsequent states and rounds.
Reject the fitted weights. No live decoder or production change.

## Reuse earlier passages within an MTP round

Run `python3 build_adaptive.py --burst --ladder --suffix` under the
Intel runtime. Compile the independent matcher test with
`g++ -O2 -std=c++17 -D_GLIBCXX_ASSERTIONS test_suffix.cpp -o build/test_suffix`.
Only the current request supplies candidates. Match backwards up
to 64 tokens from the current tentative prefix. Inspect at most
8192 historical endpoints. Reject conflicts for equally long matches.
Require the entire continuation to exist in the prior token history.
No new cross-request cache. Keep the full target verification, draft
state catch-up and rollback logic. Only greedy MTP with a full
11-proposal allowance can trigger the matcher.

Mode 1 runs after three MTP proposals would have extended. Match
at least eight tokens and fill the remaining eight slots. Mode 2
requires probability at least .98 after one MTP proposal and at
least twelve matching tokens before filling the ten remaining slots.
The logged skipped count is proposal slots filled from history.
It does not imply the unaided adaptive model would have generated
every slot before its own stopping decision.

7cb025820088 (mode 1) used 30 extensions through the first screen
including warmups and workflows. The repeated medians reached
358.6 t/s on edits and 362.0 on copies. Minimum 1.80237x vs
f656a21a105e at 1.81732x. No global gain or deployment.

17f4cdc974dc (mode 2) reached 370.1 t/s on edits and 374.6 on
copying but 279.4 on structured output. Minimum 1.81696x and
geometric decode 2.51262x. Both modes matched 20 text responses
and passed nine workflows. Neither advanced to the audit.

Add `--sustained` to the suffix build command for mode 3. Require
a preceding fully accepted round, first proposal probability at
least .98, and at least 16 matching tokens. The additional guard
is intended to avoid extending isolated matches in new text.

7989714fc1a5 (mode 3) passed the same text and workflow checks.
Medians in t/s were 126.3 prose, 151.7 code, 298.8 structured,
369.4 edits and 373.4 copying. Geometric decode reached 2.54210x.
Chores wall limited the minimum to 1.81600x. No promotion or
long-context speed claim. Keep f656a21a105e as research reference.

### Prompt reduction and residual fusion

Build from the research directory with the native indexer environment loaded.

    python3 build_ffn.py --promptdense --window --replay-gate --layout --long-fusion

The private build/longfusion backend extends the verified 2–12 token
kernels to 13–512 tokens. Q4_LONG_FUSION selects the eight-expert
weighted sum (1), sigmoid/scale and four-stream residual (2), or both
(3). Shape, stride, use-count and alias guards remain in force.
When an input overlaps the reduction output, compute into separate
scratch then copy. The warmup must independently match stock graph
outputs byte for byte in both 13–256 and 257–512 token buckets,
40 reductions and/or 80 residuals each. Missing or duplicated names
fail the trial. Search compares the same workload to the frozen
production baseline, with f656a21a105e as the research control.

Run `python3 phase_targets.py TRIAL` on a full screen to estimate
remaining factors over the candidate for the 4x goal. For each
request keep tokens and wall minus prompt and decoding time fixed.
Scale decoding duration, then bisect the prompt duration multiplier
until median wall meets a quarter of the production median. A null
prompt factor means no finite prompt speed suffices. The inf column
assumes free decoding. Compare combined tool throughput separately
from first-turn wall. Estimates omit changes in synchronization,
speculation and overlap and never affect search ranking.

Mode 1 (2a79c77c44ba, 6ad148da9257 audit, a3eacdcd84a1 restart)
passed 80 reduction checks per process, both 20-text/9-workflow
screens and 120/120 tool audits. Median schedule, chores, delivery
prompt ms were 387.44/389.68/383.19 then 384.59/386.53/376.98.
Global minimum fell from 1.82096x to 1.80830x after restart.
No capacity run or promotion. The restart requires at least 2.1824x
further prose decoding for throughput. With hypothetical 2.5x faster
decoding, chores would still need 1.9879x further prompt acceleration.

Mode 2 (4d5463e959ab, 319332ddee1d audit, 89384a877e51 restart)
passed 160 residual comparisons per process, both screens and
120/120 tool audits. The 1.82076x minimum slipped to 1.81692x,
below the 1.81732x reference. No promotion or capacity validation.

Mode 3 (cc500884dbff) passed all 240 comparisons and the 20 text
and nine tool checks. Median prompt times 374.97/376.00/367.51 ms
saved 20.71/21.64/18.96 ms over f656a21a105e. Tool minimum reached
1.89568x and geometric decode 2.30275x. Prose wall limited the
screen to 1.80027x. Exclude from promotion without a followup audit.
Keep the pair for future prompt experiments. The first priority for
a global gain remains reducing prose verifier time.

### Grouping recurrent cache writes

Build with `python3 build_ffn.py --promptdense --window --replay-gate --layout --store`
in the Intel indexer environment. The private backend groups four
consecutive pending key, value, gate and beta copies into a single
float4 kernel. Q4_INCLUDE_STATE=1 also copies the preceding 524288
float recurrent state in the same launch. Only view/no-op nodes may
intervene. Check same-layer names, strides, type, alignment, contiguous
destinations and non-overlap, then copy from each original token pitch.
Compare each resulting cache view byte for byte against the original
CPY execution on first use for 2–11 and 12 stored positions. Require
both checks in all 30 recurrent layers. Larger prompts store only
the first 12 pending positions as in the original graph. Tests against
f656a21a105e retain its previous backend settings and change only this
copy path. This is a single queue, single request experiment.

fc58d8720d36 reached only the 30 longer-prompt comparisons. The
original ggml_sycl_try_gdn_cache_fusion already passes short replay
outputs directly to the GDN kernel, bypassing the CPY dispatch.
Excluded the trial and removed both CPY options from the search.

### Recurrent state column sharing

After the layout build run `python3 build_recurrence.py` in the same
compiler environment. The private link reuses the f656a21a105e
dispatch, paired expert and prompt objects. Change only the 128-wide
single-sequence GDN replay path with 32 value heads, 16 key heads and
four pending outputs. Q4_GDN_COLS selects two or eight state columns
per subgroup instead of four. At each new cache address direct the
four-column reference into independent scratch, then compare attention,
state, keys, values, gates and betas byte for byte to the new path.
Require 30 distinct state banks at 2–12 tokens. Long prompts and other
shapes retain the original dispatch.

435194daa6d6 (two columns) and f5fc01cc7161 (eight) each passed
180 buffer comparisons, 20 text checks and nine tool workflows.
Prose speed was 125.46 and 123.91 t/s, with global minimum 1.80921x
and 1.78656x respectively on prose wall time. Both below 1.81732x.
No promotion, followup audits or capacity claims. Retain four columns.

### Predicting the benefit of a third MTP proposal

Build with `../.venv/bin/python build_adaptive.py --burst --ladder --learned-stop`
under the Intel compiler environment. Fit a regularized binary logistic
model on 1336 rounds from the 16 independent prompts in b7c23655b962.
At depth two, use only the current top scores, cumulative confidence,
margin and candidate ID bands. Predict whether the target accepts
through proposal three, including earlier mismatches as negatives.
The draft always verifies the first two proposals. At higher estimated
probabilities keep the existing 3/7/11 policy. Compare cuts .14, .10,
.18 against f656a21a105e with the existing short dual-device Q8 paths.
Require 40 layers of three-row attention and the three-row target
projection. Two-row verification is not requested by this policy.

On 676 independent validation rounds, .14 would have skipped 108
proposals with eight accepted tokens lost. At .10 the estimate is
43/4 and at .18 it is 169/16. Those are one-round estimates. Live
timing includes all changes to the subsequent draft history.

The .14 trial f3e83dfcd2ee reached 1.80412x and .18 ee9ecdf12a19
reached 1.77594x, both limited by chores. The .10 trial 530d2e781ff1
reached 1.82432x, followed by 120/120 tool calls on e77b4521d381.
The audit used a separate, unscored request after the tools to
exercise width three. The tool requests alone did not take the early
stop at .10. The fresh run 25a5a3d8a071 reached 1.82003x, geometric
decode 2.29382x. c1542d7bf0b7 retrieved the exact key at 131008
uncached positions in 83.963 s without truncation. This verifies
capacity only. Keep 530d2e781ff1 as the numerical research reference.
Its margin over f656a21a105e is too small to establish superiority.
All four screens passed 20 text and nine workflow checks. Median
prose discarded proposals were 164, 156, 145 for .10, .14, .18 vs
173 for the reference. None changed the 107 verification rounds.

For the combined trial add `--suffix --sustained` to the learned-stop
build. Reuse the identical .10 predictor with both prompt fusions
and the guarded 16-token history match. Require the existing checks
for all three optimizations and beat the strongest confirmed control.

Combined d363387b0351 reached 1.82212x and 88c191ef7858 reached
1.82320x after a restart, both limited by prose wall. Geometric
decode reached 2.54733x and 2.53999x respectively. Editing was
370.45 then 368.9 t/s and copying 374.25 then 373.0. Both matched
all 20 text requests and nine tool workflows. The two-turn tool
minimum reached 1.88338x and 1.88349x. Audit 2f629314ae48 passed
120/120. Prose stayed at 107 verification rounds, 164 discarded
proposals and 147 accepted, as on the .10 parent. The main repeatable
gain is on editing and copying. No production promotion.

88c0e3115a38 passed exact retrieval with 131008 uncached tokens
in 84.032 s with no truncation. Use d363387b0351 at 1.82212x as
the strongest numerical reference. No 128K speed comparison.

### Intermediate verification widths

From the native Intel indexer environment build private extensions.

    python3 build_q8direct.py --remote --short --middle
    python3 build_headsplit.py --short --middle
    ../.venv/bin/python build_adaptive.py --burst --ladder --suffix --sustained --learned-stop --middle

Keep d363387b0351 as control. Only when the existing draft would
stop after three proposals, allow an extension if the product of
the proposal probabilities meets Q4_MIDDLE. Recheck the product
after proposals four through six, then resume the usual seven-token
decision. Retain the fitted cutoff at depth two and the sustained
history reuse. Invoke exact-sized XMX split Q8 attention and output
kernels at verifier widths five through seven. For each exercised
width require byte agreement on every attention layer and the full
248320-row target head. Skip unused widths during the tool audit or
capacity check. Screens must exercise at least one additional width.
Test .98, .90 and .995 in that order. Log proposals and rounds
separately because additional accepted tokens can cost more than
the saved rounds.

e83f32778b75 (.98), 5257cca7b3a9 (.90) and ac82f1865c56 (.995)
all failed the initial text screen. First differing prose/code indices
(zero based) were 98/84, 12/117 and 90/84. The first two exercised
widths 5/6/7 and the last 5/6. All exercised split projections matched
stock at the same width. This does not establish equivalent numerics
across widths or identify the cause of sequence drift. Median control
prose/code rounds were 107/85. Single screens recorded 100/85, 102/75
and 103/86 respectively, on different outputs. No speed credit, no
warm repeats, audits, restarts, capacity tests or deployment. Retain
d363387b0351. Prefer reducing cost at the validated widths.

### Shared expert merge

Build under the native Intel environment with
`python3 build_ffn.py --promptdense --window --replay-gate --layout --long-fusion --shared-gate`.
The controller duplicates d363387b0351 and changes the private
backend only. Q4_SHARED_GATE=1 merges the shared sigmoid, broadcast
multiply and addition with the routed experts. Mode 2 additionally
performs the four-stream residual in the same launch. Mode 3 limits
the latter to 2–12 positions. Keep exact shape, consumer, operation,
dtype and layout checks. If a write could clobber input still needed
by another thread, use scratch and an ordered copy. Compare to the
original sigmoid, multiply and add and, for the joint path, q4_post.
The latter independently compares to standard residual dispatch.
Require 40 distinct layers at each of 2–12, 13–256 and 257–512.

Mode 1 af7a475586ae and restart c0212c9761bb passed 120 shared
comparisons per process, with no scratch copies after verification.
Both passed 20/20 text and 9/9 workflows. The minimum was 1.83412x
and 1.83562x on prose wall, geometric decode 2.55919x and 2.55826x,
workflow minimum 1.89090x and 1.90268x. Audit 0eac0b66e9f6 passed
120/120. cb3b3e344773 retrieved the exact key after 131008 uncached
positions in 84.064 seconds, without truncation. Capacity only.
Keep af7a475586ae as the research reference.

4312acea9159 failed the joint output byte assertion at the first
14-token batch. 279c8d7cb835 matched the 14-token non-joint branch
and failed on the short joint branch. Both were excluded before
timing. Add `--shared-round` to the build above to limit disabled
contraction and reassociation to the expert sum. Leave residual
multiplication and addition under the original compiler settings.
On mismatch retain the checked reference output, disable the
experimental path and reject the trial. Do not retry the old builds.

With residual arithmetic restored, 0bb75aaa6e10 matched all 120
buffers but needed two scratch copies in the longest bucket. Its
minimum was 1.82695x. Mode 3 632667e2b11e reached 1.83959x and
1d87de2c9a10 reached 1.83529x on restart, geometric decode 2.56226x
and 2.55002x. No scratch copies in either set of comparisons. Both
matched all 20 texts and passed nine workflows. Audit 5e205cc407c4
passed 120/120. 180e8d335d99 retrieved the key at 131008 uncached
positions in 84.089 seconds with no truncation. Use 632667e2b11e
as the numerical reference. Its lead over af7a475586ae is within
observed run variation. No promotion or 128K speed claim.

### Rotating primary GPU stage timing

Build with the shared-round command and `--stage-sample`. The
private single-stream diagnostic brackets a tagged code/prose pair
with two untagged pairs in the same process after the tool workflows.
The extra host clock measures intervals between llama_process calls.
The GPU sample rotates over four of 40 layers at each four-position
target forward, reading tags in the next pass. Report sums of per-layer
medians. Estimates omit work outside the markers, include submission
gaps and inter-device waits, and never enter the ranking.

Attention starts at the first HC_PRE and includes the next HC gate
through the second HC_PRE boundary. In recurrent layers the GDN and
linear output launches provide two interior boundaries. Routing starts
at the second HC_PRE and ends at the first expert projection. Expert
work ends at the weighted sum. Reduction and shared projections end
just before the expert sigmoid. The final interval covers the shared
merge and residual. Measure host draft/state separately.

998c094a5d00 matched production on both tagged and all four control
requests. For prose the mean untagged host target/draft/state times
in the first control were 16.225/2.448/1.150 ms. The sampled GPU
expert interval was 3.633 ms, attention 2.819, linear input 2.009,
reduction/shared 1.481, linear output 1.431, routing 1.027, delta
plus normalization .484 and final residual .227. Code experts 3.883 ms.
Tagged wall relative to untagged was 1.0491 prose, .9910 code.
These intervals are diagnostic and do not sum to full request time.

### Short expert output loops

Build with `python3 build_short_expert.py` after the shared-round
and post-blocksteps builds in the native environment. For one to
four tokens, top-eight selection yields at most four hits per expert
because each token selects distinct experts. Unroll only four output
columns for paired and down projections and load four route slots.
Keep all 16 DPAS columns and the original accumulation order. Mode 2
also loads each paired input tile in two contiguous 128-word reads.
The packed input always has 16 columns and starts at column zero.
Longer batches keep the 16-column output loops. Require markers and
paired/down byte checks on both GPUs across all 40 layers at 32
routes. Compare full unprofiled runs to 632667e2b11e.

### Isolated router canary

The native router normally propagates its environment to every child.
Build a private router library with `python3 build_worker_router.py`
in the same Intel compiler environment. The research service stages
the cc2733dcd4a0 child libraries and draft separately, alongside the
production model registry. The private router clears its LD_PRELOAD
on spawn and selects the custom launcher only for one exact model ID.
Other children use the original server executable. The trial uses a
temporary loopback port. Test three HTTP streaming chat requests with
default sampling and cache reuse, the three synthetic tool workflows,
model inventory and loaded Qwen worker libraries. No production
configuration writes. A canary cannot attest to normal latency under
concurrent users, non-greedy output parity or other models' generation.

The four-column store trial cc2733dcd4a0 reached 1.84105x, with
b8847a5b6b8b passing 120/120 tools and c487017143fc confirming
1.83784x on restart. e327c834a70f retrieved the exact key across
131008 uncached tokens without truncation in 84.009 seconds.
Contiguous reads 04ed107b16a4 reached 1.83246x. No promotion.
All three screens passed 160 projection checks, 20 texts and nine
workflows. The gain vs 632667e2b11e is small. Use cc2733dcd4a0 as
the current research reference.

## Profiling uncached tool prompts

Build the shared-round variant with both --stage-sample and
--prompt-sample after building shortexpert. Run bash run.sh --prompt-sample
once under the ordinary locking and recovery workflow. This is a diagnostic
on the cc2733dcd4a0 configuration. It never receives a speed score.
It captures every layer during the two prompt passes in each synthetic
workflow, bracketing the tagged workflows with untagged controls.

Trial 9200c458f11c passed nine workflows and the 160 short expert
comparisons. All six captured prompt passes covered 40 layers.
The primary GPU interval from expert projection through the start of
weighted reduction took 69.46 to 79.39 ms, versus 33.37 to 36.00 ms
for attention. Tagged prompt latency was 1.001 to 1.119 times the
control median. Tags include queue gaps and waits. The first schedule
control was 217 ms versus 175 ms after warmup. Use repeated warm
controls before claiming any performance gain. The expert stage is
the largest individual interval in both prompt and verification.
It cannot independently close the gap to 4x.

The live 37df153d7231 worker now holds mirrored weights. The preflight
accounts for its existing allocations only when that release's library
is mapped into the router's single child. After stop, the controller
rechecks actual free memory under both GPU locks without any credit.

## Flat prompt projection addresses

Run python3 build_flat_prompt.py in the Intel environment after
building promptdense, sharedround and shortexpert. The candidate
keeps the four-position verifier unchanged. For private eight-route
prompts, gather only the current 16 or 32 columns and compute one
32-bit output offset per column before the K loop. Require packed
pitch <=4128, M=512 or 2048 and contiguous output. The maximum
offset is 4096*2048-1 floats. Other layouts keep generic execution.

59ea0c06ce1f verified all four shape markers, 80 prompt checks, 160
short checks, 20 matching generated texts and nine workflows.
Warm minimum 1.84074x versus cc2733dcd4a0 at 1.84105x on the same
screen. Tool minimum 1.89530x vs 1.89624x. Two-turn prompt medians
in ms for schedule, chores and delivery were 376.58, 376.00 and 367.97
vs 376.17, 376.92 and 368.33. Differences are below one millisecond
and inconsistent in direction. No evidence for replacing production.
The automated audit threshold compares to the lower confirmed restart
floor of 1.83784x. A queued audit is not a promotion.

## Value of extending three proposals to seven

Build in the Intel environment with
`../.venv/bin/python build_adaptive.py --burst --ladder --suffix --sustained --learned-stop --opportunity`.
Use `bash run.sh --opportunity` for the private diagnostic. The controller
starts from cc2733dcd4a0 and captures eight independent validation
controls with the regular policy. It then arms a file switch for
16 training and eight validation requests. Every nonterminal round
must contain exactly seven proposals with positions and accepted
prefixes checked against actual generated IDs. All proposals still
require target verification. Never deploy this diagnostic library.

Use `../.venv/bin/python fit_extension.py trials/TRIAL`. Four regularized
logistic models predict acceptance through proposals four to seven
from only the first three distributions. The sum estimates additional
tokens. Select a cut on training examples only. The fixed-prefix
counterfactual compares to stopping every draft at three, with one
bonus token and the measured ratio of median eight-row to four-row
cost. It omits altered future histories and uses instrumented timings.
The oracle column extends on positive realized gain even when that
gain may be too small to pay for the added time. It is a diagnostic
for comparison, not an optimal bound. No score or promotion.

1d88531e4fc5 observed 1175 training and 647 validation rounds.
Four-row controls took 19.686 ms and forced eight-row rounds took
26.803 ms (median of request medians). Forced drafting reached
0.799 times adaptive median decode rate and none of the eight full
validation sequences matched. Reject unconditional extension.
The cost model selected a predicted extra count above 1. On validation
it extended 137 rounds, adding 265 accepted tokens. Fixed-prefix
rate was estimated at 1.08055 times always stopping at three. The
reference here differs from the actual adaptive production policy.

Build the candidate with the same options, replacing --opportunity
with --extension. The private library computes the four predicted
probabilities from the first three proposals of the current round.
Only extend a draft otherwise ending at three. Keep the existing
early stop, suffix reuse and the seven-to-eleven decision unchanged.
A different generated sequence fails the screen.

4ff34ffd68d0 extended 60 rounds through warmups, workflows and
the initial screen. All nine workflows passed. The code sample
used 72 verification rounds vs 85 on cc2733dcd4a0. Prose used
106 vs 107. Reject the candidate. Code first differed at token
117 (8780 to 12), prose at token 12 (1532 to 748). These match
both the offsets and token IDs from 5257cca7b3a9. The latter used
a different policy and a five-proposal block where this one used
seven in the fourth prose round. The first prose draft confidence
already differed from the control before the first extended block.
This comparison cannot attribute the divergence to one kernel.
Keep the current worker and do not count shorter runs with drift.

## Crossover test of request state and verification width

In the native environment build with the same --extension options
plus --carry. The diagnostic uses build/stop_trace.so. Run
`bash run.sh --carry-probe`. The mode file is read at position zero
only. Bit 0 enables extra proposals, bit 1 clears the prior MTP
embedding before draft prompt processing. Use only in the private
worker with synthetic uncached inputs. The controller runs a fixed
warmup, then a 256-token code request starting with zero pending
embedding and a 48-token prose request. Vary the policy for both
requests and the reset on prose. Repeat the eight combinations in
reverse order. Do not count instrumented timings.

bad874f8005c changed the first draft probability in 4/4 paired
predecessor changes with the unmodified pending embedding. Two of
those pairs also differed on the token chosen at prose index 12.
After clearing pending_h all four comparisons matched at the recorded
points, including first draft probability 0.51429385. Repetition
reproduced all observed markers. The initial target top two were
identical in every predecessor comparison. This test does not establish
universal independence. The code control with a cleared embedding
differed from frozen production at 241, so reset is not promoted.

The separate within-request effect persists under reset. Compare
code conditions 0 and 4, prose conditions 2 and 3. In both orders
the first top-two target score differences were at code index 1 and
prose index 6, each the first row of the first changed verification
width. Prose chose token 1532 over 748 by 0.035813 at index 12 with
the original policy. Extension chose 748 over 1532 by 0.342688.
Trace the first differing verifier row through the target layers
before relaxing any width constraints. No production change.

## First target verification row

Build the shared-round backend with --row-trace after shortexpert.
Build the carry diagnostic with --row-arm. Run bash run.sh --row-probe.
b49ebbcc0989 armed the dump before prompt evaluation and captured
four four-token batches. Its width check failed. The corrected trigger
moves row.ready to row.arm during the first proposal, so the next
eligible target forward is the first verification. Use synthetic data
only. Retain binary activations on the host. Collect the first five
layers in width order 4/8/8/4 under the same worker, with position-zero
reset. compare_rows.py compares only roles and shapes with exactly
one axis changing from four to eight. It selects the first token along
that axis. Fusion can suppress nodes. Inputs from different graph
positions or shuffled internal names may lack a counterpart.

94df1f29e71e reproduced both top score pairs from bad874f8005c.
The first stable difference in the matched inputs was layer 0
ffn_moe_weights_norm, six of eight entries, max absolute 5.96e-8.
The selected indices, routing logits and expert outputs matched.
Separate ARGSORT, GET_ROWS, SUM_ROWS, CLAMP and DIV routing steps
were visible only at width eight. The original summary counted
254/266 stable inputs. Reanalyzing with equal masked infinities
handled explicitly yields 261/266. The first mismatch is unchanged.
Do not rank instrumented timings.

For the follow-up run python3 build_route_consistency.py --trace
under the Intel environment, then bash run.sh --row-probe --route-snapshot.
Only normalized softmax on short 256-expert, top-eight, single-model
graphs is eligible for the additional path. Keep subgraph checks,
require disjoint outputs and copy the input scores into a private
in-order pool allocation before executing the fused operation.

87b95cdb0367 used snapshots at all short widths wherever the original
fusion was declined due to memory layout. The first two sampled score
pairs matched across widths in both orders. At position one the
winner and runner-up scored 20.368486 and 15.689919 in both paths.
The original width-four scores were 20.369087 and 15.687177.
The first five layers retained four stable differences in the
attention index computations. This does not demonstrate full parity.

For an uninstrumented candidate, run python3 build_route_consistency.py
without --trace. The search combines this backend with the learned
extension and keeps snapshot dispatch at width eight only, excluding
the last two layers that used the separate route at width four.
Require coverage at layers 0–2 and 23–37 inclusive, unchanged
ordinary paths, exact generated outputs, then normal validation.

2504625038f4 exercised all 18 snapshots and passed all nine tool
workflows. Exact prose parity returned. The first code difference
moved from 117 to 239 (token 670 vs 198). Prose needed 104 verifier
rounds vs 107 in the reference but decoded at just 117.1 t/s on this
single screen. Code needed 72 rounds vs 85. No warm repeats or
promotion. The last part of the code response includes twelve-row
verification. Add --wide to build_route_consistency.py to test the
same snapshot at both 8 and 12 rows. Require 36 coverage markers.

9a4790b75aef exercised all 36 snapshots and restored exact outputs
on the initial five and 15 warm text requests, plus nine correct
workflow checks. Relative to cc2733dcd4a0 warm medians in tokens/s
were 121.25 vs 127.65 prose, 156.95 vs 152.80 code, 328.56 vs
301.50 structured, 375.15 vs 371.99 edits, 411.66 vs 376.27 copying.
Median rounds changed from 107/84/12/18/14 to 104/75/10/17/12 in
that order. Text geometric decode vs the original baseline went
from 2.56328x to 2.64645x, tool minimum from 1.89624x to 1.91623x,
but prose wall limited overall speed to 1.74852x. Reject the
current policy for promotion. No audit, restart or capacity run.
Keep the width consistency backend for further policy experiments.

## Request-aware extension threshold

Use --selective with the --extension build. The estimator weights
are unchanged. Compare thresholds 1.0 through 2.6 in 0.2 increments
on the 16 independent training requests, separately computing
fixed-history speed estimates versus stopping at three proposals.
Require the slowest training ratio >=0.995, then maximize the
median. The selected cut was 2.2. On eight validation prompts
estimated minimum was 1.0 and median 1.01827. This is an estimate
against a fixed three-proposal policy, not deployed throughput.

a8d799198f1f used 27 extra extensions through the first screen vs
67 previously. With both routing fixes, 20 texts and nine tools
passed. Median prose, code, structured, edit and copy speeds were
126.37, 153.55, 302.06, 373.56 and 409.83 tokens/s. Tool minimum
1.87474x, text minimum 1.82342x, geometric decode 2.60790x. No
promotion. Try 65536 draft rows plus the original 1024 tail.
This omits 40/2796 accepted training token occurrences and 14/1351
validation occurrences in the independent forced-seven trace. The
actual proposal distribution and subsequent rounds may change.
The target always retains the entire 248320-token vocabulary.

5c235a5b9386 (65536) and 8a201ff8f73c (81920) verified 36
routing snapshots each and scored 9/9 on tools, but code at index
241 returned 1559 instead of 74574 on both. The same difference
was observed on 1cda9f8a5e22. The larger of the two prefixes
includes token 74574, so that difference cannot be attributed
solely to its absence from the draft shortlist. No timing credit,
repeats, audit or promotion. Retain the 98304-row prefix.

## Split Q8 scale tiles

After generating q8short, headshort and q8scale.hpp under the Intel
environment, run python3 build_scale_tile.py. Both split projection
hooks use a transposed 2D load for the eight half scales per row
and reserve eight K workers, the exact K=2048 split count. The
primary still locates scales after all weight rows, while the mirror
has only its own rows. Compare every first-use shape on the model.
Require all 40 layers for each observed attention width and each
target output width to have corresponding attention coverage.

a667ad9130b0 matched 200 attention projections (3,4,8,12,14)
and four target projections (3,4,8,12). All 20 text and nine tool
responses passed. Warm minimum 1.81586x, geometric decode 2.54407x,
tool minimum 1.88824x. Prose 126.15 and code 151.04 tokens/s.
Below cc2733dcd4a0 on both. Reject the combination. No audit,
restart confirmation, capacity test or deployment.

## Host submission sensitivity

Queued flat prompt audit 33d3643a2a01 matched all 120 workflow checks
(20 repeats each of three tasks with two prompt formats). The original
prompt median times were 651.4, 637.9 and 635.1 ms for schedule, chores
and delivery. No deployment change. The command runner now rejects
unknown long options before starting the default queue.

Build with bash build_submit.sh and run bash run.sh --submit-probe.
This interposes the short Q8 projection before the existing split path
on the private cc2733dcd4a0 worker. Each four-row target call should
intercept 40 projections. Thread CPU includes active waits. Target time
runs to the next draft call, including any pending device synchronization.
Each delay is a measured spin before projection dispatch with no extra
GPU barriers. Each case gets a warmup then nine 128-token measurements
in order 0,25,50,100,0,100,50,25,0 microseconds per layer. Report median
per request then median across repeats. The slope estimates sensitivity
at those injection points. It does not partition GPU and CPU time or
predict the benefit of removing all host work.

eecaf43e4492 stopped at the first control because the draft state
update also dispatched one qualifying projection. a26c08bb9a44
identified the target from its 40 calls in warmup and checked for
zero injected draft time. All 18 requests matched their frozen first
128 tokens. Agent checks passed. There were 45 four-row samples per
prose request and 41 per code request. At 0/1/2/4 ms total spin,
prose target medians were 14.859/14.883/14.891/14.865 ms and code
15.185/15.146/15.148/15.143 ms. Even 4 ms of distributed extra CPU
work changed median request latency by less than 0.6% in either case.
Small negative slopes are noise. There is substantial overlap at this
boundary. Prioritize device execution and inter-device dependencies
in expert projection and attention over general host dispatch changes.
No timing credit or promotion.

## Prefer remote experts used once

Build with the Intel environment after shortexpert using

    python3 build_ffn.py --promptdense --window --replay-gate --layout --long-fusion --shared-gate --shared-round --peer-rows

The original 80 mirrored experts and 50 percent quota remain fixed.
Three extra local words flag repeated eligible ranks during the original
atomic presence pass. Choose singleton ranks first and preserve rank order
within both groups. An expert's routes all stay together. Local rank
selection still counts all 256 experts when determining the quota. This
can shift activation and store work toward the primary GPU.

Replay peer_rows.simulate with the 3f13f8f57ba1 ranking. Remote output
rows across 4040 four-position layer samples fell from 72606 to 55515
on 3f13f8f57ba1. On 64624a2e5590 the counts fell from 33287 to 29344
across 2040 four-position samples and from 3463 to 3411 across 80
twelve-position samples. These estimates exclude input traffic, hardware
transaction granularity and GPU synchronization costs.

Trial 5419259bebf9 covered 40/40 layer markers. All 20 generated
texts and nine agent workflows matched. Warm prose/code/structured/
edit/copy rates were 127.46/153.12/300.62/372.13/376.05 tokens/s.
Geometric decode 2.56197x, minimum wall 1.83455x, agent minimum
1.89316x. The small differences vs cc2733dcd4a0 vary in direction.
Below the confirmed 1.83784x threshold. No promotion. Reduced estimated
remote writes alone gave no measurable global benefit.

# Engineering findings · 2026-12-18

## What runs

The stock entry is depth-three MTP. The optimized entry keeps the Q6_K_XL target and moves only the MTP output projection from Q8_0 to Q4_0. The draft evaluates the first 98,304 vocabulary rows and a 1,024-row tail on its specialized single-token path. The verifier retains the full target vocabulary. Changing draft policy can change generated output, so compare tokens every time.

The draft runs on SYCL0. The main model uses SYCL1,SYCL0 in layer mode with a 40,2 split. One slot holds 131,072 tokens with FP16 K and V. Check runtime/model.ini.in and runtime/worker.sh for the exact parameters, including the environment variables read by the private libraries.

| Area | Implementation | Why it matters |
|---|---|---|
| Proposal policy | common.patch, stop.json | Confidence and a learned early stop control expansion through 3, 7 and 11 proposals. Repeated suffixes can supply proposals for the verifier. |
| Expert execution | sycl.patch, pair.cpp, promptdense.hpp | Mirrored weights for 80 ranked experts per layer allow up to half the active unique experts to run remotely. Paired gate/up and dense down projections use ESIMD and XMX. |
| Attention and output | q8direct.cpp, q8short.cpp, headshort.cpp | Split projections and specialized short verification paths reduce GPU work on the primary device. |
| Prompt and sampling | server.patch, compact.hpp, deterministic.c | Merge eligible uncached short prompts, compact eligible CPU sampling work and constrain numerical variation. |
| Isolation | server.patch, worker.sh | The router clears inherited preload settings in children and selects a dedicated launcher for Qwen. Other models retain the base path. |

## Evidence

The original candidate cc2733dcd4a0 reached 1.84105× minimum and 2.56328× geometric decode. The independent restart c487017143fc reached 1.83784× minimum and 2.55660× geometric decode. The lower result is the reported figure. Against a separate matched warm control, the latter minimum was 1.78469×. This baseline sensitivity matters when comparing small differences.

Each run compared one screen and three warm repetitions of five tasks. All 20 matched the frozen text and token IDs. Throughput uses the server's predicted tokens per second. Wall time includes the local request. The score takes the minimum over per-task median decode and wall ratios and agent workflow metrics. The first agent metric measures the complete first tool turn, not streaming time to first token. The three simulated workflows covered schedules, chores and deliveries with three repetitions each. Their restart floor was 1.899×.

The separate b8847a5b6b8b audit passed 60 original and 60 fixed-ID tool sequences. Trial e327c834a70f processed 131,008 uncached prompt tokens without truncation and retrieved the key. Prompt processing was 83.79 seconds. This proves capacity on one synthetic retrieval, not sustained long-context throughput. Production uses sampling. Greedy equality on this suite does not establish sampled equivalence or broad quality.

## What did not earn promotion

| Trial | Finding |
|---|---|
| a8d799198f1f | Longer proposals lifted copying to about 410 tokens/s. Prose limited the minimum to about 1.82×. |
| 5c235a5b9386 and 8a201ff8f73c | Smaller draft vocabulary prefixes changed code at token 241. |
| 59ea0c06ce1f and 33d3643a2a01 | Flattening prompt offsets passed the audit. Timing differences were small and inconsistent. |
| a26c08bb9a44 | Adding 4 ms of distributed CPU spins changed median response time by less than 0.6% in the two tested cases. Overlap at these submission points limits the upside of optimizing them. |
| 5419259bebf9 | Preferring remote singletons reduced estimated output rows by 11.8–23.5% on two four-position traces. Actual minimum 1.83455× fell below the release. |

The most promising remaining questions concern GPU expert execution, attention cost and how many useful tokens each verification round accepts. Compare these separately for prompt and decode. Keep the full workload mix and cold restart confirmation. Aggregate throughput across concurrent requests is outside this objective.

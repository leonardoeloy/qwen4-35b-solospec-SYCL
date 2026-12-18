> Historical research log. Commands refer to the original lab. See the root README for portable use.

# Qwen4 two-pass GPU pilot, 2026-12-17

the test host 2x Intel B70, Qwen4 35B A3B UD Q6_K_XL, PLE on CPU, SYCL layer split 40/2, existing llama-indexer build plus a private QSA patch. Test context 1024. Output projection LoRA rank 8 retrained on XPU for 80 steps, 56 targets from eight synthetic prompts. CPU visibility perturbation changed earlier draft logits by up to 4.3333 and verifier logits by zero. FAST uses scratch sequence 1 and recurrent rollback, no host state round trip. The private library is only suitable for this runner.

Four synthetic prompts of eight generated tokens each. First case excluded from median time. Original GPU v2 greedy matched 32/32, but comparing to AR configured with the same recurrent rollback and sequence count yielded 24/32. Sampled agreement 12/32 then 18/32. The discrepancy on prompt three started at prefill. Sampled parity alone cannot establish distributional equivalence.

Median after-prefill time for eight tokens, including final decode, was 108.2 ms AR, 426.8 ms draft, 374.3 ms with hard prediction carry. 27 and 25 verification rounds for 32 tokens. Production MTP separately reported predicted_ms 73.5, 71.8, 139.1, 65.3 with different timing boundaries and 128K configured. These diagnostics do not measure sustained throughput or long contexts.

Source in <workspace>/solospec-qwen4. See README.md and results/ for method and measurements. This is a restricted two-pass variant. No multi-layer adapter, soft prediction carry, LiteTree or single-pass schedule. No production deployment. Retain MTP.

With a fresh context for each request and matched rollback settings, greedy matched 32/32 at 437.19 vs 108.57 ms. Seeded target-only sampling (731, temperature 1, top-k 20, top-p .95, min-p .05) matched 27/32 at 432.33 vs 120.47 ms. Short greedy checks succeeded but sampling differences remain unresolved. Default FAST to isolated contexts. The full sparse-attention change is important because the initial generic mask alone did not enforce draft visibility. Use isolated.py for these results. Do not deploy. Adapter and traces included in the handoff.

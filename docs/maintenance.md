# Release and resumption

The verified reference is trial cc2733dcd4a0, release 37df153d7231. Research was paused on December 18, 2026. Do not treat the newest experiment as an upgrade. No scheduler is installed by this repository.

1. Start with the recorded evidence checker and the exact pinned upstream source. Keep the original build, model shards, registry, draft and worker libraries available together. The launcher and private C++ symbols are tied to that build.
2. Build a candidate in a separate checkout. Never write into the libraries of a running worker. Preserve the base path as an independent rollback option.
3. Compare identical greedy prompts, output IDs, first tool turns, full workflow latency and throughput. Audit all 120 tool runs and repeat with a fresh process. Verify 131,072 slot capacity and uncached retrieval. Evaluate sampled conversations separately before making claims about sampled quality.
4. Drain outstanding requests before switching. Verify the model alias, slot, selected worker libraries and a streaming response. Revert to the previous worker if any gate fails. Keep telemetry free of personal prompts.
5. The research source archive records the candidate-selection logic in experiments/research/search.py. Original trial directories, systemd units and private notifications are not prerequisites for the portable comparison. A historical command in the notebook may require them. Keep host-specific automation out of the public build.

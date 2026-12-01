# Results

`ppu_bge_m3_legacy_*` and `ppu_bge_m3_regroup_*` files are forward/backward
microbenchmark results on PPU-ZW810E using real `BAAI/bge-m3` weights and the
T2Ranking triplet-15 parquet shard. They are not full training-entry A/B results
and must not be used to mark the fix deployable.

`ppu_bge_m3_abc_work_*` files are tokenizer-derived A/B/C workload estimates.
`ppu_bge_m3_entry_abc_*` files contain the corrected original-entry four-step
A/B/C runs and input fingerprints. `summary_r60.json` is the current aggregate;
`summary_r59.json` and the earlier one-step files are historical evidence for
the superseded global-padding implementation. None of these results change the
draft/non-deployable status.

`ppu_bge_m3_short_training_3ep_runs.json`, `ppu_bge_m3_retrieval_*_full.json`,
`ppu_bge_m3_deterministic_param_diff_30steps.json`, `*_segments_r60.json`, and
`summary_r61.json` add short-horizon quality, retrieval metrics, long-horizon
deterministic state, and segment attribution. They still do not mark the fix
deployable.

`ppu_bge_m3_entry_*_512-*.json`, `ppu_bge_m3_entry_abc_512_*.json`, and
`summary_r62.json` add the original 512-token configuration with separate
in-process warmup and timed complete updates, plus the right-padding guard and
evaluation provenance.

`ppu_bge_m3_retrieval_eval_training_runs.json` is the exact training provenance
for the retrieval checkpoints; `ppu_bge_m3_retrieval_checkpoint_reconciliation.json`
compares each evaluated model with its `model.safetensors` state tensor-by-tensor.

`cpu_regression_r63.log` and `cpu_regression_r64.log` are archived CPU regression
outputs; r64 is the final ordering-aware cross-entropy and negative-only swap
result.

`issue13/` and `issue13_summary.json` contain the original 512-token stream
profiler and no-profiler repeats requested by issue 13. Chrome traces themselves
are hosted separately as `pr8-issue13-raw-traces.tar.gz` because each trace is
about 25 MiB.

`issue13_upstream_equivalent_summary.json` and `issue13/upstream_*` contain the
upstream `profile_step_segments.py --steps 6 --skip 4 --prof-steps 4` repeat;
`upstream_input_fingerprints.json` records text, token-ID, and mask hashes in
original sample order.

`issue13/negative_length_crop_numeric_replay_loader_step4_superseded.json` used
the wrong loader window and is retained only as history.
`issue13/negative_length_crop_numeric_replay_original_step4.json` is the
authoritative same-snapshot numeric replay for original optimizer step 4
(micro-batches 16–19) with native/native-repeat/candidate arms and forward-hook
input/output signatures.
`issue13/numeric_replay_provenance.json` records the exact config, script,
result, command hashes, and original-environment audit.

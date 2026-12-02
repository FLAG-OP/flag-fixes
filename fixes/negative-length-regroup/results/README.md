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
result. `cpu_replay_fixes_r70.log` archives the round-70 harness checks;
`cpu_regression_r73.log` is the current nine-check regression (harness fixes,
acceptance exit codes, forward-finiteness and label cases, and the bf16
AdamW CPU replay of the audited element).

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
superseded round-69 replay: its three arms shared one environment (the
candidate never engaged the regroup branch), its capture records aliased one
dictionary (720 duplicated rows, slot indices up to 17), and its AdamW
snapshot was mutated in place across arms. Do not quote it.
`issue13/negative_length_crop_numeric_replay_original_step4_r70.json` is the
authoritative round-70 replay for original optimizer step 4 (micro-batches
16-19, real BGE-M3 weights, explicit per-arm environments, independent
per-micro records, isolated AdamW snapshots, position-level comparisons with
documented tolerance verdicts).
`issue13/negative_length_crop_numeric_replay_original_step4_randominit_r70.json`
is the same harness on a random-initialized full-size model; harness
validation only.
`issue13/numeric_replay_provenance.json` records the exact config, script,
result, command hashes, the window-reproduction check, the acceptance exit
codes (`replay_acceptance_r72.log`: real weights 3, random-init 3, CPU checks
0), and the expanded original-environment audit (including the image tag
recovered for the original `flagos-retrieval-bge` container).
`cpu_replay_fixes_r70.log` archives the CPU checks for the corrected harness.

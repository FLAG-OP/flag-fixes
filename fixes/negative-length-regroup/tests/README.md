# Tests

Run the standalone semantic regression:

```bash
python3 tests/test_negative_length_regroup.py
```

The replay harness has its own CPU checks for the round-70 fixes (per-arm
environment switching, independent per-micro capture records, and AdamW
snapshot isolation) that do not need weights or a device:

```bash
python3 tests/test_replay_fixes_cpu.py
```

For a patched FlagScale checkout, set `PYTHONPATH` to that target tree. The test
falls back to the local source snapshot when `FLAGSCALE_TREE` is not set.

# Shared test entry and optional performance mode

`test/frame/test_main.cpp` is the shared `main()` for every CSV-driven GTest suite; test files (`TEST_P`/`TEST_F`) must not define their own `main()`.

## Performance timing (issues #633 / #634)

Default behavior is unchanged (functional cases only). With the environment variable set, the shared `main()` installs an `EmptyTestEventListener` that reports the wall-clock time of each case:

```bash
# Build (A2/A3 example)
bash build.sh --soc=ascend910_93 --ops=spsm,spmv
# All test binaries, best of 3 runs per case
bash scripts/ci/run_perf.sh
# Specific operators
bash scripts/ci/run_perf.sh spsm spmv
# Run one binary directly
SPARSE_PERF=1 ./build/test/spmv/spmv_test --gtest_repeat=3
```

Example output:

```text
[PERF] case=SpsmCases/SpsmTest.TestCase/0 min_us=1234.5 avg_us=1500.2 runs=3
```

Timing covers the full case path (data setup, H2D, operator launch, D2H, golden and comparison), so it is a stable case-level latency baseline for any architecture (arch22/arch35). Absolute values depend on the machine; compare runs on the same device. `scripts/ci/run_perf.sh` only prints timing results and does not apply thresholds (performance gating is tracked in issue #633).

Automatic discovery skips binaries that emit no timing data, including suites with a custom main. The script fails if an explicitly selected binary emits no timing data or the entire run produces no samples.

# SpVV architecture validation and common benchmark

Build `test/spvv/arch35/spvv_test.cpp` against each architecture's library and
run `--arch22-common` to compare identical inputs on arch22 and arch35.

Example on each installed CANN Linux host, from the repository root (set the
library directory to the matching build output):

```sh
export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
export SPARSE_LIB_DIR=/absolute/path/to/matching/library/directory
g++ -std=c++17 -O2 test/spvv/arch35/spvv_test.cpp \
  -Iinclude -I"$ASCEND_HOME_PATH/include" \
  -L"$SPARSE_LIB_DIR" -L"$ASCEND_HOME_PATH/lib64" \
  -Wl,-rpath,"$SPARSE_LIB_DIR" -Wl,-rpath,"$ASCEND_HOME_PATH/lib64" \
  -lops_sparse -lascendcl -o spvv_fixture
./spvv_fixture --arch22-common --warmup 20 --iterations 100 --batch-size 32 --prime-iterations 64 > common.csv
```

Use identical source, flags, warmup and iterations on arch22 and arch35. Compare
rows by `(case,nnz,size,dtype,index,base,op,order)` and report both SoC/library
revision and toolkit version beside the CSVs. Run three rounds and compare the
median of each side's three per-case medians. Report each case against the
performance threshold and retain the per-round results.
`median_us` is the upper middle
sample for an even count; `mean_us` and `min_us` are also reported. An ACL Event
pair on the handle's explicit stream surrounds each batch. Each sample is the
elapsed time divided by the number of calls in that batch. Timing
includes all stream work launched by that call (including result zeroing), and
excludes fixture allocation, input copies, validation copies and warmup.
Suite priming starts after the cold accuracy checks and before timed samples. These
are device timeline measurements; they do not claim to measure asynchronous API
return latency or isolate kernel-only duration. No performance numbers are
claimed until these commands run on hardware.

```sh
# Full candidate matrix: 3 input types x 2 index widths x 2 bases x 48 cases.
./spvv_fixture --warmup 10 --iterations 100 > arch35.csv
# Small first-use, overwrite, cancellation, boundary/tail coverage.
./spvv_fixture --smoke --iterations 2 --warmup 0
# Select repeatable exact cases for focused measurement and triage.
./spvv_fixture --arch22-common --case singleton --case cancel
# Run only the arch35 complex64 conjugate-dot correctness checks.
./spvv_fixture --conjugate
```

`SPARSE_TEST_PRESMOKE=1` also selects the small matrix. Device 0 is used. Default
arch35 uses deterministic unsorted unique indices; `--arch22-common` selects
sorted unique I32/base-zero FP32/FP16 NON_TRANSPOSE inputs on **both** builds to
respect the existing arch22 contract. It runs 35 cases per dtype. Indices cover
uniform, dense, banded, clustered and strided distributions, including vectors
with more than 16 million entries and boundary cases on both sides of 262144
nonzeros. Dense values are contiguous (stride 1). The arch35 matrix also checks
strong cancellation across warps and tiles, signed infinities, opposite
infinities and NaNs. It covers the 131072-nonzero launch boundary and finite
large-magnitude products that cancel in the wide path. Indices are unique
and in range.

The finite inputs are binary fractions exactly representable in all three
input types. This makes the FP64 CPU sum a golden of the actual stored
operands. Arbitrary FP16/BF16 rounding and subnormals are outside this fixture.
The deterministic xorshift seed is
`0x53505656`; no standard-library random distributions are used.

For real inputs the result and compute type are FP32. Validation follows the FP32 column of
`ops-precision-standard/references/float_compute.md`: absolute error must satisfy
`2^-16 + 2^-10 * abs(golden)` and the cap `max(0.01, 32 * ULP(golden_fp32))`. A scalar
must pass individually to meet the 0.99 matched ratio. Each configuration checks
its first dispatch from a nonzero output sentinel, then negates current input
values and replaces the output sentinel before a second dispatch, and checks
again after all timed repetitions. This exposes stale output and accidental
accumulation. Every read follows synchronization of the handle stream. The
fixture exercises the asynchronous ABI but does not assert host return timing.

The default arch35 suite checks complex64 ordinary and conjugate dot products
against a double-precision complex reference, applying the FP32 tolerance to
each component. It covers both index widths and bases, empty inputs, warp and
core boundaries, cancellation, result reuse and output buffer bounds. These
checks run outside the CSV timing loop.

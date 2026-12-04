# SDDMM Test

## Test description

The tests cover the three-stage interface of `aclsparseSDDMM` and `torch.sparse.sampled_addmm` registered through the unified `torch_extension`. For the operator specifications, see [SDDMM operator description](../../sparse/sddmm/README_en.md).
Run the following commands from the repository root directory. arch35 and arch22 use their own matching CANN, PyTorch, and `torch_npu`; the hardware capabilities are subject to the corresponding
[arch35 description](../../sparse/sddmm/README_en.md) and
[arch22 description](../../sparse/sddmm/arch22/README_en.md).

## Directory structure

```text
test/sddmm/
├── CMakeLists.txt
├── README.md
├── python/
│   ├── test_sddmm_torch_extension.py        # arch35 public API and out/alias regression
│   ├── test_sddmm_torch_extension_arch22.py # arch22 accuracy, batch, and output ownership
│   ├── test_sddmm_cached_entry.py          # arch22 prepared/cache regression
│   ├── test_sddmm_bsr.py                   # arch22 small-block BSR regression
│   └── _sddmm_utils.py                    # Python Golden and architecture selection helpers
├── sddmm_golden.h                 # CPU reference implementation and data generation
├── sddmm_param.h                  # CSV parameter parsing
├── sddmm_test_layout.h            # Common test data and layout helpers
├── sddmm_test_common.h            # arch22 parameterized test entry helpers
├── arch22/                       # arch22 CSV and SddmmContract three-stage regression
└── arch35/
    ├── sddmm_test.cpp             # CSV, exception parameters, and extended NPU regression tests
    ├── sddmm_test_descriptor.cpp  # BSR and strided-batch descriptor interface tests
    ├── sddmm_test_support.h       # Helper type and function declarations
    ├── sddmm_test_bsr_support.cpp # BSR data, reference computation, and execution helper implementations
    ├── sddmm_test_csr_support.cpp # CSR, state, and descriptor helper implementations
    ├── sddmm_test_complex_support.cpp   # Complex special value regression helpers
    ├── sddmm_test_workspace_support.cpp # workspace cross-operator regression helpers
    ├── sddmm_test.csv             # Parameterized accuracy test cases
    ├── sddmm_npu_wrapper.h        # Three-stage NPU invocation wrapper
    └── sddmm_perf.cpp             # Native Execute performance program
```

The implementation under test is located in `sparse/sddmm/arch35/host/` and `kernels/{csr,bsr,shared}/`.
For the directory responsibilities, see [operator implementation directory](../../sparse/sddmm/README_en.md#implementation-directory).
The shared planning header of Host/Device is still located in the `arch35/` root directory; the test helper headers reference
`sddmm_complex_bsr_cube_common.h`, `sddmm_csr_cube_common.h`, and `sddmm_tiling_data.h`.

## C++ Tests

First set `ASCEND_HOME_PATH` to the actual CANN installation directory, and then load the environment:

```bash
source "${ASCEND_HOME_PATH}/set_env.sh"
```

A C++17 compiler and GTest 1.10 or later are required. If GTest is not in the default search path,
first set `GTEST_PREFIX` to its installation prefix, and then provide it to CMake through the environment variable:

```bash
export CMAKE_PREFIX_PATH="${GTEST_PREFIX}${CMAKE_PREFIX_PATH:+:${CMAKE_PREFIX_PATH}}"
```

Build and run using the unified repository entry point:

```bash
bash build.sh --ops=sddmm --soc=ascend950 --run
```

This entry point builds `sddmm_test` and `sddmm_perf`. When no GTest filter is set,
it runs all SDDMM C++ GTest suites and CSV test cases corresponding to arch35. The tests run from
`build/test/sddmm` to read the CSV files copied during the build stage. The descriptor interface test cases are in
`arch35/sddmm_test_descriptor.cpp`, and the other existing and extended regression test cases are in
`arch35/sddmm_test.cpp`; the support source files only provide helper implementations. All the preceding source files are compiled and
linked by the same `sddmm_test` target; no additional entry point is needed, and the GTest test names and filters remain unchanged.
During acceptance, check that the exit code is 0, the test summary has no failures, and verify the actually executed test cases;
use the results of this run as the acceptance basis.

arch22 configures the same test targets with the actual target `--soc`; CMake selects
`arch22/` according to `SOC_ARCH_DIRS` and additionally registers `sddmm_contract_test.cpp`.
`SddmmContract.*` covers empty dimensions, zero reduction, layouts, scalar pointer modes, batches, and wrong inputs.
The shared descriptor accepts a dense batch stride based on the minimum readable span; arch35 SDDMM still requires the complete
`major * ld` span, and dedicated test cases verify that a short span is rejected at the BufferSize/Preprocess stages.

To also check the associated SpMM regression, run:

```bash
bash build.sh --ops=sddmm,spmm --soc=ascend950 --run
```

The PyTorch tests need to be run separately as described in the next section; native performance sampling needs to be run as described in the "Native performance test" section.

arch35 covers CSR/BSR, base 0/1, ROW/COL layouts, transposes, batches, mixed output types,
complex64, Host/Device pointer mode, prepared state, zero-dimension matrices, exception parameters, and fast path fallback.
You can select the following test groups through `--gtest_filter`:

| Filter | Covered content |
| --- | --- |
| `SddmmCases/SddmmTest.SddmmFunctional/*` | CSV parameterized CSR accuracy test cases |
| `SddmmExceptionTest.*` | Null pointers, dimensions, and unsupported combinations |
| `SddmmDescriptorApiTest.*` | BSR and strided-batch descriptor interfaces |
| `SddmmZeroDimensionTest.*` | Three-stage interface behavior when M/N/K is 0 |
| `SddmmExtendedNpuTest.*` | BSR, complex, batch, fast path, and fallback |
| `SddmmCubeResourceTest.*` | Host-side complex BSR L0 capacity boundaries, grouping path requirements, and unsupported tiles; no NPU Kernel is executed |

The CPU Golden and outputs are compared according to `MIXED_TOLERANCE` in `test/frame/verify.h`;
FP16/BF16 uses FP32 accumulation, FP32 uses the FP64 Golden, and the real and imaginary parts of complex64 are compared separately.

### Optional repository-wide regression

To verify all native tests of the repository, you can omit `--ops`:

```bash
bash build.sh --soc=ascend950 --run
```

## PyTorch end-to-end tests

First build the core library, and then build and install the unified `cann_ops_sparse` wheel:

```bash
CMAKE_BUILD_TYPE=Release bash build.sh --ops=sddmm --soc=ascend950
python3 -m pip install -r torch_extension/requirements.txt
bash build.sh --torch_extension --ops=sddmm
python3 -m pip install --force-reinstall --no-deps build_out/cann_ops_sparse-*.whl
OPS_SPARSE_LIB_DIR=$PWD/build_out/lib64 \
  python3 -m pytest test/sddmm/python/test_sddmm_torch_extension.py -v
```

`import cann_ops_sparse` registers the default and `out` entries of `aten::sparse_sampled_addmm`.
The C++ wrapper is compiled by PyTorch JIT at the first NPU call; `OPS_SPARSE_LIB_DIR` points to
the directory of `libops_sparse.so`, and `$ASCEND_HOME_PATH/lib64` is used when it is not set. The first loading selects the arch22 or arch35 wrapper according to the current
device; importing only the Python package does not query the device or trigger JIT.

The tests cover FP16/FP32/complex64, int32/int64 indices, non-contiguous and lazy conjugate/negated views,
CSR batches and broadcasting, independent outputs and `out=input`, multiple streams, consecutive queue calls, empty patterns,
K=0, beta=0 ignoring old NaN/Inf, and invalid inputs. They also check that importing does not trigger JIT and the
`torch_npu.sparse.sampled_addmm` public entry. pytest reports skip when dependencies or an available NPU are missing.

Both architectures can discover the complete Python test directory:

```bash
OPS_SPARSE_LIB_DIR=$PWD/build_out/lib64 \
  python3 -m pytest test/sddmm/python -v
```

The tests check the current device at class initialization: arch35 runs the public API, `out`, and shared storage regressions;
arch22 runs the independent public interface, CSR prepared/cache, and BSR tests.
Tests of the other non-applicable architecture report skip and are not counted as passes of this architecture. The direct interface and
prepared interface of arch22 update values in place, and the standard `sampled_addmm` returns an independent output; the high dynamic range
complex64 tests compare the real and imaginary parts separately. The results of each platform must be recorded separately.

## Native performance test

After BufferSize, Preprocess, and allocation complete, `sddmm_perf` surrounds Execute with ACL Events and
outputs latency statistics and JSON. You can select a single test case:

```bash
export LD_LIBRARY_PATH="$PWD/build_out/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
(cd build/test/sddmm && \
  ./sddmm_perf --only=sddmm-P-01-bsr-float16-base0 --warmup=10 --iters=30)
```

`--only` accepts a substring of a test case name; when omitted, all native anchors run.
The result reflects only the native Execute; when recording performance results, also record the hardware, CANN version, test case, and sampling count.

## Alternating workspace reuse with SpMM

When SDDMM and SpMM are built together, `sddmm_test` additionally registers real cross-operator regressions, covering
the packed-Y and CSR Cube write paths, and verifies the same workspace and independent workspaces separately:

```bash
bash build.sh --ops=sddmm,spmm --soc=ascend950 --run
```

When only SDDMM is built, the workspace owner invalidation regression of warm Execute still runs;
the real SpMM invocation test cases are registered only when SpMM is compiled in together or a full build is performed.

# SpMM Test and Interface Description

This directory contains the C++ function, accuracy, and exception tests of `aclsparseSpMM`, as well as the PyTorch adaptation tests.

The SPMM (Sparse Matrix-Dense Matrix Multiplication) operator in the ops-sparse repository implements the multiplication of a sparse matrix and a dense matrix and is one of the core operators in high-performance sparse matrix computation.

According to the CSR structure, data type, and output layout, the operator selects the SIMT/AIV, Cube, or RegBase computation path, and the preprocessing stage generates the CSR metadata required by each path.

## Product support

| Product                                                         |  Supported |
| :----------------------------------------------------------- |:-------:|
| <term>Ascend 950PR&950DT products</term>                       |    ✓    |
| <term>Atlas A3 products</term>       |    ✓    |
| <term>Atlas A2 products</term>       |    ✓    |

> The source code and tests of the Ascend 950PR&950DT products are located in `sparse/spmm/arch35/` and `test/spmm/arch35/` respectively, and are compiled only for the `ascend950*` target.

The arch22 source code is located in `sparse/spmm/arch22/`, and the tests are located in `test/spmm/arch22/`. Compile the corresponding implementation for the target SOC. For the interface constraints, see the operator description.

## Directory structure description

```txt
sparse/spmm/arch22/
├── kernels/              // arch22 AscendC kernels and dtype dispatch
├── spmm_host.cpp         // Host-side parameter validation, workspace, and Tiling
├── spmm_csr_mat.cpp      // CSR preprocessing, row reordering, and bucketing
├── spmm_csr_mat.h
└── spmm.h                // Common interfaces and Tiling definitions
```

The implementation for the Ascend 950PR&950DT products is separately located in `arch35`, and its internal structure is as follows:

```txt
sparse/spmm/arch35/
├── host/
│   ├── spmm_host.cpp          // Host-side API, workspace management, and path selection
│   ├── spmm_csr_mat.cpp       // CSR matrix preprocessing (row reordering, bucketing)
│   └── spmm_host_tiling.h     // Host-side Tiling construction and serialization
├── kernel/
│   ├── spmm_kernel.cpp        // Kernel launch and path dispatch
│   ├── spmm_kernel_simt.cpp   // SIMT computation
│   ├── spmm_kernel_cube.cpp   // Real-number Cube computation
│   ├── spmm_kernel_complex_cube.cpp     // Complex64 Cube computation
│   ├── spmm_kernel_fp32_regbase.cpp     // FP32 RegBase computation
│   ├── spmm_kernel_complex_regbase.cpp  // Complex64 RegBase computation
│   └── spmm_kernel_tiling.h   // Kernel-side Tiling receiving and parsing
├── spmm_config.h             // Common constants
└── spmm_tiling_wire.h        // Tiling transport fields and layout validation
```

## Test directory

```text
test/spmm/
├── CMakeLists.txt
├── README.md
├── arch22/             // arch22 function, accuracy, and defect regression
├── arch35/
│   ├── spmm_test.cpp
│   ├── spmm_task_dtype_test.cpp
│   ├── spmm_cube_path_test.cpp
│   ├── spmm_cube_dtype_test.cpp
│   ├── spmm_fp32_regbase_test.cpp
│   ├── spmm_fp32_degree2_test.cpp
│   ├── spmm_complex64_degree2_test.cpp
│   ├── spmm_workspace_owner_test.cpp
│   └── spmm_transpose_test.cpp
└── python/
    ├── test_torch_extension.py
    ├── test_sparse_addmm_registry.py
    └── test_op_builder_lifecycle.py
```

The `arch35` tests are compiled only for the `ascend950*` target. The preceding C++ files are built together into `spmm_test`,
reusing the in-repo `ops_sparse_add_gtest_tests`, the common GTest main, and the device fixture.
The transpose regression covers opA=T/H, rectangular CSR, base index 0/1, alternating workspace reuse, and in-place values updates.
The basic configurations and the packed value and accuracy regressions are registered through `TEST_F` / `TEST_P`.

## Coverage

The mathematical semantics are as follows:

```text
C = alpha * op(A) * op(B) + beta * C
```

- A: a two-dimensional CSR; both row offsets and column indices are `ACL_SPARSE_INDEX_32I`,
  supporting index base 0/1;
- B/C: row-major order, column-major order, and valid leading dimensions are supported;
- dtype: FP16, BF16, FP32, and Complex64; FP16/BF16 uses FP32 accumulation, and Complex64
  uses Complex64 complex multiply-add;
- The opA/opB, CSR_ALG1/2/3, and layout combinations follow
  [the SpMM interface description](../../sparse/spmm/README_en.md); unsupported combinations return errors;
- Covers workspace query, optional preprocess, SpMM execution, Host/Device scalars, empty
  CSR, empty rows, long tails, padding, non-contiguous inputs, input read-only property, beta=0, repeated execution, and resource
  release;
- `test/spmm/python/test_torch_extension.py` covers the end-to-end regression of Python/ATen registration, the four
  dtypes, broadcasting, non-contiguous Tensors, input protection, and no CPU fallback.
- `test/spmm/python/test_spmm_algorithm.py` compiles the C++ adaptation layer on the CPU and simulates the native interfaces,
  checking that the three-stage invocation, independent output, and fallback paths use the same DEFAULT algorithm.
- `spmm_workspace_owner_test.cpp` covers alternating `A1 -> A2 -> A1`
  invocations on the same workspace, descriptor updates, the lifecycles of different workspaces, and rebuild after registered eviction,
  and covers FP32/FP16/BF16 value changes with the same pointer, changing to zero, and the FP32 padding window boundaries.
- `spmm_cube_dtype_test.cpp` covers the trailing column windows and small K of FP16/BF16, checking the B read range of the actual grouping,
  the numerical results, and the input, output, and workspace guards.
- `spmm_complex64_degree2_test.cpp` covers Complex64 RegBase value refresh and the small values on both sides of Cube packing,
  real and imaginary parts, cancellation, range checks, and partial column width fallback.
- `test_op_builder_lifecycle.py` verifies the module cache and exit cleanup order of the common builder.

The arch22 tests include FP16/BF16/FP32/Complex64, transposes, conjugate transposes, index base 0/1, zero-dimension inputs, and deterministic algorithms. For the corresponding interface constraints, see the operator description.

## C++ Invocation Flow

Use the existing common interfaces in the following order:

1. `aclsparseCreate`, `aclsparseSetStream`, and descriptor creation;
2. Query the workspace with `aclsparseSpMMGetBufferSize`;
3. Allocate the workspace and optionally call `aclsparseSpMMPreprocess`;
4. Call `aclsparseSpMM` to execute;
5. Synchronize, verify the outputs, and then destroy the descriptors, workspace, stream, and handle.

The interface declarations are in `include/cann_ops_sparse.h`. The complete parameter constraints, scalar pointer modes, layouts,
algorithm restrictions, and error behaviors are in `sparse/spmm/README.md`.

## Build and Run

First load the CANN environment matching the source code, and run in the repository root directory:

```bash
bash build.sh --ops=spmm --soc=ascend950 --run
```

This command runs the basic test cases and the dtype, Cube, RegBase, workspace ownership, and
lifecycle tests through GTest and returns a non-zero value when any test case fails. You can use
`--gtest_list_tests` on the generated `spmm_test` to list the test cases, or use `--gtest_filter` to select the regression scope.

arch22 uses the same build entry point and sets `--soc` to the corresponding product.

Python/ATen adaptation tests:

```bash
bash build.sh --torch_extension --ops=spmm
python -m pip install --force-reinstall --no-deps build_out/cann_ops_sparse-*.whl
python -m pytest -q test/spmm/python/test_torch_extension.py
```

The Python tests provide function, accuracy, registration, and common loader lifecycle coverage.

```bash
python -m pytest -q test/spmm/python/
```

## Result judgment

The C++ tests verify outputs with the CPU Golden and report the result of each test case through GTest. The Cube boundary test cases also read the
actual grouping metadata and check that the padded B read window is within the real K range. The input, output, and
workspace guard checks run together with the numerical checks.

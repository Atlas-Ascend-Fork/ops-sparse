# cube_spmm_1d

For the complete product support, interface prototype, and parameters/return values, see the [operator description](../../sparse/cube_spmm_1d/README_en.md).
For the common interface index, see the [interface list](../../docs/en/api_list.md#aclsparsecubespmm1dcreateplan).
This page describes the build, test, and invocation methods.

## Function and support scope

It uses the Cube computing unit to execute the multiplication of a sparse matrix and a dense matrix:

```text
C = A × B
A: M × K, FP16
B: K × N, FP16
C: M × N, FP32
```

It supports the vertical vector-CSR with d=16 and also provides the memory preparation interface for standard CSR.
The implementation is located in `sparse/cube_spmm_1d/arch22/` and has been verified in the Ascend910B3 and CANN 8.5 environment.
The source support scope is `arch22`; the `arch35` build neither compiles nor exports this interface family.
Transpose, alpha/beta scaling, batching, or an arbitrary leading dimension is not supported; A/B must be finite numbers.

## Environment and build

It requires the CANN development suite (including `ccec` or `bisheng`, `ld.lld`, and the ASC CMake configuration), CMake >= 3.16,
a C++17 compiler, and Python3. Building the tests also requires GTest and Eigen3 >= 3.3.
For dependencies installed in non-system directories, you can specify the installation prefix through `CMAKE_PREFIX_PATH`.
Run all the following commands in the repository root.

```bash
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
bash build.sh --ops=cube_spmm_1d --soc=ascend910b3
```

If CMake does not automatically find `ASCConfig.cmake`, set `ASC_DIR` to the directory containing that file and retry.
For example, some CANN installation layouts correspond to:

```bash
export ASC_DIR="$ASCEND_HOME_PATH/$(uname -m)-linux/lib64/cmake"
```

When you build only the library and not the tests, GTest/Eigen are not needed:

```bash
cmake -S . -B build -DOP_LIST=cube_spmm_1d \
    -DSOC_VERSION=ascend910b3 -DBUILD_TEST=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build -j4
cmake --install build
```

Installation artifacts:

```text
build_out/
├── include/cann_ops_sparse.h
└── lib64/
    ├── libops_sparse.so
    └── cube_spmm_1d_kernels/*.o
```

At runtime, the device files in `cube_spmm_1d_kernels/` are loaded according to the location of the dynamic library,
so you must deploy the dynamic library and that directory together, and cannot copy only the `.so`.

## Run tests

First confirm that the device is healthy and available through `npu-smi info`, and then select the device ID:

```bash
bash build.sh --ops=cube_spmm_1d --soc=ascend910b3 --device=1 --run
```

The tests use the repository common framework, GTest, CSV cases, and the Eigen FP64 reference, covering native/CSR inputs,
configuration selection, empty rows, padding, repeated execution, input validation, dual streams, and buffer boundaries.
On success, it outputs `[  PASSED  ]`, and the repository test summary shows `Failed: 0`.

The additional Host fault injection target does not initialize the device and replaces runtime calls with link wrappers; it directly compiles the production
Host source files, and verifies binary lookup failure and retry, registration failure rollback, rollback failure retry, failures at each allocation point, zero allocation after successful function registration,
and the retry and context checks after partial plan release failure:

```bash
cmake --build build --target cube_spmm_1d_fault_test -j4
./build/test/cube_spmm_1d/cube_spmm_1d_fault_test
```

In the CSV, each row block of `NonResidentNative` / `NonResidentCsr` contains 3073 active columns, exceeding the 64 KiB L0B
upper limit for holding a complete A row block; `AdaptiveNMajorLargeB` uses a 192 MiB logical B with N=8192,
and on the 20-core Ascend910B3 asserts that the adaptive selection chooses key 57, rather than forcing that path through explicit configuration.
These tests use the native/CSR common interfaces, non-zero B, the FP64 reference, and the C/workspace tail guard.

## Interfaces and invocation flow

The interface declarations are in `include/cann_ops_sparse.h`, linked with `ops_sparse` and the CANN runtime library.

| Interface | Function |
| --- | --- |
| `aclsparseCubeSpmm1dCreatePlan` | Prepares and uploads A from Host vector-CSR arrays |
| `aclsparseCubeSpmm1dCreateCsrPlan` | Converts and uploads A from Host standard CSR arrays |
| `aclsparseCubeSpmm1dGetPlanInfo` | Queries the logical sizes, padded sizes, configuration, and memory byte counts |
| `aclsparseCubeSpmm1dExecute` | Zeroes C on the stream of the handle and submits the computation asynchronously |
| `aclsparseCubeSpmm1dDestroyPlan` | Releases the plan and the A it holds; it does not wait for the stream |

If DestroyPlan returns a device release failure, you must keep the original handle and retry destruction; already released buffers are skipped.
After destruction starts, you can no longer query or execute the plan; for the complete constraints, see the [plan destruction description](../../sparse/cube_spmm_1d/README_en.md#aclsparsecubespmm1ddestroyplan).

Invocation sequence:

1. Initialize ACL, set the device/context, create the stream and the `aclsparse` handle, and bind the stream.
2. Pass the plan initialized to `NULL` to one of the preparation interfaces.
3. Query PlanInfo and allocate the device buffers according to `bBytes`, `cBytes`, and `workspaceBytes`.
4. Fill B according to `paddedN` and zero the tail columns; call Execute.
5. Continue submitting subsequent operations on the caller's stream, or synchronize the stream and then read the results.
6. After all executions complete, destroy the plan first, and then release the related resources and the ACL environment.

Check the return value of every API/ACL call; even if a subsequent submission fails, complete the queued work before releasing resources.
The preparation stage can allocate device memory and perform H2D, and Execute neither allocates device memory nor performs tensor H2D/D2H.

### Storage and preparation of A

Both preparation interfaces receive **Host arrays** and copy and upload A during the call.
You can free the Host arrays after the preparation returns; modifying the original arrays does not update the plan, and you must re-prepare to update A.

| Format | Row pointers | Column indexes | Values |
| --- | --- | --- | --- |
| vector-CSR | `int32_t[M/16+1]` | `int32_t[P]` | `uint16_t[16*P]`, FP16 bit pattern |
| Standard CSR | `int64_t[M+1]` | `int64_t[nnz]` | `uint16_t[nnz]`, FP16 bit pattern |

All indexes start from 0. The first item of the row pointers is 0, monotonically non-decreasing, and the last item equals P or nnz.
The passed array lengths must be consistent with the actual capacity and the row pointer endpoints. For an empty A, the column index and value pointers can be `NULL`,
but the row pointers are still required.

**vector-CSR:** M must be a multiple of 16; the column indexes of each row block are strictly increasing and in `[0,K)`.
One non-zero vector corresponds to 16 consecutive rows in the same column, with the 16 values stored contiguously; P is the number of non-zero vectors.

**Standard CSR:** It supports any positive M, unordered indexes, duplicates, explicit zeros, and empty rows.
The conversion first sorts stably by column, sums duplicates in input order with FP64, then quantizes to FP16 by the RNE rule,
and removes zero values; afterwards it takes the column union for every 16 rows, pads zeros, and pads M to a multiple of 16.
Re-quantization after summing duplicates may produce different rounding results from item-by-item CSR multiply-accumulate.
Non-finite values or values whose merged absolute value is greater than 65504 return `ACL_SPARSE_STATUS_INVALID_VALUE`.

M/N/K must be positive, M must not exceed `INT32_MAX-15`, and P after conversion must not exceed `INT32_MAX/16`.
The padding, byte counts, and workspace must satisfy the integer range and memory limits of the interfaces.
The column union of a general CSR may increase the storage amount, and you can query the A storage amount after preparation through the `persistentABytes` of PlanInfo.

### B, C, and workspace

| Buffer | Type and layout | Capacity |
| --- | --- | --- |
| B | FP16, row-major `[K,paddedN]` | `info.bBytes` |
| C | FP32, column-major `[paddedM,paddedN]` | `info.cBytes` |
| workspace | Device workspace | `info.workspaceBytes` |

- The logical elements of B are at `B[i*paddedN+j]`; the tail columns with `j >= N` must be zero.
  B can be replaced for each execution, and the caller must ensure that all input values are finite.
- The logical elements of C are at `C[j*paddedM+i]`, and only the original `M×N` range is read.
  Execute zeroes the complete physical C first and does not keep the original values of C; empty rows and padded areas output zero.
- B/C/workspace all require 32-byte alignment, belong to the device/context at plan creation, and must not overlap each other.
- The capacity parameters of Execute are in bytes, and a value smaller than the queried value returns `ACL_SPARSE_STATUS_INSUFFICIENT_RESOURCES`.

Execute is an asynchronous interface. The plan, B, C, and workspace must survive until the work of the related streams completes.
The same immutable plan can be reused; parallel execution must use different C/workspace, and you must guarantee the stream order yourself.
DestroyPlan does not wait implicitly and must be called in the context at plan creation; destroying an empty plan returns success.

### Configuration options

`options == NULL` uses the adaptive configuration. When you need explicit options, set:

| Field | Value |
| --- | --- |
| `structSize` | `sizeof(aclsparseCubeSpmm1dOptions)` |
| `tilingKey` | `-1` means adaptive; a non-negative value explicitly selects a compiled configuration |
| `reserved` | Must be 0 |
| `workspaceLimitBytes` | 0 means no extra limit; a non-zero value is the workspace byte upper limit |

The explicit key is for debugging and reproduction, and must come from the compiled configuration set of the operator.
Always allocate buffers with the `paddedN` and `workspaceBytes` returned by PlanInfo, and do not infer substitute values at the caller.

## C invocation example

For the complete initialization, CSR preparation, execution, verification, and resource cleanup, see
[`cube_spmm_1d_csr.c`](../../examples/cube_spmm_1d/cube_spmm_1d_csr.c).
After the library installation completes, you can compile and run in the repository root:

```bash
gcc -std=c11 examples/cube_spmm_1d/cube_spmm_1d_csr.c \
    -Ibuild_out/include -I"$ASCEND_HOME_PATH/include" \
    -Lbuild_out/lib64 -L"$ASCEND_HOME_PATH/lib64" \
    -lops_sparse -lascendcl -o /tmp/cube_spmm_1d_csr

ASCEND_RT_VISIBLE_DEVICES=1 \
LD_LIBRARY_PATH="$PWD/build_out/lib64:$LD_LIBRARY_PATH" \
    /tmp/cube_spmm_1d_csr
```

On success, the sample outputs `cube_spmm_1d C CSR example: PASS`.
If the runtime environment has not yet configured the driver dependency libraries, supplement the runtime library search paths according to the CANN installation instructions.

## Performance measurement

When you measure the complete Execute elapsed time, time it at consistent stream synchronization boundaries, including output zeroing, submission, and computation.
When you analyze the device computation separately, you can use the `MIX_AIC` task time of msprof without adding the `MIX_AIV` time;
this task excludes Host preparation, A conversion/upload, and C zeroing outside the task.
The asynchronous submission elapsed time cannot serve as the elapsed time of completed computation, and the pure device task elapsed time cannot replace the complete interface elapsed time.

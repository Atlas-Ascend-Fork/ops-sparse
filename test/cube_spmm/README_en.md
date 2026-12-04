# Cube SpMM Operator Implementation

## Overview

The **Cube SpMM** operator in the ops-sparse repository implements the multiplication of a sparse matrix and a dense matrix, optimized specifically for the Ascend Cube computing unit. Unlike the general `spmm` operator, Cube SpMM converts the COO sparse matrix to the Cube-BCSR format in the preprocessing stage, and improves the computing efficiency on Cube cores through column condensation and load balancing.

This operator suits scenarios where the sparse matrix is large and the dense matrix width is moderate. It achieves high throughput by multiplying an fp16 sparse matrix with an fp16 dense matrix and accumulating in fp32.

## Product support

| Product                                                         |  Supported |
| :----------------------------------------------------------- |:-------:|
| <term>Atlas A2 products (Ascend 910B)</term>                                |    ✓    |
| <term>Ascend 950PR&950DT products</term>                       |    ✗    |
| <term>Atlas A3 products</term>       |    ✗    |

> The current version of Cube SpMM is delivered only on the `arch22` (DAV-2201) platform. Compilation on non-`ascend910b*` platforms skips `cube_spmm_test`.

## Directory structure description

The test and source directories are as follows:

```txt
├── test/cube_spmm
│   ├── CMakeLists.txt          // compilation project file
│   ├── README.md               // documentation
│   └── arch22
│       └── cube_spmm_test.cpp  // arch22 operator invocation sample and accuracy test
```

The source implementation is located in:

```txt
├── sparse/cube_spmm/arch22
│   ├── cube_spmm_host.cpp      // Host-side API implementation, Tiling writing, and launch scheduling
│   ├── cube_spmm_kernel.cpp    // Kernel-side Cube computation implementation
│   ├── cube_spmm.h             // Internal header file and Tiling definitions
│   ├── cube_spmm_preprocess.cpp // COO -> Cube-BCSR preprocessing, column condensation, and load balancing
│   └── cube_spmm_preprocess.h   // Declaration of internal BCSR construction helper functions
```

## Operator description

### Function

The Cube SpMM operator implements the multiplication of a sparse matrix and a dense matrix. The corresponding mathematical expression is:

$$
C = \alpha \cdot A \cdot B + \beta \cdot C
$$

where:

- $A$ is the sparse matrix, input by the caller in COO format, and converted to the Cube-BCSR format inside the operator.
- $B$ is the dense matrix, with data type `ACL_FLOAT16` (fp16) and shape $K \times N$.
- $C$ is the dense matrix, with data type `ACL_FLOAT` (fp32) and shape $M \times N$.
- `computeType` is fixed to `ACL_FLOAT`.
- $\alpha$ and $\beta$ are scalars (the current version does not yet support non-1/0 scaling, and `nullptr` can be passed at invocation).

### Storage format

- **Sparse matrix A (input)**: COO format, composed of three device arrays:
  - `cooRows`: row indexes, `int32`, 0-based.
  - `cooCols`: column indexes, `int32`, 0-based.
  - `cooVals`: non-zero element values, `fp16` (passed in as `uint16_t *`).
- **Dense matrices B / C**: only row-major order (`ACL_SPARSE_ORDER_ROW`) is supported, with the memory layout described by `ld`.
  - `B`: `fp16`, with shape $K \times N$.
  - `C`: `fp32`, with shape $M \times N$ (the actual allocation needs to follow the padded size).
  - When `ld >= cols`, the row-to-row offset must be computed correctly through `ld`; the current kernel already supports this scenario through `bLd` / `cLd`.

### Implementation principle

1. **Parameter validation and descriptor creation**: `cube_spmm_host.cpp` validates the matrix dimensions, data types, and layouts, and creates the Cube-BCSR-specific descriptor. Currently, `blockM` and `blockK` must be fixed to $16$.
2. **Sparse matrix preprocessing** (`cube_spmm_preprocess.cpp`):
   - Copy the Device-side COO to the Host.
   - Convert to CSR, then split into blocks of $blockM \times blockK$ ($16 \times 16$) to obtain BCSR.
   - Condense the column indexes within each block row to reduce the redundant computation caused by repeated columns.
   - Balance the load across cores by the number of non-zero blocks, and generate `coreInfo`.
   - The preprocessing results (`rwPtr`, `colRef`, `vals`, and `coreInfo`) are saved inside the `matA` descriptor.
   - It uses RAII temporary Device resources internally; only after everything succeeds does it release the old resources of `matA` and commit the new resources, avoiding leaks on partial failure or repeated invocation.
3. **Dense matrix B padding** (`aclsparseCubeSpmmPadDenseMatrixB`):
   - It is decoupled from the preprocessing of sparse A and can be called separately when A is unchanged and B changes.
   - It pads the $N$ dimension of the Host-side dense B to satisfy the L0B / CopyInB alignment requirements:
     - `blockK * sizeof(fp16)` must be an integer multiple of 32B.
     - `blockK * N_pad * sizeof(fp16)` must be an integer multiple of 512B.
     - When `blockK = 16` and `sizeof(fp16) = 2`, both constraints are satisfied, and $N_{pad}$ is a multiple of 16.
   - After padding completes, it copies to `*bPadOut` through a one-shot H2D.
4. **Tiling construction and kernel launch** (`cube_spmm_host.cpp`):
   - Each `aclsparseCubeSpmm` rebuilds `CubeSpmmTilingData` on the Host side according to the current $M$, $N_{pad}$, $K$, `usedCoreNum`, `lastKLength`, `tileM`, `tileN`, `tailM`, `bLd`, and `cLd`, and sends it by value together with `<<<>>>` as kernel launch parameters, with no need to write the workspace (`GetBufferSize` always returns 0).
   - Inside the kernel, it splits in the $N$ direction by `kNChunkSize = 512`, and allocates the local buffers (B1/B2/CO1/zeroing buffer) by `min(N, 512)`.
   - It calls `cube_spmm_kernel_launch` to start the Cube kernel function.
5. **Result verification**: In `cube_spmm_test.cpp`, the CPU reference implementation computes the golden ground truth, only the actual $M \times N$ region is compared, and the accuracy is judged by the FLOAT16 standard of `precision.md`.

### Operator specifications

- Parameter description:

  <table>
  <tr><td rowspan="1" align="center">Operator type (OpType)</td><td colspan="6" align="center">CubeSpmm</td></tr>
  <tr>
  <tr><td rowspan="7" align="center">Operator input</td><td align="center">name</td><td align="center">shape</td><td align="center">data type</td><td align="center">format</td></tr>
  <tr><td align="center">A (COO)</td><td align="center">rows × cols</td><td align="center">fp16</td><td align="center">COO (int32 row/col)</td></tr>
  <tr><td align="center">B</td><td align="center">cols × N</td><td align="center">fp16</td><td align="center">row-major</td></tr>
  <tr><td align="center">C</td><td align="center">rows × N</td><td align="center">fp32</td><td align="center">row-major</td></tr>
  <tr><td align="center">alpha</td><td align="center">1</td><td align="center">-</td><td align="center">scalar (currently only nullptr / 1 is supported)</td></tr>
  <tr><td align="center">beta</td><td align="center">1</td><td align="center">-</td><td align="center">scalar (currently only nullptr / 0 is supported)</td></tr>
  <tr><td align="center">opA / opB</td><td align="center">-</td><td align="center">-</td><td align="center">only NON_TRANSPOSE is supported</td></tr>
  </tr>
  <tr><td rowspan="1" align="center">Operator output</td><td align="center">C</td><td align="center">rows × N</td><td align="center">fp32</td><td align="center">row-major</td></tr>
  <tr><td rowspan="1" align="center">Kernel function name</td><td colspan="6" align="center">cube_spmm_kernel_launch</td></tr>
  </table>

- Supported data type combinations:

  | A | B | C | computeType |
  |---|---|---|-------------|
  | fp16 (COO) | fp16 | fp32 | fp32 |

- Constraints (for details, see [`sparse/cube_spmm/README_en.md`](../../sparse/cube_spmm/README_en.md)):
  - The input format of sparse matrix A is COO; the index type supports only `int32` and must be 0-based.
  - `opA` and `opB` currently support only `ACL_SPARSE_OP_NON_TRANSPOSE`.
  - Dense matrices B and C support only row-major order (`ACL_SPARSE_ORDER_ROW`).
  - In `aclsparseCreateCubeSpmmMat`, `blockM` and `blockK` must be fixed to $16$.
  - $M$, $K$, and $N$ are all greater than 0 and not greater than `INT32_MAX`; $M \times K \le$ `INT64_MAX`.
  - The `values` pointers of dense B/C must not be `nullptr`.
  - `numCores` must be greater than 0 and match the core count planning of the runtime.
  - In the current version, the `alpha` / `beta` parameters are placeholders only, and the computation actually uses $\alpha=1$ and $\beta=0$.

### Test implementation

Test flow (`cube_spmm_test.cpp`):

1. **Initialization**: Initialize the ACL environment, set the device, and create the stream.
2. **Generate test data**:
   - Without parameters: generate a random COO sparse matrix and the fp16 dense matrix B online, with the default $N=1024$.
   - With parameters: read an external Matrix Market (`.mtx`) file, and you can specify `num_cores`, `device_id`, and `N`.
3. **CPU reference computation**: Use the CPU implementation to compute the fp32 reference result.
4. **Device memory management**: Allocate and copy the COO data to the device memory.
5. **Sparse matrix descriptor**: Call `aclsparseCreateCubeSpmmMat` to create the Cube-BCSR descriptor, with `blockM=blockK=16`.
6. **Preprocess A**: Call `aclsparseCubeSpmmPreprocess` to complete the COO -> BCSR conversion, and write the result into `matA`.
7. **Pad dense B**: Call `aclsparseCubeSpmmPadDenseMatrixB`, pass in the Host-side original B and dimensions, and obtain $N_{pad}$ and `bPadOut`.
8. **Create padded B/C descriptors**: Create `matB` / `matC` with $N_{pad}$, `bPadOut`, and the device-side `dC`.
9. **Query the workspace**: Call `aclsparseCubeSpmmGetBufferSize` (currently it always returns 0, so no allocation is needed).
10. **Execute Cube SpMM**: Call `aclsparseCubeSpmm` twice (pass `nullptr` as `buffer`), zero C before the second call, and verify that the results of the repeated calls are consistent.
11. **Result verification**: Copy the result back to the host, extract the first $M \times N$ region, and compare it with the CPU golden value.
12. **Clean up resources**: Release the device memory and destroy the descriptors.

Key code snippet:

```cpp
// 1. Create the Cube-BCSR descriptor
CHECK_ACL_SPARSE(aclsparseCreateCubeSpmmMat(
    &matA, M, K, nnz, 16, 16, numCores));

// 2. Preprocess A: COO -> BCSR
CHECK_ACL_SPARSE(aclsparseCubeSpmmPreprocess(
    handle, nullptr, matA,
    cooRowsDev, cooColsDev, cooValsDev,
    ACL_FLOAT));

// 3. Pad the Host-side B and perform H2D
int64_t nPad = 0;
void *bPadOut = nullptr;
CHECK_ACL_SPARSE(aclsparseCubeSpmmPadDenseMatrixB(
    handle, K, N, N, hB.data(),
    ACL_FLOAT16, ACL_SPARSE_ORDER_ROW,
    &nPad, &bPadOut));

// 4. Create the padded B/C descriptors
CHECK_ACL_SPARSE(aclsparseCreateDnMat(
    &matB, K, nPad, nPad, bPadOut,
    ACL_FLOAT16, ACL_SPARSE_ORDER_ROW));
CHECK_ACL_SPARSE(aclsparseCreateDnMat(
    &matC, M, nPad, nPad, dC,
    ACL_FLOAT, ACL_SPARSE_ORDER_ROW));

// 5. Query the workspace (currently fixed to 0) and execute SpMM
size_t bufferSize = 0;
CHECK_ACL_SPARSE(aclsparseCubeSpmmGetBufferSize(
    handle, nullptr, matA, matB, nullptr, matC, ACL_FLOAT, &bufferSize));

CHECK_ACL_SPARSE(aclsparseCubeSpmm(
    handle, nullptr, matA, matB, nullptr, matC, ACL_FLOAT, nullptr));
CHECK_ACL(aclrtSynchronizeStream(stream));
```

## Compilation and running

Perform the following steps in the root directory of the ops-sparse repository to compile and execute the Cube SpMM operator test.

### Configure environment variables

According to how the CANN development suite package is installed in the current environment, select the corresponding command to configure the environment variables.

- Default path, with the CANN software package installed by the root user

  ```bash
  source /usr/local/Ascend/cann/set_env.sh
  ```

- Default path, with the CANN software package installed by a non-root user

  ```bash
  source $HOME/Ascend/cann/set_env.sh
  ```

- CANN software package installed at the specified path install_path

  ```bash
  source ${install_path}/cann/set_env.sh
  ```

### Quick verification

One-click run without parameters, using the built-in random sparse matrix:

```bash
bash build.sh --ops=cube_spmm --soc=<*arch name*> --run
```

The execution result is as follows, indicating that the accuracy comparison succeeds:

```txt
Random mode: M=512 K=512 nnz=2621 N=1024 numCores=20
N_pad=1024
Mean Relative Error: 5.9609e-08 (threshold 0.000976562)
Max Relative Error:  0.00199062 (threshold 0.00976562)
Mismatch count: 0/524288
[Success] test case accuracy is verification passed.
[PASS] cube_spmm_test
```

### Verification with an external dataset

Verification with an external `.mtx` file is also supported:

```bash
./build/test/cube_spmm/cube_spmm_test <mtx_file> [num_cores] [device_id] [N]
```

### Matrix Market format and Host regression

The external file supports the `real`, `integer`, and `pattern` fields of `matrix coordinate`, as well as the
`general` and `symmetric` symmetry types. The value of `pattern` is 1; the off-diagonal entries of `symmetric` are completed with their mirrors,
diagonal entries are kept only once, and the `nnz` passed to the subsequent tests is the expanded entry count.
Type names are parsed case-insensitively. Legacy coordinate inputs without a type header follow the general semantics.
Other formats (for example, `array`, `complex`, and `skew-symmetric`) report errors explicitly and stop reading.

When you verify only the Host file reading, run in the repository root:

```bash
g++ -std=c++17 -O2 -I. -Isparse/common test/cube_spmm/host/test_mtx_reader.cpp -o /tmp/cube_spmm_mtx_test
mtx_test_dir=$(mktemp -d)
/tmp/cube_spmm_mtx_test "$mtx_test_dir"
rm -r "$mtx_test_dir"
```

The 15 small-matrix checks directly call the reading implementation shared with the original test, and verify the expanded COO indexes, values, entry counts, and the rejection results of unsupported formats; the NPU does not run.

## Interface description

Cube SpMM uses the invocation flow:

```
CreateCubeSpmmMat
    -> CubeSpmmPreprocess(A)
    -> CubeSpmmPadDenseMatrixB(B)
    -> GetBufferSize
    -> CubeSpmm
```

For the complete API description, see [`include/cann_ops_sparse.h`](../../include/cann_ops_sparse.h).

### aclsparseCreateCubeSpmmMat

Creates the Cube-BCSR-specific sparse matrix descriptor.

```cpp
aclsparseStatus_t aclsparseCreateCubeSpmmMat(
    aclsparseCubeSpmmMatDescr_t *descr,
    int64_t rows, int64_t cols, int64_t nnz,
    int64_t blockM, int64_t blockK, int32_t numCores);
```

### aclsparseCubeSpmmPreprocess

Performs the COO → Cube-BCSR conversion, column condensation, and load balancing. It processes only the sparse matrix A.

```cpp
aclsparseStatus_t aclsparseCubeSpmmPreprocess(
    aclsparseHandle_t handle,
    const void *alpha, aclsparseCubeSpmmMatDescr_t matA,
    const int32_t *cooRows, const int32_t *cooCols, const uint16_t *cooVals,
    aclDataType computeType);
```

### aclsparseCubeSpmmPadDenseMatrixB

Performs the padding alignment of dense matrix B and the H2D copy. It can be called separately when A is unchanged and B changes.

```cpp
aclsparseStatus_t aclsparseCubeSpmmPadDenseMatrixB(
    aclsparseHandle_t handle,
    int64_t bRows, int64_t bCols, int64_t bLd, const void *bValues,
    aclDataType bType, aclsparseOrder_t bOrder,
    int64_t *nPadOut, void **bPadOut);
```

### aclsparseCubeSpmmGetBufferSize / aclsparseCubeSpmm

The standard workspace + compute flow. In the current implementation, the tiling is sent with the kernel launch parameters, and no device workspace is needed: `GetBufferSize` always returns 0, and pass `nullptr` as `buffer`.

```cpp
aclsparseStatus_t aclsparseCubeSpmmGetBufferSize(
    aclsparseHandle_t handle,
    const void *alpha, aclsparseConstCubeSpmmMatDescr_t matA,
    aclsparseConstDnMatDescr_t matB, const void *beta,
    aclsparseDnMatDescr_t matC, aclDataType computeType,
    size_t *size);

aclsparseStatus_t aclsparseCubeSpmm(
    aclsparseHandle_t handle,
    const void *alpha, aclsparseConstCubeSpmmMatDescr_t matA,
    aclsparseConstDnMatDescr_t matB, const void *beta,
    aclsparseDnMatDescr_t matC, aclDataType computeType,
    void *buffer);
```

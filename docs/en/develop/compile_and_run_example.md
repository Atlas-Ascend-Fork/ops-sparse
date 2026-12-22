# Build and Run Sample

## Prerequisites

- Ensure that the basic environment has been set up, including the NPU driver and firmware and the CANN software packages (toolkit + ops). For environment setup, see [Environment deployment](../install/quick_install.md).
- The `aclsparseSnnz` example in this document applies only to the Ascend 950PR&950DT products: this interface currently has only an arch35 implementation, and arch22 has no corresponding implementation. The fact that `build.sh` supports a certain `--soc` value does not mean that the platform implements all interfaces.
- On the Atlas A2 products and Atlas A3 products, refer to the [in-repo SpMV tests](../../../test/spmv/README.md) and run with the target SOC specified at the repository root respectively:
  - Atlas A2 products: `bash build.sh --soc=ascend910b --ops=spmv --run`
  - Atlas A3 products: `bash build.sh --soc=ascend910_93 --ops=spmv --run`

## Step 1: Build and install ops-sparse

Before building, complete [Environment deployment](../install/quick_install.md), including [downloading the source code](../install/quick_install.md), [installing basic dependencies](../install/quick_install.md#install-basic-dependencies), and [configuring the CANN environment variables](../install/quick_install.md#environment-variable-configuration).

1. Build to generate the run installation package.

    Taking the Ascend 950PR&950DT products as an example, run the following in the ops-sparse source root directory:

    ```bash
    bash build.sh --pkg --soc=ascend950
    ```
    - The `--soc` parameter must match the chip model of the running device. Supported SOC values: `ascend910b`, `ascend910_93`, and `ascend950`. Ascend 310P (`ascend310p`) has no operator implementation yet; CMake configuration rejects it explicitly.
    - If unspecified, **Release** is the default. When debugging kernels, you can switch to Debug through an environment variable:

      ```bash
      CMAKE_BUILD_TYPE=Debug bash build.sh --pkg --soc=ascend950
      ```

      Passing `-DCMAKE_BUILD_TYPE=Debug` when invoking CMake directly has the same effect.

    After a successful build, the installation package is generated in the `build_out/` directory, with a file name like `cann-950-ops-sparse-<cann_version>_linux-<arch>.run`.

    - `${cann_version}`: denotes the version of the ops-sparse run package, taken from `OPS_SPARSE_RUN_VERSION` in [cmake/version.cmake](../../../cmake/version.cmake).
    - `${arch}`: denotes the CPU architecture, such as `aarch64` and `x86_64`.
    

<a id="install-the-run-package"></a>

2. Install the run package.

    ```bash
    # Grant execute permission
    run_package="build_out/cann-950-ops-sparse-<cann_version>_linux-<arch>.run"
    chmod +x "$run_package"
    # Install to ${install_path}/cann
    "./$run_package" --install --quiet --install-path="${install_path}"
    ```
    - Replace `<cann_version>` and `<arch>` with the exact values from the package just built. Older packages can remain in `build_out`.
    - Before running, set `${install_path}` to a non-empty installation root directory without spaces, for example `install_path=/opt/Ascend`.
    - The installer appends `cann/` under that root directory: root installs to `/usr/local/Ascend/cann/` by default, and a regular user installs to `${HOME}/Ascend/cann/` by default. When `--install-path` is omitted, the installer uses the same default root directory.

    After installation, the header files and library files of ops-sparse are located at:

    ```
    ${install_path}/cann/
    ├── include/
    │   ├── cann_ops_sparse.h
    │   └── cann_ops_sparseLt.h
    └── lib64/
        ├── libops_sparse.so
        └── libops_sparseLt.so
    ```

## Step 2: Prepare the example code

This chapter uses the scenario where the development and runtime environments are co-located as an example — that is, code development and execution happen on the same machine. The following **aclsparseSnnz** example applies only to the Ascend 950PR&950DT products; the `libops_sparse.so` on the Atlas A2 products and Atlas A3 products does not contain this interface. To invoke other computation interfaces, modify the API invocation script (\*.cpp) and the build script (CMakeLists.txt) according to the actual situation.

1. Create the project directory.

    ```bash
    mkdir -p ops-sparse-example
    cd ops-sparse-example
    ```

2. Create the code file `test_snnz.cpp` in the project directory.

    ```bash
    vi test_snnz.cpp
    ```

    Paste the following code into the file and save it:

    ```cpp
    #include <cstdio>
    #include <memory>
    #include <vector>
    
    #include "acl/acl.h"
    #include "cann_ops_sparse.h"
    
    #define CHECK_RET(cond, return_expr) \
        do {                             \
            if (!(cond)) {               \
                return_expr;             \
            }                            \
        } while (0)
    
    #define LOG_PRINT(message, ...)         \
        do {                                \
            printf(message, ##__VA_ARGS__); \
        } while (0)
    
    class AclContext {
    public:
        explicit AclContext(int32_t deviceId) : deviceId_(deviceId) {}
    
        ~AclContext()
        {
            if (stream_ != nullptr) {
                aclrtDestroyStream(stream_);
                stream_ = nullptr;
            }
            if (deviceSet_) {
                aclrtResetDevice(deviceId_);
                deviceSet_ = false;
            }
            if (aclInited_) {
                aclFinalize();
                aclInited_ = false;
            }
        }
    
        int Init()
        {
            auto ret = aclInit(nullptr);
            CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
            aclInited_ = true;
    
            ret = aclrtSetDevice(deviceId_);
            CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
            deviceSet_ = true;
    
            ret = aclrtCreateStream(&stream_);
            CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
            return ACL_SUCCESS;
        }
    
        aclrtStream Stream() const { return stream_; }
    
    private:
        int32_t deviceId_;
        aclrtStream stream_ = nullptr;
        bool aclInited_ = false;
        bool deviceSet_ = false;
    };
    
    int aclsparseSnnzTest(AclContext& ctx)
    {
        aclrtStream stream = ctx.Stream();
    
        // 1. Create the ops-sparse handle
        aclsparseHandle_t rawHandle = nullptr;
        auto sparseRet = aclsparseCreate(&rawHandle);
        CHECK_RET(sparseRet == ACL_SPARSE_STATUS_SUCCESS, LOG_PRINT("aclsparseCreate failed. ERROR: %d\n", sparseRet);
                  return sparseRet);
        std::unique_ptr<aclsparseContext, aclsparseStatus_t (*)(aclsparseHandle_t)> handlePtr(rawHandle, aclsparseDestroy);
    
        sparseRet = aclsparseSetStream(static_cast<aclsparseHandle_t>(handlePtr.get()), stream);
        CHECK_RET(sparseRet == ACL_SPARSE_STATUS_SUCCESS, LOG_PRINT("aclsparseSetStream failed. ERROR: %d\n", sparseRet);
                  return sparseRet);
    
        // 2. Set the PointerMode (location of the nnzTotalDevHostPtr memory: HOST mode means host memory)
        sparseRet = aclsparseSetPointerMode(static_cast<aclsparseHandle_t>(handlePtr.get()), ACL_SPARSE_POINTER_MODE_HOST);
        CHECK_RET(sparseRet == ACL_SPARSE_STATUS_SUCCESS, LOG_PRINT("aclsparseSetPointerMode failed. ERROR: %d\n", sparseRet);
                  return sparseRet);
    
        // 3. Prepare the host data (column-major 3x3 matrix)
        //    Matrix contents:
        //    [1.0  0.0  3.0]
        //    [0.0  0.0  4.0]
        //    [2.0  0.0  0.0]
        int m = 3, n = 3, lda = 3;
        std::vector<float> hA(static_cast<size_t>(lda) * n, 0.0f);
        hA[0 * lda + 0] = 1.0f;  // A[0][0]
        hA[0 * lda + 2] = 2.0f;  // A[2][0]
        hA[2 * lda + 0] = 3.0f;  // A[0][2]
        hA[2 * lda + 1] = 4.0f;  // A[1][2]
    
        // 4. Allocate device memory and copy the data
        void* rawMemA = nullptr;
        auto aclRet = aclrtMalloc(&rawMemA, static_cast<size_t>(lda) * n * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for A failed. ERROR: %d\n", aclRet); return aclRet);
        std::unique_ptr<void, aclError (*)(void*)> dA(rawMemA, aclrtFree);
    
        aclRet = aclrtMemcpy(dA.get(), static_cast<size_t>(lda) * n * sizeof(float),
                              hA.data(), static_cast<size_t>(lda) * n * sizeof(float),
                              ACL_MEMCPY_HOST_TO_DEVICE);
        CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for A failed. ERROR: %d\n", aclRet); return aclRet);
    
        void* rawMemNnzPerRow = nullptr;
        aclRet = aclrtMalloc(&rawMemNnzPerRow, m * sizeof(int), ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for nnzPerRow failed. ERROR: %d\n", aclRet); return aclRet);
        std::unique_ptr<void, aclError (*)(void*)> dNnzPerRow(rawMemNnzPerRow, aclrtFree);
    
        int hNnzTotal = 0;
    
        // 5. Create the MatDescr
        aclsparseMatDescr_t matDescr = nullptr;
        sparseRet = aclsparseCreateMatDescr(&matDescr);
        CHECK_RET(sparseRet == ACL_SPARSE_STATUS_SUCCESS, LOG_PRINT("aclsparseCreateMatDescr failed. ERROR: %d\n", sparseRet);
                  return sparseRet);
        aclsparseSetMatType(matDescr, ACL_SPARSE_MATRIX_TYPE_GENERAL);
        aclsparseSetMatIndexBase(matDescr, ACL_SPARSE_INDEX_BASE_ZERO);
    
        // 6. Invoke aclsparseSnnz (counting by row)
        aclsparseDirection_t dirA = ACL_SPARSE_DIRECTION_ROW;
        sparseRet = aclsparseSnnz(
            static_cast<aclsparseHandle_t>(handlePtr.get()), dirA, m, n, matDescr,
            static_cast<const float*>(dA.get()), lda,
            static_cast<int*>(dNnzPerRow.get()), &hNnzTotal);
        CHECK_RET(sparseRet == ACL_SPARSE_STATUS_SUCCESS, LOG_PRINT("aclsparseSnnz failed. ERROR: %d\n", sparseRet);
                  aclsparseDestroyMatDescr(matDescr); return sparseRet);
    
        // 7. Synchronize and wait for the task to finish
        aclRet = aclrtSynchronizeStream(stream);
        CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", aclRet);
                  aclsparseDestroyMatDescr(matDescr); return aclRet);
    
        // 8. Copy the results from the device back to the host and print them
        std::vector<int> hNnzPerRow(m, 0);
        aclRet = aclrtMemcpy(hNnzPerRow.data(), m * sizeof(int),
                              dNnzPerRow.get(), m * sizeof(int),
                              ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("copy nnzPerRow from device to host failed. ERROR: %d\n", aclRet);
                  aclsparseDestroyMatDescr(matDescr); return aclRet);
    
        for (int i = 0; i < m; i++) {
            LOG_PRINT("nnzPerRow[%d] is: %d\n", i, hNnzPerRow[i]);
        }
        LOG_PRINT("nnzTotal is: %d\n", hNnzTotal);
    
        // 9. Clean up the MatDescr
        aclsparseDestroyMatDescr(matDescr);
    
        return ACL_SUCCESS;
    }
    
    int main()
    {
        AclContext ctx(0);
        auto ret = ctx.Init();
        CHECK_RET(ret == ACL_SUCCESS, return ret);
    
        ret = aclsparseSnnzTest(ctx);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclsparseSnnzTest failed. ERROR: %d\n", ret); return ret);
        return 0;
    }
    ```

3. Create the build script `CMakeLists.txt` in the project directory.

    ```bash
    vi CMakeLists.txt
    ```

    Paste the following content into the file and save it (nothing needs to be modified; paths are obtained automatically from environment variables):

    ```cmake
    cmake_minimum_required(VERSION 3.16)

    project(ACLSPARSE_EXAMPLE)

    add_compile_options(-std=c++11)

    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY  "./bin")
    set(CMAKE_CXX_FLAGS_DEBUG "-fPIC -O0 -g -Wall")
    set(CMAKE_CXX_FLAGS_RELEASE "-fPIC -O2 -Wall")

    add_executable(opapi_test
                   test_snnz.cpp)

    # CANN toolkit path; the environment variable is read with priority, and the default path is used if unset
    if(NOT "$ENV{ASCEND_HOME_PATH}" STREQUAL "")
        set(ASCEND_PATH $ENV{ASCEND_HOME_PATH})
    else()
        set(ASCEND_PATH "/usr/local/Ascend/cann")
    endif()

    # ops-sparse path; if it differs from the CANN installation path, specify it through the OPS_SPARSE_PATH environment variable
    if(NOT "$ENV{OPS_SPARSE_PATH}" STREQUAL "")
        set(OPS_SPARSE_PATH $ENV{OPS_SPARSE_PATH})
    else()
        set(OPS_SPARSE_PATH "${ASCEND_PATH}")
    endif()

    include_directories(
        ${OPS_SPARSE_PATH}/include
        ${ASCEND_PATH}/include
        ${ASCEND_PATH}/include/aclnn
    )

    target_link_libraries(opapi_test PRIVATE
                          ${ASCEND_PATH}/lib64/libascendcl.so
                          ${OPS_SPARSE_PATH}/lib64/libops_sparse.so)

    install(TARGETS opapi_test DESTINATION ${CMAKE_RUNTIME_OUTPUT_DIRECTORY})
    ```

4. Configure the path environment variables.

    CMakeLists.txt obtains the paths automatically from environment variables, so no manual editing is needed. Run the following commands in the current terminal to set the environment variables:

    ```bash
    # Configure the CANN environment variables (ASCEND_HOME_PATH is set automatically after sourcing set_env.sh)
    source /usr/local/Ascend/cann/set_env.sh
    # For a custom-path installation, replace with:
    # source ${install_path}/cann/set_env.sh

    # If the ops-sparse installation path differs from CANN, specify the path at build time, and libops_sparse.so must also be findable at runtime
    # export OPS_SPARSE_PATH=/your/ops-sparse/install/path
    # export LD_LIBRARY_PATH="${OPS_SPARSE_PATH}/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    ```

    > **Note**:
    >
    > - `source set_env.sh` automatically sets the `ASCEND_HOME_PATH` environment variable, which CMakeLists.txt uses to locate the CANN header and library files.
    > - If the ops-sparse run package has been installed under the CANN directory (see [Install the run package](#install-the-run-package)), `OPS_SPARSE_PATH` defaults to the same value as `ASCEND_HOME_PATH` and no extra setting is needed.
    > - When customizing `OPS_SPARSE_PATH`, also set `LD_LIBRARY_PATH` above; this example builds with `-DCMAKE_SKIP_RPATH=TRUE`, so the executable does not record the custom library directory.

## Step 3: Build and run

The following steps are all executed in the project directory created in Step 2.

If the linking reports `undefined reference to aclsparseSnnz`, check whether the current device belongs to the Ascend 950PR&950DT products and whether `OPS_SPARSE_PATH` points to the ops-sparse installation directory containing this interface's implementation; arch22 does not support this example.

1. Create the build directory and build.

    ```bash
    mkdir -p build
    cd build
    cmake ../ -DCMAKE_CXX_COMPILER=g++ -DCMAKE_SKIP_RPATH=TRUE
    make
    ```

    After a successful build, the executable `opapi_test` is generated in the `build/bin/` directory.

2. Run.

    ```bash
    cd bin
    ./opapi_test
    ```

    Taking the **aclsparseSnnz** interface (3x3 matrix, counted by row) as an example, the expected output is as follows:

    ```bash
    nnzPerRow[0] is: 2
    nnzPerRow[1] is: 1
    nnzPerRow[2] is: 1
    nnzTotal is: 4
    ```
    
3. If the execution result reports an error or the expected result does not appear, use the `aclGetRecentErrMsg` interface to obtain the detailed error information. Example:

    ```cpp
    ret = aclsparseSnnz(handle, dirA, m, n, matDescr, A, lda, nnzPerRow, &nnzTotal);
    if (ret != ACL_SPARSE_STATUS_SUCCESS) {
        printf("aclsparseSnnz failed. ERROR: %d\n[ERROR msg]%s\n", ret, aclGetRecentErrMsg());
        return ret;
    }
    ```

<a id="spmv-a2-a3"></a>

## Supplementary Standalone SpMV Example for Atlas A2/A3

This section applies to Atlas A2 products (Ascend 910B) and Atlas A3 products (Ascend 910C). It uses `aclsparseSpMV` to compute `y = 2 * A * x + y` with contiguous FP32 storage, zero-based I32 CSR indices, and the default algorithm. The program uses logical device 0, checks the return value of each call, and returns a nonzero exit code if the result is incorrect.

The interface baseline for this section is source commit [`6ca310f56fe33e051038358302a13935057fd61a`](https://gitcode.com/cann/ops-sparse/tree/6ca310f56fe33e051038358302a13935057fd61a). In this revision, `sparse/spmv/arch22/spmv_host.cpp` implements `aclsparseSpMVGetBufferSize`, `aclsparseSpMVPreprocess`, and `aclsparseSpMV`. The build configuration maps both `ascend910b` and `ascend910_93` to arch22. This example uses the FP32 CSR non-transpose path supported by these three interfaces. Build the ops-sparse package for the target chip from this source baseline, or verify support for the same interfaces and parameters in a later revision. The installation package version `1.0.0` alone does not distinguish source revisions, so also check the source commit.

This example has been compiled, linked, and run on Atlas A2 (Ascend 910B3, CANN 9.3.0), producing the expected output shown in this section. The Atlas A3 target library and standalone example have been compiled and linked. Execution on an A3 device remains to be verified. The platform restrictions described earlier for `aclsparseSnnz` continue to apply to that interface.

### Prepare the Environment

Complete [Environment deployment](../install/quick_install.md), and install CMake 3.16 or later and g++ with C++11 support. Generate an installation package for the local chip from the ops-sparse source root.

```bash
# Use ascend910b for Atlas A2 and ascend910_93 for Atlas A3.
SOC=ascend910b
bash build.sh --pkg --soc="$SOC"
```

Select the installation package generated by the preceding step in `build_out/`. Atlas A2 package names start with `cann-910b-ops-sparse-`, and Atlas A3 package names start with `cann-A3-ops-sparse-`. Set `run_file` to the actual path of that file, and set `install_path` to an installation root directory for which you have write permission.

```bash
run_file=build_out/<actual-package-file>.run
install_path=/opt/Ascend
bash "$run_file" --install --quiet --install-path="$install_path"
```

The Toolkit and ops-sparse installation directories may differ. Load the environment from the actual Toolkit directory. The installer appends `cann/` to `install_path`.

```bash
# Point this variable to the actual Toolkit directory that contains set_env.sh.
TOOLKIT_PATH=/path/to/installed/toolkit
source "${TOOLKIT_PATH}/set_env.sh"
# ops-sparse installation root; it should contain include/ and lib64/.
export OPS_SPARSE_PATH="${install_path}/cann"
```

### Create a Standalone Project

Create an empty directory outside the source repository and save the following two code blocks as `test_spmv.cpp` and `CMakeLists.txt`. This project depends on the installed headers and libraries.

```bash
mkdir -p /tmp/spmv-example
cd /tmp/spmv-example
```

Save the following content as `test_spmv.cpp`.

```cpp
/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "acl/acl.h"
#include "cann_ops_sparse.h"

bool CheckStatus(int status, const char* operation)
{
    if (status == 0) {
        return true;
    }
    std::fprintf(stderr, "%s failed (status %d)\n", operation, status);
    return false;
}

#define CHECK_CALL(operation) \
    do { \
        if (!CheckStatus(static_cast<int>(operation), #operation)) { \
            return false; \
        } \
    } while (0)

struct Resources {
    bool initialized = false;
    bool deviceSet = false;
    aclrtStream stream = nullptr;
    aclsparseHandle_t handle = nullptr;
    aclsparseSpMatDescr_t matrix = nullptr;
    aclsparseDnVecDescr_t vecX = nullptr;
    aclsparseDnVecDescr_t vecY = nullptr;
    std::vector<void*> allocations;

    bool Allocate(void** address, size_t bytes)
    {
        CHECK_CALL(aclrtMalloc(address, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
        allocations.push_back(*address);
        return true;
    }

    bool CopyToDevice(void** address, const void* source, size_t bytes)
    {
        if (!Allocate(address, bytes)) {
            return false;
        }
        CHECK_CALL(aclrtMemcpy(*address, bytes, source, bytes, ACL_MEMCPY_HOST_TO_DEVICE));
        return true;
    }

    bool Release()
    {
        bool success = true;
        // A failed enqueue can still leave work on the stream. Drain it before freeing any inputs.
        if (stream != nullptr) {
            success &= CheckStatus(aclrtSynchronizeStream(stream), "aclrtSynchronizeStream during cleanup");
        }
        if (vecY != nullptr) {
            success &= CheckStatus(aclsparseDestroyDnVec(vecY), "aclsparseDestroyDnVec(y)");
        }
        if (vecX != nullptr) {
            success &= CheckStatus(aclsparseDestroyDnVec(vecX), "aclsparseDestroyDnVec(x)");
        }
        if (matrix != nullptr) {
            success &= CheckStatus(aclsparseDestroySpMat(matrix), "aclsparseDestroySpMat");
        }
        if (handle != nullptr) {
            success &= CheckStatus(aclsparseDestroy(handle), "aclsparseDestroy");
        }
        for (void* allocation : allocations) {
            success &= CheckStatus(aclrtFree(allocation), "aclrtFree");
        }
        if (stream != nullptr) {
            success &= CheckStatus(aclrtDestroyStream(stream), "aclrtDestroyStream");
        }
        if (deviceSet) {
            success &= CheckStatus(aclrtResetDevice(0), "aclrtResetDevice");
        }
        if (initialized) {
            success &= CheckStatus(aclFinalize(), "aclFinalize");
        }
        return success;
    }
};

bool RunSpmv(Resources& resources)
{
    CHECK_CALL(aclInit(nullptr));
    resources.initialized = true;
    CHECK_CALL(aclrtSetDevice(0));
    resources.deviceSet = true;
    CHECK_CALL(aclrtCreateStream(&resources.stream));
    CHECK_CALL(aclsparseCreate(&resources.handle));
    CHECK_CALL(aclsparseSetStream(resources.handle, resources.stream));
    CHECK_CALL(aclsparseSetPointerMode(resources.handle, ACL_SPARSE_POINTER_MODE_HOST));

    // A = [1 0 2; 0 3 0; 4 0 5], x = [1 2 3], initial y = [1 1 1].
    const int32_t rowOffsets[] = {0, 2, 3, 5};
    const int32_t columnIndices[] = {0, 2, 1, 0, 2};
    const float values[] = {1, 2, 3, 4, 5};
    const float x[] = {1, 2, 3};
    float y[] = {1, 1, 1};
    void* deviceRows = nullptr;
    void* deviceColumns = nullptr;
    void* deviceValues = nullptr;
    void* deviceX = nullptr;
    void* deviceY = nullptr;
    if (!resources.CopyToDevice(&deviceRows, rowOffsets, sizeof(rowOffsets)) ||
        !resources.CopyToDevice(&deviceColumns, columnIndices, sizeof(columnIndices)) ||
        !resources.CopyToDevice(&deviceValues, values, sizeof(values)) ||
        !resources.CopyToDevice(&deviceX, x, sizeof(x)) ||
        !resources.CopyToDevice(&deviceY, y, sizeof(y))) {
        return false;
    }

    CHECK_CALL(aclsparseCreateCsr(&resources.matrix, 3, 3, 5, deviceRows, deviceColumns, deviceValues,
        ACL_SPARSE_INDEX_32I, ACL_SPARSE_INDEX_32I, ACL_SPARSE_INDEX_BASE_ZERO, ACL_FLOAT));
    CHECK_CALL(aclsparseCreateDnVec(&resources.vecX, 3, deviceX, ACL_FLOAT));
    CHECK_CALL(aclsparseCreateDnVec(&resources.vecY, 3, deviceY, ACL_FLOAT));

    const float alpha = 2.0f;
    const float beta = 1.0f;
    size_t workspaceBytes = 0;
    CHECK_CALL(aclsparseSpMVGetBufferSize(resources.handle, ACL_SPARSE_OP_NON_TRANSPOSE, &alpha,
        resources.matrix, resources.vecX, &beta, resources.vecY, ACL_FLOAT,
        ACL_SPARSE_SPMV_ALG_DEFAULT, &workspaceBytes));
    void* workspace = nullptr;
    if (workspaceBytes != 0 && !resources.Allocate(&workspace, workspaceBytes)) {
        return false;
    }
    CHECK_CALL(aclsparseSpMVPreprocess(resources.handle, ACL_SPARSE_OP_NON_TRANSPOSE, &alpha,
        resources.matrix, resources.vecX, &beta, resources.vecY, ACL_FLOAT,
        ACL_SPARSE_SPMV_ALG_DEFAULT, workspace));
    CHECK_CALL(aclsparseSpMV(resources.handle, ACL_SPARSE_OP_NON_TRANSPOSE, &alpha,
        resources.matrix, resources.vecX, &beta, resources.vecY, ACL_FLOAT,
        ACL_SPARSE_SPMV_ALG_DEFAULT, workspace));
    CHECK_CALL(aclrtSynchronizeStream(resources.stream));
    CHECK_CALL(aclrtMemcpy(y, sizeof(y), deviceY, sizeof(y), ACL_MEMCPY_DEVICE_TO_HOST));

    const float expected[] = {15, 13, 39};
    for (size_t i = 0; i < 3; ++i) {
        std::printf("y[%zu] = %.1f\n", i, y[i]);
        if (!std::isfinite(y[i]) || std::fabs(y[i] - expected[i]) > 1e-5f) {
            std::fprintf(stderr, "Expected y[%zu] = %.1f\n", i, expected[i]);
            return false;
        }
    }
    return true;
}

int main()
{
    Resources resources;
    const bool computed = RunSpmv(resources);
    const bool released = resources.Release();
    if (!computed || !released) {
        return 1;
    }
    std::puts("SpMV example passed");
    return 0;
}
```

Save the following content as `CMakeLists.txt`.

```cmake
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under the CANN Open Software License Agreement Version 2.0.
cmake_minimum_required(VERSION 3.16)
project(ops_sparse_spmv_example LANGUAGES CXX)

set(ASCEND_PATH "$ENV{ASCEND_HOME_PATH}" CACHE PATH "CANN Toolkit root containing include and lib64")
set(OPS_SPARSE_PATH "$ENV{OPS_SPARSE_PATH}" CACHE PATH "ops-sparse installation root containing include and lib64")
if(NOT ASCEND_PATH)
    message(FATAL_ERROR "Set ASCEND_HOME_PATH or pass -DASCEND_PATH=<CANN Toolkit root>")
endif()
if(NOT OPS_SPARSE_PATH)
    message(FATAL_ERROR "Set OPS_SPARSE_PATH or pass -DOPS_SPARSE_PATH=<ops-sparse installation root>")
endif()

foreach(required_file
        "${ASCEND_PATH}/include/acl/acl.h"
        "${ASCEND_PATH}/lib64/libascendcl.so"
        "${OPS_SPARSE_PATH}/include/cann_ops_sparse.h"
        "${OPS_SPARSE_PATH}/lib64/libops_sparse.so")
    if(NOT EXISTS "${required_file}")
        message(FATAL_ERROR "Required installed file is missing: ${required_file}")
    endif()
endforeach()

add_executable(spmv_example test_spmv.cpp)
target_compile_features(spmv_example PRIVATE cxx_std_11)
target_compile_options(spmv_example PRIVATE -Wall -Wextra)
# The selected sparse header must take precedence over any Toolkit copy.
target_include_directories(spmv_example PRIVATE "${OPS_SPARSE_PATH}/include" "${ASCEND_PATH}/include")
target_link_libraries(spmv_example PRIVATE
    "${OPS_SPARSE_PATH}/lib64/libops_sparse.so"
    "${ASCEND_PATH}/lib64/libascendcl.so")
```

### Build and Run

Run the following commands in the standalone project directory created above.

```bash
cmake -S . -B build -DCMAKE_CXX_COMPILER=g++ -DCMAKE_SKIP_RPATH=TRUE
cmake --build build

# Prefer the selected ops-sparse library while keeping the other library paths set by the Toolkit environment script.
LD_LIBRARY_PATH="${OPS_SPARSE_PATH}/lib64:${ASCEND_HOME_PATH}/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
    ./build/spmv_example
```

You can also configure CMake with `-DASCEND_PATH=/path/to/toolkit -DOPS_SPARSE_PATH=/path/to/ops-sparse`. The runtime library paths must point to the same installation directories. If linking reports undefined SpMV symbols, ensure that the selected `libops_sparse.so` comes from this repository's package for the target chip. Use `ldd build/spmv_example` to check the library paths actually loaded at runtime.

The matrix, input vector, and initial output vector are shown below.

```text
A = [1 0 2]    x = [1]    initial y = [1]
    [0 3 0]        [2]                [1]
    [4 0 5]        [3]                [1]
```

`A * x = [7, 6, 19]`, so the expected output is as follows, with exit code 0.

```text
y[0] = 15.0
y[1] = 13.0
y[2] = 39.0
SpMV example passed
```

After installing the package for each chip on Atlas A2 or Atlas A3, use the same standalone build and run commands and check the output above. The program returns 1 if a device call fails or a numerical result is incorrect.

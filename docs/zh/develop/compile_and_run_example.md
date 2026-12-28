# 编译与运行样例

## 前提说明

- 请确保基础环境已搭建完成，包括 NPU 驱动与固件、CANN 软件包（toolkit + ops）等。环境搭建请参考[环境部署](../install/quick_install.md)。
- 本文的 `aclsparseSnnz` 示例仅适用于 Ascend 950PR&950DT 系列产品：该接口当前只有 arch35 实现，arch22 没有对应实现。`build.sh` 支持某个 `--soc` 值不代表该平台实现了所有接口。
- Atlas A2系列产品和 Atlas A3系列产品可按 [补充：Atlas A2/A3 独立 SpMV 样例](#spmv-a2-a3)在仓外编译、链接已安装的库并运行。若需运行仓内测试，可参考[SpMV 仓内测试](../../../test/spmv/README.md)，并在仓库根目录分别指定目标 SOC 运行：
  - Atlas A2系列产品：`bash build.sh --soc=ascend910b --ops=spmv --run`
  - Atlas A3系列产品：`bash build.sh --soc=ascend910_93 --ops=spmv --run`

## 步骤一：编译并安装 ops-sparse

开始编译前，请先完成[环境部署](../install/quick_install.md)中的[下载源码](../install/quick_install.md)、[安装基础依赖](../install/quick_install.md#安装基础依赖)与[配置 CANN 环境变量](../install/quick_install.md#环境变量配置)。

1. 编译生成 run 安装包。

    以 Ascend 950PR&950DT系列产品为例，在 ops-sparse 源码根目录下执行：

    ```bash
    bash build.sh --pkg --soc=ascend950
    ```
    - `--soc` 参数须与运行设备的芯片型号一致，支持的 SOC 值：`ascend910b`、`ascend910_93`、`ascend950`。Ascend 310P（`ascend310p`）暂无算子实现，构建会在 CMake 配置阶段明确报错。
    - 未指定时默认 **Release**。调试 kernel 时可通过环境变量切换为 Debug：

      ```bash
      CMAKE_BUILD_TYPE=Debug bash build.sh --pkg --soc=ascend950
      ```

      直接调用 CMake 时传 `-DCMAKE_BUILD_TYPE=Debug` 同样生效。

    编译成功后，安装包生成在 `build_out/` 目录下，文件名类似 `cann-950-ops-sparse-<cann_version>_linux-<arch>.run`。

    - `${cann_version}`：表示 ops-sparse 的 run 包版本，取自 [cmake/version.cmake](../../../cmake/version.cmake) 中的 `OPS_SPARSE_RUN_VERSION`。
    - `${arch}`：表示 CPU 架构，如 `aarch64`、`x86_64`。
    

<a id="安装-run-包"></a>

2. 安装 run 包。

    ```bash
    # 赋予可执行权限
    run_package="build_out/cann-950-ops-sparse-<cann_version>_linux-<arch>.run"
    chmod +x "$run_package"
    # 安装到 ${install_path}/cann
    "./$run_package" --install --quiet --install-path="${install_path}"
    ```
    - 将 `<cann_version>` 和 `<arch>` 替换为本次构建产物的实际版本和架构。
      `build_out` 中可能仍保留旧安装包。
    - 执行前请设置 `${install_path}` 为非空且不含空格的安装根目录，例如 `install_path=/opt/Ascend`。
    - 安装器在该根目录下追加 `cann/`：root 默认安装到 `/usr/local/Ascend/cann/`，普通用户默认安装到 `${HOME}/Ascend/cann/`。省略 `--install-path` 时，安装器也采用相同的默认根目录。

    安装后，ops-sparse 的头文件和库文件位于：

    ```
    ${install_path}/cann/
    ├── include/
    │   ├── cann_ops_sparse.h
    │   └── cann_ops_sparseLt.h
    └── lib64/
        ├── libops_sparse.so
        └── libops_sparseLt.so
    ```

## 步骤二：准备示例代码

本章以开发和运行环境合设场景为例，即代码开发和代码运行在同一台机器上。以下 **aclsparseSnnz** 示例仅适用于 Ascend 950PR&950DT系列产品；Atlas A2系列产品和 Atlas A3系列产品上的 `libops_sparse.so` 不含该接口。调用其他计算接口请根据实际情况自行修改 API 调用脚本（\*.cpp）和编译脚本（CMakeLists.txt）。

1. 新建项目目录。

    ```bash
    mkdir -p ops-sparse-example
    cd ops-sparse-example
    ```

2. 在项目目录下创建代码文件 `test_snnz.cpp`。

    ```bash
    vi test_snnz.cpp
    ```

    将以下代码粘贴到文件中并保存：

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
    
        // 1. 创建 ops-sparse 句柄
        aclsparseHandle_t rawHandle = nullptr;
        auto sparseRet = aclsparseCreate(&rawHandle);
        CHECK_RET(sparseRet == ACL_SPARSE_STATUS_SUCCESS, LOG_PRINT("aclsparseCreate failed. ERROR: %d\n", sparseRet);
                  return sparseRet);
        std::unique_ptr<aclsparseContext, aclsparseStatus_t (*)(aclsparseHandle_t)> handlePtr(rawHandle, aclsparseDestroy);
    
        sparseRet = aclsparseSetStream(static_cast<aclsparseHandle_t>(handlePtr.get()), stream);
        CHECK_RET(sparseRet == ACL_SPARSE_STATUS_SUCCESS, LOG_PRINT("aclsparseSetStream failed. ERROR: %d\n", sparseRet);
                  return sparseRet);
    
        // 2. 设置 PointerMode（nnzTotalDevHostPtr 内存位置：HOST 模式为 Host 内存）
        sparseRet = aclsparseSetPointerMode(static_cast<aclsparseHandle_t>(handlePtr.get()), ACL_SPARSE_POINTER_MODE_HOST);
        CHECK_RET(sparseRet == ACL_SPARSE_STATUS_SUCCESS, LOG_PRINT("aclsparseSetPointerMode failed. ERROR: %d\n", sparseRet);
                  return sparseRet);
    
        // 3. 准备 Host 数据（列主序 3x3 矩阵）
        //    矩阵内容：
        //    [1.0  0.0  3.0]
        //    [0.0  0.0  4.0]
        //    [2.0  0.0  0.0]
        int m = 3, n = 3, lda = 3;
        std::vector<float> hA(static_cast<size_t>(lda) * n, 0.0f);
        hA[0 * lda + 0] = 1.0f;  // A[0][0]
        hA[0 * lda + 2] = 2.0f;  // A[2][0]
        hA[2 * lda + 0] = 3.0f;  // A[0][2]
        hA[2 * lda + 1] = 4.0f;  // A[1][2]
    
        // 4. 申请 Device 内存并拷贝数据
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
    
        // 5. 创建 MatDescr
        aclsparseMatDescr_t matDescr = nullptr;
        sparseRet = aclsparseCreateMatDescr(&matDescr);
        CHECK_RET(sparseRet == ACL_SPARSE_STATUS_SUCCESS, LOG_PRINT("aclsparseCreateMatDescr failed. ERROR: %d\n", sparseRet);
                  return sparseRet);
        aclsparseSetMatType(matDescr, ACL_SPARSE_MATRIX_TYPE_GENERAL);
        aclsparseSetMatIndexBase(matDescr, ACL_SPARSE_INDEX_BASE_ZERO);
    
        // 6. 调用 aclsparseSnnz（按行统计）
        aclsparseDirection_t dirA = ACL_SPARSE_DIRECTION_ROW;
        sparseRet = aclsparseSnnz(
            static_cast<aclsparseHandle_t>(handlePtr.get()), dirA, m, n, matDescr,
            static_cast<const float*>(dA.get()), lda,
            static_cast<int*>(dNnzPerRow.get()), &hNnzTotal);
        CHECK_RET(sparseRet == ACL_SPARSE_STATUS_SUCCESS, LOG_PRINT("aclsparseSnnz failed. ERROR: %d\n", sparseRet);
                  aclsparseDestroyMatDescr(matDescr); return sparseRet);
    
        // 7. 同步等待任务执行结束
        aclRet = aclrtSynchronizeStream(stream);
        CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", aclRet);
                  aclsparseDestroyMatDescr(matDescr); return aclRet);
    
        // 8. 将结果从 Device 拷贝回 Host 并打印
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
    
        // 9. 清理 MatDescr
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

3. 在项目目录下创建编译脚本 `CMakeLists.txt`。

    ```bash
    vi CMakeLists.txt
    ```

    将以下内容粘贴到文件中并保存（无需修改任何内容，路径通过环境变量自动获取）：

    ```cmake
    cmake_minimum_required(VERSION 3.16)

    project(ACLSPARSE_EXAMPLE)

    add_compile_options(-std=c++11)

    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY  "./bin")
    set(CMAKE_CXX_FLAGS_DEBUG "-fPIC -O0 -g -Wall")
    set(CMAKE_CXX_FLAGS_RELEASE "-fPIC -O2 -Wall")

    add_executable(opapi_test
                   test_snnz.cpp)

    # CANN toolkit 路径，优先读取环境变量，若未设置则使用默认路径
    if(NOT "$ENV{ASCEND_HOME_PATH}" STREQUAL "")
        set(ASCEND_PATH $ENV{ASCEND_HOME_PATH})
    else()
        set(ASCEND_PATH "/usr/local/Ascend/cann")
    endif()

    # ops-sparse 路径，若与 CANN 安装路径不同请通过环境变量 OPS_SPARSE_PATH 指定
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

4. 配置路径环境变量。

    CMakeLists.txt 通过环境变量自动获取路径，无需手动编辑。请在当前终端执行以下命令设置环境变量：

    ```bash
    # 配置 CANN 环境变量（source set_env.sh 后 ASCEND_HOME_PATH 会自动设置）
    source /usr/local/Ascend/cann/set_env.sh
    # 若 CANN Toolkit 安装在其他路径，请改为加载 Toolkit 的 set_env.sh：
    # source /your/cann-toolkit/install/path/cann/set_env.sh

    # 若 ops-sparse 安装路径与 CANN 不同，编译时指定路径，运行时也需能找到 libops_sparse.so
    # export OPS_SPARSE_PATH="/your/ops-sparse/install/path/cann"
    # export LD_LIBRARY_PATH="${OPS_SPARSE_PATH}/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    ```

    > **说明**：
    >
    > - `source set_env.sh` 会自动设置 `ASCEND_HOME_PATH` 环境变量，CMakeLists.txt 通过该变量定位 CANN 头文件和库文件。
    > - 若 ops-sparse 的 run 包已安装到 CANN 目录下（参见 [安装 run 包](#安装-run-包)），则 `OPS_SPARSE_PATH` 默认与 `ASCEND_HOME_PATH` 相同，无需额外设置。分目录安装时，仍需从 Toolkit 目录加载 `set_env.sh`，并将 `OPS_SPARSE_PATH` 设为步骤一实际生成的 `cann` 目录的绝对路径。若安装时使用相对路径，以安装时的工作目录为基准。
    > - 自定义 `OPS_SPARSE_PATH` 时请同时设置上面的 `LD_LIBRARY_PATH`；本示例编译使用 `-DCMAKE_SKIP_RPATH=TRUE`，可执行文件不会记录自定义库目录。

## 步骤三：编译与运行

以下步骤均在步骤二创建的项目目录下执行。

若链接时报 `undefined reference to aclsparseSnnz`，请检查当前设备是否属于 Ascend 950PR&950DT系列产品，以及 `OPS_SPARSE_PATH` 是否指向包含该接口实现的 ops-sparse 安装目录；arch22 不支持此示例。

1. 新建 build 目录并执行编译。

    ```bash
    mkdir -p build
    cd build
    cmake ../ -DCMAKE_CXX_COMPILER=g++ -DCMAKE_SKIP_RPATH=TRUE
    make
    ```

    编译成功后，会在 `build/bin/` 目录下生成可执行文件 `opapi_test`。

2. 运行。

    ```bash
    cd bin
    ./opapi_test
    ```

    以 **aclsparseSnnz** 接口（3x3 矩阵，按行统计）为例，预期输出如下：

    ```bash
    nnzPerRow[0] is: 2
    nnzPerRow[1] is: 1
    nnzPerRow[2] is: 1
    nnzTotal is: 4
    ```
    
3. 若执行结果报错，未出现预期结果，可以使用 `aclGetRecentErrMsg` 接口获取报错具体信息。示例如下：

    ```cpp
    ret = aclsparseSnnz(handle, dirA, m, n, matDescr, A, lda, nnzPerRow, &nnzTotal);
    if (ret != ACL_SPARSE_STATUS_SUCCESS) {
        printf("aclsparseSnnz failed. ERROR: %d\n[ERROR msg]%s\n", ret, aclGetRecentErrMsg());
        return ret;
    }
    ```

<a id="spmv-a2-a3"></a>

## 补充：Atlas A2/A3 独立 SpMV 样例

本节适用于 Atlas A2系列产品（Ascend 910B）和 Atlas A3系列产品（Ascend 910C），通过 `aclsparseSpMV` 计算 `y = 2 * A * x + y`。数据使用连续 FP32 存储、零基址 I32 CSR 索引和默认算法。程序使用逻辑设备 0，检查每个调用的返回值，并在结果不符时返回非零退出码。

本节以源码提交 [`6ca310f56fe33e051038358302a13935057fd61a`](https://gitcode.com/cann/ops-sparse/tree/6ca310f56fe33e051038358302a13935057fd61a) 为接口基线。该版本的 `sparse/spmv/arch22/spmv_host.cpp` 已实现 `aclsparseSpMVGetBufferSize`、`aclsparseSpMVPreprocess` 和 `aclsparseSpMV`。构建配置将 `ascend910b` 和 `ascend910_93` 均映射到 arch22。此样例使用这三个接口支持的 FP32 CSR 非转置路径。请使用该源码基线构建对应芯片的 ops-sparse 包，或在更新版本中核对相同接口和参数支持情况。安装包的 `1.0.0` 版本号不足以区分源码修订，请同时核对源码提交。

该样例已在 Atlas A2（Ascend 910B3、CANN 9.3.0）上完成编译、链接和运行，输出与本节预期一致。Atlas A3 的目标库及仓外样例已通过编译和链接，A3 实机运行仍待验证。前文 `aclsparseSnnz` 的平台限制继续适用于该接口。

### 准备环境

请先完成[环境部署](../install/quick_install.md)，安装 CMake 3.16 及以上版本和支持 C++11 的 g++。在 ops-sparse 源码根目录为本机芯片生成安装包。

```bash
# Atlas A2 使用 ascend910b；Atlas A3 使用 ascend910_93。
SOC=ascend910b
bash build.sh --pkg --soc="$SOC"
```

在 `build_out/` 中选取上一步生成的安装包。Atlas A2 的文件名以 `cann-910b-ops-sparse-` 开头，Atlas A3 的文件名以 `cann-A3-ops-sparse-` 开头。将 `run_file` 改成该文件的实际路径，`install_path` 改成有写权限的安装根目录。

```bash
run_file=build_out/实际生成的文件名.run
install_path=/opt/Ascend
bash "$run_file" --install --quiet --install-path="$install_path"
```

Toolkit 目录和 ops-sparse 安装目录可以不同，请从实际的 Toolkit 目录加载环境。安装器会在 `install_path` 下追加 `cann/`。

```bash
# 将此变量改成实际包含 set_env.sh 的 Toolkit 目录。
TOOLKIT_PATH=/path/to/installed/toolkit
source "${TOOLKIT_PATH}/set_env.sh"
# ops-sparse 安装根目录，目录下应包含 include/ 和 lib64/。
export OPS_SPARSE_PATH="${install_path}/cann"
```

### 新建独立工程

在源码仓库外新建空目录，将下面两段代码分别保存为 `test_spmv.cpp` 和 `CMakeLists.txt`。该工程只依赖已安装的头文件和库。

```bash
mkdir -p /tmp/spmv-example
cd /tmp/spmv-example
```

`test_spmv.cpp` 的内容如下。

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

`CMakeLists.txt` 的内容如下。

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

### 编译与运行

在上述独立工程目录执行以下命令。

```bash
cmake -S . -B build -DCMAKE_CXX_COMPILER=g++ -DCMAKE_SKIP_RPATH=TRUE
cmake --build build

# 优先加载所选 ops-sparse 库，同时保留 Toolkit 环境脚本设置的其他库路径。
LD_LIBRARY_PATH="${OPS_SPARSE_PATH}/lib64:${ASCEND_HOME_PATH}/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
    ./build/spmv_example
```

也可以使用 `-DASCEND_PATH=/path/to/toolkit -DOPS_SPARSE_PATH=/path/to/ops-sparse` 配置 CMake，运行时的库路径须指向同一套安装目录。若链接报 SpMV 符号未定义，请确认所选 `libops_sparse.so` 来自本仓库对应芯片的安装包。运行时可用 `ldd build/spmv_example` 检查实际加载的库路径。

矩阵、输入和初始输出为

```text
A = [1 0 2]    x = [1]    initial y = [1]
    [0 3 0]        [2]                [1]
    [4 0 5]        [3]                [1]
```

`A * x = [7, 6, 19]`，所以预期输出如下，退出码为 0。

```text
y[0] = 15.0
y[1] = 13.0
y[2] = 39.0
SpMV example passed
```

Atlas A2 和 Atlas A3 分别安装各自芯片的包后，执行同一组仓外编译与运行命令，并核对以上输出。设备调用失败或数值不符时程序返回 1。

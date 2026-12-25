# Quick Start: Based on the ops-sparse Repository

## Before You Start

This guide helps you quickly get started with using CANN and the `ops-sparse` operator repository. To help you quickly understand the full operator development process, the **Spmv** operator is used as the hands-on subject; its source files are located in `ops-sparse/sparse/spmv/arch22` (Ascend 910B implementation). The specific workflow is as follows:

1. **[Environment deployment](en/install/quick_install.md)**: Complete the software package installation and source code download; details are not repeated here. For the quick-start scenario, the **CANNLab or Docker environment is recommended**, as installation is simple.

   > **Note**: The current CANNLab or Docker environment has the latest commercial-release CANN package installed by default; to experience the latest master branch capabilities, you can manually install the CANN package, paying attention to the software/source version matching.

2. **[Build and run](#1-build-and-run)**: Build and install the operator package, enabling quick operator invocation.

3. **[Operator development](#2-operator-development)**: Experience the complete closed loop of development, building, and verification by modifying an existing operator kernel.

4. **[Operator debugging](#3-operator-debugging)**: Learn operator printing and performance profiling methods.

## Environment Preparation

**[Environment deployment](en/install/quick_install.md)**: Complete the software package installation and source code download; details are not repeated here. For the quick-start scenario, the **CANNLab or Docker environment is recommended**, as installation is simple.

> **Note**: The current CANNLab or Docker environment has the latest commercial-release CANN package installed by default; to experience the latest master branch capabilities, you can manually install the CANN package, paying attention to the software/source version matching.

---

## 1. Build and Run

The goal of this phase is to **quickly experience the standard project workflow** and verify that the environment can successfully compile, package, install, and run operator source code.

### 1. Build the Spmv operator

After the environment is ready (note the software/source version matching), enter the environment, go to the project source root directory, and build the specified operator.

The general build command format is `bash build.sh --pkg --soc=<chip version> --ops=<operator name>`. Taking the Spmv operator as an example, the build command is:

```bash
bash build.sh --pkg --soc=ascend910b --ops=spmv
```

> **Note**: The chip field in the run package name uses the short name (see `cmake/package.cmake`): `ascend910b` corresponds to `910b`, `ascend950` corresponds to `950`, and `ascend910_93` corresponds to `A3`. The full package name is `cann-<chip short name>-ops-sparse-<version>_linux-<arch>.run`. For example, `--soc=ascend910b` generates `cann-910b-ops-sparse-<version>_linux-<arch>.run`.

If the following message is displayed, the build succeeded.

```bash
Self-extractable archive "cann-910b-ops-sparse-${cann_version}_linux-${arch}.run" successfully created.
```

After a successful build, the run package is stored in the build_out directory at the project root.

The packaging dependency makeself is stored in `third-party/makeself/` under the source directory by default; cleaning
`build/` during the build preserves this dependency. Offline servers can pre-place `makeself.sh` and
`makeself-header.sh` of the same version, and add execute permission to `makeself.sh`. When these two files are missing,
the online build downloads the repository-specified version and verifies SHA256.

You can use the `CANN_3RD_LIB_PATH` environment variable to specify the external dependency root directory, for example
`CANN_3RD_LIB_PATH=/opt/ops-sparse-deps bash build.sh --pkg --soc=ascend910b --ops=spmv`.
When invoking CMake directly, use `-DCANN_3RD_LIB_PATH=/opt/ops-sparse-deps`, or use
`-DFETCHCONTENT_SOURCE_DIR_MAKESELF=/opt/makeself` to specify the full makeself source directory.

Some tests (such as `spmv_op` and `cube_spmm_1d`) require Eigen3 (>= 3.3). Prefer a local Eigen3
installation: on Ubuntu/Debian run `sudo apt-get install -y libeigen3-dev`, and on
CentOS/openEuler/RHEL run `sudo yum install -y eigen3-devel`; alternatively point CMake at local
headers with `-DEIGEN3_INCLUDE_DIR=/path/to/eigen3`. You can also preload the pinned Eigen 3.4.0
archive as `${CANN_3RD_LIB_PATH}/eigen-3.4.0.tar.gz` to reuse it across clean builds.
Local archives use the same SHA256 verification as downloads, and an invalid hash fails configuration.
The GitCode download is used when neither local headers nor an archive is available.
Tests with optional Eigen3 support continue to search local installations only.

### 2. Install the Spmv operator package

```bash
./build_out/cann-910b-ops-sparse-*.run --install --install-path=/usr/local/Ascend/
```

Note: After the operator package is installed, each call loads the operator from the package. To quickly debug and verify operator functionality, you can follow the steps in [3. Quick verification: run the operator sample](#3-quick-verification-run-the-operator-sample) without installing the operator package.

### 3. Quick verification: run the operator sample

The general run command format is `bash build.sh --soc=<chip version> --ops=<operator name> --run`.

Taking Spmv as an example, it provides the operator sample `test/spmv/arch22/spmv_test.cpp`, covering multiple dtype combinations such as float / int32 / fp16 / bf16 and transpose scenarios. Run this sample to verify that the operator works properly.

```bash
bash build.sh --soc=ascend910b --ops=spmv --run
```

Expected output: accuracy comparison of each test case passes, and the summary is printed at the end.

```txt
[PASS] spmv_test

========================================
Test Summary:
  Passed: 1 - spmv
  Skipped: 0 -
  Failed: 0 -
========================================
```

## 2. Operator Development

In this phase, experience the closed loop of operator modification and verification by **modifying the kernel code → rebuilding → running the tests**.

### 1. Modify the kernel

Open `sparse/spmv/arch22/kernels/spmv_kernel.h`, find `this->alpha = alpha;` in the `SpmvKernel<CompT, ValT, OutT>::Init` of the non-transpose path, and temporarily change it to (**for learning purposes only, do not merge**):

```cpp
this->alpha = alpha * 2;
```

### 2. Build and verify

```bash
bash build.sh --soc=ascend910b --ops=spmv --run
```

- After the modification: the accuracy comparison fails, and `spmv_test` exits with a non-zero code
- After restoring the correct implementation: each case outputs `====Test case pass!====`, and build.sh prints `[PASS] spmv_test`

If packaging and installation are needed, the steps are the same as [1. Build and run](#1-build-and-run).

## 3. Operator Debugging

In this phase, taking Spmv as an example, add printing to the operator and collect operator performance data for subsequent problem analysis and locating.

### 1. Printing

If the operator fails to execute or shows accuracy anomalies, add printing for problem analysis and locating.

Modify the code in `sparse/spmv/arch22/kernels/spmv_kernel.h` (or the `kernels/spmv_kernel_*.cpp` corresponding to the specific dtype).

* **printf**

  This interface supports printing scalar data, such as integers, characters, and booleans. For details, see "Operator debugging APIs > printf" in the [Ascend C API](https://hiascend.com/document/redirect/CannCommunityAscendCApi) documentation.

  After `SpmvSplitBlockRange` is called in `SpmvKernel<CompT, ValT, OutT>::Init`, print the row range assigned to the current core:

  ```cpp
  SpmvSplitBlockRange(totalRowsNum, blockNum, this->blockRowNum, this->startRow);
  AscendC::PRINTF("blockIdx=%u startRow=%u blockRowNum=%u\n",
                  AscendC::GetBlockIdx(), this->startRow, this->blockRowNum);
  ```

* **DumpTensor**

  This interface dumps the content of a specified tensor and supports printing custom additional information, such as the current line number. For details, see "Operator debugging APIs > DumpTensor" in the [Ascend C API](https://hiascend.com/document/redirect/CannCommunityAscendCApi) documentation.

  After obtaining `bufAcc` in `SpmvKernel<CompT, ValT, OutT>::FinalizeGroup`, dump the accumulation result of the current row group:

  ```cpp
  AscendC::LocalTensor<CompT> acc = bufAcc.Get<CompT>();
  AscendC::DumpTensor(acc, 0, groupCount);
  ```

### 2. Performance profiling

After the operator functionality is verified, use the `msprof` tool to collect operator performance data.

- **Generate the executable**

  Invoke the Spmv operator test sample to generate the executable (spmv_test), which is located in the project directory `ops-sparse/build/test/spmv`.

  ```bash
  bash build.sh --soc=ascend910b --ops=spmv
  ```

- **Collect performance data**

  Go to the Spmv operator executable directory `ops-sparse/build/test/spmv` and run the following command:

  ```bash
  msprof --application="./spmv_test"
  ```

The collected results are in the project directory `ops-sparse/build/test/spmv`. After the msprof command completes, the performance data result files are automatically parsed and exported. For details, see [msprof](https://www.hiascend.com/document/detail/zh/mindstudio/82RC1/T&ITools/Profiling/atlasprofiling_16_0110.html#ZH-CN_TOPIC_0000002504160251).

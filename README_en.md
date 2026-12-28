# ops-sparse

## 🔥Latest News

- [2026/12] ops-sparse v1.0.0 is officially released, providing mainstream sparse matrix multiplication operations.
- [2026/09] The ops-sparse related [open-source tasks](https://www.hiascend.com/activities/task-center?activeCategory=Cann) have been released. Developers are welcome to participate and jointly improve the CANN sparse operator capabilities.
- [2026/06] Added the sparse matrix-dense matrix multiplication (SpMM) operator implementation.
- [2026/05] The ops-sparse project went online, providing sparse matrix computation APIs and an optimized sparse matrix-vector multiplication implementation.

## 🚀Overview

ops-sparse is an operator library in the [CANN](https://hiascend.com/software/cann) (Compute Architecture for Neural Networks) operator library that provides high-performance sparse matrix computation, focusing on optimizing the computational efficiency of sparse matrices.

## 🛠️Environment Preparation

[Environment deployment](docs/en/install/quick_install.md) is the prerequisite for experiencing the capabilities of this project. Complete the NPU driver and CANN package installation first to ensure the environment is normal. Obtain the CANN software packages (toolkit/ops packages) from the [CANN official download center](https://www.hiascend.com/cann/download), and select the corresponding version by product series, CPU architecture, and operating system.

> **Note**: This project supports only CANN 9.0.0 and later versions. For the mapping between the source code version and the CANN version, see the [release repository](https://gitcode.com/cann/release-management).

## ⬇️Source Code Download

After the environment is ready, download the branch source code matching the CANN version using the following command, replacing \${tag\_version\} with the branch tag name.

> Note: If the matching branch source code already exists in the environment, **you can skip this step**. For example, CANNLab provides the source code corresponding to the latest commercial-release CANN by default.

```bash
git clone -b ${tag_version} https://gitcode.com/cann/ops-sparse.git
```

Note: For the CANNLab cloud development environment, the source code matching the latest commercial-release CANN version is provided by default. To obtain source code of other versions, use the command above.

## 📖Tutorials

- [Quick Start](docs/QUICKSTART_en.md): Quickly experience the core basic capabilities of the project from scratch, covering source code compilation, operator invocation, development, debugging, and other operations.
- [Operator support](#operator-support)
- [Interface list](docs/en/api_list.md): Provides the full API information, allowing you to view the classification and functions of the aclsparse interfaces.

## Operator Support

The following table summarizes the support status of the **implemented computation/conversion operators** on `arch22` / `arch35` (compiled from the source code and the product descriptions in each operator's README). General APIs such as handle/descriptor creation and destruction are **not included**. Entries already documented in the interface documentation are listed in the [interface list](docs/en/api_list.md) (classified by general API / operator API; for some operators in this table, the detailed interface descriptions are still subject to the `README.md` in each operator directory, and the interface list will be continuously completed).

Legend: `√` supported, `×` not currently supported. Columns are displayed by source architecture; the specific product support scope is subject to the `README.md` in each operator directory.

| Operator | Representative Interface | arch22 | arch35 |
|------|----------|:-----:|:----------:|
| [SpMV](sparse/spmv/README_en.md) | `aclsparseSpMV` | √ | √ |
| [SpMVOp](sparse/spmv_op/README_en.md) | `aclsparseSpMVOp` | √ | √ |
| [SpMM](sparse/spmm/README_en.md) | `aclsparseSpMM` | √ | √ |
| [SpMMOp](sparse/spmm_op/README_en.md) | `aclsparseSpMMOp` | × | √ |
| [CubeSpMM](sparse/cube_spmm/README_en.md) | `aclsparseCubeSpmm` | √ | × |
| [CubeSpMM 1D](sparse/cube_spmm_1d/README_en.md) | `aclsparseCubeSpmm1dExecute` | √ | × |
| [SDDMM](sparse/sddmm/README_en.md) | `aclsparseSDDMM` | √ | √ |
| [SpGEMM](sparse/spgemm/README_en.md) | `aclsparseSpGEMM` | √ | √ |
| [SpGEAM](sparse/spgeam/README_en.md) | `aclsparseSpGEAM` | × | √ |
| [SpSM](sparse/spsm/README_en.md) | `aclsparseSpSM` | √ | √ |
| [SpSV](sparse/spsv/README_en.md) | `aclsparseSpSV_solve` | √ | √ |
| [SpVV](sparse/spvv/README_en.md) | `aclsparseSpvv` | √ | √ |
| [Gather](sparse/gather/README_en.md) | `aclsparseGather` | √ | √ |
| [Scatter](sparse/scatter/README_en.md) | `aclsparseScatter` | √ | √ |
| [Axpyi](sparse/axpyi/README_en.md) | `aclsparseAxpyi` | √ | √ |
| [ScatterReduce_prod](sparse/scatter_reduce_prod/README_en.md) | `aclSparseScatterReduce_prod` | × | √ |
| [ScatterReduce_amax_amin](sparse/scatter_reduce_amax_amin/README_en.md) | `aclSparseScatterReduce_amax` / `aclSparseScatterReduce_amin` | × | √ |
| [DenseToSparse](sparse/densetosparse/README_en.md) | `aclsparseDenseToSparseConvert` | √ | √ |
| [SparseToDense](sparse/sparse2dense/README_en.md) | `aclsparseSparseToDense` | √ | √ |
| [gtsv2](sparse/gtsv2/README_en.md) | `aclsparseSgtsv2` | √ | √ |
| [Cgtsv2](sparse/cgtsv2/README_en.md) | `aclsparseCgtsv2` | √ | √ |
| [gtsv2_nopivot](sparse/gtsv2_nopivot/README_en.md) | `aclsparseSgtsv2Nopivot` | × | √ |
| [gtsv2_strided_batch](sparse/gtsv2_strided_batch/README_en.md) | `aclsparseSgtsv2StridedBatch` | × | √ |
| [gtsv_interleaved_batch](sparse/gtsv_interleaved_batch/README_en.md) | `aclsparseSgtsvInterleavedBatch` | × | √ |
| [gpsv_interleaved_batch](sparse/gpsv_interleaved_batch/README_en.md) | `aclsparseSgpsvInterleavedBatch` | × | √ |
| [cgpsv_interleaved_batch](sparse/cgpsv_interleaved_batch/README_en.md) | `aclsparseCgpsvInterleavedBatch` | × | √ |
| [CSR sorting](sparse/csrsort/README_en.md) | `aclsparseXcsrsort` | × | √ |
| [CSC sorting](sparse/cscsort/README_en.md) | `aclsparseXcscsort` | √ | √ |
| [COO sorting](sparse/coosort/README_en.md) | `aclsparseXcoosortByRow` | × | √ |
| [COO→CSR](sparse/coo2csr/README_en.md) | `aclsparseXcoo2csr` | × | √ |
| [CSR→COO](sparse/csr2coo/README_en.md) | `aclsparseXcsr2coo` | × | √ |
| [CSR→CSC](sparse/csr2csc_ex2/README_en.md) | `aclsparseCsr2cscEx2` | × | √ |
| [CSR→GEBSR](sparse/csr2gebsr/README_en.md) | `aclsparseScsr2gebsr` | × | √ |
| [GEBSR→GEBSC](sparse/gebsr2gebsc/README_en.md) | `aclsparseGebsr2gebsc` | × | √ |
| [CSRGEAM2](sparse/csrgeam2/README_en.md) | `aclsparseScsrgeam2` / `aclsparseCcsrgeam2` | × | √ |
| [NNZ](sparse/nnz/README_en.md) | `aclsparseSnnz` | × | √ |

> For finer dtype/algorithm combinations, refer to the `README.md` in each operator directory; the documented interface descriptions are in `docs/en/api_list.md`. For structured sparsity (`aclsparseLt*`), see [api_list_sparseLt.md](docs/en/api_list_sparseLt.md).

## 🔍Directory Structure

For the key directory structure of the ops-sparse repository, see [Directory Structure](docs/en/install/dir_structure.md).

> **Note**: Standalone operator invocation samples are located in the `examples/` directory (for example, `examples/cube_spmm_1d/cube_spmm_1d_csr.c`); the `test/` directory also contains test cases (for example, `test/spmv/arch22/spmv_test.cpp`). For detailed invocation instructions of each operator, refer to `test/<operator>/README.md`.

## 💬Related Information

- [Operator support](#operator-support)
- [Directory structure](docs/en/install/dir_structure.md)
- [Interface list](docs/en/api_list.md)
- [Contribution guide](CONTRIBUTING_en.md)
- [Security statement](SECURITY_en.md)
- [License](LICENSE)
- [Affiliated SIG](https://gitcode.com/cann/community/tree/master/CANN/sigs/ops-linear-algebra)

## 🤝Contact Us

The functions and documentation of this project are being continuously updated and improved. It is recommended that you follow the latest version.

- **Issue feedback**: Submit issues via GitCode [Issues](https://gitcode.com/cann/ops-sparse/issues).
- **Community interaction**: Participate in discussions via GitCode [Discussions](https://gitcode.com/cann/ops-sparse/discussions).
- **Technical column**: Obtain technical articles, such as serialized tutorials and best practices, via GitCode [Wiki](https://gitcode.com/cann/ops-sparse/wiki).

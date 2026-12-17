# Contribution Guide

This project welcomes all developers to try it out and contribute. Before participating in community contributions, see [cann-community](https://gitcode.com/cann/community) for the code of conduct, complete the CLA agreement signing, and familiarize yourself with the contribution process of the source code repository.

## Preparation

When preparing local code and submitting PRs, developers should pay close attention to the following:

1. When submitting a PR, carefully fill in the business background, purpose, solution, and other information of this PR according to the PR template.
2. If your changes involve new features, new interfaces, new configuration parameters, or modified code flows (anything beyond a simple bug fix), be sure to discuss the solution through an Issue first to avoid having your code rejected from merging. If you are unsure whether your change counts as a "simple bug fix", it is recommended to submit an Issue for discussion.

## Contribution scenarios

Developer contribution scenarios mainly include:

- [Contribute a new operator](#1-contribute-a-new-operator)
- [Operator bug fixes](#2-operator-bug-fixes)
- [Operator optimization](#3-operator-optimization)
- [Documentation corrections](#4-documentation-corrections)
- [Help resolve others' issues](#5-help-resolve-others-issues)

---

## 1. Contribute a new operator

The operator development contribution process is as follows:

```mermaid
flowchart LR
    A["1. Create Requirement Issue"] --> B["2. SIG Requirement Review"]
    B --> C["3. Submit Code & Doc PR"]
    C --> D["4. CI Build & Static Check"]
    D --> E["5. Committer Review"]
    E --> F["6. Merge"]
```

If you have a brand-new sparse operator that you want to design and implement based on the NPU, feel free to raise your ideas and design proposals in an Issue. The complete contribution process is as follows:

### 1. Create a requirement issue

Create a `Requirement|需求建议` type issue and describe the design proposal for the new operator. The issue generally needs to include:

- **Background information**
- **Value/purpose**
- **Design proposal**

For the specific operation steps, see: [Issue operation guide](https://gitcode.com/cann/community/blob/master/contributor/issue-operation.md).

### 2. Requirement review

After creating the requirement issue, declare a SIG topic and attend the Ops-linear-algebra SIG regular meeting at the specified time for review.

- [Meeting time](https://etherpad-cann.meeting.osinfra.cn/p/sig-ops-linear-algebra)
- [Topic application](https://etherpad-cann.meeting.osinfra.cn/p/sig-ops-linear-algebra)
- [Meeting link](https://meeting.osinfra.cn/cann?sig=sig-ops-linear-algebra)

**Urgent requirement handling:**

If the requirement is urgent, you can request an ad-hoc SIG meeting:

1. Fill in the topic application: [Topic application](https://etherpad-cann.meeting.osinfra.cn/p/sig-ops-linear-algebra)
2. Send an email to the [maintainers](https://gitcode.com/cann/community/blob/master/CANN/sigs/ops-linear-algebra/README.md), with the email subject suggesting: application for an ad-hoc SIG topic and the topic content

**Requirement acceptance:**

If the requirement is accepted, the [SIG members](https://gitcode.com/cann/community/blob/master/CANN/sigs/ops-linear-algebra/sig-info.yaml) will assign you a suitable operator classification path; submit your operator to the corresponding `sparse/${operator}/` directory.

### 3. PR submission

#### PR submission notes

**Preparation before submission:**

- It is recommended to submit the PR only after the requirement review passes.
- Before submitting the PR, complete the development environment preparation, and carefully understand the project-specific development standards and copyright statement requirements to ensure your contribution meets the project standards, and sign the CLA. For the specific operation steps, see: [PR operation guide](https://gitcode.com/cann/community/blob/master/contributor/pull_request_operation.md).

**Deliverable requirements:**

| Type | Requirement | Reference |
|------|------|---------|
| Code deliverables | Provide the operator host-side implementation, device-side kernel implementation, and operator test files | [Quick start](docs/QUICKSTART_en.md) |
| Documentation deliverables | The operator description document is mandatory and must be placed in `sparse/${operator}/README.md`; test and reproduction instructions go in `test/${operator}/README.md`; other documents are optional as appropriate | Refer to existing operator READMEs (such as [sparse/spmv/README_en.md](sparse/spmv/README_en.md) and [test/spmv/README_en.md](test/spmv/README_en.md)) |
| Accuracy requirement | Newly contributed operators must meet the accuracy standard | [Ecosystem operator open-source accuracy standard](https://gitcode.com/cann/opbase/blob/master/docs/zh/ops_precision_standard/mixed_tolerance_standard.md) |

**Compliance checks:**

- [ ] Whether the code complies with the [C++ Coding Standards](https://gitcode.com/cann/community/blob/master/contributor/coding-standards/C++%20Coding%20standards.md)
- [ ] Whether the code builds (`bash build.sh --ops=${operator} --soc=${soc_version}`)
- [ ] Whether all tests pass (`bash build.sh --ops=${operator} --soc=${soc_version} --run`)
- [ ] Whether the Markdown document syntax complies with the specifications

**Submission standards:**

- **Interface declaration**: New operators need an API declaration added in `include/cann_ops_sparse.h`.
- **Contribution directory**: Submit to the `sparse/${operator}/` directory according to SIG members' opinions; refer to the file placement rules of existing operators.
- **PR submission**: Submit a PR to the target branch via `git` commands, checking that the PR title is clear and the PR description is standardized (indicating what was changed and why, and whether the related issue is linked).

> **Note**: If you want to contribute a project-standard operator, its deliverables and development process are more complex than those of ecosystem operators, including multi-architecture support. For the specific contribution guidance, see the [Appendix](#appendix).

### 4. CI gate

Trigger the open-source repository gate by commenting `compile`, and make modifications based on the CI detection results. The CI gate currently includes the following checks:

- Code compilation
- Static check (for codecheck false positives, submit to SIG members for shielding)

After the gate passes, @ the Committer in the related issue.

### 5. Committer review

After the Committer review, review comments will be fed back; please modify accordingly. During the PR modification process, it is recommended to add the `[WIP]` label to the PR title; remove it after the modifications are complete and @ the assigned Committer for a second review.

### 6. Maintainer merge

After the Committer review passes, the `/lgtm` label will be applied. The Maintainer performs the final review and, after confirming there are no problems, applies the `/approve` label to merge the PR.

---

## 2. Operator bug fixes

If you discover bugs in some operators of this project and want to fix them, feel free to create an issue for feedback and tracking.

You can create a `Bug-Report|缺陷反馈` type issue to describe the bug, following the [Submit/process issue tasks](https://gitcode.com/cann/community#提交Issue处理Issue任务) guide.

---

## 3. Operator optimization

If you have ideas for generalization enhancements or performance optimization of some operator implementations in this project and want to implement them, you are welcome to contribute operator optimizations.

You can create a `Requirement|需求建议` type issue to describe the optimization points and provide your design proposal, following the [Submit/process issue tasks](https://gitcode.com/cann/community#提交Issue处理Issue任务) guide.

---

## 4. Documentation corrections

If you find description errors in some operator documentation of this project, feel free to create an issue for feedback and fixes.

You can create a `Documentation|文档反馈` type issue pointing out the problems in the corresponding documentation, following the [Submit/process issue tasks](https://gitcode.com/cann/community#提交Issue处理Issue任务) guide. For the README documentation standards, refer to the existing operator READMEs (such as [sparse/spmv/README_en.md](sparse/spmv/README_en.md)).

---

## 5. Help resolve others' issues

If you have a suitable solution to a problem encountered by others in the community, feel free to comment in the issue to exchange ideas, help others solve their problems and pain points, and jointly improve usability.

If the corresponding issue requires code changes, you can enter `/assign` or `/assign @yourself` in the issue comment box to assign the issue to yourself and track it to help resolve the problem.

---

## Appendix

### Project-standard operator deliverables

```text
sparse/${operator}/                            # Operator source directory
├── README.md                               # Mandatory, operator description: semantics, interfaces, parameter constraints, supported sparse formats
└── ${arch_dir}/                            # Architecture-specific implementations (such as arch22 and arch35)
    ├── ${operator}_host.cpp                # Host side: parameter validation, task dispatch
    ├── ${operator}_kernel.cpp              # Device side: Ascend C kernel function implementation
    ├── ${operator}_csr_mat.h               # Optional, CSR matrix data structure header file
    ├── ${operator}_csr_mat.cpp             # Optional, CSR matrix preprocessing implementation
    └── ${operator}.h                       # Operator internal header file

test/${operator}/                           # Operator test directory
├── CMakeLists.txt                          # Test target build configuration
├── README.md                               # Optional, test description: test entry, run commands, reproduction steps, platform support
└── ${arch_dir}/                            # Architecture-specific tests
    └── ${operator}_test.cpp                # Main test file
```

> **Note**:
> - `${operator}` is the operator name, such as `spmv`, `spmm`, and `sddmm`.
> - `${arch_dir}` is the architecture subdirectory, such as `arch22` (Atlas A2 products and Atlas A3 products), `arch35` (Ascend 950PR&950DT products), determined by the `--soc` parameter at build time:
>   - `arch22`: Ascend 910B / 910_93 (NPU architecture `dav-2201`)
>   - `arch35`: Ascend 950PR&950DT products (NPU architecture `dav-3510`)
>   - `arch20`: Ascend 310P (NPU architecture `dav-2002`)
> - A `CMakeLists.txt` is **not required** under the operator source directory (`sparse/`); it is collected automatically by `sparse/CMakeLists.txt`.
> - The operator description document `README.md` is placed in the **operator source directory** (`sparse/${operator}/README.md`), carrying the operator semantics, interfaces, parameter constraints, and supported sparse formats; the test and reproduction instructions are placed in the **test directory** (`test/${operator}/README.md`), carrying the test entry, run commands, and reproduction steps. The two have different responsibilities, and **existing operator READMEs do not need to be relocated**.
> - The test directory (`test/`) **must** provide a `CMakeLists.txt` that registers the test target.
> - For a detailed description of the directory structure, see the [Directory structure description](docs/en/install/dir_structure.md).

### Multi-architecture coexistence rules

This repository adopts the **multi-architecture coexistence** model: the implementations for each platform are placed in their corresponding `${arch_dir}/` subdirectories, selected automatically by `--soc` at build time, and only the source files under the directory corresponding to the current SOC are compiled at any given moment.

| SOC version | NPU architecture | Architecture directory `${arch_dir}` | Current operator example |
|----------|----------|------------------------|--------------|
| `ascend910b*`, `ascend910_93*` | `dav-2201` | `arch22` | `spmv` |
| `ascend950*` | `dav-3510` | `arch35` | `spmm` |
| `ascend310p*` | `dav-2002` | `arch20` | — |

**Placement principles**:

1. Host/kernel implementations go into `sparse/${operator}/${arch_dir}/`; do not place same-named entry files simultaneously in the operator root directory and multiple `${arch_dir}/` directories, otherwise symbol conflicts will occur.
2. The implementations of the same operator on different chips are maintained separately in their own `${arch_dir}/` directories (such as `arch22/` for 910B and `arch35/` for the Ascend 950PR&950DT products).
3. Place architecture-specific tests in `test/${operator}/${arch_dir}/`. Select the sources for the target SOC in the operator's test `CMakeLists.txt`.

For a simple test target with a single architecture entry such as `cube_spmm`, use `ops_sparse_add_test` from `cmake/test.cmake`:

```cmake
ops_sparse_add_test(cube_spmm ${OPS_SPARSE})
```

When one operator needs different registration per architecture (for example `add_executable` on arch22 and `ops_sparse_add_gtest_tests` on arch35), branch on the architecture in the operator's test `CMakeLists.txt` instead of forcing this wrapper.

**SpMM example (selected files)**

The two SpMM architectures use different test entry points and directory layouts. The `ops_sparse_add_gtest_tests` helper in `cmake/test.cmake` registers the arch35 GoogleTest target.

`test/spmm/CMakeLists.txt` uses `add_executable(spmm_test ...)` for arch22. For arch35 it calls `ops_sparse_add_gtest_tests(spmm ${OPS_SPARSE})` and adds the remaining test sources.

```text
sparse/spmm/
├── arch22/                 # keeps the existing arch22 layout: kernels/
│   ├── spmm_host.cpp
│   └── kernels/spmm_kernel.h
└── arch35/                 # keeps the existing arch35 layout: kernel/
    ├── host/spmm_host.cpp
    ├── host/spmm_csr_mat.h
    ├── host/spmm_csr_mat.cpp
    └── kernel/spmm_kernel.cpp

test/spmm/
├── CMakeLists.txt
├── arch22/spmm_test.cpp
└── arch35/spmm_test.cpp
```

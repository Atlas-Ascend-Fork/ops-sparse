# 项目目录

> 本章罗列的部分目录或文件为可选，请以实际交付件为准。另请注意：
>
> - **算子源码目录**：`sparse/` 下按算子名组织（如 `sparse/spmv/`、`sparse/spmm/`），各平台实现放入 `${arch_dir}/` 子目录，由 `--soc` 决定编译哪套实现。
> - **多架构并存**：Atlas A2系列产品、Atlas A3系列产品（`dav-2201`）→ `arch22`，Ascend 950PR&950DT系列产品（`dav-3510`）→ `arch35`，310P（`dav-2002`）→ `arch20`。当前 `spmv` 和 `spmm` 均包含 `arch22/` 与 `arch35/` 实现，具体支持能力以对应算子说明为准。
> - **sparseLt 目录**：`sparseLt/` 为稀疏矩阵高级运算库（类比 ops-blas 的 blasLt），已包含库管理、描述符、算法选择、执行计划和 matmul 计算接口。
> - **测试目录**：`test/` 下按算子名组织（如 `test/spmv/`、`test/spmm/`），每个算子目录包含测试源码；部分目录提供可选的 `README.md`，不能假定所有算子测试目录都包含该文件。算子自身的语义与接口说明以 `sparse/<算子名>/README.md` 为准。
> - **测试工程**：`test/` 下用例需在配置工程时开启 `BUILD_TEST` 并设置 `OP_LIST`（分号分隔的算子测试子目录名）后才会参与构建，详见根目录 [CMakeLists.txt](../../../CMakeLists.txt) 与 [QuickStart](../../../docs/QUICKSTART.md)。
> - 若需补充算子或文档，欢迎参考 [贡献指南](../../../CONTRIBUTING.md)。

项目全量目录层级介绍如下：

```text
├── sparse                                              # 稀疏算子源码目录
│   ├── CMakeLists.txt                                 # sparse 源文件收集与编译规则
│   ├── common                                         # 初始化、上下文管理等通用代码
│   │   ├── aclsparse_auxiliary.cpp                    # 辅助功能实现
│   │   ├── aclsparse_descr.cpp                        # 描述符实现
│   │   ├── aclsparse_descr_guard.h                    # 描述符保护工具
│   │   ├── aclsparse_descr_internal.h                 # 描述符内部定义
│   │   ├── aclsparse_fp16_utils.h                     # FP16 工具
│   │   ├── aclsparse_handle_internal.h                # 句柄内部定义
│   │   ├── aclsparse_host_utils.h                     # Host 侧工具函数与宏（CHECK_RET、CHECK_ACL 等）
│   │   ├── aclsparse_logger_manager.cpp               # 日志管理器实现
│   │   ├── aclsparse_logger_manager.h                 # 日志管理器头文件
│   │   ├── aclsparse_matdescr.cpp                    # 矩阵描述符实现
│   │   ├── aclsparse_spsv_descr.h                    # SpSV 描述符
│   │   ├── arch22/                                   # arch22 公共实现
│   │   ├── index_conversion_device.h                 # Device 索引转换
│   │   ├── index_conversion_host.h                   # Host 索引转换
│   │   ├── index_conversion_layout.h                 # 索引布局转换
│   │   ├── scatter_reduce_tensor.h                   # ScatterReduce 张量工具
│   │   ├── scatter_reduce_tensor_log.h               # ScatterReduce 日志工具
│   │   └── sort_tiling_utils.h                       # 排序 tiling 工具
│   └── ${operator}                                    # 算子目录（如 spmv、spmm、csrgeam2）
│       ├── README.md                                  # 算子说明文档与调用样例
│       └── ${arch_dir}/                               # 面向特定架构的源码（如 arch22、arch35），由 SOC 配置决定是否编译
│           ├── ${operator}_host.cpp                   # Host 侧：参数检查、任务下发等
│           ├── ${operator}_kernel.cpp                 # Device 侧：Ascend C 核函数入口（或多个 kernels/*.cpp）
│           ├── ${operator}_csr_mat.h                  # 可选，CSR 矩阵数据结构头文件
│           ├── ${operator}_csr_mat.cpp                # 可选，CSR 矩阵处理实现
│           └── ${operator}.h                          # 算子内部头文件
├── sparseLt                                            # 稀疏矩阵高级运算库（已实现库管理、描述符、算法选择与执行计划接口）
│   ├── CMakeLists.txt                                 # sparseLt 源文件收集与编译规则
│   ├── common                                         # handle、错误处理及跨算子公共能力（Host 侧 C++）
│   ├── ${operator}                                    # 算子目录（如 prune），含实现文件、内部头文件和 README
│   └── shared                                         # host/kernel 共享头文件及平台查询 helper
├── include                                            # 对外头文件
│   ├── cann_ops_sparse.h                              # aclsparse API 声明（纯 C，含公共类型定义）
│   └── cann_ops_sparseLt.h                            # aclsparseLt API 声明（含库管理与描述符接口，include cann_ops_sparse.h）
├── docs                                               # 项目文档
│   ├── QUICKSTART.md                                  # 中文快速入门
│   ├── QUICKSTART_en.md                               # English quick start
│   ├── en                                              # English documentation
│   │   ├── api_list.md                                # Interface list
│   │   ├── api_list_sparseLt.md                       # aclsparseLt interface list
│   │   ├── develop                                    # Development guide
│   │   └── install                                    # Installation guide
│   └── zh                                              # 中文文档
│       ├── api_list.md                                # 接口列表
│       ├── api_list_sparseLt.md                       # aclsparseLt 接口列表
│       ├── develop                                    # 开发指导
│       │   ├── compile_and_run_example.md             # 编译与运行样例
│       │   └── readme_develop_guide.md                # 算子 README 编写模板
│       ├── figures                                    # 文档配图
│       └── install
│           ├── quick_install.md                       # 环境部署
│           └── dir_structure.md                       # 目录结构
├── cmake                                              # 构建函数库（test.cmake 测试目标注册、operator_extensions.cmake 扩展、package.cmake 打包、makeself.cmake 自解压 run 包、version.cmake 版本信息、third_party 依赖）
├── torch_extension                                    # PyTorch 集成框架（算子的 torch.ops 注册与 Python 绑定）
│   ├── README.md                                      # 中文集成说明
│   ├── README_en.md                                   # English integration guide
│   ├── cann_ops_sparse                                # Python 包源与各算子扩展（csrc 绑定源由 PyTorch JIT 单独编译，不进 libops_sparse）
│   ├── setup.py                                       # pip 安装入口（依赖 torch>=2.6.0 与 torch_npu）
│   └── MANIFEST.in / requirements.txt                # 打包清单与 Python 依赖
├── torch_npu                                          # PyTorch/torch_npu SpMV 桥接（可选目标 BUILD_TORCH_ADAPTER，默认 OFF）
├── examples                                           # 独立算子调用示例代码（如 cube_spmm_1d/cube_spmm_1d_csr.c）
├── scripts                                            # 辅助脚本（OAT 检查、打包安装说明、版本信息生成等）
│   ├── package
│   ├── util
│   ├── oat_check.py                                   # OAT 许可证检查入口
│   └── oat_check.sh                                   # OAT 检查脚本入口
├── tests                                              # Host 侧脚本自测（区别于 test/ 的算子级测试）
├── agent                                              # Agent 工作流配置（技能定义与初始化脚本）
├── test                                               # 算子级测试（BUILD_TEST=ON 且配置 OP_LIST 时参与构建）
│   ├── CMakeLists.txt                                 # 按 OP_LIST 批量 add_subdirectory
│   └── ${operator}                                    # 算子目录（如 spmv、spmm）
│       ├── CMakeLists.txt
│       ├── README.md                                  # 可选，算子说明文档与调用样例
│       └── ${arch_dir}/                               # 面向特定架构的测试，与 sparse 侧 arch 目录对应
│           └── ${operator}_test.cpp                   # 可执行测试源文件
├── CMakeLists.txt                                     # 工程入口：ops_sparse / ops_sparseLt 库、安装规则、可选测试与打包
├── CONTRIBUTING.md                                    # 贡献指南
├── LICENSE                                            # 开源许可证
├── README.md                                          # 项目总览
├── SECURITY.md                                        # 安全声明
├── build.sh                                           # 编译脚本
├── install_deps.sh                                    # 依赖安装脚本
└── ...
```

# SpVV（稀疏向量-稠密向量点积）算子

## 算子概述

`aclsparseSpvv` 计算稀疏向量与稠密向量的点积，结果为 Device 端单个标量：

```text
result = sum(x_values[i] * y[x_indices[i] - index_base]),  i ∈ [0, nnz)
```

x 为稀疏向量（`aclsparseSpVecDescr_t`），y 为稠密向量（`aclsparseDnVecDescr_t`）。两个向量的元素类型须一致。实数输入输出 FP32，arch35 的 `ACL_COMPLEX64` 输入输出一个 `aclsparseComplex`，实部和虚部依次以 FP32 存放。

## 产品支持情况

| 产品 | 支持情况 |
| --- | --- |
| Atlas A2系列产品 | 支持，arch22 / DAV_2201 |
| Atlas A3系列产品 | 支持，arch22 / DAV_2201 |
| Ascend 950PR&950DT系列产品 | 支持，arch35 / DAV_3510 |

## 接口说明

### aclsparseSpvv

#### 函数原型

```cpp
aclsparseStatus_t aclsparseSpvv(aclsparseHandle_t handle, aclsparseOperation_t op,
                                aclsparseConstSpVecDescr_t x, aclsparseConstDnVecDescr_t y,
                                void* result, aclDataType computeType);
```

#### 参数说明

| 参数名 | 输入/输出 | 参数类型 | 说明 |
| --- | --- | --- | --- |
| handle | 输入 | aclsparseHandle_t | 稀疏计算句柄，Host 内存 |
| op | 输入 | aclsparseOperation_t | 支持 `ACL_SPARSE_OP_NON_TRANSPOSE`。arch35 复数输入还支持 `ACL_SPARSE_OP_CONJUGATE_TRANSPOSE`，仅对 x 取共轭。 |
| x | 输入 | aclsparseConstSpVecDescr_t | 稀疏向量描述符，索引和数值位于 Device 内存 |
| y | 输入 | aclsparseConstDnVecDescr_t | 稠密向量描述符，Device 内存 |
| result | 输出 | void* | 指向 Device 端一个结果元素，类型为 `float` 或 `aclsparseComplex` |
| computeType | 输入 | aclDataType | 实数输入使用 `ACL_FLOAT`，复数输入使用 `ACL_COMPLEX64` |

#### 约束说明

- arch22 支持 FP32、FP16 和 0 基 32 位索引。索引须严格升序。
- arch22 要求两向量逻辑长度一致，且 `nnz ≤ UINT32_MAX`、`nnz ≤ size`；非空稀疏向量（`nnz > 0`）要求稠密向量 stride 为 1，否则返回 `ACL_SPARSE_STATUS_NOT_SUPPORTED`（`nnz == 0` 时空向量路径仍清零 result 并返回成功）。
- arch35 支持 FP32、FP16、BF16、complex64 和 0 基或 1 基的 32 位、64 位索引，允许无序索引。两向量长度须一致，稠密向量 stride 须为 1。资源受限或流捕获等场景的归约路径可能不同，不保证逐位一致。
- 调用方须保证稀疏索引唯一且位于稠密向量有效范围内。
- 非空向量须绑定 values/indices 指针；`x`/`y`/`result` 不可为 nullptr（空 `handle` 返回 `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR`，其余空指针或非法描述符返回 `ACL_SPARSE_STATUS_INVALID_VALUE`，平台或内部校验异常返回 `ACL_SPARSE_STATUS_INTERNAL_ERROR`）
- result 所指元素在 stream 上异步写出，读取前须同步

#### 调用顺序

```cpp
aclsparseCreate(&handle);
aclsparseSetStream(handle, stream);
// CreateSpVec(x, size, nnz, indices, values, INDEX_32I, BASE_ZERO, FP32/FP16)
// CreateDnVec(y, size, values, 与 x 相同的 valueType)
aclsparseSpvv(handle, ACL_SPARSE_OP_NON_TRANSPOSE, x, y, dResult, ACL_FLOAT);
aclrtSynchronizeStream(stream);   // 读取 dResult 前
aclsparseDestroy(handle);
```

## 目录结构

```text
sparse/spvv/
├── arch22/               # Atlas A2/A3 向量化实现
└── arch35/               # Ascend 950 SIMT 实现
```

测试代码位于 `test/spvv/`（README 见该目录）。

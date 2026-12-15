# aclsparseCgtsv2StridedBatch 测试

在已配置 CANN 的 Ascend 950 环境中，从仓库根目录构建并运行。

```bash
bash build.sh --soc=ascend950 --ops=cgtsv2_strided_batch --run
```

原生 C++ GoogleTest 覆盖最小系统、大分子复除、带填充的 stride、系数只读、RHS 原位写回与填充区保持、重复调用、工作区和非法参数校验。

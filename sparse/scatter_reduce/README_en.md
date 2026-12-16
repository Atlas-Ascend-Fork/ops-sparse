# ScatterReduce sum and mean (Ascend 950)

`aclSparseScatterReduce_sum` and `aclSparseScatterReduce_mean` submit work on the stream associated with the handle. Each tensor descriptor specifies the device address of its first logical element, shape, strides in elements, data type, device ID, and the number of bytes accessible from that address. The output has the shape and data type of `self`. For an in-place call, pass the same view as `self`. A separate output uses non-overlapping storage.

Each index must be within the output extent along the reduction axis. Descriptors support scalars and tensors of up to 16 dimensions with non-negative strides. Out-of-range indices are reported as device execution errors. An empty `index` preserves all values in `self`. Each position that receives no updates retains its original value.

The kernels accumulate FP16 and BF16 in FP32. The fixed-order path supports FP64, complex, and integer data types. Integer mean follows PyTorch 2.10 semantics. Both the numerator and the update count wrap in the output data type. A denominator that wraps to zero is replaced with one before floor division. Boolean sum uses logical OR. In the default mode, larger inputs accumulate updates by index in parallel and track how many updates reach each output position. When global workspace is used, each output element needs 8 bytes for an FP32 accumulator and a UINT32 count. Eligible two-dimensional reductions keep their counts and accumulators in each core's unified buffer (UB), and the same core writes the result.

Two-dimensional FP32 column sums can split the input by rows. Each partition uses `4 × number of output elements` bytes of global workspace for partial sums, with up to 16 partitions. Each vector core's UB holds at most `8 × output extent along the reduction axis` FP32 partial sums. Large FP32 sums can accumulate directly into the output, in which case the workspace query returns zero. Kernels that use the UB configure its capacity at launch based on the tensor shape.

Use `aclSparseScatterReduceGetWorkspaceSize` to query the required size and `aclsparseSetWorkspace` to bind the workspace. Keep the workspace and tensor storage alive until the stream completes. Use `aclSparseScatterReduceSetDeterministic` to select the fixed-order path.

## Build and Torch registration

Build in Release mode with the CANN environment that matches your toolchain.

```bash
cmake -S . -B build-scatter -DSOC_VERSION=ascend950 -DOP_LIST=scatter_reduce \
    -DCMAKE_BUILD_TYPE=Release -DBUILD_TORCH_SCATTER_REDUCE=ON
cmake --build build-scatter -j
```

Import `torch_npu`, then use `torch.ops.load_library` to load `torch_npu/libops_sparse_scatter_torch.so` from the build tree. The companion op-plugin calls the device library through the registered `ops_sparse::scatter_reduce_out` operator. For standalone validation with the standard TorchNPU package, add `-DSCATTER_REDUCE_ATEN_REGISTRATION=ON` to enable the standalone ATen registrations, including the `copy_` and `clone` optimizations. The default configuration uses TorchNPU's built-in `copy_` and `clone`.

For supported two-dimensional floating-point shapes, Autograd allocates `grad_self` and `grad_src` as requested and invokes first-order backward kernels that count updates on chip and compute the gradients. Other shapes use PyTorch's generated Autograd implementation. The adapter submits device work asynchronously to the current NPU stream through the framework queue.

Torch base layouts support non-contiguous strides. `FRACTAL_NZ` supports contiguous tensors and views that become contiguous when their last two axes are transposed. Private layouts support writeback when the output covers the entire underlying tensor. Their supported views require a zero storage offset and a layout that can be restored to contiguous form.

Run the native regression tests through the repository's standard entry point.

```bash
bash build.sh --ops=scatter_reduce --soc=ascend950 --run
```

For the native ATK entry point, set `DECEMBER_NPU_ADAPTER=scatter_reduce_adapter`. Add the repository's `torch_npu/` directory to `PYTHONPATH` and set `OPS_SPARSE_SCATTER_TORCH_LIBRARY` to the absolute path of the adapter library.

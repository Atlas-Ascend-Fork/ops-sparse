# ScatterReduce sum / mean Design (Ascend 950)

## 1. Background and scope

This proposal covers `aclSparseScatterReduce_sum` and `aclSparseScatterReduce_mean` for device execution of graph-neighbor aggregation, grouped feature sums, and means. It integrates forward execution and first-order gradients through native PyTorch `scatter_reduce`, with elementwise indices and both values of `include_self`.

This submission is for design review only. The enabled 950PR device has completed compilation and partial functional, accuracy, and training checks for the composed candidate. Implementation code and raw results will be delivered separately. Full performance, HBM, and 950DT validation remain incomplete; partial results do not establish public ops-sparse ABI approval or complete acceptance.

The review baseline is ops-sparse `cf568b67061cc9d323d3438be697500448d76159`. Implementation must pin the actual integration branch and compatible CANN, PyTorch, torch_npu, and op-plugin versions again.

The proposed repository responsibilities are:

| Repository | Proposed contribution |
|---|---|
| ops-sparse | Two named device interfaces; an ABI contract shared by five reductions; Host / Device implementations, native-interface tests, and documentation |
| op-plugin | sum / mean branches under the existing scatter_reduce registrations; three-entry adaptation, first-order backward dependencies, and cross-mode regression |
| ops-nn | ACLNN / Ascend C implementation only if a new general fused operator is required, with explicit version dependencies |

The shared contract means that `sum`, `mean`, `prod`, `amax`, and `amin` use consistent descriptors, status codes, streams, and workspaces. This proposal implements only sum / mean computation; it does not design the other algorithms. Other modes retain their implementations and registration ownership in the target branch.

## 2. Semantics and interface contract

### 2.1 Elementwise reduction

For each valid coordinate p in `index`, q has the same coordinates as p except that `q[dim] = index[p]`. Let `S(q)` contain all p mapped to q, `c(q) = |S(q)|`, and `b = int(include_self)`.

```text
c(q) == 0:
    output[q] = self[q]
c(q) > 0:
    total = sum(src[p] for p in S(q))
    if include_self:
        total += self[q]
    sum:  output[q] = total
    mean: output[q] = total / (c(q) + b)
```

Read indices element by element; an index from one column cannot substitute for another column's index. `include_self=False` excludes the initial value only at touched positions. Untouched positions preserve `self`, including signed zero and non-finite values. Do not exclude the initial value using `self * 0`, which can contaminate the result with NaN / Inf.

### 2.2 Parameters, layouts, and errors

- `self`, `src`, and int64 `index` reside on the same NPU, and `self.dtype == src.dtype`.
- Ordinary non-scalar inputs have the same rank. Every axis satisfies `index.size(d) <= src.size(d)`; non-reduction axes also satisfy `index.size(d) <= self.size(d)`. Only the src region covered by index participates.
- Indices must lie in `[0, self.size(dim))`. Negative and out-of-bounds indices fail according to the frozen contract. Device-value validation must not copy each value back to the CPU.
- Freeze positive / negative `dim`, legal scalars, empty index, higher ranks, and non-contiguous strided layouts separately against PyTorch 2.10. Empty index must not bypass checks required by the reference.
- The result has self's shape, dtype, and device. Support legal non-contiguous output layouts. Check overlap, aliasing, resizing, and invalid parameters separately for the three entries.
- FP32 and BF16 are required. Add FP16, other floating types, and integers per mode according to the pinned reference and device capabilities. Do not claim complex or bool support without checking it.
- Ordinary repeated indices are accepted under the task's accuracy requirements. For deterministic mode, verify deterministic results or the required error separately; available device atomic addition alone does not establish determinism.

### 2.3 Three Torch entries

| ATen entry | Return value and main requirements |
|---|---|
| `aten::scatter_reduce.two` | A new result; first-order backward within the task scope |
| `aten::scatter_reduce.two_out` | Returns the supplied out object; legal resizing / non-contiguous output; rejects gradient recording with inputs requesting gradients according to the framework contract |
| `aten::scatter_reduce_.two` | Updates and returns self; follows view, leaf-tensor, saved-tensor, and version-counter constraints |

Choose registration by the actual target commit. When three NPU entries already exist, integrate sum / mean into their existing op-plugin ownership. Otherwise deliver explicit loadable C++ registrations with the acceptance project, checking before loading and refusing to replace existing `aten / PrivateUse1` kernels. These approaches are mutually exclusive. Do not globally override native operators in Python or apply a newer op-plugin patch blindly to an older branch.

The pinned device environment is PyTorch 2.10.0, torch_npu 2.10.0.post6 (`38e483ee79ec8a3286517808740a811c0f0ae66c`), and op-plugin `eaf6b55812a1998a4a40e485e3b2861a40e9c2f6`. It has no dedicated PrivateUse1 kernels for the three ScatterReduce entries, so the standalone C++ registration is used. Public dispatch ownership and final integration across modes still require joint review.

## 3. Public ops-sparse interface design

### 3.1 Reuse existing infrastructure

The baseline public types are `aclsparseHandle_t` and `aclsparseStatus_t`. Existing functions include `aclsparseCreate`, `aclsparseDestroy`, `aclsparseSetStream`, `aclsparseGetStream`, `aclsparseSetWorkspace`, and `aclsparseGetWorkspace`. Reuse these types and functions.

Existing `aclsparseScatter` overwrites sparse-vector entries; it is not an alias for elementwise scatter-reduce. The specialized vector / matrix descriptors in the reviewed headers also cannot directly express all ND / stride requirements here.

Private handle layout, signatures, and stream generation are not public ABI. The Torch bridge must not cast a custom handle to `aclsparseHandle_t`. The default workspace currently starts at 4 MiB and grows as needed; a user workspace must not be silently replaced. New computation must follow the actual target version's workspace and concurrency contract.

### 3.2 Device entries and ND descriptor proposal

Preserve the task's logical parameter order and two independent exports:

```text
aclSparseScatterReduce_sum(handle, self, dim, index, src, include_self, output)
aclSparseScatterReduce_mean(handle, self, dim, index, src, include_self, output)
```

Propose a public opaque ND descriptor that copies metadata at creation and borrows caller-owned device storage. The following are contracts for review, not published C types:

| Content | Proposed contract |
|---|---|
| Data address and extent | Device-storage base, storage bytes, and logical-start offset; enable stride-address range and overflow checks |
| shape / stride | int64, in elements, with explicit rank; copy metadata rather than retain temporary caller arrays |
| dtype / device | Reuse public data types and specify device ordinal; check consistency at creation and execution |
| Mutability | Read-only inputs and writable output; define exact in-place aliasing and invalid partial overlap |
| Lifetime | Destroying a descriptor does not free caller storage; inputs, output, and workspace remain valid until the associated stream completes |
| Evolution | Agree on public names, version queries, and extensions; use one definition across all five modes |

Descriptors express device data and metadata without exposing `at::Tensor` or C++ STL types. The final device C interface does not require callers to construct libtorch objects.

Propose a metadata-only workspace-size query returning a safe upper bound with alignment requirements, then execute using the existing handle workspace. Review must determine the query name, whether a plan object is needed, and ownership of dynamic scratch. Insufficient capacity must produce an explicit error before launch; do not bypass the bound with unaccounted allocations during computation.

### 3.3 Errors and asynchronous behavior

Classify errors using existing status values rather than publish another numerically identical but semantically different set:

| Condition | Target status |
|---|---|
| Successful submission | `ACL_SPARSE_STATUS_SUCCESS` |
| Null handle | `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR` |
| Invalid parameters, metadata, or addressing range | `ACL_SPARSE_STATUS_INVALID_VALUE` |
| Unsupported type, layout, or feature | `ACL_SPARSE_STATUS_NOT_SUPPORTED` |
| Allocation failure | `ACL_SPARSE_STATUS_ALLOC_FAILED` |
| Insufficient user resources | `ACL_SPARSE_STATUS_INSUFFICIENT_RESOURCES`, following the workspace API contract |
| Device-execution failure | `ACL_SPARSE_STATUS_EXECUTION_FAILED`, preserving original runtime diagnostics |

Preserve the target library's meanings for `NOT_INITIALIZED`, `ARCH_MISMATCH`, and `INTERNAL_ERROR`; do not infer categories from exception strings. Successful submission does not mean device completion. Report asynchronous errors through existing runtime / stream synchronization paths. Device-index error timing and mechanism require explicit device-implementation review.

### 3.4 Library dependencies and implementation boundary

The offline composed prototype depends on ATen. Its candidate exports validate algorithms and bridging but do not satisfy the public ABI above. It must not be delivered as the framework-independent ops-sparse base library.

Prefer CANN-based device entries in ops-sparse, with the Torch adapter translating tensors to public descriptors. Existing optional `BUILD_TORCH_ADAPTER` / `ops_sparse_torch` targets provide a build-ownership reference. Do not force the base `ops_sparse` library to depend on libtorch / torch_npu because of the prototype. If review permits a temporary composed path in the optional Torch target, specify its interim role and complete the device entry afterward; avoid exporting the same symbols from two libraries.

## 4. Forward computation

Validate a composed device baseline first, then decide on fusion from measured performance and allocation evidence. Dependencies and temporary storage of the composed path are part of interface cost.

### 4.1 sum

For `include_self=True`, copy or promote self into the accumulation buffer, perform elementwise scatter-add over the src region covered by index, and convert to the target dtype. Counts and division are unnecessary.

For `include_self=False`, zero-initialize the accumulation buffer and scatter-add src. Build a separate touched mask to select the aggregate or the original self. The offline prototype uses int32 touched markers, with repeated indices writing the same 1. Use this only if the device provides scatter with defined duplicate-write semantics. Ordinary concurrent writes do not establish freedom from data races; otherwise use atomic marking or another supported mask-building method.

### 4.2 mean

1. Reduce src into the accumulation buffer using elementwise indices while counting hits at each output position independently.
2. At touched positions, add self according to include_self and divide by `count + int(include_self)`.
3. Select the original self at untouched positions to avoid division by an empty count. When excluding the initial value, do not read it into numerical computation.
4. Write the target dtype with the legal output layout.

Use FP32 or equivalent accuracy for FP16 / BF16 accumulation, FP32 for FP32, and corresponding precision for FP64 if supported. Propose int64 counts to avoid count loss in low-precision floating point. Verify accumulation and division precision against formal accuracy tests.

Use pinned PyTorch 2.10 CPU behavior as the integer-mean reference: sums and denominators must handle wrapping at the target integer width, and division follows the corresponding floor behavior. Independent Golden computation must use integers instead of conversion to float64; large int64 values are not generally exactly representable in float64. Freeze extreme count wrapping, exceptional denominators, and division boundaries separately. A higher-precision mathematical mean is not automatically the interface result.

Here floor is `torch.scatter_reduce` behavior, not default C++ `/` semantics. Real PyTorch 2.10.0 CPU runs with int8 / int16 / int32 / int64, `self=[-1]`, `src=[-3,-4]`, and `index=[0,0]` produce -4 without self and -3 with self, covering eight combinations. For int8, 129 copies of 2 without self wrap sum 258 to 2 and count 129 to -127, producing -1. Integer division must explicitly handle floor, width wrapping, and division boundaries rather than directly use C++ integer `/`. These are CPU reference results; legal NPU dtypes and device implementation still need separate validation.

### 4.3 Strides, aliasing, and empty inputs

Compute device addresses from full ND coordinates and strides, checking metadata multiply-add overflow. If contiguous conversion is necessary, include its time and memory in interface cost. Write legal non-contiguous output using its strides.

The Torch adapter handles allocation / adjustment for functional and out entries; the native interface does not implicitly resize caller descriptors. In-place execution completes required reads before overwrite and follows framework saved-tensor and version rules. Handle partial overlap within the same physical storage according to the frozen contract. Empty index returns the identity result while preserving entry-specific object identity, checks, and backward behavior.

### 4.4 Ascend C tiling and synchronization proposal

The CANN operators called by the composed baseline own their tiling. This section separately describes a proposed fused device path. A description of composed calls cannot substitute for tiling or storage bounds of our own kernel.

First implement an output-ownership path without conflicting writes across cores, as a candidate for high repetition and determinism:

1. Host queries available AIV core count C and UB capacity U from the target SDK, without hardcoded cores or assuming equal UB across 950 SKUs. If O=0, take the legal empty-output path. Otherwise set `blockDim=min(C,ceil(O/R))`, where R is the output-tile element count.
2. Output tile t covers logical linear range `[t*R,min((t+1)*R,O))` and belongs exclusively to core `t % blockDim`. Each core maintains the tile's sums, compensation, and required int64 counts / touched state. Metadata determines all tiles; mask the final tile by its valid length.
3. For each output tile, scan index/src in fixed p order in batches of P. Decode q from full shape/stride and reduce only elements belonging to that tile into core-private state. Input larger than UB increases scan batches, not per-core resident arrays. Load only this output tile's self. A unique execution unit must update the same q in a defined order; multiple threads must not concurrently update compensation. Confirm SIMT thread / subgroup division and vectorization by compiling with the target SDK.
4. Apply local compensation from Section 4.5 to finite values and maintain separate NaN and positive / negative Inf state. Only after all scans, add touched self and perform mean division; untouched positions preserve self. Every q has one writer, so this path requires no cross-core floating atomic addition.
5. Write ordinary non-aliased output directly by stride. If legal exact output/self aliasing could affect later reads of other tiles, first finish a separate result buffer and submit a second copy kernel. If contract-permitted src/index sharing with output exists, additionally prove reads complete before overwrite; do not allow unproven combinations.

Sum actual per-core InitBuffer allocations with individual upward alignment. Define `A(x)=ceil(x/alignment)*alignment`, queue depth B (candidate 2, falling back to 1 if necessary), src element bytes bs, output element bytes bo, accumulation bytes a (4 for FP32), and H for platform reservations, fixed TPipe / operator scratch, and ND metadata. A conservative requirement is:

```text
U_req(R,P) = H
           + B * (A(8P) + A(bs*P))       # index/src input queues
           + A(8P) + A(a*P) + A(P)      # mapped coordinates, conversion, validity
           + 2*A(a*R)                   # sum and compensation
           + A(8R)                      # count/touched; omittable for sum with self
           + A(bo*R)                    # output tile
           + U_extra(R,P)               # special-value flags and SDK primitive scratch
U_req(R,P) <= U
```

Derive `U_extra` from every actual buffer and primitive query; unknown storage must not be replaced by zero. Host chooses legal R and P using aligned arithmetic with integer-overflow checks. Reject unsupported / insufficient-resource cases before launch if even a minimum tile is infeasible. Do not reuse another operator's 190 KiB constant as this operator's UB bound.

The input pipeline is `AllocTensor -> CopyIn -> EnQue`; computation is `DeQue -> mapping/reduction -> FreeTensor`, with an appropriate VECOUT queue for output. Use double buffering only for confirmed MTE2 / compute overlap. Consumers must finish the preceding batch's updates to the same q before advancing its order. Implement pipeline events under the target SDK's TQue/TPipe contract; ordinary writes do not establish visibility. Assume no global barrier across cores. When initialization, reduction, and postprocessing require separate kernels, submit them in order on the same stream; use explicit event dependencies across streams.

This candidate rescans I for every output tile, with worst-case input reads `ceil(O/R)*I`. It is a correctness / high-repetition accuracy candidate, with no advance promise of meeting every performance threshold. If this cost is excessive, evaluate index segments with partial results followed by a fixed reduction tree. Include intermediate results in workspace queries; unordered FP32 atomic addition cannot simply replace the accuracy strategy.

### 4.5 Error control for highly repeated groups

FP32 accumulation is the minimum precision configuration, not a guarantee for arbitrary hit counts. Sequential-sum rounding relates to `gamma_n * sum(abs(x))`; cancellation can make condition number `sum(abs(x))/abs(sum(x))` large. Dividing by the count for mean does not automatically eliminate this relative error. Routing cannot be accepted solely from dtype or AtomicAdd support.

The output-ownership candidate maintains FP32 sum s and compensation c per finite group and performs compensated summation in fixed input order. A segmented path uses compensation within segments and a fixed tree between segments, specifying tree depth and residual treatment. Classify NaN / Inf before applying compensation to avoid `Inf-Inf` contaminating otherwise defined same-sign results. Integer paths follow the width contract instead of floating compensation.

Do not assume efficient FP64 on 950, guaranteed success after compensation, or an error bound determined only by hit count. If finite-value error remains excessive, evaluate higher precision / expansion accumulation supported by confirmed device capabilities and validate its performance too. If unavailable, expose the unfinished item rather than alter tolerance or silently fall back to CPU.

Stress inputs include `c=1/2/127/128/129/255/256/257/65537` and the maximum legal acceptance hit count; interleaved large / small values, cancellation, reversed order, uniform / long-tail groups, independent indices per column, dominant initial values, and small means. Compare both reductions, both include_self settings, and FP32/BF16 against an independent FP64 Golden using the same quantized inputs. Report element match rate, maximum finite error, and ULP rather than only compare two FP32 implementations. Record repeated-run differences. Deterministic mode requires bitwise repeatability or the frozen error contract. Compare compensated / segmented paths with the composed baseline using the same input files for kernel count, time, and temporary allocation; include overhead in interface timing and HBM.

## 5. First-order backward and device routing

The task's gradient scope is `src.shape == index.shape` with floating inputs differentiable in pinned PyTorch. For upstream gradient g and finite values:

```text
grad_self[q]:
    c(q) == 0: g[q]
    c(q) > 0 and not include_self: 0
    c(q) > 0 and include_self:
        sum:  g[q]
        mean: g[q] / (c(q) + 1)

grad_src[p]:
    sum:  g[q]
    mean: g[q] / (c(q) + int(include_self))
```

index is non-differentiable. Validate self-only, src-only, and joint gradients separately. Test special-value propagation against the pinned framework implementation; finite-value formulas do not establish all NaN / Inf behavior.

Reusing framework Autograd requires every scatter-add, count, gather, mask, and division it actually calls to execute on the NPU. Inspect dispatch tables, complete profiler data, and host / device transfers individually. Implement missing device dependencies or dedicated backward code. A custom Python backward cannot replace native Torch acceptance.

Device entries use the handle's stream. The Torch adapter aligns current device, current stream, and handle. Avoid `.cpu()`, `.item()`, and implicit host fallback during computation. An NPU output alone does not prove NPU execution. Temporary buffers must respect asynchronous stream lifetimes, covering non-default streams, two-stream concurrency, repeated creation / destruction, and cross-device rejection.

## 6. Performance and memory

### 6.1 Composed-path costs

Let `O = self.numel()` and `I = index.numel()`. For FP32 / BF16 composed mean, FP32 accumulation and int64 counts alone require roughly `4O + 8O` bytes. Also account for source conversion, masks, denominators, output conversion, operator scratch, and backward temporaries. The int32 touched array for sum excluding self costs about `4O` bytes; sum including self does not need it.

These are partial tensor estimates, not workspace upper bounds. Derive the query from live intervals, alignment, and physical aliasing to obtain peak usage, including all library allocations. If full output counts violate constraints, evaluate output tiling or fusion. Extra input scans must also count toward performance, with no advance guarantee of passing.

The output-ownership candidate holds sums, compensation, and counts in per-core UB rather than full-size HBM counts. Its proposed forward workspace is `W_forward=align(W_metadata + W_error + W_alias + W_runtime)`, where `W_alias=0` or `align(O*bo)` for legal alias protection. Do not duplicate metadata passed directly by value during descriptor preparation. Include each HBM metadata item, error record, and runtime scratch. The query cannot claim a verified upper bound before these quantities come from a real implementation.

For a segmented path, let K be the number of simultaneously resident segments, each with O sums, compensation values, and counts. Additional HBM is at least `K*(2*align(a*O)+align(8*O))`. Output tiling can replace O by tile length R but must include rescans, per-tile error state, and scheduling cost. K and R must satisfy both workspace contracts and actual resources, not performance alone. Take peak temporary storage for mutually exclusive phases, and sum simultaneously live buffers for asynchronous overlap. Include library scratch outside the framework allocator. Analyze backward gather, count reuse / recomputation, and gradient-output lifetimes separately; forward formulas do not establish backward memory usage.

UB and L2 are distinct resources. `U_req <= U` only establishes that a proposed tile fits per-core UB; `W <= L2` is only a capacity condition for the workspace route. Neither alone proves HBM allocation limits, on-chip residency, or measured performance. If alias copies or runtime scratch exceed that route's limits, use the task's allowed measured-peak comparison route or improve the implementation; do not claim the 112 MiB limit is met in advance.

### 6.2 Acceptance measurements

- Use identical input files and attributes on both devices for all 203 frozen cases, verify SHA256, and measure forward and applicable backward separately.
- Warm up at least 10 times and collect at least 30 samples per case. First sum all kernels associated with a call, then take the median across samples. Require `GPU kernel / NPU kernel >= 0.3`. Report Event measurements separately as reference, plus Host time and combined forward / backward time.
- Include temporary initialization, counting, conversions, and interface-internal synchronization. Restore in-place inputs and prepare backward graphs outside the corresponding timing interval as required by the task.
- Establish the memory baseline after input preparation; deduplicate physical storage and include framework, ACLNN / runtime, and external allocations. Extra peak must satisfy `NPU <= max(16 MiB, 1.5 * GPU)`.
- When total physical input/output storage strictly exceeds 500 MiB, choose the task's peak-comparison or workspace route and submit raw evidence.
- The workspace route requires `workspace <= min(117440512, actual_L2_bytes)` and evidence for the required on-chip usage scope. Query raw bytes using `ACL_DEV_ATTR_L2_CACHE_SIZE`; a buffer smaller than L2 is not proof of on-chip residency.

Begin fusion optimization only after measuring the composed baseline. Compare forward / backward kernel counts, time, and temporary allocations. No unmeasured speed ratio or HBM peak is promised.

## 7. Validation and delivery plan

| Stage | Main work | Completion evidence |
|---|---|---|
| Interface review | Link requirements; agree on shared ND / handle / stream / workspace / errors, directories, and registration ownership across five modes | Review decisions and actual target commits |
| Device baseline | Linux / CANN / torch_npu build, dependency probing, three entries, both include_self values, and non-default streams | Real build logs, dispatch tables, and forward / backward profiler data |
| Accuracy and contracts | Native and Torch each run 200 fixed + 800 fresh random cases; independent high-precision Golden, special values, errors, aliasing, and gradients | Original official ATK case / task records from the same version and input fingerprints |
| Performance and memory | Stage-specific measurements for 203 cases, complete allocation tracing, resource release, and large-scale tests | Raw samples, call associations, and allocation lifetimes |
| Models and compatibility | 80 training steps for each mode with FP32 / BF16 AMP; compare forward, input / parameter gradients, and updates; regress other merged modes | Device training logs and cross-mode regression |
| Submission | Repository-specific implementation / tests / docs, version dependencies, and required self-verification tables / logs | Reproducible commits, build commands, and real results |

Use 950PR for formal acceptance and confirm operation on 950DT. Record device, driver, firmware, CANN, compiler, PyTorch, torch_npu, op-plugin, ATK, and operator-library versions. Select the latest published ATK wheel when acceptance begins, using the same version to generate and run cases. Revalidate routing and functionality after environment changes.

As of 2026-12-09, the 950PR composed candidate has passed 24 native forward combinations, 24 Torch forward and applicable backward combinations, 80 calls across two streams, and 80 training steps for each FP32/BF16 and reduction combination. Official ATK 26.11.11 native fixed 200 and random 800, and Torch fixed 200 cases passed; Torch random and performance collection continue. The missing MaskedFill dtype used by float64 mean backward is repaired with a device Where path in matching dependency sources; independent diagnostics passed 200/200. Implementation PRs must state the dependency version and patch.

These are partial candidate results, not approval of the public ABI or proof that all 203 performance cases and complete HBM limits pass. The task attachment supplies a GPU performance CSV, which can first be compared against NPU results using identical frozen inputs. Obtain resources separately if complete GPU allocation traces must be collected. GPU and 950DT access are currently unavailable; retain those unexecuted items and all task thresholds. Implementation PRs will provide reproducible code, versions, input hashes, and raw reports.

## 8. Questions for this review

1. Is there an existing requirements Issue / SIG decision? Should the directory be `sparse/scatter_reduce/`, with shared Host infrastructure across modes?
2. Is a public ND descriptor already being developed? Please confirm naming, metadata ownership, storage extents, version extensions, and in-place aliasing.
3. Should workspace use a size query plus the existing handle workspace? Is a plan object needed, and what restrictions apply to concurrent streams sharing one handle?
4. Which library target owns the two named exports? How should the final base library avoid mandatory libtorch dependencies and duplicate exports in the adapter?
5. Which merged implementation owns shared dispatch across five modes? Please confirm op-plugin / torch_npu branches and the three-entry adaptation point.
6. How should device integer support, deterministic mode, asynchronous index-error reporting, and missing backward dependencies be frozen together?

Freeze public headers and cross-repository calls after interface agreement. Let real measurements decide performance questions, avoiding unconfirmed ABI or hardware assumptions.

## 9. References

- [ops-sparse contribution guide](../../../../CONTRIBUTING.md)
- [ops-sparse public header](../../../../include/cann_ops_sparse.h)
- [ops-sparse Torch adapter build](../../../../torch_npu/CMakeLists.txt)
- [PyTorch 2.10 scatter_reduce_](https://docs.pytorch.org/docs/2.10/generated/torch.Tensor.scatter_reduce_.html)
- [PyTorch 2.10 native definitions](https://github.com/pytorch/pytorch/blob/v2.10.0/aten/src/ATen/native/native_functions.yaml)
- [PyTorch 2.10 Autograd definitions](https://github.com/pytorch/pytorch/blob/v2.10.0/tools/autograd/derivatives.yaml)
- [PyTorch 2.10 manual backward](https://github.com/pytorch/pytorch/blob/v2.10.0/torch/csrc/autograd/FunctionsManual.cpp)
- [op-plugin](https://gitcode.com/Ascend/op-plugin)
- [Mixed tolerance standard](https://gitcode.com/cann/opbase/blob/master/docs/zh/ops_precision_standard/mixed_tolerance_standard.md)
- [Official ATK](https://gitcode.com/AscendTest/ATK)
- [Task details](https://www.hiascend.com/activities/task-center/details/bc51d102d5464735995aab2945ff0625?menu=tasks)

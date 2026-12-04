# torch_extension Development Guidelines

This document specifies the directory organization, naming, layer implementations, packaging, testing, and documentation conventions for adding or modifying PyTorch sparse operator adaptations in `cann_ops_sparse` (torch_extension). Before development, confirm the target PyTorch API,
ATen schema, and dispatch key. This document uses the `spmm` operator as an example to describe the implementation form; it is only an example, not a
registration prerequisite of the framework. A new operator must be independently packagable, installable, and registrable.

`cann_ops_sparse` JIT compiles
the C++ kernel wrapper through `torch.utils.cpp_extension.load` when the operator executes for the first time, bridging `at::Tensor` to the ACLSparse C API provided by ops-sparse. A complete adaptation usually
includes the Python registration layer, the C++ kernel wrapper, the wheel collection rules, API documents, and tests. At package import, the
`torch_npu.sparse` Python facade can also be installed, but it must not overwrite a namespace already occupied by other modules.

> This repository preferentially reuses existing ATen schemas of PyTorch, calls the ACLSparse C API at the bottom layer, and manages by itself the
> handle, descriptor, workspace, and stream lifecycles. An adaptation implementation must not introduce
> custom schemas, ACLNN wrappers, or graph-mode conversion dependencies unrelated to this repository.

## 1. Directory organization

New operator files must belong to the corresponding operator directory and must not be placed in the repository root `torch_extension`:

```text
ops-sparse/
├── sparse/<op>/
│   ├── archXX/                         # original host / kernel implementation
│   └── torch_extension/
│       ├── __init__.py                 # imports the module and triggers registration
│       ├── <op_api>.py                 # Python dispatch registration
│       └── csrc/
│           └── <op_api>.cpp            # C++ kernel wrapper from at::Tensor to ACLSparse
└── torch_extension/
    ├── setup.py                         # collects the extension files of all operators
    ├── README.md                        # installation and usage description
    └── cann_ops_sparse/
        ├── __init__.py                  # package entry: loads registrations and installs the facade
        ├── torch_npu_sparse.py          # centralized management of the torch_npu.sparse facade
        ├── op_builder/                  # common JIT builder
        ├── ops/                         # automatically discovers operators in the wheel
        │   └── matmul/                  # matmul family routing, ATen registration, and autograd
        └── docs/
            ├── torch_extension_guidelines.md
            └── zh/<op_api>.md           # external API document
```

Taking the `spmm` operator as an example, its extension source code is in
`sparse/spmm/torch_extension/`. When adding other operators, place them in their own
`<category>/<op>/torch_extension/` directory; registration must not be implemented by modifying the Python registration or C++ wrapper
of `spmm`.

The current collection rules of `setup.py` are as follows:

1. Copies the top-level `*.py` files of `sparse/<op>/torch_extension/` to
   `cann_ops_sparse/ops/sparse/<op>/`;
2. Copies the top-level `*.cpp` files of `sparse/<op>/torch_extension/csrc/` to
   `cann_ops_sparse/csrc/sparse/<op>/`;
3. Generates the category-level `__init__.py` according to the discovered operators, and at package import
   `cann_ops_sparse.ops` automatically discovers and imports the operator packages.

Therefore, when adding nested Python modules, header files, or other compiled sources, you must synchronously extend the collection
rules of `setup.py` and verify the wheel content. The C++ source code of different operators is isolated by operator directory; files with the same name must not exist within one
operator. The generated `__init__.py` must be a syntactically valid, actually importable Python file, and must not write
escaped newline characters in literal form.

A new operator must deliver the C++ kernel wrapper declared by `sources()` and complete wheel/JIT verification. Each operator
should be able to generate a minimal wheel through `bash build.sh --torch_extension --ops=<op>`; that wheel does not need to
contain or import the registration implementation of `spmm`.

## 2. API and naming conventions

### 2.1 API selection principles

1. **Prefer adapting standard PyTorch APIs**: first confirm whether PyTorch already has a public Python API and an ATen
   schema; for example, `torch.sparse.addmm` corresponds to `aten::_sparse_addmm`.
2. **Do not define existing schemas repeatedly**: for an existing ATen operator, only the NPU implementation is registered; do not call again
   `Library(..., "DEF")` or `define()` to define a schema with the same name.
3. **Strictly consistent signatures**: the parameter order, default values, keyword arguments, and return values of the dispatcher must be consistent with the target
   ATen schema. Do not privately change the public API semantics to adapt to the underlying interface.
4. **Confirm dispatch keys**: register all necessary keys according to the Tensor layouts participating in dispatch. A CSR
   Tensor may preferentially enter `SparseCsrPrivateUse1`, so registering only `PrivateUse1` is not enough.
5. **Adding a custom op is an exception**: when there is truly no corresponding ATen schema, you must first complete the API design review, clarifying the
   custom namespace, schema, Meta/FakeTensor implementation, external entry points, and compatibility strategy. Custom operator names
   must not disguise themselves as `aten` operators.

### 2.2 Naming of each layer

The following uses the `spmm` operator as an example:

| Layer | Naming convention | Example |
| --- | --- | --- |
| public PyTorch API | Uses the official PyTorch name and semantics | `torch.sparse.addmm` |
| ATen schema | Uses the existing fully qualified name of PyTorch | `aten::_sparse_addmm` |
| Operator directory | Consistent with the underlying operator directory, lower snake case | `sparse/spmm/` |
| Python file | Lower snake case, expressing the adapted operator | `spmm.py` |
| OpBuilder subclass | Upper CamelCase + `OpBuilder` | `SpMMOpBuilder` |
| builder instance | Single underscore prefix, lower snake case | `_spmm_op_builder` |
| dispatcher function | Single underscore prefix, reflecting the key or layout | `_sparse_addmm_sparse_csr_privateuse1` |
| C++ kernel wrapper file | Lower snake case, unique within the category | `spmm.cpp` |
| pybind export name | Consistent with the attribute name through which Python calls the wrapper | `sparse_addmm` |
| API document | Corresponds to the public API or the adapted name | `spmm.md` |

The same parameter must use consistent semantics in the ATen schema, Python dispatcher, C++ kernel wrapper, underlying ACLSparse invocation, and documents.
The underlying ACLSparse interface names keep the original C API names and are not
renamed to cater to Python names.

### 2.3 Identifiers and types

- Python functions, variables, and parameters use lower snake case; classes use Upper CamelCase; module constants use fully capitalized snake case;
  internal symbols use a single underscore prefix.
- New Python functions should provide type annotations; external facades or custom APIs must provide complete docstrings.
- C++ functions and local variables follow the existing style in the repository; constants use named `const`/`constexpr`, and using
  incomprehensible bare magic numbers is forbidden.
- Required Tensors use `const at::Tensor &`; optional Tensors use
  `const c10::optional<at::Tensor> &`; integer attributes preferentially use `int64_t`, and the range must be
  checked before narrowing conversions.
- Enumerations such as dtype, layout, and index type must be explicitly converted and validated, and must not rely on different enumeration values happening to be identical.

## 3. Python registration layer

The Python file is responsible for declaring the C++ source code, registering the ATen dispatch, and loading the C++ wrapper when the NPU invocation occurs.

### 3.1 OpBuilder

Each operator should inherit from `OpBuilder`, pass the unique JIT module name and category in the constructor, and implement
`sources()`. The following uses the `spmm` operator as an example:

```python
class SpMMOpBuilder(OpBuilder):
    def __init__(self):
        super().__init__("spmm", category="sparse")

    def sources(self):
        return ["csrc/sparse/spmm/spmm.cpp"]
```

The paths in `sources()` are based on the root of the installed `cann_ops_sparse` package and must be consistent with the target
paths of `setup.py`. The JIT module name must be unique within the process and must not share the `_loaded_ops` cache key with other operators.

At module import, you can instantiate the builder and call `_ensure_initialized()` to complete backend initialization, but you must not
call `load()`. `load()` can appear only in the actual dispatcher execution path, to guarantee "compilation only at the
first call" and avoid depending on the compiler, the CANN environment, or generated build artifacts just by importing the package.

### 3.2 ATen dispatch registration

#### 3.2.1 Registration of ordinary single operators

Operators outside the matrix multiplication family continue to use `torch.library.impl` in their own Python modules,
registering NPU implementations for existing ATen schemas. The following uses the `aten::index_select` of in-repo Gather as an example:

```python
import torch
from torch.library import impl


@impl("aten::index_select", "PrivateUse1")
def _index_select_privateuse1(self: torch.Tensor, dim: int,
                             index: torch.Tensor) -> torch.Tensor:
    if self.dim() != 1:
        raise RuntimeError("aclsparseGather index_select requires a 1-D input")
    if dim not in (0, -1):
        raise IndexError(f"Dimension out of range for 1-D Gather input: {dim}")
    return _gather_op_builder.load().index_select(self, index)
```

`_gather_op_builder` is defined as in section 3.1, and the module top level only instantiates the builder.
The `PrivateUse1` here applies to the dense inputs of this implementation; if other operators accept COO/CSR inputs,
they should register `SparsePrivateUse1` / `SparseCsrPrivateUse1` according to their own schemas and input layouts,
and must not copy the dispatch key of Gather. Overloads (such as `index_select.out`) must be registered separately according to their complete signatures,
and unsupported overloads must not register placeholder implementations.

The `__init__.py` of the operator package explicitly imports the registration module, for example `from . import gather`; when the framework automatically discovers
and imports this package, it assembles the registration, and JIT executes only at the first actual invocation. Ordinary operators do not declare
`MATMUL_CAPABILITIES` and are not invoked through the unified matmul routing.

Existing ATen autograd rules continue to be used, but the NPU operators they depend on must be verified separately; registering a
forward kernel does not mean backward is supported. When backward dependencies truly need to be supplemented, register them according to the corresponding ATen schema,
and do not put the backward of ordinary operators into the matmul capability table.

#### 3.2.2 Unified registration of the matrix multiplication family

The ATen registration of the matrix multiplication family is managed uniquely by `ops/matmul/registration.py`. Operator packages only declare
`MATMUL_CAPABILITIES` and must not register `mm/addmm/_sparse_addmm/_sparse_sparse_matmul`
and their out overloads repeatedly.

For example, a later SpMM package can declare:

```python
from ...matmul.dispatch import MatmulCapability


def execute_spmm(request):
    extension = _spmm_op_builder.load()
    if request.out is not None:
        raise RuntimeError("SpMM provider has no out= implementation")
    if request.operation == "mm":
        return extension.spmm(request.mat1, request.mat2)
    return extension.sparse_addmm(request.self, request.mat1, request.mat2,
                                  request.beta, request.alpha)


MATMUL_CAPABILITIES = (
    MatmulCapability(owner="spmm", route="spmm", forward=execute_spmm),
)
```

Here `spmm` / `sparse_addmm` are example pybind signatures of providers to be connected and must be adjusted according to their real
C++ exports; this repository currently has no SpMM provider. `forward` receives `MatmulRequest`:
operation is `mm` or `addmm`, containing mat1/mat2, optional self/out, and alpha/beta, and keeps the original ATen `schema`.
SpMM receives normalized CSR×dense inputs; dense×sparse is reduced by the framework with a normal transpose,
COO is converted to CSR after coalesce, and CSC is converted to CSR. The provider must preserve the device, dtype, and numerical semantics;
the out implementation is responsible for writing back and returning the passed-in out object, and unsupported invocations should report explicit errors.
SpGEMM receives matching COO×COO (mm) or CSR×CSR; the self of CSR addmm must be CSR.

Capabilities can be limited through operations, dtypes, and device_types. Repeated route/operation registrations fail at
import; missing capabilities report explicit errors at invocation. Package import only assembles registrations and does not call JIT load.

#### 3.2.3 Reference for connecting the backward of matrix operators

The optional `backward` receives the original request and `grad_output`, and returns
`(grad_self, grad_mat1, grad_mat2)`; inputs without accumulation terms or that do not need gradients return `None`.
The common layer installs the `AutogradPrivateUse1` implementation for sparse requests with declared backward, saves the inputs, and
calls this backward function; other requests continue to be dispatched to the original autograd of ATen.

VJP is the **vector–Jacobian product**, which propagates the upstream gradient
`grad_output` through the derivative of the operator into the gradients of each input. Here it can be directly understood as a "backward function",
without explicitly constructing the Jacobian matrix.

Taking the `Y = beta * self + alpha * (A @ B)` of a future SpMM as an example, with the upstream gradient denoted `G`,
the backward formulas in dense form are:

```text
grad_A    = conj(alpha) * G @ Bᴴ
grad_B    = conj(alpha) * Aᴴ @ G
grad_self = conj(beta) * G, *then reduce to the original shape of self*
```

`ᴴ` denotes the conjugate transpose. These are the usual dense formulas; the formal implementation must follow the PyTorch backward rules corresponding to the original `request.schema`. In PyTorch 2.10, `aten::_sparse_addmm` uses unconjugated beta/alpha for self and mat1
respectively, and mat2 uses `conj(alpha)`; the three terms of ordinary `aten::addmm`
use conjugated scalars. `aten::mm` does not project input patterns, and `aten::_sparse_sparse_matmul`
handles the structure through the native `sparse_mask_like_grad` branch. Indices are not differentiated.
The following shows the connection method and mathematical reference implementation for finite values and a dense upstream, facilitating reuse by other matmul providers.
It demonstrates the semantics through densified computation; non-finite values and a sparse upstream must additionally be checked against the native sparse structure and propagation rules.
The formal SpMM implementation should replace this with its own sparse backward kernel to avoid the
memory and computation overhead of full dense matrices; the NPU dependencies used, such as `to_dense`, complex operations, and `sparse_mask`, need actual verification.

```python
import torch
from ...matmul.dispatch import MatmulCapability


def _as_dense(tensor):
    return tensor if tensor.layout == torch.strided else tensor.to_dense()


def _conjugate_scalar(value):
    return value.conjugate() if isinstance(value, complex) else value


def _input_gradient(dense_gradient, original):
    if original.layout == torch.strided:
        return dense_gradient.sum_to_size(original.shape)
    return dense_gradient.sparse_mask(original)


def backward_spmm(request, grad_output):
    # backward receives the original inputs, the original ATen schema, and the upstream gradient layout,
    # not the request already converted to CSR×dense by forward.
    a, b = request.mat1, request.mat2
    g = _as_dense(grad_output)
    alpha = _conjugate_scalar(request.alpha)
    beta = _conjugate_scalar(request.beta)
    alpha_a = request.alpha if request.schema == "aten::_sparse_addmm" else alpha
    beta_self = request.beta if request.schema == "aten::_sparse_addmm" else beta
    grad_a = grad_b = grad_self = None
    if a.requires_grad:
        dense_grad_a = alpha_a * torch.mm(g, _as_dense(b).mH)
        grad_a = (_input_gradient(dense_grad_a, a)
                  if request.schema == "aten::_sparse_addmm" else dense_grad_a)
    if b.requires_grad:
        grad_b = alpha * torch.mm(_as_dense(a).mH, g)
    if request.self is not None and request.self.requires_grad:
        grad_self = _input_gradient(beta_self * g, request.self)
    return grad_self, grad_a, grad_b

# execute_spmm and _spmm_op_builder are provided as in the previous section.
# Replace the MATMUL_CAPABILITIES of the forward example with this declaration, instead of appending the same route again.
MATMUL_CAPABILITIES = (
    MatmulCapability(owner="spmm", route="spmm", forward=execute_spmm,
                     backward=backward_spmm),
)
```

The backward implementation is responsible for conjugation, broadcast reduction, and the sparse gradient structure of the original inputs. If the formal implementation reuses the
layout conversion of forward, it must transform the upstream gradient and returned gradients back to the original input layouts by itself; the common layer does not automatically perform
the transpose or projection of backward. Do not directly return zero gradients for zero alpha/beta, otherwise the native NaN propagation is masked.

`backward_helpers` can declare the helper implementations required for constructor backward or gradient accumulation, for example
`(("sparse_mask", sparse_mask_impl),)`. The schema that a provider can currently declare is
`sparse_mask`; `add.out` and `add_.Tensor` required for CSR gradient accumulation are implemented and registered uniformly by the common matmul layer, and providers must not declare them repeatedly. Adding a helper requires synchronously extending the common layer and verifying the complete ATen semantics.
Declaring helpers does not replace the `backward` of the main operator.

The current common autograd wrapper supports only first-order backward, not second-order backward or `out=` autograd.
A new provider should cover inputs on both sides, accumulation terms, broadcasting, complex numbers, original sparse layouts, and gradient accumulation,
and can declare backward capability in the support list only after passing NPU verification.

The following must be satisfied at registration:

1. The fully qualified operator name, overload, parameter order, default values, and return structure are consistent with the ATen schema;
2. The dispatch keys are completed for the sparse layouts actually participating in dispatch, and tests cover them separately;
3. The dispatcher only forwards necessary parameters and does not copy the large blocks of validation and resource management logic in the C++ wrapper;
4. No NPU computation, device synchronization, or JIT compilation is triggered at the module top level;
5. If an existing ATen operator already provides a Meta implementation, do not register it repeatedly; if a new custom op is added, a Meta/FakeTensor implementation fully
   consistent with the real output shape, dtype, and layout must be provided.

### 3.3 Operator package import

`sparse/<op>/torch_extension/__init__.py` should explicitly import the module responsible for registration, so that the automatic
discovery in the wheel can collect capabilities or trigger the registration of non-matmul operators. Matmul operator packages only export their own capabilities and do not depend on each other. When the internal registration module is not a public API, `__all__` can remain empty; if a custom API truly needs to be exported, list it explicitly in `__all__`, and relying on the accidental behavior of wildcard imports is forbidden.

## 4. C++ backend (C++ kernel wrapper)

`csrc/<op_api>.cpp` is responsible for safely converting PyTorch Tensors into ACLSparse descriptors and dispatching the computation.
New source files must contain the repository license header and follow the following order.

### 4.1 Parameter validation

Use `TORCH_CHECK` to complete validation before accessing data pointers or requesting large memory blocks, covering at least:

- All Tensors are defined and on a supported NPU device; Tensors that need to be on the same device must be consistent;
- The sparse layout, dense layout, dimensions, shape, and stride/continuity satisfy the underlying interface constraints;
- The combination of value dtype, compute type, and output dtype truly has a corresponding kernel;
- The CSR/COO index dtype, index base, row/column ranges, and `nnz` satisfy the interface constraints;
- The scalar types and value ranges are correct and do not overflow before narrowing to `int32_t`/`uint32_t`;
- The computation of the output shape passes overflow checks; invalid inputs must not cause out-of-bounds access or excessive allocation.

Error messages should include the parameter name, expected value, and actual value. Predictable unsupported combinations should stably return a recognizable error,
and must not silently select a kernel of another dtype/layout.

### 4.2 Device, stream, and outputs

1. Before requesting outputs and the workspace, set `c10::OptionalDeviceGuard` according to the main input, and use
   the `{}` scope to wrap the DeviceGuard together with the requests of all output Tensors. The DeviceGuard must take effect before
   output requests such as `at::empty`; otherwise, when invoked on a non-default NPU, the outputs may be created on the current default
   device, causing the input and output devices to be inconsistent.
2. Obtain the current NPU stream of PyTorch instead of the default stream; bind the ACLSparse handle to that
   stream to keep the correct order with the existing operators of the caller.
3. The shape, dtype, layout, and device of the output Tensors must be consistent with the ATen semantics and Meta derivation;
   deriving outputs through implicit host round-trips is forbidden.
4. The normal execution path must stay asynchronous and must not actively perform device synchronize at the end of each invocation.

The recommended code is as follows:

```cpp
at::Tensor output;
{
    const c10::OptionalDeviceGuard device_guard(c10::Device(input.device()));
    output = at::empty(output_sizes, input.options());
    // The other output Tensors must also be requested within this scope.
}
```

### 4.3 ACLSparse resource lifecycle

- The return value of every ACLSparse API must be validated through the common layer `ACLSPARSE_CHECK(...)` and converted into a
  `TORCH_CHECK` exception containing the interface name and status code; status codes must not be ignored.
- Sparse/dense descriptors and other invocation-level native resources must be released
  exactly once on all success and exception paths. Prefer local RAII wrappers to avoid leaks or double releases caused by manual cleanup in multiple places.
- The common layer caches ACLSparse handles by `device + stream` and serializes invocations for the same handle; operator
  wrappers reuse the handles of the common layer. Taking `spmm` as an example, `OpBuilder` registers at first loading the
  `release_cached_handles` exit callback. The callback releases the handles by their owning
  device through `AclSparseHandleCache::Clear`, and `torch_npu` then cleans up the stream and device.
- The workspace size must be queried by the corresponding API and requested through the common layer `AclSparseWorkspace`; this class
  records the workspace to the stream bound at handle initialization, and its storage must not be reused or destroyed before the asynchronous task completes.
- Temporary Tensors and input/output storages must be recorded to the current stream through the mechanism provided by torch_npu. Prefer
  `AclSparseContext::RecordTensors(...)`; what is recorded must be the stream bound at handle initialization,
  and it must not depend on the accidental survival of Python local variables after they leave scope.
- Caching descriptors with invocation-level state, raw data pointers, or streams is forbidden; except for the handle cache of the common layer,
  if read-only global objects are cached, their thread safety and multi-device behavior must be explained.

The boundary between the common layer and the operator layer is as follows:

| Common layer `common/aclsparse_common.h` | Operator C++ kernel wrapper |
| --- | --- |
| DeviceGuard, current stream, ACLSparse handles cached by device + stream | Input validation and ATen output semantics |
| `ACLSPARSE_CHECK(...)` status checks | Construction and release of sparse/dense descriptors |
| `AclSparseWorkspace` request and stream record | Operator-specific invocation sequences such as `GetBufferSize → Preprocess → Compute` |
| storage lifecycle management of `RecordTensors(...)` | Algorithm selection, tiling, and operator-specific parameters |

Taking the `spmm` operator as an example, the wrapper should only declare descriptors and invoke the SpMM sequence; the operator side must not repeatedly
create handles, set streams, manually request workspaces, or reimplement status checks.

### 4.4 Wrapper export

Use `PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)` to export the functions actually invoked by the Python dispatcher; the export names must be fully consistent with `builder.load().<name>`. The C++ function signatures, parameter order, and return values
must align with the Python dispatcher; when modifying any layer, modify synchronously and supplement tests.

## 5. `torch_npu.sparse` facade

The main entry of standard ATen adaptations is still the PyTorch public API. `torch_npu.sparse` only provides an equivalent
Python facade and should not bypass the ATen dispatcher to directly call the C++ wrapper.

All facade installations and exports must be performed uniformly by `torch_npu_sparse.py`:

1. Checks both the `torch_npu.sparse` attribute and `sys.modules["torch_npu.sparse"]`;
2. Creates the module only when neither is occupied; if occupied by a third party, it must report an explicit error, and overwriting is strictly forbidden;
3. Only this package is allowed to identify and reuse the same module it created through the owner marker;
4. Operator registration modules declare the `{*name*: public PyTorch API}`
   mapping through `TORCH_NPU_SPARSE_FACADE_APIS`; for the matrix multiplication family, the common `ops/matmul/registration.py` declares this mapping uniformly, and operator packages only declare capabilities.
   `cann_ops_sparse.ops` collects automatically, and `namespace.__all__` is generated automatically at installation;
5. New facade functions must guarantee that their signatures and semantics are consistent with the corresponding public PyTorch APIs;
6. The operator's own `__init__.py` and registration modules must not directly modify `torch_npu` attributes or `sys.modules`.

## 6. Packaging and import conventions

- The build logic must stay deterministic: directories and operators are collected in a stable order, and depending on the file system traversal order is forbidden.
- Automatic discovery imports only operator directories containing `__init__.py`; new operators must verify the installed paths and import
  behavior, and must not be tested only in the source tree.
- The wheel must contain all C++ source code declared by the dispatcher and the header files required for compilation. Missing source code should
  produce a clear error containing the operator name and missing path at the first invocation.
- The common builder, automatic discovery, and facade logic are placed in the repository root `torch_extension`; operator-specific logic stays in
  `sparse/<op>/torch_extension`, and continuously stacking single-operator judgments into the common module is forbidden.
- The error messages of the common builder must not hardcode a specific ATen operator name; diagnostics should be generated using the name of the current builder.
- The minimal wheel of a new operator must not depend on the imports, side-effect registrations, or C++ wrapper source code of other operator packages; taking the
  `spmm` operator as an example, the `--ops=<op>` builds of other operators should not collect its files.

## 7. Documentation conventions

Every external ATen adaptation or custom API must provide a Chinese document at
`torch_extension/cann_ops_sparse/docs/zh/<op_api>.md`. Taking the `spmm` operator as an example,
the section order is as follows; other operators are written independently following the same section structure:

1. **Product support**: lists the supported Ascend products and architectures in a table;
2. **Function description**: states the public PyTorch API, ATen schema, underlying ACLSparse interface, and
   `torch_npu.sparse` facade, and describes the computation semantics, formulas, and symbol definitions;
3. **Function prototype**: gives the complete Python signature, including default values and keyword arguments;
4. **Parameter description**: explains item by item the semantics, shape, dtype, layout, device, continuity, value range, default
   values, and consistency constraints among parameters;
5. **Outputs**: explains the number of outputs, shape, dtype, layout, device, and alias/in-place behavior;
6. **Constraints**: lists the unsupported dtype/layout/transpose/index types, empty Tensors and boundary
   shape behaviors, and the corresponding exception types;
7. **Invocation example**: provides runnable NPU examples covering the standard PyTorch API; if a facade exists, gives the
   equivalent invocation method as well;

If an API has special stream, synchronization, or lifecycle requirements, they must be explicitly stated in "Constraints".

The documents, Python docstrings, ATen schemas, and implementations must stay consistent. When the API support list changes, update
`docs/zh/api_list.md` synchronously.

## 8. Testing conventions

Tests are placed in the existing `test/<op>/` of the corresponding operator or in the unified repository test system, and a test tree detached from operators must not be created in
`torch_extension/tests/`. Taking the `spmm` operator as an example, the coverage includes at least:

- **Registration tests**: after importing the package, each required dispatch key is registered, and importing does not trigger JIT compilation;
- **Function and accuracy**: typical shapes, all supported dtype/layout/index types, and default and non-default
  parameters are consistent with the CPU/reference results;
- **Boundary scenarios**: empty Tensors, zero `nnz`, minimum/maximum valid shapes, non-contiguous Tensors, and transpose scenarios
  behave as documented;
- **Invalid inputs**: device/dtype/layout/shape/index type mismatches and integer overflows fail stably before accessing the device, with locatable error messages;
- **Device and asynchrony**: non-default NPUs, non-default streams, multiple consecutive invocations, and necessary concurrent invocations have no
  wrong device, premature release, or implicit synchronization;
- **Packaging tests**: install and import from the built wheel, confirm that the Python/C++ source code is collected completely, and that the first NPU
  invocation can be JIT compiled and loaded;
- **Namespace tests**: the first installation of `torch_npu.sparse`, idempotent imports, and third-party occupation conflict behaviors are correct.

If the current environment cannot run NPU tests, the commit message must list the items not run, the reasons, and the alternative verification; "not run" must not be equated with "passed".

## 9. General coding constraints

- All new `.py`, `.cpp`, and `.h` files must contain the Huawei copyright and CANN Open Software
  License Agreement Version 2.0 license header, with the year being the year of creation.
- External APIs must provide docstrings; in C++, add concise comments for resource ownership, stream lifecycles, and non-obvious boundary
  checks; the comments explain "why", avoiding restating the code line by line.
- Preferentially reuse the common builder, status checks, and resource management capabilities, and do not copy similar implementations in each operator.
- Swallowing exceptions, ignoring return codes, using bare `new/delete` to manage invocation-level resources, or masking
  lifecycle problems through active synchronization is forbidden.
- Python code follows PEP 8, and C++ code follows the existing repository format; commits must not carry unrelated formatting.

## 10. Pre-commit self-check list

- [ ] The public PyTorch API, complete ATen schema, and all necessary dispatch keys have been confirmed.
- [ ] Existing ATen schemas are not defined repeatedly, and the Python dispatcher signature is fully consistent with the schema.
- [ ] The files are in `sparse/<op>/torch_extension/`, the naming follows the conventions, and the C++ file names have no conflicts.
- [ ] The `sources()` paths are consistent with the paths in the wheel, and importing the package does not trigger JIT compilation.
- [ ] The wheel contains all Python, C++, and header files, and passes the post-installation import/JIT verification.
- [ ] The C++ wrapper completes device, dtype, layout, shape, index, and narrowing range validation.
- [ ] The DeviceGuard and all output requests are wrapped in the `{}` scope, and the DeviceGuard takes effect before the requests.
- [ ] The handle is bound to the current stream, and the execution path has no active synchronization.
- [ ] The lifecycles of handles, descriptors, workspaces, and Tensor storages are correct on all paths.
- [ ] The pybind export names are consistent with the `builder.load()` invocation names.
- [ ] The `torch_npu.sparse` facade does not overwrite third-party namespaces, and `__all__` is maintained synchronously.
- [ ] Function, accuracy, invalid input, boundary, dispatch, non-default device/stream, and wheel tests are covered.
- [ ] The API documents, docstrings, support list, and implementation stay consistent.
- [ ] The hardware or environment related tests not run have been clearly recorded in the commit message.

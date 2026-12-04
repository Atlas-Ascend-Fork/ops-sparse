# Specialized Test for the Null Semantics of the Descriptor Destroy Series

## Test content

It covers the null semantics contract of the four descriptor destroy interfaces `aclsparseDestroySpMat` / `aclsparseDestroySpVec` / `aclsparseDestroyDnVec` /
`aclsparseDestroyDnMat` (issue #377):

- **DN-E01**: `Destroy*(nullptr)` always returns `ACL_SPARSE_STATUS_SUCCESS` (null tolerance,
  aligned with the existing contract asserted by cuSPARSE `cusparseDestroy*`, the in-repo `aclsparseSpGEMMDestroyDescr`, and
  DS-E01 of `test/destroy_spmat`).
- **DN-E02**: After normal creation, `Destroy*` returns SUCCESS—confirming that the null branch adjustment does not affect the non-null path.
- **DN-E03**: When a SpMat handle is disguised as SpVec/DnVec/DnMat, each Destroy returns
  `ACL_SPARSE_STATUS_INVALID_VALUE` and does not `delete`; the original object is then released normally through `DestroySpMat`
  (no leak on the error path).

## Test nature

Pure Host-side descriptor operations (NO_SRC_DIR layout, with no arch subdirectory), which do not start an NPU kernel;
the buffers are placeholders only (the descriptors only borrow pointers and do not dereference the content). It depends only on common library symbols.

## Compilation and run

```bash
bash build.sh --soc=ascend950 --ops=destroy_descr_null
cd build/test/destroy_descr_null && ./destroy_descr_null_test
```

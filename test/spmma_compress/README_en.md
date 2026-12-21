# SpMMACompress Test

The tests cover the compressed size query, structured sparse compression, parameter validation, and asynchronous execution. For the interface specifications and output format, see [the operator description](../../sparseLt/spmma_compress/README_en.md).

## Function tests

The CSV driven tests cover four data types, row/column directions, the A/B sparse sides, op/order combinations, ld padding, batches and broadcasting, as well as full width, tails, and multiple chunks. Special values cover negative zero, NaN payload bits, Inf, subnormal numbers, and INT8 extreme values.

The independent CPU reference implementation compares values and metadata byte by byte and checks the input, padding area, and output protected area. For inputs whose number of non-zero elements in a group exceeds the limit (overfull), only the unchanged input and the output boundaries are checked; a deterministic compressed numerical result or a synchronous error is not required.

Load the CANN environment according to the repository [environment deployment description](../../docs/en/install/quick_install.md), and make sure CMake can find GTest. Run the following commands in the repository root directory; the full function tests require a device of the Ascend 950PR&950DT products:

```bash
bash build.sh --ops=spmma_compress --soc=ascend950 --run
```

The script runs in the directory of the test program and reads `spmma_compress_test.csv` in the same directory. To run only the CPU reference and empty-handle checks, build without `--run` and then select the host tests. Building still requires the Ascend950 CANN toolchain and sparseLt; the filtered tests do not initialize a device:

```bash
bash build.sh --ops=spmma_compress --soc=ascend950
(
    cd build/test/spmma_compress
    ./spmma_compress_test --gtest_filter='CompressOracleTest.*:CompressHostNullTest.*'
)
```

## Performance test

[spmma_compress_perf.cpp](arch35/spmma_compress_perf.cpp) is registered as an independent target by the [CMakeLists.txt](CMakeLists.txt) of this directory and requires explicit building. After completing the preceding configuration and build, run:

```bash
cmake --build build --target spmma_compress_perf -j
mkdir -p build/spmma-compress-results
./build/test/spmma_compress/spmma_compress_perf build/spmma-compress-results/compress
```

The parameter is the output path prefix, and the parent directory must already exist. The program generates `compress-samples.csv` and `compress-summary.csv`. Both the function and performance targets depend on GTest being available; at run time, the sparseLt library of this project and the CANN dependencies must be loadable.

The performance tests cover four types, row/column directions, large and small matrices, and full/tail widths, with 32 scenarios in total; the inputs are in mixed mode, single batch, and contiguous storage. Each scenario runs 5 warm-up iterations and 30 samples, and checks the complete output, input, padding area, and protected area after both the warm-up and the sampling. It returns a non-zero exit code when execution, verification, or result file writing fails.

The time unit is microseconds, and each raw sample corresponds to one Compress invocation. The event time is the interval between two device events and may include the Host submission gap; the Host time includes only the interface invocation and does not include stream synchronization. Plan creation, memory allocation, and reference result computation are not counted in the sampling.

The summary file records the median, P95, minimum, maximum, and overall coefficient of variation (CV) of the event, as well as the median and P95 of the Host. The median is the mean of the two middle values, and P95 uses the nearest-rank method. The program does not compare the performance of other implementations.

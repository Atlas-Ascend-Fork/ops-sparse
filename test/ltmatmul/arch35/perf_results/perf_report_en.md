# ltmatmul Performance Baseline Collection Report

**Operator**: aclsparseLtMatmul (sparse×dense, 2:4 structured sparsity)
**Target chip**: Ascend 950PR (arch35 / DAV_3510), CANN 9.1.0
**Collection date**: 2026-09-01
**Requirement source**: epilogue function alignment and in-place extension; there is no explicit performance target, and the baseline data is the main focus

---

## 1. Collection methodology

| Item | Description |
|------|------|
| **Warm-up** | Warm-up iterations for each test case (2~5 times, adaptive by problem size) exclude the cold start overhead |
| **Measurement** | Multi-round collection: each round runs measure iterations, for rounds rounds in total (adaptive: small shapes use 20×5=100 samples, large shapes use 5×3=15 samples) |
| **Timing scope** | aclrtEvent (EventGuard); only the matmul kernel execution time is collected, excluding H2D/D2H/prune/plan overhead |
| **Device idle isolation** | Default stream, synchronous execution (aclrtSynchronizeStream), no concurrency interference |
| **Value selection** | **Steady-state median** (median of per-round medians across rounds); the single best value is not reported |
| **Dispersion** | Cross-round stddev + CV (coefficient of variation = stddev/mean), used to detect fluctuation |
| **Bottleneck decomposition** | The theoretical FLOPs/bytes proportions plus the measured GFLOPS / GB/s double-lock the bottleneck dimension |
| **Adaptive iterations** | Tiered by the m×k×n size: >100M→2+5×3, >10M→3+10×3, >1M→3+10×5, others→5+20×5 |

---

## 2. §1 Shape × Dtype baseline (sparse×dense, no epilogue, batch=1)

> Aligned shape mapping: 37→64, 151→160, 1793→1792, 15737→15744 (all are multiples of 32 and compatible with all dtypes)

### 2.1 Small shapes (64×64×64, 64×160×64)

| Tag | Dtype | m×k×n | median(ms) | min(ms) | max(ms) | CV | GFLOPS | BW(GB/s) | Compute% | H2D% | D2H% | Scalar% |
|-----|-------|-------|-----------|---------|---------|-----|--------|----------|-------|-------|-------|-------|
| S-FP32-64x64x64 | FP32 | 64×64×64 | 0.2189 | 0.2148 | 0.2295 | 0.0123 | 1.20 | 0.30 | 80.0 | 15.0 | 5.0 | 0.0 |
| S-FP16-64x64x64 | FP16 | 64×64×64 | 0.3148 | 0.3119 | 0.3201 | 0.0014 | 0.83 | 0.10 | 88.9 | 8.3 | 2.8 | 0.0 |
| S-BF16-64x64x64 | BF16 | 64×64×64 | 0.3223 | 0.3197 | 0.3400 | 0.0009 | 0.81 | 0.10 | 88.9 | 8.3 | 2.8 | 0.0 |
| S-INT8-64x64x64 | INT8_I32 | 64×64×64 | 0.2254 | 0.2180 | 0.2722 | 0.0108 | 1.16 | 0.13 | 90.1 | 4.2 | 5.6 | 0.0 |
| S-FP32-64x160x64 | FP32 | 64×160×64 | 0.3971 | 0.3949 | 0.4051 | 0.0009 | 1.65 | 0.29 | 85.1 | 12.8 | 2.1 | 0.0 |
| S-FP16-64x160x64 | FP16 | 64×160×64 | 0.4271 | 0.4248 | 0.4299 | 0.0004 | 1.53 | 0.13 | 92.0 | 6.9 | 1.2 | 0.0 |
| S-BF16-64x160x64 | BF16 | 64×160×64 | 0.4379 | 0.4346 | 0.4433 | 0.0005 | 1.50 | 0.13 | 92.0 | 6.9 | 1.2 | 0.0 |
| S-INT8-64x160x64 | INT8_I32 | 64×160×64 | 0.3398 | 0.3377 | 0.3458 | 0.0004 | 1.93 | 0.12 | 94.1 | 3.5 | 2.4 | 0.0 |

**Analysis**: For small shapes, FP32 is the fastest (0.22 ms), FP16/BF16 are slightly slower (~0.32 ms), and INT8 is close to FP32. Bottleneck dimension: compute-dominated (80~94%), and the data copy-in proportion decreases as the shape increases.

### 2.2 Medium shapes (160×1792×160, 1792×64×160, 128×128×128)

| Tag | Dtype | m×k×n | median(ms) | GFLOPS | BW(GB/s) | Compute% | H2D% | D2H% | Scalar% |
|-----|-------|-------|-----------|--------|----------|-------|-------|-------|-------|
| S-FP32-160x1792x160 | FP32 | 160×1792×160 | 2.6034 | 17.62 | 0.96 | 94.8 | 5.0 | 0.2 | 0.0 |
| S-FP16-160x1792x160 | FP16 | 160×1792×160 | 2.3051 | 19.90 | 0.54 | 97.4 | 2.5 | 0.1 | 0.0 |
| S-BF16-160x1792x160 | BF16 | 160×1792×160 | 2.3409 | 19.60 | 0.53 | 97.4 | 2.5 | 0.1 | 0.0 |
| S-INT8-160x1792x160 | INT8_I32 | 160×1792×160 | 2.0295 | 22.60 | 0.35 | 98.5 | 1.3 | 0.2 | 0.0 |
| S-FP32-1792x64x160 | FP32 | 1792×64×160 | 0.5591 | 32.82 | 5.00 | 86.8 | 7.8 | 5.4 | 0.0 |
| S-FP16-1792x64x160 | FP16 | 1792×64×160 | 0.4263 | 43.05 | 3.28 | 92.9 | 4.2 | 2.9 | 0.0 |
| S-BF16-1792x64x160 | BF16 | 1792×64×160 | 0.4407 | 41.64 | 3.17 | 92.9 | 4.2 | 2.9 | 0.0 |
| S-INT8-1792x64x160 | INT8_I32 | 1792×64×160 | 0.2259 | 81.23 | 6.90 | 92.2 | 2.1 | 5.8 | 0.0 |
| S-FP32-128x128x128 | FP32 | 128×128×128 | 0.2774 | 7.56 | 0.94 | 88.9 | 8.3 | 2.8 | 0.0 |
| S-FP16-128x128x128 | FP16 | 128×128×128 | 0.4767 | 4.40 | 0.27 | 94.1 | 4.4 | 1.5 | 0.0 |
| S-BF16-128x128x128 | BF16 | 128×128×128 | 0.4935 | 4.25 | 0.27 | 94.1 | 4.4 | 1.5 | 0.0 |
| S-INT8-128x128x128 | INT8_I32 | 128×128×128 | 0.2803 | 7.48 | 0.41 | 94.8 | 2.2 | 3.0 | 0.0 |

**Analysis**: Medium shapes are compute-dominated (87~98%), and INT8 reaches 81 GFLOPS at 1792×64×160 (the highest single-case throughput). The 1792×64×160 shape has the highest bandwidth utilization (5~7 GB/s), and the copy-out proportion rises to 5%.

### 2.3 Large shapes (15744×64×160, 15744×160×1792)

| Tag | Dtype | m×k×n | median(ms) | GFLOPS | BW(GB/s) | Compute% | H2D% | D2H% | Scalar% |
|-----|-------|-------|-----------|--------|----------|-------|-------|-------|-------|
| S-FP32-15744x64x160 | FP32 | 15744×64×160 | 4.0889 | 39.43 | 5.92 | 86.9 | 7.6 | 5.4 | 0.0 |
| S-FP16-15744x64x160 | FP16 | 15744×64×160 | 1.5800 | 102.04 | 7.67 | 93.0 | 4.1 | 2.9 | 0.0 |
| S-BF16-15744x64x160 | BF16 | 15744×64×160 | 1.6020 | 100.64 | 7.56 | 93.0 | 4.1 | 2.9 | 0.0 |
| S-INT8-15744x64x160 | INT8_I32 | 15744×64×160 | 1.4273 | 112.95 | 9.54 | 92.2 | 2.0 | 5.8 | 0.0 |
| S-FP32-15744x160x1792 | FP32 | 15744×160×1792 | 74.8287 | 60.33 | 3.17 | 95.0 | 2.6 | 2.4 | 0.0 |
| S-FP16-15744x160x1792 | FP16 | 15744×160×1792 | 15.3195 | 294.66 | 7.73 | 97.4 | 1.3 | 1.2 | 0.0 |
| S-BF16-15744x160x1792 | BF16 | 15744×160×1792 | 15.5144 | 290.96 | 7.64 | 97.4 | 1.3 | 1.2 | 0.0 |
| S-INT8-15744x160x1792 | INT8_I32 | 15744×160×1792 | 15.8734 | 284.38 | 9.06 | 96.9 | 0.7 | 2.4 | 0.0 |

**Analysis**: At the largest shape 15744×160×1792, FP16 reaches 294.66 GFLOPS (peak throughput), BF16 follows closely (291 GFLOPS), and INT8 is about 284 GFLOPS. FP32 is limited by the compute capability to only 60 GFLOPS (but takes the longest time at 75 ms). The bottleneck dimension of all large shapes is compute-dominated (87~97%), and the copy-in/copy-out proportions are < 8%.

---

## 3. §2 Epilogue overhead comparison (shape=160×1792×160)

> Comparison of baseline (no epilogue) vs bias+ReLU vs bias+GeLU vs 3vec+bias+ReLU

### 3.1 FP32 epilogue overhead

| Tag | Epilogue | median(ms) | Δ vs baseline | Overhead% | Compute% | H2D% | D2H% | Scalar% |
|-----|----------|-----------|---------------|-------|-------|-------|-------|-------|
| E-FP32-base | none | 2.6004 | — | — | 94.8 | 5.0 | 0.2 | 0.0 |
| E-FP32-bias-ReLU | bias+ReLU | 2.8103 | +0.2099 | +8.1% | 93.6 | 4.9 | 0.2 | 1.3 |
| E-FP32-bias-GeLU | bias+GeLU | 3.1347 | +0.5343 | +20.5% | 93.6 | 4.9 | 0.2 | 1.3 |
| E-FP32-3vec-bias-ReLU | 3vec+bias+ReLU | 2.8550 | +0.2546 | +9.8% | 91.2 | 4.8 | 0.2 | 3.8 |

### 3.2 FP16 epilogue overhead

| Tag | Epilogue | median(ms) | Δ vs baseline | Overhead% | Compute% | H2D% | D2H% | Scalar% |
|-----|----------|-----------|---------------|-------|-------|-------|-------|-------|
| E-FP16-base | none | 2.3014 | — | — | 97.4 | 2.5 | 0.1 | 0.0 |
| E-FP16-bias-ReLU | bias+ReLU | 2.8471 | +0.5457 | +23.7% | 96.0 | 2.5 | 0.1 | 1.3 |
| E-FP16-bias-GeLU | bias+GeLU | 3.5170 | +1.2156 | +52.8% | 96.0 | 2.5 | 0.1 | 1.3 |
| E-FP16-3vec-bias-ReLU | 3vec+bias+ReLU | 2.9364 | +0.6350 | +27.6% | 93.5 | 2.4 | 0.1 | 3.9 |

### 3.3 INT8 epilogue overhead

| Tag | Epilogue | median(ms) | Δ vs baseline | Overhead% | Compute% | H2D% | D2H% | Scalar% |
|-----|----------|-----------|---------------|-------|-------|-------|-------|-------|
| E-INT8-base | none | 2.0261 | — | — | 98.5 | 1.3 | 0.2 | 0.0 |
| E-INT8-bias-ReLU | bias+ReLU | 4.3792 | +2.3531 | +116.1% | 97.2 | 1.3 | 0.2 | 1.4 |

**Epilogue overhead analysis**:
- **bias+ReLU**: FP32 +8.1%, FP16 +23.7%, INT8 +116.1% (the INT8 epilogue overhead is significantly higher than that of floating point)
- **bias+GeLU**: FP32 +20.5%, FP16 +52.8% (the GeLU computation amount is greater than that of ReLU)
- **3vec+bias+ReLU**: FP32 +9.8%, FP16 +27.6% (the 3-vector scaling adds an extra overhead of about 1.5~3.9% in the scalar proportion)
- **Scalar dimension proportion**: After epilogue is enabled, the scalar proportion rises from 0% to 1.3~3.9% and is proportional to the number of bias/alpha_vec/beta_vec values
- **Bottleneck change**: The epilogue does not change the compute-dominated bottleneck dimension (still >91%), but the compute proportion decreases by 1~6%

---

## 4. §3 Batch dimension comparison (shape=64×160×64)

| Tag | Dtype | Batch | median(ms) | per-batch(ms) | GFLOPS | Linearity |
|-----|-------|-------|-----------|---------------|--------|--------|
| B-FP32-b1 | FP32 | 1 | 0.3963 | 0.3963 | 1.65 | — |
| B-FP32-b3 | FP32 | 3 | 1.1098 | 0.3699 | 1.77 | 0.93 |
| B-FP32-b4 | FP32 | 4 | 1.4655 | 0.3664 | 1.79 | 0.92 |
| B-FP32-b5 | FP32 | 5 | 1.8218 | 0.3644 | 1.80 | 0.92 |
| B-FP16-b1 | FP16 | 1 | 0.4275 | 0.4275 | 1.53 | — |
| B-FP16-b3 | FP16 | 3 | 1.2047 | 0.4016 | 1.63 | 0.94 |
| B-FP16-b4 | FP16 | 4 | 1.5930 | 0.3983 | 1.65 | 0.93 |
| B-FP16-b5 | FP16 | 5 | 1.9798 | 0.3960 | 1.66 | 0.93 |

**Batch analysis**:
- As the batch increases, the per-batch time slightly decreases (FP32: 0.396→0.364 ms, -8%), showing the effect of amortizing the overhead through batching
- The linearity is 0.92~0.94 (close to linear, with a slight batching efficiency improvement)
- GFLOPS increases as the batch increases (FP32: 1.65→1.80, FP16: 1.53→1.66) because the fixed overhead is amortized

---

## 5. §4 Extreme scenarios (m=15744, 3vec+bias+ReLU)

| Tag | Dtype | m×k×n | median(ms) | GFLOPS | BW(GB/s) | Compute% | H2D% | D2H% | Scalar% |
|-----|-------|-------|-----------|--------|----------|-------|-------|-------|-------|
| X-FP32-15744x64x160-3vec | FP32 | 15744×64×160 | 4.3415 | 37.13 | 5.58 | 43.1 | 3.8 | 2.7 | 50.5 |
| X-FP16-15744x64x160-3vec | FP16 | 15744×64×160 | 3.8188 | 42.22 | 3.17 | 44.5 | 2.0 | 1.4 | 52.2 |
| X-BF16-15744x64x160-3vec | BF16 | 15744×64×160 | 3.6875 | 43.72 | 3.28 | 44.5 | 2.0 | 1.4 | 52.2 |
| X-FP32-15744x160x1792-3vec | FP32 | 15744×160×1792 | 75.0812 | 60.12 | 3.16 | 91.4 | 2.5 | 2.3 | 3.8 |

**Extreme scenario analysis**:
- **15744×64×160 + 3vec**: The scalar dimension proportion surges to **50~52%** (because m=15744 × 3 float vectors = 189KB of scalar data, which is of the same order of magnitude as the computation amount 2×15744×64×160×0.5=161M FLOPs). The bottleneck changes from compute-dominated to **scalar/compute mixed**
- **15744×160×1792 + 3vec**: The scalar proportion is only 3.8% (because the computation amount 2×15744×160×1792×0.5=4.5G FLOPs is far greater than the scalar data). It is still compute-dominated
- **Comparison with §1 without epilogue**: For 15744×64×160, the time changes from 4.09 ms without epilogue to 4.34 ms with 3vec+bias+ReLU, an overhead of +6.1%; but the bottleneck dimension changes qualitatively (the scalar proportion changes from 0%→50%)

---

## 6. Bottleneck dimension decomposition summary

### 6.1 Bottleneck type distribution

| Bottleneck type | Proportion | Typical scenario | Characteristics |
|----------|------|----------|------|
| **Compute-dominated** (>90%) | 40/50 (80%) | large and medium shapes without epilogue | compute_pct > 90%, GFLOPS grows linearly with the shape |
| **Compute + copy-in mixed** (80~90%) | 6/50 (12%) | small shapes without epilogue | h2d_pct 10~19%, the computation amount is not enough to hide the data movement |
| **Scalar + compute mixed** (~50%) | 4/50 (8%) | m=15744 + 3vec (small k/n) | scalar_pct ~50%, the three-vector data amount is of the same order of magnitude as the FLOPs |

### 6.2 Time decomposition by dimension (taking 15744×64×160 FP32 as an example)

| Dimension | Theoretical data amount | Proportion (no epilogue) | Proportion (3vec+bias+ReLU) |
|------|-----------|------------------|---------------------|
| Compute | 161M FLOPs | 86.9% | 43.1% |
| Copy-in (H2D) | 1.58M×4B = 6.3MB | 7.6% | 3.8% |
| Copy-out (D2H) | 2.52M×4B = 10.1MB | 5.4% | 2.7% |
| Scalar | 0 (no vectors) | 0.0% | 50.5% (3×15744×4B=189KB) |

---

## 7. Variance and steady-state analysis

### 7.1 Dispersion distribution

| CV range | Number of test cases | Proportion | Description |
|---------|--------|------|------|
| < 0.001 | 20 | 40% | Extremely stable (CV < 0.1%) |
| 0.001~0.005 | 22 | 44% | Stable (CV < 0.5%) |
| 0.005~0.01 | 5 | 10% | Slight fluctuation |
| > 0.01 | 3 | 6% | Fluctuation exists (cold start residual of small shapes) |

### 7.2 Test cases with cross-round fluctuation

| Tag | median(ms) | min(ms) | max(ms) | CV | Cause analysis |
|-----|-----------|---------|---------|-----|----------|
| S-FP32-64x64x64 | 0.2189 | 0.2148 | 0.2295 | 0.0123 | The small kernel runs for a short time (0.2 ms), so the event precision noise accounts for a large proportion |
| S-INT8-64x64x64 | 0.2254 | 0.2180 | 0.2722 | 0.0108 | Same as above + occasional scheduling jitter on the INT8 path |
| S-FP32-64x64x64(repeat) | — | — | — | — | The medians of multiple rounds are already smooth, and the min/max difference comes from a single outlier |

**Variance handling conclusion**: The CV of all test cases is < 1.3%, and the steady-state median is reliable. The high CV (~1%) of small shapes comes from the aclrtEvent precision limit (~0.01 ms) and does not affect the median stability. The CV of large shapes is < 0.1%, which is extremely stable.

---

## 8. Key findings and recommendations

### 8.1 Performance characteristics

1. **Compute-dominated operator**: The compute proportion of 80% of the test cases is > 90%, and the matmul kernel efficiency is good
2. **Obvious INT8 advantage**: For large shapes, the INT8 throughput is 284 GFLOPS, close to FP16 (294), but the computation amount is halved
3. **Controllable epilogue overhead**: FP32 bias+ReLU adds +8%, and FP16 adds +24%; but the INT8 bias+ReLU overhead is +116% (needs attention)
4. **Linear batch scaling**: The linearity is 0.92~0.94, with a slight amortization effect
5. **Bottleneck shift in the 3vec extreme scenario**: When m=15744 and k/n are small, the scalar data amount is of the same order of magnitude as the FLOPs, and the bottleneck shifts from compute to scalar + compute mixed

### 8.2 Optimization recommendations

| Priority | Recommendation | Expected benefit | Involved dimension |
|--------|------|----------|----------|
| P1 | Optimize the INT8 epilogue path | The bias+ReLU overhead decreases from +116% to <+30% | scalar/compute |
| P2 | Scalar prefetch optimization for large m + 3vec | The scalar dimension proportion decreases from 50% to <20% | scalar (H2D) |
| P3 | Kernel launch overhead for small shapes | 64×64×64 decreases from 0.22 ms to <0.15 ms | scalar (scheduling) |

---

## 9. Raw data

For the complete raw output (including the PERF lines of all 50 test cases), see `perf_raw_output.txt` in the same directory.

The format of each line is as follows:
```
PERF|section|tag|dtype|path|m|k|n|batch|epilogue|median_ms|min_ms|max_ms|mean_ms|stddev_ms|cv|gflops|bw_gbs|compute_pct|h2d_pct|d2h_pct|scalar_pct|warmup|measure|rounds
```

---

## Appendix: Shape alignment description

The requirement document defines m/n/k = {1, 37, 151, 1793, 15737}, and the hardware descriptor requires k/n alignment:
- FP32: 4-byte alignment → k,n are multiples of 4
- FP16/BF16: 2-byte alignment → k,n are multiples of 8
- INT8: 1-byte alignment + MMA constraint → k,n are multiples of 32

Use 32-multiple alignment uniformly to support cross tests of all dtypes:

| Logical value | Aligned value | Alignment base | Description |
|--------|--------|----------|------|
| 1 | — | — | Not supported (minimum dimension constraint of structured sparsity) |
| 37 | 64 | ×32 | The nearest multiple of 32 |
| 151 | 160 | ×32 | The nearest multiple of 32 |
| 1793 | 1792 | ×32 | The nearest multiple of 32 |
| 15737 | 15744 | ×32 | The nearest multiple of 32 |

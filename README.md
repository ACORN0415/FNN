# FNN

[한국어](README.ko.md)

## Performance work in this fork

Based on the CRAN Git mirror of FNN 1.1.4.1. Set `OMP_NUM_THREADS=8` before starting R with an OpenMP-enabled build. Call `get.knnx(data, query, k = 10, algorithm = "kd_tree")`. Query searches use independent scratch state.

**Benchmark.** 10,000 reference points, 5,000 queries, 15 features and k=10. Warm elapsed time was measured three times on a
Ryzen 5 5600 host. Median time went from 1.849 s to 0.2693 s
with 8 worker(s) in the measured configuration.

```sh
git clone --branch kd-query-openmp https://github.com/ACORN0415/FNN.git
cd FNN
R CMD INSTALL .
```

<!-- fork-validation: start -->
## Original vs. modified validation

Same inputs in separate R processes on a Ryzen 5 5600 with R 4.1.2. Synthetic inputs use seed 20261203. Timings are medians of three elapsed calls after one warm-up, in milliseconds. CPU worker counts are shown in the column headings. Extremely short timings are sensitive to call overhead.

Times include construction of the kd-tree. The checks compare both neighbor order and distances. The 50-query case uses the serial fallback.

| Input | Original 1 | Modified 1 | Modified 8 | Result |
| --- | ---: | ---: | ---: | --- |
| iris, 100 reference / 50 queries, k=5 | 0.211 | 0.243 | 0.208 | Identical |
| 4000 reference / 1200 queries x 5, k=10 | 15.96 | 14.98 | 3.956 | Identical |
| 12000 reference / 4000 queries x 16, k=20 | 2,204.10 | 2,118.41 | 350.15 | Identical |

Results matched in all 3 cases. Equality checks cover return values, attributes and warning messages. Numeric comparisons allow a relative tolerance of 1e-12 when values are not identical.
<!-- fork-validation: end -->

## Expanded optimization

Self-queries, entropy and direct KL computations now use reusable per-worker search state. The 4,000-row KL distance case fell from 1,810.4 ms to 267.5 ms with identical values.

[Project benchmarks](https://github.com/ACORN0415/r-package-performance#expanded-validation)

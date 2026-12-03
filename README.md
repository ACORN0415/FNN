# FNN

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

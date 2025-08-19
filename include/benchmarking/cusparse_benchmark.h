#ifndef CUSPARSE_BENCHMARK_H
#define CUSPARSE_BENCHMARK_H
#include "crs_structs.h"

namespace cusparse_custom {

float spmm_cusparse_benchmark(const magicubecrs::CRS<float>& A, const float* B, int B_cols, int numWarmups, int numBenchmarkProfiles);

int cusparse_spmm(const magicubecrs::CRS<float>& A, float* h_C, const float* B, int B_cols);

float spmm_cusparse_benchmark_fp16(const magicubecrs::CRS<__half>& A_fp16, const __half* B_fp16, int B_cols, int numWarmups, int numBenchmarkProfiles);
}  

#endif
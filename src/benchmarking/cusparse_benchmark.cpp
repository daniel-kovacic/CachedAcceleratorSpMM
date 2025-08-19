#include "benchmarking/cusparse_benchmark.h"

#include <algorithm>
#include <assert.h>
#include <ctime>
#include <cuda_profiler_api.h>
#include <cuda_runtime.h>
#include <cusparse.h>
#include <fstream>
#include <magicube_spmm_facade/crs_structs.h>
#include <iomanip>
#include <iostream>
#include <math.h>
#include <random>
#include <stdexcept>
#include <stdio.h>
#include <string>

#include "benchmarking/cusparse_benchmark.h"

#define CHECK_CUSPARSE(func)                                                                                                  \
    {                                                                                                                         \
        cusparseStatus_t status = (func);                                                                                     \
        if (status != CUSPARSE_STATUS_SUCCESS) {                                                                              \
            printf("CUSPARSE API failed at line %d with error: %s (%d)\n", __LINE__, cusparseGetErrorString(status), status); \
            return EXIT_FAILURE;                                                                                              \
        }                                                                                                                     \
    }

#define CHECK_CUDA(func)                                                                                              \
    {                                                                                                                 \
        cudaError_t status = (func);                                                                                  \
        if (status != cudaSuccess) {                                                                                  \
            printf("CUDA API failed at line %d with error: %s (%d)\n", __LINE__, cudaGetErrorString(status), status); \
            return EXIT_FAILURE;                                                                                      \
        }                                                                                                             \
    }

namespace cusparse_custom {
void load_and_print_result(const float* d_C, int rows, int cols) {
    float* h_C = new float[rows * cols];

    cudaMemcpy(h_C, d_C, sizeof(float) * rows * cols, cudaMemcpyDeviceToHost);

    std::cout << "Result matrix C: " << std::endl;
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) { std::cout << h_C[i * cols + j] << " "; }
        std::cout << std::endl;
    }

    delete[] h_C;
}

int cusparse_spmm(const magicubecrs::CRS<float>& A, float* h_C, const float* B, int B_cols) {
    cusparseHandle_t handle;
    CHECK_CUSPARSE(cusparseCreate(&handle));

    int* d_offsets;
    int* d_indices;
    float* d_values;
    cudaMalloc(&d_offsets, sizeof(int) * (A.row_n + 1));
    cudaMalloc(&d_indices, sizeof(int) * A.nnz);
    cudaMalloc(&d_values, sizeof(float) * A.nnz);
    cudaMemcpy(d_offsets, A.row_indices.data(), sizeof(int) * (A.row_n + 1), cudaMemcpyHostToDevice);
    cudaMemcpy(d_indices, A.clmn_offset.data(), sizeof(int) * A.nnz, cudaMemcpyHostToDevice);
    cudaMemcpy(d_values, A.values.data(), sizeof(float) * A.nnz, cudaMemcpyHostToDevice);

    float* d_B;
    cudaMalloc(&d_B, sizeof(float) * A.clmn_n * B_cols);
    cudaMemcpy(d_B, B, sizeof(float) * A.clmn_n * B_cols, cudaMemcpyHostToDevice);

    cusparseSpMatDescr_t matA;
    CHECK_CUSPARSE(cusparseCreateCsr(&matA, A.row_n, A.clmn_n, A.nnz, d_offsets, d_indices, d_values, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F));

    cusparseDnMatDescr_t matB;
    CHECK_CUSPARSE(cusparseCreateDnMat(&matB, A.clmn_n, B_cols, B_cols, d_B, CUDA_R_32F, CUSPARSE_ORDER_ROW));

    // Allocate device memory for C
    float* d_C;
    cudaMalloc(&d_C, sizeof(float) * A.row_n * B_cols);

    cusparseDnMatDescr_t matC;
    CHECK_CUSPARSE(cusparseCreateDnMat(&matC, A.row_n, B_cols, B_cols, d_C, CUDA_R_32F, CUSPARSE_ORDER_ROW));

    float alpha = 1.0f, beta = 0.0f;
    size_t bufferSize = 0;
    void* dBuffer     = nullptr;
    CHECK_CUSPARSE(cusparseSpMM_bufferSize(handle, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, matA, matB, &beta, matC, CUDA_R_32F, CUSPARSE_SPMM_ALG_DEFAULT, &bufferSize));
    cudaMalloc(&dBuffer, bufferSize);

    CHECK_CUSPARSE(cusparseSpMM(handle, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, matA, matB, &beta, matC, CUDA_R_32F, CUSPARSE_SPMM_ALG_DEFAULT, dBuffer));
    cudaDeviceSynchronize();

    cudaMemcpy(h_C, d_C, sizeof(float) * A.row_n * B_cols, cudaMemcpyDeviceToHost);

    cudaFree(d_offsets);
    cudaFree(d_indices);
    cudaFree(d_values);
    cudaFree(d_B);
    cudaFree(d_C);
    cudaFree(dBuffer);
    cusparseDestroySpMat(matA);
    cusparseDestroyDnMat(matB);
    cusparseDestroyDnMat(matC);
    cusparseDestroy(handle);

    return 0;
}

float spmm_cusparse_benchmark_fp16(const magicubecrs::CRS<__half>& A, const __half* B, int B_cols, int numWarmups, int numBenchmarkProfiles) {
    cusparseHandle_t handle;
    CHECK_CUSPARSE(cusparseCreate(&handle));

    int* d_offsets;
    int* d_indices;
    __half* d_values;
    cudaMalloc(&d_offsets, sizeof(int) * (A.row_n + 1));
    cudaMalloc(&d_indices, sizeof(int) * A.nnz);
    cudaMalloc(&d_values, sizeof(__half) * A.nnz);
    cudaMemcpy(d_offsets, A.row_indices.data(), sizeof(int) * (A.row_n + 1), cudaMemcpyHostToDevice);
    cudaMemcpy(d_indices, A.clmn_offset.data(), sizeof(int) * A.nnz, cudaMemcpyHostToDevice);
    cudaMemcpy(d_values, A.values.data(), sizeof(__half) * A.nnz, cudaMemcpyHostToDevice);

    __half* d_B;
    cudaMalloc(&d_B, sizeof(__half) * A.clmn_n * B_cols);
    cudaMemcpy(d_B, B, sizeof(__half) * A.clmn_n * B_cols, cudaMemcpyHostToDevice);

    __half* d_C;
    cudaMalloc(&d_C, sizeof(__half) * A.row_n * B_cols);

    cusparseSpMatDescr_t matA;
    CHECK_CUSPARSE(cusparseCreateCsr(&matA, A.row_n, A.clmn_n, A.nnz, d_offsets, d_indices, d_values, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_16F));

    cusparseDnMatDescr_t matB;
    CHECK_CUSPARSE(cusparseCreateDnMat(&matB, A.clmn_n, B_cols, B_cols, (void*) d_B, CUDA_R_16F, CUSPARSE_ORDER_ROW));

    cusparseDnMatDescr_t matC;
    CHECK_CUSPARSE(cusparseCreateDnMat(&matC, A.row_n, B_cols, B_cols, (void*) d_C, CUDA_R_16F, CUSPARSE_ORDER_ROW));

    __half alpha = __float2half(1.0f), beta = __float2half(0.0f);
    void* dBuffer     = nullptr;
    size_t bufferSize = 0;

    CHECK_CUSPARSE(cusparseSpMM_bufferSize(handle, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, matA, matB, &beta, matC, CUDA_R_32F, CUSPARSE_SPMM_ALG_DEFAULT, &bufferSize));

    cudaMalloc(&dBuffer, bufferSize);

    for (int i = 0; i < numWarmups; ++i) {
        CHECK_CUSPARSE(cusparseSpMM(handle, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, matA, matB, &beta, matC, CUDA_R_32F, CUSPARSE_SPMM_ALG_DEFAULT, dBuffer));
        CHECK_CUDA(cudaDeviceSynchronize());
    }

    cudaEvent_t start, stop;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));

    float totalTimeMs = 0.0f;

    for (int i = 0; i < numBenchmarkProfiles; ++i) {
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaEventRecord(start));

        CHECK_CUSPARSE(cusparseSpMM(handle, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, matA, matB, &beta, matC, CUDA_R_32F, CUSPARSE_SPMM_ALG_DEFAULT, dBuffer));

        CHECK_CUDA(cudaEventRecord(stop));
        CHECK_CUDA(cudaEventSynchronize(stop));

        float milliseconds = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&milliseconds, start, stop));
        totalTimeMs += milliseconds;
    }

    float avgTime = totalTimeMs / numBenchmarkProfiles;
    float gflops  = (2.0f * A.nnz * B_cols) / (avgTime / 1000.0f) / 1e9;

    cudaFree(d_C);
    cudaFree(dBuffer);
    cusparseDestroySpMat(matA);
    cusparseDestroyDnMat(matB);
    cusparseDestroyDnMat(matC);
    cusparseDestroy(handle);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    return avgTime;
}

float spmm_cusparse_benchmark(const magicubecrs::CRS<float>& A, const float* B, int B_cols, int numWarmups, int numBenchmarkProfiles) {
    cusparseHandle_t handle;
    CHECK_CUSPARSE(cusparseCreate(&handle));

    cusparseStatus_t status;
    cudaError_t cudaStat;

    int* d_offsets;
    int* d_indices;
    float* d_values;
    cudaMalloc(&d_offsets, sizeof(int) * (A.row_n + 1));
    cudaMalloc(&d_indices, sizeof(int) * A.nnz);
    cudaMalloc(&d_values, sizeof(float) * A.nnz);
    cudaMemcpy(d_offsets, A.row_indices.data(), sizeof(int) * (A.row_n + 1), cudaMemcpyHostToDevice);
    cudaMemcpy(d_indices, A.clmn_offset.data(), sizeof(int) * A.nnz, cudaMemcpyHostToDevice);
    cudaMemcpy(d_values, A.values.data(), sizeof(float) * A.nnz, cudaMemcpyHostToDevice);

    float* d_B;
    cudaMalloc(&d_B, sizeof(float) * A.clmn_n * B_cols);
    cudaMemcpy(d_B, B, sizeof(float) * A.clmn_n * B_cols, cudaMemcpyHostToDevice);

    cusparseSpMatDescr_t matA;
    CHECK_CUSPARSE(cusparseCreateCsr(&matA, A.row_n, A.clmn_n, A.nnz, d_offsets, d_indices, d_values, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F));

    cusparseDnMatDescr_t matB;

    CHECK_CUSPARSE(cusparseCreateDnMat(&matB, A.clmn_n, B_cols, B_cols, (void*) d_B, CUDA_R_32F, CUSPARSE_ORDER_ROW));

    float* d_C;
    CHECK_CUDA(cudaMalloc(&d_C, sizeof(float) * A.row_n * B_cols));

    cusparseDnMatDescr_t matC;

    CHECK_CUSPARSE(cusparseCreateDnMat(&matC, A.row_n, B_cols, B_cols, d_C, CUDA_R_32F, CUSPARSE_ORDER_ROW));

    float alpha = 1.0f, beta = 0.0f;
    size_t bufferSize = 0;
    void* dBuffer     = nullptr;
    CHECK_CUSPARSE(cusparseSpMM_bufferSize(handle, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, matA, matB, &beta, matC, CUDA_R_32F, CUSPARSE_SPMM_ALG_DEFAULT, &bufferSize));
    CHECK_CUDA(cudaMalloc(&dBuffer, bufferSize));

    for (int i = 0; i < numWarmups; ++i) {
        CHECK_CUSPARSE(cusparseSpMM(handle, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, matA, matB, &beta, matC, CUDA_R_32F, CUSPARSE_SPMM_ALG_DEFAULT, dBuffer));
        CHECK_CUDA(cudaDeviceSynchronize());
    }

    cudaEvent_t start, stop;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));

    float totalTimeMs = 0.0f;

    for (int i = 0; i < numBenchmarkProfiles; ++i) {
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaEventRecord(start));

        CHECK_CUSPARSE(cusparseSpMM(handle, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, matA, matB, &beta, matC, CUDA_R_32F, CUSPARSE_SPMM_ALG_DEFAULT, dBuffer));

        CHECK_CUDA(cudaEventRecord(stop));
        CHECK_CUDA(cudaEventSynchronize(stop));

        float milliseconds = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&milliseconds, start, stop));
        totalTimeMs += milliseconds;
    }

    float avgTime = totalTimeMs / numBenchmarkProfiles;
    CHECK_CUDA(cudaFree(d_C));
    CHECK_CUDA(cudaFree(dBuffer));
    CHECK_CUSPARSE(cusparseDestroySpMat(matA));
    CHECK_CUSPARSE(cusparseDestroyDnMat(matB));
    CHECK_CUSPARSE(cusparseDestroyDnMat(matC));
    CHECK_CUSPARSE(cusparseDestroy(handle));
    CHECK_CUDA(cudaEventDestroy(start));
    CHECK_CUDA(cudaEventDestroy(stop));
    return avgTime;
}
}  // namespace cusparse_custom
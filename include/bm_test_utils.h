#ifndef BM_TEST_UTILS_H
#define BM_TEST_UTILS_H
#include <algorithm>
#include <assert.h>
#include <cstring>
#include <cublas_v2.h>
#include <random>
#include <stdio.h>
#include <typeinfo>

#include "cuda_fp16.h"

inline cudaError_t checkCuda(cudaError_t result) {
    if (result != cudaSuccess) {
        fprintf(stderr, "CUDA Runtime Error: %s\n", cudaGetErrorString(result));
        assert(result == cudaSuccess);
    }
    return result;
}

template <typename ValueType>
float* GenerateDenseMatrix(int rows, int columns, std::default_random_engine& generator) {
    float* matrix = new float[rows * columns];
    std::uniform_real_distribution<float> distribution(0.0, 1.0);
    for (int64_t i = 0; i < static_cast<int64_t>(rows) * columns; ++i) {
        float value = distribution(generator);
        if (typeid(ValueType) == typeid(int)) {
            matrix[i] = 0x11111111 + int(117.0 * value);
        } else if (typeid(ValueType) == typeid(long long)) {
            matrix[i] = 0x1111111111111111 + int(117.0 * value);
        } else if (typeid(ValueType) == typeid(short)) {
            matrix[i] = ValueType(10240.0 * value);
        } else if (typeid(ValueType) == typeid(char)) {
            matrix[i] = ValueType(127.0 * value);
        } else {
            matrix[i] = value;
        }
    }
    return matrix;
}

template <typename ValueType>
void CastMatrix(int rows, int columns, const float* src, ValueType* dest) {
    for (int64_t i = 0; i < static_cast<int64_t>(rows) * columns; ++i) {
        if (typeid(dest[i]) == typeid(int)) {
            dest[i] = int(src[i]);
        } else if (typeid(dest[i]) == typeid(long long)) {
            dest[i] = int(src[i]);
        } else if (typeid(dest[i]) == typeid(short)) {
            dest[i] = ValueType(src[i]);
        } else if (typeid(dest[i]) == typeid(char)) {
            dest[i] = ValueType(src[i]);
        } else {
            printf("Unsupported datatype for matrix elements!\n");
        }
    }
}

inline void IdentityRowSwizzle(int rows, int* row_indices) {
    std::iota(row_indices, row_indices + rows, 0);
}

inline void SortedRowSwizzle(int rows, const int* row_offsets, int* row_indices) {
    std::vector<int> swizzle_staging(rows);
    std::iota(swizzle_staging.begin(), swizzle_staging.end(), 0);

    std::sort(swizzle_staging.begin(), swizzle_staging.end(), [&row_offsets](int idx_a, int idx_b) {
        int length_a = row_offsets[idx_a + 1] - row_offsets[idx_a];
        int length_b = row_offsets[idx_b + 1] - row_offsets[idx_b];
        return length_a > length_b;
    });

    std::memcpy(row_indices, swizzle_staging.data(), sizeof(int) * rows);
}

#endif

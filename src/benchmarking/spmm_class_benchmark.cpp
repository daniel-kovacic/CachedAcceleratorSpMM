#include "benchmarking/spmm_class_benchmark.h"

#include <algorithm>
#include <assert.h>
#include <chrono>
#include <cuda_profiler_api.h>
#include <cuda_runtime.h>
#include <fstream>
#include <iostream>
#include <math.h>
#include <random>
#include <set>
#include <stdexcept>
#include <stdio.h>
#include <string>

#include "magicube_spmm_facade/cached_spmm.h"
#include "magicube_spmm_facade/crs_structs.h"
#include "helpers.h"
#include "wmma_spmm.cuh"

CachedSPMM cachedSPMMfromMagicubeCRS(int* packed_values, magicubecrs::MagicubeCRS magicubeCRS, int precisionA, int precisionB) {
    return CachedSPMM(packed_values, magicubeCRS.row_indices.data(), magicubeCRS.clmn_offset.data(), magicubeCRS.row_n, magicubeCRS.clmn_n, magicubeCRS.vec_length, magicubeCRS.row_n / magicubeCRS.vec_length, precisionA, precisionB, true);
}

void truncateAndPack(const std::vector<int>& input, int*& packedData, int precision) {
    if (precision != 4 && precision != 8 && precision != 16) { throw std::invalid_argument("Only 4, 8, or 16-bit precision is supported."); }

    int valuesPerInt = 32 / precision;
    long packedSize  = (input.size() + valuesPerInt - 1) / valuesPerInt;
    packedData       = new int[packedSize]{0};

    for (size_t i = 0; i < input.size(); ++i) {
        int value       = input[i] & ((1 << precision) - 1);
        int packedIndex = i / valuesPerInt;
        int bitOffset   = (i % valuesPerInt) * precision;
        packedData[packedIndex] |= (value << bitOffset);
    }
}

float benchmark(CachedSPMM& cachedSPMM, int N, int precisionB, bool verifyResults) {
    cachedSPMM.activate_profiling();
    double total_flops = 0;

    long array_size_B;

    std::vector<int> B_vec = magicubecrs::generateRandomIntVector(N * cachedSPMM.getDimK(), precisionB);
    int* B;
    truncateAndPack(B_vec, B, precisionB);

    int* C_referenceHost = new int[cachedSPMM.getDimM() * N];

    cudaProfilerStart();

    int numWarmup            = 5;
    int numBenchmarkProfiles = 10;
    float spmmAverageTime    = 0.0f;
    for (int iter = 0; iter < numWarmup; ++iter) { cachedSPMM.mat_Mul(B, N, false); }

    for (int iter = 0; iter < numBenchmarkProfiles; ++iter) {
        cudaEvent_t start, stop;
        cudaEventCreate(&start);
        cudaEventCreate(&stop);
        cudaEventRecord(start, 0);
        cachedSPMM.mat_Mul(B, N, false);
        cudaEventRecord(stop, 0);
        cudaEventSynchronize(stop);
        float milliseconds = 0;

        cudaEventDestroy(start);
        cudaEventDestroy(stop);
        spmmAverageTime += cachedSPMM.get_subroutine_time("matMul");
    }

    spmmAverageTime /= numBenchmarkProfiles;

    cudaProfilerStop();
    if (verifyResults) {
        total_flops = cachedSPMM.ComputeReferenceProduct(B, C_referenceHost, N);
        std::cout << "total number of int operations: " << total_flops << ", TOP/s: " << total_flops / spmmAverageTime / 1000.0 << "\n";
    }

    if (verifyResults) {
        int* C_calc = cachedSPMM.mat_Mul(B, N, true);

        int errors  = 0;
        int counter = 0;
        for (int j = 0; j < cachedSPMM.getDimM() * N; j++) {
            if (C_calc[j] > 0) counter++;
            if ((C_calc[j] - C_referenceHost[j]) != 0) {
                errors++;
                printf("Error at index %d: C_referenceDevice = %d, C_referenceHost = %d\n", j, C_calc[j], C_referenceHost[j]);
            }
        }
        if (errors > 0) {
            printf("SPMM does not agree with SEQUENTIAL! %d errors!\n", errors);
        } else {
            printf("Results verification: PASS\n");
        }
    }
    return spmmAverageTime;
}

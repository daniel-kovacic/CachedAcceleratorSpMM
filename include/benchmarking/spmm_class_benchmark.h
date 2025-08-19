#ifndef SPMM_CLASS_BENCHMARK_H
#define SPMM_CLASS_BENCHMARK_H

#define MATH_UTILS_H
#include <string>

#include "magicube_spmm_facade/cached_spmm.h"
#include "magicube_spmm_facade/crs_structs.h"

void truncateAndPack(const std::vector<int>& input, int*& packedData, int precision);
CachedSPMM createSpMMObject(char* A_char, std::string benchmark, int N, int vec_length, bool sortEnabled, int precisionA, int precisionB);
float benchmark(CachedSPMM& cachedSPMM, int N, int precisionB, bool verifyResults);
CachedSPMM cachedSPMMfromMagicubeCRS(int* packed_values, magicubecrs::MagicubeCRS magicubeCRS, int precisionA, int precisionB);
#endif
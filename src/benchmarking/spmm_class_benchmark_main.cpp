#include <chrono>
#include <string>

#include "magicube_spmm_facade/crs_structs.h"
#include "benchmarking/spmm_class_benchmark.h"

int main(int argc, char** argv) {
    std::string benchmarkFilePath(argv[1]);
    int dimN           = std::atoi(argv[2]);
    int vec_length     = std::atoi(argv[3]);
    bool sortEnabled   = std::atoi(argv[4]);
    bool verifyResults = std::atoi(argv[5]);
    int precisionA     = std::atoi(argv[6]);
    int precisionB     = std::atoi(argv[7]);

    long array_size           = 0;
    magicubecrs::CRS<int> crs = magicubecrs::readCRSfromFile(benchmarkFilePath);
    std::vector<int> values   = magicubecrs::generateRandomIntVector(crs.nnz, precisionA);

    crs.values = values;

    auto start = std::chrono::high_resolution_clock::now();

    magicubecrs::MagicubeCRS magicubeCRS = from_CRS_to_MagicubeCRS_omp_updated(crs, vec_length);

    auto end = std::chrono::high_resolution_clock::now();

    magicubecrs::MagicubeCRS naiveMagicubeCRS = from_CRS_to_MagicubeCRS_naive(crs, vec_length);

    std::chrono::duration<double, std::micro> duration = end - start;
    std::cout << "Preprocessing format to Magicube: " << duration.count() / 1000 << " ms" << std::endl;

    int* packed_values;
    int* naive_packed_values;
    truncateAndPack(magicubeCRS.values, packed_values, precisionA);
    truncateAndPack(naiveMagicubeCRS.values, naive_packed_values, precisionA);
    CachedSPMM naiveCachedSpmm = CachedSPMM(naive_packed_values, naiveMagicubeCRS.row_indices.data(), naiveMagicubeCRS.clmn_offset.data(), naiveMagicubeCRS.row_n, naiveMagicubeCRS.clmn_n, naiveMagicubeCRS.vec_length, naiveMagicubeCRS.row_n / naiveMagicubeCRS.vec_length, precisionA, precisionB, true);
    std::cout << "Magicube Runtime on naive SR-BCRS: " << benchmark(naiveCachedSpmm, dimN, precisionB, verifyResults) << "ms\n";
    CachedSPMM cachedSPMM(packed_values, magicubeCRS.row_indices.data(), magicubeCRS.clmn_offset.data(), magicubeCRS.row_n, magicubeCRS.clmn_n, magicubeCRS.vec_length, magicubeCRS.row_n / magicubeCRS.vec_length, precisionA, precisionB, true);
    std::cout << "Preprocessing transformation BCSR -> SR-BCRS: " << cachedSPMM.get_subroutine_time("alignCSR") / 1000. << "ms\n";
    std::cout << "Magicube Runtime: " << benchmark(cachedSPMM, dimN, precisionB, verifyResults) << " ms\n";
}
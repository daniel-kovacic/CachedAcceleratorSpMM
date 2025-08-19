#include <ctime>
#include <magicube_spmm_facade/crs_structs.h>
#include <benchmarking/cusparse_benchmark.h>
#include <iostream>
#include <string>

__half* createRandomHalfArray(size_t numElements) {
    std::srand(static_cast<unsigned int>(std::time(nullptr)));

    __half* arr = new __half[numElements];

    for (size_t i = 0; i < numElements; ++i) {
        float rand_val = static_cast<float>(rand()) / static_cast<float>(RAND_MAX);
        arr[i]         = __float2half(rand_val);
    }

    return arr;
}

int main(int argc, char** argv) {
    int numWarmup            = 5;
    int numBenchmarkProfiles = 10;
    float spmmAverageTime    = 0.0f;

    std::string benchmarkFilePath(argv[1]);
    int dimN                  = std::atoi(argv[2]);
    int vec_length            = std::atoi(argv[3]);
    magicubecrs::CRS<int> crs = magicubecrs::readCRSfromFile(benchmarkFilePath);
    crs.values                = magicubecrs::generateRandomIntVector(crs.nnz, 4);

    magicubecrs::MagicubeCRS magicube_crs          = magicubecrs::from_CRS_to_MagicubeCRS_omp_updated(crs, vec_length);
    magicubecrs::CRS<int> updated_crs              = magicubecrs::createCRSfromBCRS(magicube_crs);
    float* rhs_matrix                              = magicubecrs::createRandomFloat32Array(static_cast<long>(dimN) * magicube_crs.clmn_n);
    float averag_runtime_against_structured_matrix = cusparse_custom::spmm_cusparse_benchmark(magicubecrs::convertToFloat(updated_crs), rhs_matrix, dimN, numWarmup, numBenchmarkProfiles);
    float average_runtime_unstructured             = cusparse_custom::spmm_cusparse_benchmark(magicubecrs::convertToFloat(crs), rhs_matrix, dimN, numWarmup, numBenchmarkProfiles);
    float average_runtime_fl16                     = cusparse_custom::spmm_cusparse_benchmark_fp16(magicubecrs::convertToHalf(magicubecrs::convertToFloat(crs)), createRandomHalfArray(dimN * magicube_crs.clmn_n), dimN, numWarmup, numBenchmarkProfiles);
    std::cout << "Cusparse SpMM runtime against structured matrix: " << averag_runtime_against_structured_matrix << "ms\n";
    std::cout << "Cusparse SpMM runtime against unstructured matrix: " << average_runtime_unstructured << "ms\n";
    std::cout << "Cusparse SpMM with fp16 runtime against unstructured matrix: " << average_runtime_fl16 << "ms\n";
}

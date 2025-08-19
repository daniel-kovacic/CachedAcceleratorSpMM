#include "magicube_spmm_facade/crs_structs.h"

#include <algorithm>
#include <ctime>
#include <fstream>
#include <iostream>
#include <omp.h>
#include <random>
#include <stdexcept>
#include <stdio.h>
#include <string>
#include <vector>

namespace magicubecrs {

MagicubeCRS::MagicubeCRS(const long row_n, const long clmn_n, const long nnz, std::vector<int> clmn_offset, std::vector<int> row_indices, std::vector<int> values, int non_zero_vectors, int vec_length) {
    this->row_n            = row_n;
    this->clmn_n           = clmn_n;
    this->nnz              = nnz;
    this->clmn_offset      = clmn_offset;
    this->row_indices      = row_indices;
    this->values           = values;
    this->non_zero_vectors = non_zero_vectors;
    this->vec_length       = vec_length;
}

CRS<int> readCRSfromFile(const std::string& benchmark) {
    std::ifstream infile(benchmark);
    if (!infile.is_open()) { throw std::runtime_error("Failed to open benchmark file: " + benchmark); }

    std::string line;
    std::vector<int> values;
    std::cout << "benchmark file: " << benchmark;
    std::getline(infile, line, ',');
    std::cout << "\nFirst line: " << line << std::endl;
    const int M = std::stoi(line);

    std::getline(infile, line, ',');
    const int K = std::stoi(line);

    std::getline(infile, line);
    const int totalNonZeroElements = std::stoi(line);

    printf("m %d, nonzeros_elements  %d, dimk %d \n", M, totalNonZeroElements, K);

    std::vector<int> rowOffsetsCSR(M + 1);
    for (int i = 0; i < M + 1; ++i) {
        if (i == M)
            std::getline(infile, line);
        else
            std::getline(infile, line, ' ');
        rowOffsetsCSR[i] = std::stoi(line);
    }

    std::vector<int> columnIndicesCSR(totalNonZeroElements);
    for (int i = 0; i < totalNonZeroElements; ++i) {
        std::getline(infile, line, ' ');
        columnIndicesCSR[i] = std::stoi(line);
    }



    infile.close();

    return CRS<int>(M, K, totalNonZeroElements, std::move(columnIndicesCSR), std::move(rowOffsetsCSR), std::move(values));
}

std::vector<int> generateRandomIntVector(int numValues, int precision) {
    if (precision != 4 && precision != 8 && precision != 16) { throw std::invalid_argument("Only 4, 8, or 16-bit precision is supported."); }

    std::random_device rd;
    std::mt19937 generator(rd());

    std::vector<int> result;
    result.reserve(numValues);

    for (int i = 0; i < numValues; ++i) {
        int value;

        switch (precision) {
            case 4: {
                std::uniform_int_distribution<int> dist(0, 15);  
                value = dist(generator);
                break;
            }
            case 8: {
                std::uniform_int_distribution<uint8_t> dist(0, 255);
                value = static_cast<int>(dist(generator));
                break;
            }
            case 16: {
                std::uniform_int_distribution<uint16_t> dist(0, 0x7FFF);
                value = static_cast<int>(dist(generator));
                break;
            }
        }
        result.push_back(value);
    }

    return result;
}

std::ostream& operator<<(std::ostream& os, const MagicubeCRS& crs) {
    os << "row_n: " << crs.row_n << "\n"
       << "clmn_n: " << crs.clmn_n << "\n"
       << "nnz: " << crs.nnz << "\n"
       << "non zero vectors: " << crs.non_zero_vectors << "\n"
       << "vec length: " << crs.vec_length << "\n";

    os << "row_indices: ";
    for (int i = 0; i < (crs.row_n + crs.vec_length - 1) / crs.vec_length + 1; ++i) { os << crs.row_indices[i] << " "; }
    os << "\n";

    os << "clmn_offset: ";
    for (int i = 0; i < crs.non_zero_vectors; ++i) { os << crs.clmn_offset[i] << " "; }
    os << "\n";

    os << "values: ";
    for (int i = 0; i < (crs.non_zero_vectors * crs.vec_length); ++i) { os << crs.values[i] << " "; }
    os << "\n";

    return os;
}

CRS<float> convertToFloat(const CRS<int>& input) {
    std::vector<float> float_values;
    float_values.reserve(input.values.size());
    for (int v : input.values) { float_values.push_back(static_cast<float>(v)); }

    return CRS<float>(input.row_n, input.clmn_n, input.nnz, input.clmn_offset, input.row_indices, std::move(float_values));
}

CRS<__half> convertToHalf(const CRS<float>& input) {
    std::vector<__half> half_values;
    half_values.reserve(input.values.size());

    for (float v : input.values) {
        half_values.push_back(__float2half(v));  
    }

    return CRS<__half>(input.row_n, input.clmn_n, input.nnz, input.clmn_offset, input.row_indices, std::move(half_values));
}

MagicubeCRS from_CRS_to_MagicubeCRS_naive(CRS<int>& crs, int vec_length) {
    std::vector<int> magicubeClmnOffsets = crs.clmn_offset;
    std::vector<int> magicubeRowOffsets  = crs.row_indices;
    std::vector<int> values;
    for (int i = 0; i < vec_length * crs.nnz; i++) {
        if (i % vec_length) {
            values.push_back(0);
        } else {
            values.push_back(crs.values[i / vec_length]);
        }
    }
    return MagicubeCRS(crs.row_n * vec_length, crs.clmn_n, crs.nnz, magicubeClmnOffsets, magicubeRowOffsets, values, crs.nnz * vec_length, vec_length);
}

MagicubeCRS from_CRS_to_MagicubeCRS(CRS<int>& crs, int vec_length) {
    std::vector<int> magicubeClmnOffsets;
    std::vector<int> magicubeRowOffsets;
    std::vector<int> values;

    magicubeRowOffsets.push_back(0);

    for (int i = 0; i < (crs.row_n + vec_length - 1) / vec_length; i++) {
        std::vector<int> non_zero_clmn_indices;
        long current_row     = i * vec_length;
        int clmn_start_index = crs.row_indices[current_row];
        int clmn_end_index   = crs.row_indices[std::min(current_row + vec_length, crs.row_n)];


        for (int j = clmn_start_index; j < clmn_end_index; j++) {
            non_zero_clmn_indices.push_back(crs.clmn_offset[j]);
        }

        std::sort(non_zero_clmn_indices.begin(), non_zero_clmn_indices.end());
        non_zero_clmn_indices.erase(std::unique(non_zero_clmn_indices.begin(), non_zero_clmn_indices.end()), non_zero_clmn_indices.end());

        magicubeRowOffsets.push_back(magicubeRowOffsets.at(i) + non_zero_clmn_indices.size());

        magicubeClmnOffsets.insert(magicubeClmnOffsets.end(), non_zero_clmn_indices.begin(), non_zero_clmn_indices.end());


        for (int j = 0; j < vec_length; j++) {
            if (current_row + j >= crs.row_n)
                for (int k = 0; k < non_zero_clmn_indices.size(); k++) values.push_back(0);
            else {
                int clm_index      = crs.row_indices[current_row + j];
                int clmn_end_index = crs.row_indices[current_row + j + 1];
                auto non_zero_it   = non_zero_clmn_indices.begin();


                while (non_zero_it != non_zero_clmn_indices.end()) {
                    if (clm_index >= clmn_end_index || crs.clmn_offset[clm_index] > *non_zero_it) {
                        values.push_back(0);
                        ++non_zero_it;
                    } else if (crs.clmn_offset[clm_index] == *non_zero_it) {
                        values.push_back(crs.values[clm_index]);
                        ++non_zero_it;
                        ++clm_index;
                    } else {
                        throw std::runtime_error("Unexpected condition in sparse matrix iteration.");
                    }
                }
            }
        }
    }

    return magicubecrs::MagicubeCRS(((crs.row_n + vec_length - 1) / vec_length) * vec_length, crs.clmn_n, crs.nnz, std::move(magicubeClmnOffsets), std::move(magicubeRowOffsets), values, magicubeClmnOffsets.size(), vec_length);
}

MagicubeCRS from_CRS_to_MagicubeCRS_updated(CRS<int>& crs, int vec_length) {
    std::vector<int> magicubeClmnOffsets;
    std::vector<int> magicubeRowOffsets;
    std::vector<int> values;

    magicubeRowOffsets.push_back(0);

    int crs_value_ptr = 0;
    for (int i = 0; i < (crs.row_n + vec_length - 1) / vec_length; i++) {
        std::vector<int> non_zero_clmn_indices;
        long current_row     = i * vec_length;
        int clmn_start_index = crs.row_indices[current_row];
        int clmn_end_index   = crs.row_indices[std::min(current_row + vec_length, crs.row_n)];


        for (int j = clmn_start_index; j < clmn_end_index; j++) {
            non_zero_clmn_indices.push_back(crs.clmn_offset[j]);
        }

        std::sort(non_zero_clmn_indices.begin(), non_zero_clmn_indices.end());
        non_zero_clmn_indices.erase(std::unique(non_zero_clmn_indices.begin(), non_zero_clmn_indices.end()), non_zero_clmn_indices.end());

        magicubeRowOffsets.push_back(magicubeRowOffsets.at(i) + non_zero_clmn_indices.size());

        magicubeClmnOffsets.insert(magicubeClmnOffsets.end(), non_zero_clmn_indices.begin(), non_zero_clmn_indices.end());

        std::vector<int> row_ptr(vec_length, 0);
        for (int j = 0; j < vec_length; j++) {
            int row_index = current_row + j;
            if (row_index < crs.row_n)
                row_ptr[j] = crs.row_indices[row_index];  
            else
                row_ptr[j] = -1;
        }

        for (int candidate : non_zero_clmn_indices) {
            for (int j = 0; j < vec_length; j++) {
                int row_index = current_row + j;
                if (row_index >= crs.row_n) {
                    values.push_back(0);
                } else {
                    int current_index = row_ptr[j];
                    int row_end       = crs.row_indices[row_index + 1];

                    if (current_index < row_end && crs.clmn_offset[current_index] == candidate) {
                        values.push_back(crs.values[current_index]);
                        row_ptr[j] = current_index + 1;
                    } else {
                        values.push_back(0);
                    }
                }
            }
        }
    }

    return magicubecrs::MagicubeCRS(crs.row_n, crs.clmn_n, crs.nnz, std::move(magicubeClmnOffsets), std::move(magicubeRowOffsets), values, magicubeClmnOffsets.size(), vec_length);
}

magicubecrs::MagicubeCRS from_CRS_to_MagicubeCRS_omp_updated(magicubecrs::CRS<int>& crs, int vec_length) {
    int num_groups = (crs.row_n + vec_length - 1) / vec_length;

    // Preallocate space for thread results
    std::vector<std::vector<int>> thread_magicubeClmnOffsets(omp_get_max_threads());
    std::vector<std::vector<int>> thread_magicubeRowOffsets(omp_get_max_threads());
    std::vector<std::vector<int>> thread_values(omp_get_max_threads());

#pragma omp parallel
    {
        int tid                         = omp_get_thread_num();
        auto& local_magicubeClmnOffsets = thread_magicubeClmnOffsets[tid];
        auto& local_magicubeRowOffsets  = thread_magicubeRowOffsets[tid];
        auto& local_values              = thread_values[tid];

#pragma omp for
        for (int i = 0; i < num_groups; i++) {
            std::vector<int> non_zero_clmn_indices;
            long current_row     = i * vec_length;
            int clmn_start_index = crs.row_indices[current_row];
            int clmn_end_index   = crs.row_indices[std::min(current_row + vec_length, crs.row_n)];

            for (int j = clmn_start_index; j < clmn_end_index; j++) { non_zero_clmn_indices.push_back(crs.clmn_offset[j]); }

            std::sort(non_zero_clmn_indices.begin(), non_zero_clmn_indices.end());
            non_zero_clmn_indices.erase(std::unique(non_zero_clmn_indices.begin(), non_zero_clmn_indices.end()), non_zero_clmn_indices.end());

            local_magicubeRowOffsets.push_back(local_magicubeClmnOffsets.size() + non_zero_clmn_indices.size());

            local_magicubeClmnOffsets.insert(local_magicubeClmnOffsets.end(), non_zero_clmn_indices.begin(), non_zero_clmn_indices.end());

            std::vector<int> row_ptr(vec_length, 0);
            for (int j = 0; j < vec_length; j++) {
                int row_index = current_row + j;
                if (row_index < crs.row_n)
                    row_ptr[j] = crs.row_indices[row_index];
                else
                    row_ptr[j] = -1;
            }

            for (int candidate : non_zero_clmn_indices) {
                for (int j = 0; j < vec_length; j++) {
                    int row_index = current_row + j;
                    if (row_index >= crs.row_n) {
                        local_values.push_back(0);
                    } else {
                        int p       = row_ptr[j];
                        int row_end = crs.row_indices[row_index + 1];
                        if (p < row_end && crs.clmn_offset[p] == candidate) {
                            local_values.push_back(crs.values[p]);
                            row_ptr[j] = p + 1;
                        } else {
                            local_values.push_back(0);
                        }
                    }
                }
            }
        }
    }

    std::vector<int> final_magicubeClmnOffsets;
    std::vector<int> final_magicubeRowOffsets;
    std::vector<int> final_values;

    final_magicubeRowOffsets.push_back(0); 

    for (size_t tid = 0; tid < thread_magicubeRowOffsets.size(); ++tid) {
        for (size_t i = 0; i < thread_magicubeRowOffsets[tid].size(); ++i) { final_magicubeRowOffsets.push_back(final_magicubeRowOffsets.back() + (thread_magicubeRowOffsets[tid][i] - (i == 0 ? 0 : thread_magicubeRowOffsets[tid][i - 1]))); }
        final_magicubeClmnOffsets.insert(final_magicubeClmnOffsets.end(), thread_magicubeClmnOffsets[tid].begin(), thread_magicubeClmnOffsets[tid].end());
        final_values.insert(final_values.end(), thread_values[tid].begin(), thread_values[tid].end());
    }

    return magicubecrs::MagicubeCRS(((crs.row_n + vec_length - 1) / vec_length) * vec_length, crs.clmn_n, crs.nnz, std::move(final_magicubeClmnOffsets), std::move(final_magicubeRowOffsets), final_values, final_magicubeClmnOffsets.size(), vec_length);
}

std::vector<int> get_crs_clm_offsets(const std::vector<int>& columnIndices, int numVectorRows, int nonZeroVectors, int n, const std::vector<int>& rowOffsets) {
    std::vector<int> result(nonZeroVectors * n);
    int index = 0;

    for (int i = 0; i < numVectorRows; ++i) {
        int start = rowOffsets[i];
        int end   = rowOffsets[i + 1];
        for (int rep = 0; rep < n; ++rep) {
            for (int j = start; j < end; ++j) { result[index++] = columnIndices[j]; }
        }
    }

    return result;
}

std::vector<int> get_crs_row_offsets(const std::vector<int>& rowIndices, int numVectorRows, int nonZeroVectors, int vecLength) {
    std::vector<int> result(vecLength * numVectorRows + 1);
    result[0] = 0;
    int index = 1;

    for (int i = 0; i < numVectorRows; ++i) {
        int difference = rowIndices[i + 1] - rowIndices[i];
        for (int j = 0; j < vecLength; ++j) {
            result[index] = difference + result[index - 1];
            ++index;
        }
    }

    result[vecLength * numVectorRows] = nonZeroVectors * vecLength;
    return result;
}

CRS<int> createCRSfromBCRS(MagicubeCRS magicube_crs) {
    std::vector<int> crs_clm_offsets = get_crs_clm_offsets(magicube_crs.clmn_offset, magicube_crs.row_n / magicube_crs.vec_length, magicube_crs.non_zero_vectors, magicube_crs.vec_length, magicube_crs.row_indices);
    std::vector<int> crs_row_offsets = get_crs_row_offsets(magicube_crs.row_indices, magicube_crs.row_n / magicube_crs.vec_length, magicube_crs.non_zero_vectors, magicube_crs.vec_length);
    return CRS<int>(magicube_crs.row_n, magicube_crs.clmn_n, magicube_crs.vec_length * magicube_crs.non_zero_vectors, std::move(crs_clm_offsets), std::move(crs_row_offsets), magicube_crs.values);  // magicube_crs.clmn_n, magicube_crs.row_n, magicube_crs.nnz, crs_clm_offsets, crs_row_offsets);
}

float* createRandomFloat32Array(size_t numElements) {
    std::srand(static_cast<unsigned int>(std::time(nullptr)));

    float* arr = new float[numElements];

    for (size_t i = 0; i < numElements; ++i) { arr[i] = static_cast<float>(rand()) / static_cast<float>(RAND_MAX); }

    return arr;
}

} 

void generateRandomCharArray(char*& charArray, int numValues, int precision, long& arraySize) {
    long nmbr_of_bits = static_cast<long long>(precision) * numValues;
    if (nmbr_of_bits % 8 != 0) { throw std::invalid_argument("Total number of bits (precision * numValues) must be divisible by 8."); }

    arraySize = nmbr_of_bits / 8;
    charArray = new char[arraySize];

    std::random_device rd;
    std::mt19937 generator(rd());
    std::uniform_int_distribution<uint8_t> distribution(0, 255);  

    for (int i = 0; i < arraySize + (4 - arraySize % 4); ++i) { charArray[i] = ((i % 2 == 1) && precision == 16) ? static_cast<char>(0) : static_cast<char>(distribution(generator)); }
}

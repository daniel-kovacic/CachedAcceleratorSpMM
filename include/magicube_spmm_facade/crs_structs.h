#ifndef CRS_STRUCTS_H
#define CRS_STRUCTS_H

#include <cuda_fp16.h>
#include <iostream>
#include <string>
#include <vector>

namespace magicubecrs {

template <typename T>
struct CRS {
    long row_n;
    long clmn_n;
    long nnz;
    std::vector<int> clmn_offset;
    std::vector<int> row_indices;
    std::vector<T> values;

    CRS(const long row_n, const long clmn_n, const long nnz, std::vector<int> clmn_offset, std::vector<int> row_indices, std::vector<T> values);

    bool includes_values();
};

struct MagicubeCRS {
    long row_n;
    long clmn_n;
    long nnz;
    std::vector<int> clmn_offset;
    std::vector<int> row_indices;
    std::vector<int> values;
    int non_zero_vectors;
    int vec_length;

    MagicubeCRS(const long row_n, const long clmn_n, const long nnz, std::vector<int> clmn_offset, std::vector<int> row_indices, std::vector<int> values, int non_zero_vectors, int vec_length);
};

CRS<int> readCRSfromFile(const std::string& benchmark);
std::vector<int> generateRandomIntVector(int numValues, int precision);
CRS<float> convertToFloat(const CRS<int>& input);
MagicubeCRS from_CRS_to_MagicubeCRS(CRS<int>& crs, int vec_length);
MagicubeCRS from_CRS_to_MagicubeCRS_omp(CRS<int>& crs, int vec_length);
CRS<int> createCRSfromBCRS(MagicubeCRS magicube_crs);
std::vector<int> get_crs_clm_offsets(const std::vector<int>& columnIndices, int numVectorRows, int nonZeroVectors, int n, const std::vector<int>& rowOffsets);
std::vector<int> get_crs_row_offsets(const std::vector<int>& rowIndices, int numVectorRows, int nonZeroVectors, int vecLength);
float* createRandomFloat32Array(size_t numElements);
MagicubeCRS from_CRS_to_MagicubeCRS_updated(CRS<int>& crs, int vec_length);
magicubecrs::MagicubeCRS from_CRS_to_MagicubeCRS_omp_updated(magicubecrs::CRS<int>& crs, int vec_length);
MagicubeCRS from_CRS_to_MagicubeCRS_naive(CRS<int>& crs, int vec_length);
CRS<__half> convertToHalf(const CRS<float>& input);
template <typename T>
std::ostream& operator<<(std::ostream& os, const CRS<T>& crs);

std::ostream& operator<<(std::ostream& os, const MagicubeCRS& crs);

template <typename T>
void print_dense_from_crs(const CRS<T>& A);

template <typename T>
CRS<T>::CRS(const long row_n, const long clmn_n, const long nnz, std::vector<int> clmn_offset, std::vector<int> row_indices, std::vector<T> values) : row_n(row_n), clmn_n(clmn_n), nnz(nnz), clmn_offset(std::move(clmn_offset)), row_indices(std::move(row_indices)), values(std::move(values)) {
}

template <typename T>
bool CRS<T>::includes_values() {
    return !values.empty();
}

template <typename T>
std::ostream& operator<<(std::ostream& os, const CRS<T>& crs) {
    os << "row_n: " << crs.row_n << "\n"
       << "clmn_n: " << crs.clmn_n << "\n"
       << "nnz: " << crs.nnz << "\n";

    os << "row_indices: ";
    for (int i = 0; i < crs.row_n + 1; ++i) os << crs.row_indices[i] << " ";
    os << "\n";

    os << "clmn_offset: ";
    for (int i = 0; i < crs.nnz; ++i) os << crs.clmn_offset[i] << " ";
    os << "\n";

    os << "values: ";
    for (int i = 0; i < crs.nnz; ++i) os << crs.values[i] << " ";
    os << "\n";

    return os;
}

template <typename T>
void print_dense_from_crs(const CRS<T>& A) {
    for (int row = 0; row < A.row_n; ++row) {
        std::vector<int> row_vals(A.clmn_n, 0);
        int row_start = A.row_indices[row];
        int row_end   = A.row_indices[row + 1];

        for (int idx = row_start; idx < row_end; ++idx) {
            int col       = A.clmn_offset[idx];
            row_vals[col] = A.values[idx];
        }

        for (int col = 0; col < A.clmn_n; ++col) std::cout << row_vals[col] << " ";
        std::cout << std::endl;
    }
}

} 

#endif
#include <cassert>
#include <chrono>
#include <iostream>
#include <omp.h>
#include <torch/extension.h>
#include <vector>

#include "magicube_spmm_facade/cached_spmm.h"
#include "magicube_spmm_facade/crs_structs.h"

class MagicubeTorchAdapter {
   private:
    CachedSPMM* cached_spmm;

    magicubecrs::CRS<int> convert_to_crs(torch::Tensor sparse_tensor) {
        std::cout << "\nConverting PyTorch tensor to CRS format..." << std::endl;

        auto indices = sparse_tensor._indices();
        auto values  = sparse_tensor._values();
        auto sizes   = sparse_tensor.sizes();

        std::vector<int> row_indices(sizes[0] + 1, 0);
        std::vector<int> col_indices(values.size(0));
        std::vector<int> values_vec(values.size(0));

        auto row_idx    = indices[0].contiguous();
        auto col_idx    = indices[1].contiguous();
        auto values_ptr = values.contiguous();

        for (int i = 0; i < values.size(0); i++) { row_indices[row_idx[i].item<int>() + 1]++; }

        for (int i = 1; i <= sizes[0]; i++) { row_indices[i] += row_indices[i - 1]; }

        std::vector<int> row_pos(sizes[0], 0);
        for (int i = 0; i < values.size(0); i++) {
            int row          = row_idx[i].item<int>();
            int pos          = row_indices[row] + row_pos[row];
            col_indices[pos] = col_idx[i].item<int>();
            values_vec[pos]  = values_ptr[i].item<int>();
            row_pos[row]++;
        }

        std::cout << "CRS conversion complete" << std::endl;
        return magicubecrs::CRS<int>(sizes[0], sizes[1], values.size(0), std::move(col_indices), std::move(row_indices), std::move(values_vec));
    }

   public:
    MagicubeTorchAdapter(torch::Tensor sparse_tensor, int vec_length, int precisionA, int precisionB) {
        assert(sparse_tensor.is_sparse() && "Input tensor must be sparse");

        if (!sparse_tensor.device().is_cpu()) { sparse_tensor = sparse_tensor.to(torch::kCPU); }

        magicubecrs::CRS<int> crs             = this->convert_to_crs(sparse_tensor);
        magicubecrs::MagicubeCRS magicube_crs = magicubecrs::from_CRS_to_MagicubeCRS_omp_updated(crs, vec_length);

        int* packed_values = nullptr;
        try {
            truncateAndPack(magicube_crs.values, packed_values, precisionA);
        } catch (const std::exception& e) {
            std::cerr << "Error packing values: " << e.what() << std::endl;
            throw;
        }

        this->cached_spmm = new CachedSPMM(packed_values, magicube_crs.row_indices.data(), magicube_crs.clmn_offset.data(), magicube_crs.row_n, magicube_crs.clmn_n, magicube_crs.vec_length, magicube_crs.row_n / magicube_crs.vec_length, precisionA, precisionB, true);
    }
    ~MagicubeTorchAdapter() { delete cached_spmm; }
    static void truncateAndPack(const std::vector<int>& input, int*& packedData, int precision) {
        if (precision != 4 && precision != 8 && precision != 16) { throw std::invalid_argument("Only 4, 8, or 16-bit precision is supported."); }

        int valuesPerInt = 32 / precision;

        long packedSize = (input.size() + valuesPerInt - 1) / valuesPerInt;
        packedData      = new int[packedSize]{0};

        for (size_t i = 0; i < input.size(); ++i) {
            int value       = input[i] & ((1 << precision) - 1);
            int packedIndex = i / valuesPerInt;
            int bitOffset   = (i % valuesPerInt) * precision;
            packedData[packedIndex] |= (value << bitOffset);
        }
    }

    static void truncateAndPackArray(const int* input, size_t input_size, int*& packedData, int precision) {
        if (precision != 4 && precision != 8 && precision != 16) { throw std::invalid_argument("Only 4, 8, or 16-bit precision is supported."); }

        int valuesPerInt = 32 / precision;
        long packedSize  = (input_size + valuesPerInt - 1) / valuesPerInt;
        packedData       = new int[packedSize]{0};

#pragma omp parallel for
        for (long packedIndex = 0; packedIndex < packedSize; ++packedIndex) {
            int packedValue = 0;

            for (int j = 0; j < valuesPerInt; ++j) {
                size_t i = packedIndex * valuesPerInt + j;
                if (i >= input_size) break;

                int value     = input[i] & ((1 << precision) - 1);
                int bitOffset = j * precision;
                packedValue |= (value << bitOffset);
            }

            packedData[packedIndex] = packedValue;
        }
    }
    /*
    static void truncatePackAndPadd(const std::vector<int>& input, int*& packedData, int precision, int column_nmbr, int row_nmbr) {
        if (precision != 4 && precision != 8 && precision != 16) { throw std::invalid_argument("Only 4, 8, or 16-bit precision is supported."); }
        if (column_nmbr % 128 == 0) {
            truncateAndPack(input, packedData, precision);
            return;
        }
        int padded_width = ((column_nmbr + 127) / 128) * 128;
        int valuesPerInt = 32 / precision;
        int size         = (padded_width * row_nmbr);
        long packedSize  = size / valuesPerInt;
        packedData       = new int[packedSize]{0};
        int j            = 0;
        for (size_t i = 0; i < size; ++i) {
            int value = 0;
            if (i % padded_width < column_nmbr) value = input[j++] & ((1 << precision) - 1);
            int packedIndex = i / valuesPerInt;
            int bitOffset   = (i % valuesPerInt) * precision;
            packedData[packedIndex] |= (value << bitOffset);
        }
    }
    */
    /*static void truncatePackAndPaddArray(const int* input, size_t input_size, int*& packedData, int precision, int column_nmbr, int row_nmbr) {
        if (precision != 4 && precision != 8 && precision != 16) { throw std::invalid_argument("Only 4, 8, or 16-bit precision is supported."); }
        if (column_nmbr % 128 == 0) {
            truncateAndPackArray(input, input_size, packedData, precision);
            return;
        }
        int padded_width = ((column_nmbr + 127) / 128) * 128;
        int valuesPerInt = 32 / precision;
        int size         = (padded_width * row_nmbr);
        long packedSize  = size / valuesPerInt;
        packedData       = new int[packedSize]{0};
        int j            = 0;
        for (size_t i = 0; i < size; ++i) {
            int value = 0;
            if (i % padded_width < column_nmbr) value = input[j++] & ((1 << precision) - 1);
            int packedIndex = i / valuesPerInt;
            int bitOffset   = (i % valuesPerInt) * precision;
            packedData[packedIndex] |= (value << bitOffset);
        }
    }
    */

    class Spmm : public torch::autograd::Function<Spmm> {
       public:
        static torch::Tensor forward(torch::autograd::AutogradContext* ctx, torch::Tensor dense_tensor, CachedSPMM* cached_spmm, int precisionB, bool verbose) {
            auto total_start = std::chrono::high_resolution_clock::now();

            if (!dense_tensor.is_cuda()) {
                if (verbose) std::cout << "Transferring tensor to GPU..." << std::endl;
                dense_tensor = dense_tensor.to(torch::kCUDA);
                cudaDeviceSynchronize();
            }

            auto flatten_start = std::chrono::high_resolution_clock::now();
            auto dense_flat    = dense_tensor.reshape(-1);
            cudaDeviceSynchronize();
            auto flatten_end      = std::chrono::high_resolution_clock::now();
            auto flatten_duration = std::chrono::duration_cast<std::chrono::microseconds>(flatten_end - flatten_start);
            if (verbose) std::cout << "Tensor flattening time: " << flatten_duration.count() << " microseconds" << std::endl;

            auto pack_start = std::chrono::high_resolution_clock::now();

            int* packed_dense        = nullptr;
            size_t packed_size_bytes = (dense_tensor.size(0) * dense_tensor.size(1) * precisionB) / 8;

            cudaError_t err1 = cudaMalloc(reinterpret_cast<void**>(&packed_dense), packed_size_bytes);
            if (err1 != cudaSuccess) {
                std::cerr << "cudaMalloc failed for packed_dense: " << cudaGetErrorString(err1) << std::endl;
                throw std::runtime_error("cudaMalloc failed");
            }

            auto C_tensor = torch::empty({cached_spmm->getDimM(), dense_tensor.size(1)}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));
            int* C_d      = C_tensor.data_ptr<int>();

            try {
                cached_spmm->truncate_pack_gpu(dense_flat.template data_ptr<int>(), packed_dense, dense_tensor.size(1), 1.0f, 0.0f);
            } catch (const std::exception& e) {
                std::cerr << "Error packing dense matrix: " << e.what() << std::endl;
                throw;
            }

            auto pack_end      = std::chrono::high_resolution_clock::now();
            auto pack_duration = std::chrono::duration_cast<std::chrono::microseconds>(pack_end - pack_start);
            if (verbose) std::cout << "Dense matrix packing time: " << pack_duration.count() << " microseconds" << std::endl;

            auto mul_start   = std::chrono::high_resolution_clock::now();
            int padded_width = ((dense_tensor.size(1) + 127) / 128) * 128;

            int* result = nullptr;

            try {
                cached_spmm->mat_Mul_gpu(packed_dense, C_d, padded_width, false);
            } catch (const std::exception& e) {
                std::cerr << "Error during multiplication: " << e.what() << std::endl;
                throw;
            }
            cudaError_t err_sync = cudaDeviceSynchronize();
            if (err_sync != cudaSuccess) { std::cerr << "CUDA sync failed: " << cudaGetErrorString(err_sync) << std::endl; }

            auto mul_end      = std::chrono::high_resolution_clock::now();
            auto mul_duration = std::chrono::duration_cast<std::chrono::microseconds>(mul_end - mul_start);
            if (verbose) std::cout << "Matrix multiplication time: " << mul_duration.count() << " microseconds" << std::endl;

            auto process_start = std::chrono::high_resolution_clock::now();
            auto gpu_options   = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);

            if (dense_tensor.size(1) % 128 != 0) {
                std::vector<int64_t> index_vec;

                for (int i = 0; i < padded_width * cached_spmm->getDimM(); i++) {
                    if (i % padded_width < dense_tensor.size(1)) { index_vec.push_back(i); }
                }

                auto idx_tensor          = torch::tensor(index_vec, torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA));
                torch::Tensor raw_tensor = torch::from_blob(result, {padded_width * cached_spmm->getDimM()}, gpu_options).clone();
                auto valid_flat          = raw_tensor.index_select(0, idx_tensor);
                C_tensor                 = valid_flat.reshape({static_cast<int64_t>(cached_spmm->getDimM()), dense_tensor.size(1)});
            }

            cudaDeviceSynchronize();
            auto process_end      = std::chrono::high_resolution_clock::now();
            auto process_duration = std::chrono::duration_cast<std::chrono::microseconds>(process_end - process_start);
            if (verbose) std::cout << "Result processing time: " << process_duration.count() << " microseconds" << std::endl;

            auto total_end      = std::chrono::high_resolution_clock::now();
            auto total_duration = std::chrono::duration_cast<std::chrono::microseconds>(total_end - total_start);
            if (verbose) std::cout << "Total forward pass time: " << total_duration.count() << " microseconds" << std::endl;

            return C_tensor;
        }

        static std::vector<torch::Tensor> backward(torch::autograd::AutogradContext* ctx, std::vector<torch::Tensor> grad_output) { return {torch::Tensor()}; }
    };

    torch::Tensor forward_Spmm(torch::Tensor dense_tensor, int precisionB, int verbose) { return Spmm::apply(dense_tensor, this->cached_spmm, precisionB, verbose); }
};

namespace py = pybind11;

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    py::class_<MagicubeTorchAdapter>(m, "MagicubeTorchAdapter").def(py::init<torch::Tensor, int, int, int>(), py::arg("sparse_tensor"), py::arg("vec_length"), py::arg("precisionA"), py::arg("precisionB")).def("forward_Spmm", &MagicubeTorchAdapter::forward_Spmm, py::arg("dense_tensor"), py::arg("precisionB"), py::arg("verbose"));
}
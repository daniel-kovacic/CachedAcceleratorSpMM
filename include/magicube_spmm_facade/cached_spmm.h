#ifndef CACHED_SPMM_H
#define CACHED_SPMM_H
#include <algorithm>
#include <assert.h>
#include <chrono>
#include <cuda_runtime.h>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unordered_map>

#include "bm_test_utils.h"
#include "helpers.h"
#include "truncate_pack.cuh"
#include "wmma_spmm.cuh"

class CachedSPMM {
   private:
    bool profile;
    const int dimM, dimK, vec_length;
    const int precisionA, precisionB;
    const bool sortEnabled;
    int scalingFactorA, mmaKernelTileSize;
    int *rowOffsetsCSR, *columnIndicesCSR;
    const int numVectorRows;
    int *deviceRowOffsets, *deviceColumnIndices, *deviceRowIndices;
    int* A_deviceValues;
    bool A_already_set;

    struct TypeDependentMethodsBase {
        virtual void load_A_into_accelerator_memory(int* A) = 0;
        virtual int* matMul(int* B_d, int* C_d, int dim_N, bool transferResultToCPU) = 0;
        virtual double compute_reference_product(int* inputB, int* referenceC, int dimN) = 0;
        virtual ~TypeDependentMethodsBase()                                              = default;
    };

    TypeDependentMethodsBase* typeDependentMethods;

    class Profiler {
       public:
        void start(const std::string& name) { start_times[name] = std::chrono::steady_clock::now(); }

        void stop(const std::string& name) {
            auto end             = std::chrono::steady_clock::now();
            auto start           = start_times[name];
            last_durations[name] = std::chrono::duration<double, std::micro>(end - start).count();
        }

        void set(const std::string& name, double duration_us) { last_durations[name] = duration_us; }

        double get(const std::string& name) const {
            auto it = last_durations.find(name);
            return (it != last_durations.end()) ? it->second : -1.0;
        }

       private:
        std::unordered_map<std::string, std::chrono::steady_clock::time_point> start_times;
        std::unordered_map<std::string, double> last_durations;
    };
    Profiler profiler;

    template <typename TypeA, typename TypeB, typename TypeC>
    struct TypeDependentMethods : TypeDependentMethodsBase {
        CachedSPMM* cachedSPMM;
        int *deviceRowOffsets, *deviceColumnIndices, *deviceRowIndices;
        int* A_deviceValues;
        int* aligned_values_transpose_decompose_int;
        int* aligned_values_transpose_int;
        int* sourceColumnIndices;
        int* sourceAValues;
        TypeA* A_values;

        TypeDependentMethods(CachedSPMM* cachedSPMM) { this->cachedSPMM = cachedSPMM; }
        ~TypeDependentMethods() override {
            cudaFree(deviceRowOffsets);
            cudaFree(deviceColumnIndices);
            cudaFree(deviceRowIndices);
            cudaFree(A_deviceValues);
        }

        int ComputePowerOfTwo(int exponent) {
            int result = 1;
            for (int i = 0; i < exponent; i++) result *= 2;
            return result;
        }

        void load_A_into_accelerator_memory(int* A) override {
            A_values = reinterpret_cast<TypeA*>(A);
            cachedSPMM->profiler.start("alignCSR");
            AlignedCSR<TypeA> A_aligned = AlignCSRMatrix<TypeA>(cachedSPMM->numVectorRows, cachedSPMM->vec_length, cachedSPMM->precisionA, cachedSPMM->scalingFactorA, cachedSPMM->mmaKernelTileSize, cachedSPMM->rowOffsetsCSR, cachedSPMM->columnIndicesCSR, A_values);
            cachedSPMM->profiler.stop("alignCSR");

            int* swizzledRowIndices = new int[cachedSPMM->numVectorRows];
            if (cachedSPMM->sortEnabled) {
                SortedRowSwizzle(cachedSPMM->numVectorRows, cachedSPMM->rowOffsetsCSR, swizzledRowIndices);
            } else {
                IdentityRowSwizzle(cachedSPMM->numVectorRows, swizzledRowIndices);
            }

            aligned_values_transpose_decompose_int = reinterpret_cast<int*>(A_aligned.alignedAValuesDecomposed);
            aligned_values_transpose_int           = reinterpret_cast<int*>(A_aligned.alignedAValuesTranspose);

            checkCuda(cudaMalloc(&deviceRowOffsets, (cachedSPMM->numVectorRows * 2) * sizeof(int)));
            checkCuda(cudaMalloc(&deviceRowIndices, cachedSPMM->numVectorRows * sizeof(int)));
            checkCuda(cudaMalloc(&deviceColumnIndices, A_aligned.alignedNonZeroElementsCount * sizeof(int)));
            checkCuda(cudaMalloc(&A_deviceValues, A_aligned.alignedNonZeroElementsCount * sizeof(TypeA) * cachedSPMM->scalingFactorA));

            sourceColumnIndices = (cachedSPMM->mmaKernelTileSize == 16) ? A_aligned.alignedColumnIndices : A_aligned.shuffledAlignedColumnIndices;
            sourceAValues       = (cachedSPMM->precisionA > cachedSPMM->precisionB || (cachedSPMM->precisionA == 16 && cachedSPMM->precisionB == 16)) ? aligned_values_transpose_decompose_int : aligned_values_transpose_int;

            checkCuda(cudaMemcpy(deviceRowOffsets, A_aligned.alignedRowOffsets, (cachedSPMM->numVectorRows * 2) * sizeof(int), cudaMemcpyHostToDevice));
            checkCuda(cudaMemcpy(deviceRowIndices, swizzledRowIndices, cachedSPMM->numVectorRows * sizeof(int), cudaMemcpyHostToDevice));
            checkCuda(cudaMemcpy(deviceColumnIndices, sourceColumnIndices, A_aligned.alignedNonZeroElementsCount * sizeof(int), cudaMemcpyHostToDevice));
            checkCuda(cudaMemcpy(A_deviceValues, sourceAValues, A_aligned.alignedNonZeroElementsCount * sizeof(TypeA) * cachedSPMM->scalingFactorA, cudaMemcpyHostToDevice));
        }

        double compute_reference_product(int* inputB, int* referenceC, int dimN) override {
            int bitsA                = cachedSPMM->precisionA;
            int bitsB                = cachedSPMM->precisionB;
            TypeA fullPrecisionMaskA = (TypeA) (ComputePowerOfTwo(bitsA) - 1); 
            int fullPrecisionMaskB   = ComputePowerOfTwo(bitsB) - 1;

            for (int i = 0; i < cachedSPMM->dimM * dimN; i++) { referenceC[i] = 0; }

            TypeA* vectorTilesA = new TypeA[cachedSPMM->scalingFactorA];
            double totalFLOPs   = 0;
            int tileSizeB       = 32 / bitsB;

            for (int i = 0; i < cachedSPMM->numVectorRows; i++) {
                for (int j = cachedSPMM->rowOffsetsCSR[i]; j < cachedSPMM->rowOffsetsCSR[i + 1]; j++) {
                    int columnIdx = cachedSPMM->columnIndicesCSR[j];
                    for (int t = 0; t < cachedSPMM->scalingFactorA; t++) vectorTilesA[t] = A_values[j * cachedSPMM->scalingFactorA + t];
                    for (int tileIdx = 0; tileIdx < cachedSPMM->scalingFactorA; tileIdx++) {
                        TypeA tileValueA = vectorTilesA[tileIdx];
                        for (int offsetVecA = 0; offsetVecA < cachedSPMM->vec_length / cachedSPMM->scalingFactorA; offsetVecA++) {
                            int rowIdx = i * cachedSPMM->vec_length + offsetVecA + tileIdx * cachedSPMM->vec_length / cachedSPMM->scalingFactorA;
                            int shiftA = offsetVecA * bitsA;
                            int valueA = (int) (((((fullPrecisionMaskA << shiftA) & tileValueA) >> shiftA) & fullPrecisionMaskA));
                            for (int n = 0; n < dimN / tileSizeB; n++) {
                                int tileB = inputB[columnIdx * (dimN / tileSizeB) + n];
                                for (int offsetVecB = 0; offsetVecB < tileSizeB; offsetVecB++) {
                                    int shiftB = offsetVecB * bitsB;
                                    int valueB = (((fullPrecisionMaskB << shiftB) & tileB) >> shiftB) & fullPrecisionMaskB;
                                    referenceC[rowIdx * dimN + n * tileSizeB + offsetVecB] += valueA * valueB;

                                    totalFLOPs += 2.0;
                                }
                            }
                        }
                    }
                }
            }
            delete[] vectorTilesA;
            return totalFLOPs;
        }

        int* matMul(int* B_d, int* C_d, int dimN, bool transferResultToCPU) override {
            auto RunSpmm = [&](int precisionA, int precisionB) {
                if ((precisionA == 4) && (precisionB == 4)) {
                    spmm::wmmaSpmm_4b(cachedSPMM->numVectorRows, cachedSPMM->vec_length, dimN, cachedSPMM->dimK, deviceRowIndices, deviceRowOffsets, deviceColumnIndices, A_deviceValues, B_d, C_d);
                } else if ((precisionA == 8) && (precisionB == 4)) {
                    spmm::wmmaSpmm_8b4b(cachedSPMM->numVectorRows, cachedSPMM->vec_length, dimN, cachedSPMM->dimK, deviceRowIndices, deviceRowOffsets, deviceColumnIndices, A_deviceValues, B_d, C_d);
                } else if ((precisionA == 16) && (precisionB == 4)) {
                    spmm::wmmaSpmm_16b4b(cachedSPMM->numVectorRows, cachedSPMM->vec_length, dimN, cachedSPMM->dimK, deviceRowIndices, deviceRowOffsets, deviceColumnIndices, A_deviceValues, B_d, C_d);
                } else if ((precisionA == 8) && (precisionB == 8)) {
                    spmm::wmmaSpmm_8b(cachedSPMM->numVectorRows, cachedSPMM->vec_length, dimN, cachedSPMM->dimK, deviceRowIndices, deviceRowOffsets, deviceColumnIndices, A_deviceValues, B_d, C_d);
                } else if ((precisionA == 16) && (precisionB == 8)) {
                    spmm::wmmaSpmm_16b8b(cachedSPMM->numVectorRows, cachedSPMM->vec_length, dimN, cachedSPMM->dimK, deviceRowIndices, deviceRowOffsets, deviceColumnIndices, A_deviceValues, B_d, C_d);
                } else if ((precisionA == 16) && (precisionB == 16)) {
                    spmm::wmmaSpmm_16b(cachedSPMM->numVectorRows, cachedSPMM->vec_length, dimN, cachedSPMM->dimK, deviceRowIndices, deviceRowOffsets, deviceColumnIndices, A_deviceValues, B_d, C_d);
                } else {
                    printf("Unsupported precision combination: precisionA = %d, precisionB = %d\n", precisionA, precisionB);
                }
            };
            if (cachedSPMM->profile) {
                cudaEvent_t start, stop;
                cudaEventCreate(&start);
                cudaEventCreate(&stop);

                cudaDeviceSynchronize();
                cudaEventRecord(start, 0);

                RunSpmm(cachedSPMM->precisionA, cachedSPMM->precisionB);

                cudaDeviceSynchronize();
                cudaEventRecord(stop, 0);
                cudaEventSynchronize(stop);

                float milliseconds = 0;
                cudaEventElapsedTime(&milliseconds, start, stop);

                cudaEventDestroy(start);
                cudaEventDestroy(stop);

                cachedSPMM->profiler.set("matMul", milliseconds);
            } else
                RunSpmm(cachedSPMM->precisionA, cachedSPMM->precisionB);

            if (transferResultToCPU) {
                TypeC* C_h = new TypeC[cachedSPMM->dimM * dimN];
                checkCuda(cudaMemcpy(C_h, C_d, cachedSPMM->dimM * dimN * sizeof(TypeC), cudaMemcpyDeviceToHost));
                cudaDeviceSynchronize();
                return C_h;
            }
            return C_d;
        }
    };

    void assign_appropriate_types() {
        scalingFactorA = 1;
        if ((precisionA == 4) && (precisionB == 4) && (vec_length == 8)) {
            typeDependentMethods = new TypeDependentMethods<int, int, int>(this);
        } else if ((precisionA == 4) && (precisionB == 4) && (vec_length == 4)) {
            typeDependentMethods = new TypeDependentMethods<short, int, int>(this);
        } else if ((precisionA == 4) && (precisionB == 4) && (vec_length == 2)) {
            typeDependentMethods = new TypeDependentMethods<char, int, int>(this);
        } else if ((precisionA == 8) && (precisionB == 4) && (vec_length == 8)) {
            typeDependentMethods = new TypeDependentMethods<long long, int, int>(this);
        } else if ((precisionA == 8) && (precisionB == 4) && (vec_length == 4)) {
            typeDependentMethods = new TypeDependentMethods<int, int, int>(this);
        } else if ((precisionA == 8) && (precisionB == 4) && (vec_length == 2)) {
            typeDependentMethods = new TypeDependentMethods<short, int, int>(this);
        } else if ((precisionA == 16) && (precisionB == 4) && (vec_length == 8)) {
            scalingFactorA       = 2;
            typeDependentMethods = new TypeDependentMethods<long long, int, int>(this);
        } else if ((precisionA == 16) && (precisionB == 4) && (vec_length == 4)) {
            typeDependentMethods = new TypeDependentMethods<long long, int, int>(this);
        } else if ((precisionA == 16) && (precisionB == 4) && (vec_length == 2)) {
            typeDependentMethods = new TypeDependentMethods<int, int, int>(this);
        } else if ((precisionA == 8) && (precisionB == 8) && (vec_length == 8)) {
            typeDependentMethods = new TypeDependentMethods<long long, int, int>(this);
        } else if ((precisionA == 8) && (precisionB == 8) && (vec_length == 4)) {
            typeDependentMethods = new TypeDependentMethods<int, int, int>(this);
        } else if ((precisionA == 8) && (precisionB == 8) && (vec_length == 2)) {
            typeDependentMethods = new TypeDependentMethods<short, int, int>(this);
        } else if ((precisionA == 16) && (precisionB == 8) && (vec_length == 8)) {
            scalingFactorA       = 2;
            typeDependentMethods = new TypeDependentMethods<long long, int, int>(this);
        } else if ((precisionA == 16) && (precisionB == 8) && (vec_length == 4)) {
            typeDependentMethods = new TypeDependentMethods<long long, int, int>(this);
        } else if ((precisionA == 16) && (precisionB == 8) && (vec_length == 2)) {
            typeDependentMethods = new TypeDependentMethods<int, int, int>(this);
        } else if ((precisionA == 16) && (precisionB == 16) && (vec_length == 8)) {
            scalingFactorA       = 8;
            typeDependentMethods = new TypeDependentMethods<short, int, int>(this);
        } else if ((precisionA == 16) && (precisionB == 16) && (vec_length == 4)) {
            scalingFactorA       = 4;
            typeDependentMethods = new TypeDependentMethods<short, int, int>(this);
        } else if ((precisionA == 16) && (precisionB == 16) && (vec_length == 2)) {
            scalingFactorA       = 2;
            typeDependentMethods = new TypeDependentMethods<short, int, int>(this);
        } else {
            throw std::invalid_argument("Unsupported precision and vec_length!");
        }
    }

   public:
    CachedSPMM(int* A, int* rowOffsetsCSR, int* columnIndicesCSR, int dimM, int dimK, int vec_length, int numVectorRows, int precisionA, int precisionB, bool sortEnabled) : dimM(dimM), dimK(dimK), vec_length(vec_length), numVectorRows(numVectorRows), precisionA(precisionA), precisionB(precisionB), sortEnabled(sortEnabled) {
        this->profile          = false;
        this->rowOffsetsCSR    = rowOffsetsCSR;
        this->columnIndicesCSR = columnIndicesCSR;
        mmaKernelTileSize      = (precisionA == 4 || precisionB == 4) ? 32 : 16;
        assign_appropriate_types();
        A_already_set = true;
        typeDependentMethods->load_A_into_accelerator_memory(A);
    }
    ~CachedSPMM() { delete typeDependentMethods; }
    int getDimM() const { return dimM; }
    int getDimK() const { return dimK; }
    int getVecLength() const { return vec_length; }

    int* mat_Mul(int* B_h, int dimN, bool transferResultToCPU) const {
        if (dimN % 128 != 0) { throw std::invalid_argument("Error: dimN must be a multiple of 128. This implementation does not support other values."); }
        int* B_d;
        int* C_d;
        checkCuda(cudaMalloc(&B_d, this->dimK * dimN * this->precisionB / 8));
        checkCuda(cudaMemcpy(B_d, B_h, this->dimK * dimN * this->precisionB / 8, cudaMemcpyHostToDevice));
        checkCuda(cudaMalloc(&C_d, this->dimM * dimN * sizeof(int)));
        int* result = typeDependentMethods->matMul(B_d, C_d, dimN, transferResultToCPU);
        checkCuda(cudaFree(B_d));
        if (transferResultToCPU) { checkCuda(cudaFree(C_d)); }
        return result;
    }

    int* mat_Mul_gpu(int* B_d, int* C_d, int dimN, bool transferResultToCPU) const {
        if (dimN % 128 != 0) { throw std::invalid_argument("Error: dimN must be a multiple of 128. This implementation does not support other values."); }
        int* result = typeDependentMethods->matMul(B_d, C_d, dimN, transferResultToCPU);
        return result;
    }

    void truncate_pack_gpu(int* BFullPrecision, int* BTruncatedAndPacked, int dimN, float scale, float offset) {
        long sizeB = dimN * this->getDimK();
        truncate_pack::truncateAndPack(BFullPrecision, BTruncatedAndPacked, 32, this->precisionB, sizeB, scale, offset);
        cudaDeviceSynchronize();
    }

    const double ComputeReferenceProduct(int* inputB, int* referenceC, int dimN) const { return typeDependentMethods->compute_reference_product(reinterpret_cast<int*>(inputB), referenceC, dimN); }

    double get_subroutine_time(std::string s) const { return profiler.get(s); }

    void activate_profiling() { this->profile = true; }

    void deactivate_profiling() { this->profile = true; }
};

#endif
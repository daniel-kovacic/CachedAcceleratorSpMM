#ifndef SPMM_SPARSE_TILE_H
#define SPMM_SPARSE_TILE_H

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace spmm {

template <typename LoadType, typename VecType, int VecLength, int Tile_K, int BlockWidth>
struct wmmaSparseTile {
    //
    // Static members
    //

    static constexpr int kValuesPerLoad_ = sizeof(LoadType) / sizeof(char);
    static constexpr int kThreadItemsK_  = Tile_K / BlockWidth;

    //
    // Member variables
    //

    // The number of columns in the rhs matrix
    const int rhs_columns_;
    // The sparse matrix value array.
    const VecType* values_;
    // The sparse matrix column indices for each value
    const int* column_idxs_;
    VecType* values_tile_base_;
    // shared memory tile for sparse marix values
    int* column_idxs_tile_base_;

    // Constructor. Set the initial pointer offsets
    __device__ __forceinline__ wmmaSparseTile(int rhs_columns, int row_offset_vec, int thread_id_x, const int* __restrict__ values, const int* __restrict__ column_idxs, VecType* values_tile, int* column_idxs_tile)
        : rhs_columns_(rhs_columns / 4), values_(reinterpret_cast<const VecType*>(values) + row_offset_vec + thread_id_x), column_idxs_(reinterpret_cast<const int*>(column_idxs) + row_offset_vec + thread_id_x), values_tile_base_(reinterpret_cast<VecType*>(values_tile) + thread_id_x), column_idxs_tile_base_(reinterpret_cast<int*>(column_idxs_tile) + thread_id_x) {}

    // Load
    __device__ __forceinline__ void Load() {
        VecType* values_tile  = values_tile_base_;
        int* column_idxs_tile = column_idxs_tile_base_;

#pragma unroll
        for (int n_item_idx = 0; n_item_idx < kThreadItemsK_; n_item_idx++) {
            *(values_tile)      = __ldg(values_);
            *(column_idxs_tile) = rhs_columns_ * __ldg(column_idxs_);
            //*(values_tile) = *(values_);
            //*(column_idxs_tile) = rhs_columns_ * (*(column_idxs_));
            values_ += BlockWidth;
            column_idxs_ += BlockWidth;
            values_tile += BlockWidth;
            column_idxs_tile += BlockWidth;
        }
    }

    // Zero Tile
    __device__ __forceinline__ void ZeroTiles() {
        VecType* values_tile  = values_tile_base_;
        int* column_idxs_tile = column_idxs_tile_base_;

        // const half kZeroValues[VecLength] = {};
        const char kZeroValues[VecLength] = {};

#pragma unrill
        for (int n_item_idx = 0; n_item_idx < kThreadItemsK_; n_item_idx++) {
            *(values_tile)      = reinterpret_cast<const VecType*>(kZeroValues)[0];
            *(column_idxs_tile) = 0;
            values_tile += BlockWidth;
            column_idxs_tile += BlockWidth;
        }
    }

    // Load Residual
    __device__ __forceinline__ void Residue(int residue) {
        VecType* values_tile  = values_tile_base_;
        int* column_idxs_tile = column_idxs_tile_base_;

#pragma unroll
        for (int n_item_idx = 0; n_item_idx < kThreadItemsK_; n_item_idx++) {
            // if (residue <= threadIdx.x) return;
            if (residue <= 0) return;
            *(values_tile)      = __ldg(values_);
            *(column_idxs_tile) = rhs_columns_ * __ldg(column_idxs_);
            //*(values_tile) = *(values_);
            //*(column_idxs_tile) = rhs_columns_ * (*(column_idxs_));

            values_ += BlockWidth;
            column_idxs_ += BlockWidth;
            values_tile += BlockWidth;
            column_idxs_tile += BlockWidth;
            residue -= BlockWidth;
        }
        asm("");  // without this, it is said that the loop cannot be unrolled.
    }
};

// 8-bit 4 warps
template <typename LoadType, typename VecType, int ValuesBlockWidth, int BlockWidth>
struct wmmaSparseTile_8b {
    const int in_warp_tid_;
    const int warp_id_;
    // The sparse matrix value array.
    const int* values_;
    // The sparse matrix column indices for each value
    const int* column_idxs_;
    int* values_tile_base_;
    // shared memory tile for sparse marix values
    int* column_idxs_tile_base_;

    // Constructor. Set the initial pointer offsets
    __device__ __forceinline__ wmmaSparseTile_8b(int row_offset_vec, int in_warp_tid, int warp_id, const VecType* __restrict__ values, const int* __restrict__ column_idxs, int* values_tile, int* column_idxs_tile)
        : in_warp_tid_(in_warp_tid), warp_id_(warp_id), values_(reinterpret_cast<const int*>(values + row_offset_vec) + in_warp_tid), column_idxs_(reinterpret_cast<const int*>(column_idxs + row_offset_vec) + in_warp_tid), values_tile_base_(reinterpret_cast<int*>(values_tile) + in_warp_tid), column_idxs_tile_base_(reinterpret_cast<int*>(column_idxs_tile) + in_warp_tid) {}

    // Load
    __device__ __forceinline__ void Load(int step) {
        int* values_tile      = values_tile_base_ + (step % 2) * ValuesBlockWidth;
        int* column_idxs_tile = column_idxs_tile_base_ + (step % 2) * BlockWidth;

        if (warp_id_ == 0 && in_warp_tid_ < ValuesBlockWidth)
            *(values_tile) = __ldg(values_);
        else if (warp_id_ == 1 && in_warp_tid_ < BlockWidth)
            *(column_idxs_tile) = __ldg(column_idxs_);
        values_ += ValuesBlockWidth;
        column_idxs_ += BlockWidth;
    }

    // Load Residual
    __device__ __forceinline__ void Residue() {
        int* values_tile      = values_tile_base_;
        int* column_idxs_tile = column_idxs_tile_base_;

        if (warp_id_ == 0 && in_warp_tid_ < ValuesBlockWidth)
            *(values_tile) = __ldg(values_);
        else if (warp_id_ == 1 && in_warp_tid_ < BlockWidth)
            *(column_idxs_tile) = __ldg(column_idxs_);
        asm("");  // without this, it is said that the loop cannot be unrolled.
    }
};

// 4-bit 2 warps
template <typename LoadType, typename VecType, int ValuesBlockWidth, int BlockWidth>
struct wmmaSparseTile_4b {
    const int in_warp_tid_;
    const int warp_id_;
    // The sparse matrix value array.
    const int* values_;
    // The sparse matrix column indices for each value
    const int* column_idxs_;
    int* values_tile_base_;
    // shared memory tile for sparse marix values
    int* column_idxs_tile_base_;

    // Constructor. Set the initial pointer offsets
    __device__ __forceinline__ wmmaSparseTile_4b(int row_offset_vec, int in_warp_tid, int warp_id, const VecType* __restrict__ values, const int* __restrict__ column_idxs, int* values_tile, int* column_idxs_tile)
        : in_warp_tid_(in_warp_tid), warp_id_(warp_id), values_(reinterpret_cast<const int*>(values + row_offset_vec) + in_warp_tid), column_idxs_(reinterpret_cast<const int*>(column_idxs + row_offset_vec) + in_warp_tid), values_tile_base_(reinterpret_cast<int*>(values_tile) + in_warp_tid), column_idxs_tile_base_(reinterpret_cast<int*>(column_idxs_tile) + in_warp_tid) {}

    // Load
    __device__ __forceinline__ void Load(int step) {
        int* values_tile      = values_tile_base_ + (step % 2) * ValuesBlockWidth;
        int* column_idxs_tile = column_idxs_tile_base_ + (step % 2) * BlockWidth;

        if (warp_id_ == 0 && in_warp_tid_ < ValuesBlockWidth)
            *(values_tile) = __ldg(values_);
        else if (in_warp_tid_ < BlockWidth)
            *(column_idxs_tile) = __ldg(column_idxs_);
        values_ += ValuesBlockWidth;
        column_idxs_ += BlockWidth;
    }

    // Load Residual
    __device__ __forceinline__ void Residue() {
        int* values_tile      = values_tile_base_;
        int* column_idxs_tile = column_idxs_tile_base_;
        if (warp_id_ == 0 && in_warp_tid_ < ValuesBlockWidth)
            *(values_tile) = __ldg(values_);
        else if (in_warp_tid_ < BlockWidth)
            *(column_idxs_tile) = __ldg(column_idxs_);
        asm("");  // without this, it is said that the loop cannot be unrolled.
    }
};

template <typename LoadType, typename VecType, int ValuesBlockWidth, int BlockWidth>
struct wmmaSparseTile_8b4b {
    const int in_warp_tid_;
    const int warp_id_;
    // The sparse matrix value array.
    const int* values_;
    // The sparse matrix column indices for each value
    const int* column_idxs_;
    int* values_tile_base_;
    // shared memory tile for sparse marix values
    int* column_idxs_tile_base_;

    // Constructor. Set the initial pointer offsets
    __device__ __forceinline__ wmmaSparseTile_8b4b(int row_offset_vec, int in_warp_tid, int warp_id, const VecType* __restrict__ values, const int* __restrict__ column_idxs, int* values_tile, int* column_idxs_tile)
        : in_warp_tid_(in_warp_tid), warp_id_(warp_id), values_(reinterpret_cast<const int*>(values + row_offset_vec) + in_warp_tid), column_idxs_(reinterpret_cast<const int*>(column_idxs + row_offset_vec) + in_warp_tid), values_tile_base_(reinterpret_cast<int*>(values_tile) + in_warp_tid), column_idxs_tile_base_(reinterpret_cast<int*>(column_idxs_tile) + in_warp_tid) {}

    // Load
    __device__ __forceinline__ void Load(int step) {
        int* values_tile      = values_tile_base_ + (step % 2) * ValuesBlockWidth;
        int* column_idxs_tile = column_idxs_tile_base_ + (step % 2) * BlockWidth;

        if (warp_id_ == 0 && in_warp_tid_ < ValuesBlockWidth)
            *(values_tile) = __ldg(values_);
        else if (in_warp_tid_ < BlockWidth)
            *(column_idxs_tile) = __ldg(column_idxs_);
        values_ += ValuesBlockWidth;
        column_idxs_ += BlockWidth;
    }

    // Load Residual
    __device__ __forceinline__ void Residue() {
        int* values_tile      = values_tile_base_;
        int* column_idxs_tile = column_idxs_tile_base_;
        if (warp_id_ == 0 && in_warp_tid_ < ValuesBlockWidth)
            *(values_tile) = __ldg(values_);
        else if (in_warp_tid_ < BlockWidth)
            *(column_idxs_tile) = __ldg(column_idxs_);
        asm("");  // without this, it is said that the loop cannot be unrolled.
    }
};

template <typename LoadType, typename VecType, int ValuesBlockWidth, int BlockWidth>
struct wmmaSparseTile_12b4b2v {
    const int in_warp_tid_;
    const int warp_id_;
    // The sparse matrix value array.
    const int* values_;
    // The sparse matrix column indices for each value
    const int* column_idxs_;
    int* values_tile_base_;
    // shared memory tile for sparse marix values
    int* column_idxs_tile_base_;

    // Constructor. Set the initial pointer offsets
    __device__ __forceinline__ wmmaSparseTile_12b4b2v(int row_offset_vec, int in_warp_tid, int warp_id, const VecType* __restrict__ values, const int* __restrict__ column_idxs, int* values_tile, int* column_idxs_tile)
        : in_warp_tid_(in_warp_tid), warp_id_(warp_id), values_(reinterpret_cast<const int*>(values + row_offset_vec) + in_warp_tid), column_idxs_(reinterpret_cast<const int*>(column_idxs + row_offset_vec) + in_warp_tid), values_tile_base_(reinterpret_cast<int*>(values_tile) + in_warp_tid), column_idxs_tile_base_(reinterpret_cast<int*>(column_idxs_tile) + in_warp_tid) {}

    // Load
    __device__ __forceinline__ void Load(int step) {
        int* values_tile      = values_tile_base_ + (step % 2) * ValuesBlockWidth;
        int* column_idxs_tile = column_idxs_tile_base_ + (step % 2) * BlockWidth;

        if (warp_id_ == 0)
            *(values_tile) = __ldg(values_);
        else if (warp_id_ == 1)
            *(column_idxs_tile) = __ldg(column_idxs_);
        values_ += ValuesBlockWidth;
        column_idxs_ += BlockWidth;
    }

    // Load Residual
    __device__ __forceinline__ void Residue() {
        int* values_tile      = values_tile_base_;
        int* column_idxs_tile = column_idxs_tile_base_;
        if (warp_id_ == 0)
            *(values_tile) = __ldg(values_);
        else if (warp_id_ == 1)
            *(column_idxs_tile) = __ldg(column_idxs_);
        asm("");  // without this, it is said that the loop cannot be unrolled.
    }
};

template <typename LoadType, typename VecType, int ValuesBlockWidth, int BlockWidth>
struct wmmaSparseTile_12b4b4v {
    const int lane_id_;
    // The sparse matrix value array.
    const int* values_;
    // The sparse matrix column indices for each value
    const int* column_idxs_;
    int* values_tile_base_;
    // shared memory tile for sparse marix values
    int* column_idxs_tile_base_;

    // Constructor. Set the initial pointer offsets
    __device__ __forceinline__ wmmaSparseTile_12b4b4v(int row_offset_vec, int lane_id, const VecType* __restrict__ values, const int* __restrict__ column_idxs, int* values_tile, int* column_idxs_tile)
        : lane_id_(lane_id), values_(reinterpret_cast<const int*>(values + row_offset_vec) + lane_id), column_idxs_(reinterpret_cast<const int*>(column_idxs + row_offset_vec) + lane_id), values_tile_base_(reinterpret_cast<int*>(values_tile) + lane_id), column_idxs_tile_base_(reinterpret_cast<int*>(column_idxs_tile) + lane_id) {}

    // Load
    __device__ __forceinline__ void Load(int step) {
        int* values_tile      = values_tile_base_ + (step % 2) * ValuesBlockWidth;
        int* column_idxs_tile = column_idxs_tile_base_ + (step % 2) * BlockWidth;

        if (lane_id_ < ValuesBlockWidth) *(values_tile) = __ldg(values_);
        if (lane_id_ < BlockWidth) *(column_idxs_tile) = __ldg(column_idxs_);
        values_ += ValuesBlockWidth;
        column_idxs_ += BlockWidth;
    }

    // Load Residual
    __device__ __forceinline__ void Residue() {
        int* values_tile      = values_tile_base_;
        int* column_idxs_tile = column_idxs_tile_base_;
        if (lane_id_ < ValuesBlockWidth) *(values_tile) = __ldg(values_);
        if (lane_id_ < BlockWidth) *(column_idxs_tile) = __ldg(column_idxs_);
        asm("");  // without this, it is said that the loop cannot be unrolled.
    }
};

template <typename LoadType, typename VecType, int ValuesBlockWidth, int RoundValuesBlockWidth, int BlockWidth>
struct wmmaSparseTile_12b4b8v {
    const int lane_id_;
    const int lane_size_;
    // The sparse matrix value array.
    const int* values_;
    // The sparse matrix column indices for each value
    const int* column_idxs_;
    int* values_tile_base_;
    // shared memory tile for sparse marix values
    int* column_idxs_tile_base_;

    // Constructor. Set the initial pointer offsets
    __device__ __forceinline__ wmmaSparseTile_12b4b8v(int row_offset_vec, int lane_id, int lane_size, const VecType* __restrict__ values, const int* __restrict__ column_idxs, int* values_tile, int* column_idxs_tile)
        : lane_id_(lane_id),
          lane_size_(lane_size),
          values_(reinterpret_cast<const int*>(values + row_offset_vec * 2) + lane_id),  // scale = 2
          column_idxs_(reinterpret_cast<const int*>(column_idxs + row_offset_vec) + lane_id - (ValuesBlockWidth - lane_size)),
          values_tile_base_(reinterpret_cast<int*>(values_tile) + lane_id),
          column_idxs_tile_base_(reinterpret_cast<int*>(column_idxs_tile) + lane_id - (ValuesBlockWidth - lane_size)) {}

    // Load
    __device__ __forceinline__ void Load(int step) {
        int* values_tile      = values_tile_base_ + (step % 2) * ValuesBlockWidth;
        int* column_idxs_tile = column_idxs_tile_base_ + (step % 2) * BlockWidth;

        // if(lane_id_ < ValuesBlockWidth)
        *(values_tile) = __ldg(values_);
        if (lane_id_ + lane_size_ < ValuesBlockWidth)
            *(values_tile + lane_size_) = __ldg(values_ + lane_size_);
        else
            *(column_idxs_tile) = __ldg(column_idxs_);
        values_ += RoundValuesBlockWidth;
        column_idxs_ += BlockWidth;
    }

    // Load Residual
    __device__ __forceinline__ void Residue() {
        int* values_tile      = values_tile_base_;
        int* column_idxs_tile = column_idxs_tile_base_;
        *(values_tile)        = __ldg(values_);
        if (lane_id_ + lane_size_ < ValuesBlockWidth)
            *(values_tile + lane_size_) = __ldg(values_ + lane_size_);
        else
            *(column_idxs_tile) = __ldg(column_idxs_);
        asm("");  // without this, it is said that the loop cannot be unrolled.
    }
};

template <typename LoadType, typename VecType, int ValuesBlockWidth, int BlockWidth>
struct wmmaSparseTile_16b4b4v {
    const int lane_id_;
    // The sparse matrix value array.
    const int* values_;
    // The sparse matrix column indices for each value
    const int* column_idxs_;
    int* values_tile_base_;
    // shared memory tile for sparse marix values
    int* column_idxs_tile_base_;

    // Constructor. Set the initial pointer offsets
    __device__ __forceinline__ wmmaSparseTile_16b4b4v(int row_offset_vec, int lane_id, const VecType* __restrict__ values, const int* __restrict__ column_idxs, int* values_tile, int* column_idxs_tile)
        : lane_id_(lane_id), values_(reinterpret_cast<const int*>(values + row_offset_vec) + lane_id), column_idxs_(reinterpret_cast<const int*>(column_idxs + row_offset_vec) + lane_id), values_tile_base_(reinterpret_cast<int*>(values_tile) + lane_id), column_idxs_tile_base_(reinterpret_cast<int*>(column_idxs_tile) + lane_id) {}

    // Load
    __device__ __forceinline__ void Load(int step) {
        int* values_tile      = values_tile_base_ + (step % 2) * ValuesBlockWidth;
        int* column_idxs_tile = column_idxs_tile_base_ + (step % 2) * BlockWidth;

        *(values_tile) = __ldg(values_);
        if (lane_id_ < BlockWidth) *(column_idxs_tile) = __ldg(column_idxs_);
        values_ += ValuesBlockWidth;
        column_idxs_ += BlockWidth;
    }

    // Load Residual
    __device__ __forceinline__ void Residue() {
        int* values_tile      = values_tile_base_;
        int* column_idxs_tile = column_idxs_tile_base_;
        *(values_tile)        = __ldg(values_);
        if (lane_id_ < BlockWidth) *(column_idxs_tile) = __ldg(column_idxs_);
        asm("");  // without this, it is said that the loop cannot be unrolled.
    }
};

template <typename LoadType, typename VecType, int ValuesBlockWidth, int BlockWidth>
struct wmmaSparseTile_16b4b8v {
    const int lane_id_;
    const int lane_size_;
    // The sparse matrix value array.
    const int* values_;
    // The sparse matrix column indices for each value
    const int* column_idxs_;
    int* values_tile_base_;
    // shared memory tile for sparse marix values
    int* column_idxs_tile_base_;

    // Constructor. Set the initial pointer offsets
    __device__ __forceinline__ wmmaSparseTile_16b4b8v(int row_offset_vec, int lane_id, int lane_size, const VecType* __restrict__ values, const int* __restrict__ column_idxs, int* values_tile, int* column_idxs_tile)
        : lane_id_(lane_id),
          lane_size_(lane_size),
          values_(reinterpret_cast<const int*>(values + row_offset_vec * 2) + lane_id),  // scale = 2
          column_idxs_(reinterpret_cast<const int*>(column_idxs + row_offset_vec) + lane_id),
          values_tile_base_(reinterpret_cast<int*>(values_tile) + lane_id),
          column_idxs_tile_base_(reinterpret_cast<int*>(column_idxs_tile) + lane_id) {}

    // Load
    __device__ __forceinline__ void Load(int step) {
        int* values_tile      = values_tile_base_ + (step % 2) * ValuesBlockWidth;
        int* column_idxs_tile = column_idxs_tile_base_ + (step % 2) * BlockWidth;

        *(values_tile)              = __ldg(values_);
        *(values_tile + lane_size_) = __ldg(values_ + lane_size_);
        if (lane_id_ < BlockWidth) *(column_idxs_tile) = __ldg(column_idxs_);
        values_ += ValuesBlockWidth;
        column_idxs_ += BlockWidth;
    }

    // Load Residual
    __device__ __forceinline__ void Residue() {
        int* values_tile            = values_tile_base_;
        int* column_idxs_tile       = column_idxs_tile_base_;
        *(values_tile)              = __ldg(values_);
        *(values_tile + lane_size_) = __ldg(values_ + lane_size_);
        if (lane_id_ < BlockWidth) *(column_idxs_tile) = __ldg(column_idxs_);
        asm("");  // without this, it is said that the loop cannot be unrolled.
    }
};

template <typename LoadType, typename VecType, int ValuesBlockWidth, int BlockWidth>
struct wmmaSparseTile_8b4b8v {
    const int lane_id_;
    // The sparse matrix value array.
    const int* values_;
    // The sparse matrix column indices for each value
    const int* column_idxs_;
    int* values_tile_base_;
    // shared memory tile for sparse marix values
    int* column_idxs_tile_base_;

    // Constructor. Set the initial pointer offsets
    __device__ __forceinline__ wmmaSparseTile_8b4b8v(int row_offset_vec, int lane_id, const VecType* __restrict__ values, const int* __restrict__ column_idxs, int* values_tile, int* column_idxs_tile)
        : lane_id_(lane_id), values_(reinterpret_cast<const int*>(values + row_offset_vec) + lane_id), column_idxs_(reinterpret_cast<const int*>(column_idxs + row_offset_vec) + lane_id), values_tile_base_(reinterpret_cast<int*>(values_tile) + lane_id), column_idxs_tile_base_(reinterpret_cast<int*>(column_idxs_tile) + lane_id) {}

    // Load
    __device__ __forceinline__ void Load(int step) {
        int* values_tile      = values_tile_base_ + (step % 2) * ValuesBlockWidth;
        int* column_idxs_tile = column_idxs_tile_base_ + (step % 2) * BlockWidth;

        if (lane_id_ < ValuesBlockWidth) *(values_tile) = __ldg(values_);
        if (lane_id_ < BlockWidth) *(column_idxs_tile) = __ldg(column_idxs_);
        values_ += ValuesBlockWidth;
        column_idxs_ += BlockWidth;
    }

    // Load Residual
    __device__ __forceinline__ void Residue() {
        int* values_tile      = values_tile_base_;
        int* column_idxs_tile = column_idxs_tile_base_;

        if (lane_id_ < ValuesBlockWidth) *(values_tile) = __ldg(values_);
        if (lane_id_ < BlockWidth) *(column_idxs_tile) = __ldg(column_idxs_);
        asm("");  // without this, it is said that the loop cannot be unrolled.
    }
};

// 4 warps
// TODO: Same as wmmaSparseTile_8b?
template <typename LoadType, typename VecType, int ValuesBlockWidth, int BlockWidth>
struct wmmaSparseTile_16b8b {
    const int in_warp_tid_;
    const int warp_id_;
    // The sparse matrix value array.
    const int* values_;
    // The sparse matrix column indices for each value
    const int* column_idxs_;
    int* values_tile_base_;
    // shared memory tile for sparse marix values
    int* column_idxs_tile_base_;

    // Constructor. Set the initial pointer offsets
    __device__ __forceinline__ wmmaSparseTile_16b8b(int row_offset_vec, int in_warp_tid, int warp_id, const VecType* __restrict__ values, const int* __restrict__ column_idxs, int* values_tile, int* column_idxs_tile)
        : in_warp_tid_(in_warp_tid), warp_id_(warp_id), values_(reinterpret_cast<const int*>(values + row_offset_vec) + in_warp_tid), column_idxs_(reinterpret_cast<const int*>(column_idxs + row_offset_vec) + in_warp_tid), values_tile_base_(reinterpret_cast<int*>(values_tile) + in_warp_tid), column_idxs_tile_base_(reinterpret_cast<int*>(column_idxs_tile) + in_warp_tid) {}

    // Load
    __device__ __forceinline__ void Load(int step) {
        int* values_tile      = values_tile_base_ + (step % 2) * ValuesBlockWidth;
        int* column_idxs_tile = column_idxs_tile_base_ + (step % 2) * BlockWidth;

        if (warp_id_ == 0 && in_warp_tid_ < ValuesBlockWidth)
            *(values_tile) = __ldg(values_);
        else if (warp_id_ == 1 && in_warp_tid_ < BlockWidth)
            *(column_idxs_tile) = __ldg(column_idxs_);
        values_ += ValuesBlockWidth;
        column_idxs_ += BlockWidth;
    }

    // Load Residual
    __device__ __forceinline__ void Residue() {
        int* values_tile      = values_tile_base_;
        int* column_idxs_tile = column_idxs_tile_base_;

        if (warp_id_ == 0 && in_warp_tid_ < ValuesBlockWidth)
            *(values_tile) = __ldg(values_);
        else if (warp_id_ == 1 && in_warp_tid_ < BlockWidth)
            *(column_idxs_tile) = __ldg(column_idxs_);
        asm("");  // without this, it is said that the loop cannot be unrolled.
    }
};

// 4 warps
// TODO: Same as wmmaSparseTile_8b?
template <typename LoadType, typename VecType, int ValuesBlockWidth, int BlockWidth>
struct wmmaSparseTile_16b8b8v {
    const int lane_id_;
    // The sparse matrix value array.
    const int* values_;
    // The sparse matrix column indices for each value
    const int* column_idxs_;
    int* values_tile_base_;
    // shared memory tile for sparse marix values
    int* column_idxs_tile_base_;

    // Constructor. Set the initial pointer offsets
    __device__ __forceinline__ wmmaSparseTile_16b8b8v(int row_offset_vec, int lane_id, const VecType* __restrict__ values, const int* __restrict__ column_idxs, int* values_tile, int* column_idxs_tile)
        : lane_id_(lane_id),
          values_(reinterpret_cast<const int*>(values + row_offset_vec * 2) + lane_id),  // scaleA = 2
          values_tile_base_(reinterpret_cast<int*>(values_tile) + lane_id),
          column_idxs_(reinterpret_cast<const int*>(column_idxs + row_offset_vec) + lane_id - ValuesBlockWidth),
          column_idxs_tile_base_(reinterpret_cast<int*>(column_idxs_tile) + lane_id - ValuesBlockWidth) {}

    // Load
    __device__ __forceinline__ void Load(int step) {
        int* values_tile      = values_tile_base_ + (step % 2) * ValuesBlockWidth;
        int* column_idxs_tile = column_idxs_tile_base_ + (step % 2) * BlockWidth;

        if (lane_id_ < ValuesBlockWidth)
            *(values_tile) = __ldg(values_);
        else if ((lane_id_ - ValuesBlockWidth) < BlockWidth)
            *(column_idxs_tile) = __ldg(column_idxs_);
        values_ += ValuesBlockWidth;
        column_idxs_ += BlockWidth;
    }

    // Load Residual
    __device__ __forceinline__ void Residue() {
        int* values_tile      = values_tile_base_;
        int* column_idxs_tile = column_idxs_tile_base_;

        if (lane_id_ < ValuesBlockWidth)
            *(values_tile) = __ldg(values_);
        else if ((lane_id_ - ValuesBlockWidth) < BlockWidth)
            *(column_idxs_tile) = __ldg(column_idxs_);
        asm("");  // without this, it is said that the loop cannot be unrolled.
    }
};
}  // namespace spmm
#endif

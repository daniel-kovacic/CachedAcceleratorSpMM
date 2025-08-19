#ifndef TRUNCATE_PACK_H
#define TRUNCATE_PACK_H

namespace truncate_pack {
    cudaError_t truncateAndPack(int* input_array, int* output_array, int initial_precision, int target_precision, long size, float scale, float offset);
}

#endif

#include "truncate_pack.cuh"

namespace truncate_pack {

#include <stdio.h> 

__global__ void truncateAndPack_kernel(
    unsigned int* input_array,
    int* output_array,
    int initial_precision,
    int target_precision,
    long output_size,
    int elements_per_thread,
    float scale,
    float offset
) {
    int output_index = blockIdx.x * blockDim.x + threadIdx.x;
    int input_index = output_index * elements_per_thread;

    if (output_index >= output_size)
        return;
    

    int mask = ((1 << target_precision) - 1);
    int packed_value = 0;


    for (int i = 0; i < elements_per_thread; i++) {
        int input_value = input_array[input_index + i];
        float scaled = input_value * scale + offset;
        int quantized = roundf(scaled);
        int masked = quantized & mask;
        int shifted = masked << (target_precision * i);

        

        packed_value |= shifted;
    }



    output_array[output_index] = packed_value;
}

cudaError_t truncateAndPack(
    int* input_array,
    int* output_array,
    int initial_precision,
    int target_precision,
    long size,
    float scale,
    float offset
) {
    int elements_per_thread = initial_precision / target_precision;
    long total_number_of_elements = size / elements_per_thread;
    int thread_block_size = 512;
    int number_of_blocks = (total_number_of_elements + thread_block_size - 1) / thread_block_size;


    truncateAndPack_kernel<<<number_of_blocks, thread_block_size>>>(
        reinterpret_cast<unsigned int*>(input_array),
        output_array,
        initial_precision,
        target_precision,
        total_number_of_elements,
        elements_per_thread,
        scale,
        offset
    );

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        printf("CUDA error: %s\n", cudaGetErrorString(err));
    }

    return err;
}

}
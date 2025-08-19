import time
import torch
import random
import sys



def smtx_file_to_torch_sparse_tensor(filename, value_max=15):
    """
    Converts a CSR-like .smtx file into a PyTorch sparse COO tensor.
    
    File format:
        Line 1: n_rows,n_cols,nnz
        Line 2: row_offsets (space-separated, length = n_rows + 1)
        Line 3: col_indices (space-separated, length = nnz)
    
    Args:
        filename (str): Path to the .smtx file.
        value_max (int): Maximum random value (inclusive), default is 15.
    
    Returns:
        torch.sparse_coo_tensor with int32 values.
    """
    with open(filename, 'r') as f:
        lines = [line.strip() for line in f if line.strip()]

    n_rows, n_cols, nnz = map(int, lines[0].split(','))

    row_offsets = list(map(int, lines[1].split()))
    if len(row_offsets) != n_rows + 1:
        raise ValueError("Row offsets length must be n_rows + 1.")

    col_indices = list(map(int, lines[2].split()))
    if len(col_indices) != nnz:
        raise ValueError("Column indices length must equal nnz.")

    row_indices = []
    for row in range(n_rows):
        start = row_offsets[row]
        end = row_offsets[row + 1]
        row_indices.extend([row] * (end - start))

    if len(row_indices) != nnz:
        raise ValueError("Expanded row indices length doesn't match nnz.")

    indices = torch.tensor([row_indices, col_indices], dtype=torch.int32)

    values = torch.randint(0, value_max + 1, (nnz,), dtype=torch.int32)

    sparse_tensor = torch.sparse_coo_tensor(indices, values, size=(n_rows, n_cols), dtype=torch.int32)

    return sparse_tensor

def benchmark_spmm_operations(spmm_fun):
    for _ in range(20):
        spmm_fun
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)

    torch.cuda.synchronize()
    wall_start = time.time()
    start_event.record()

    nmbr_of_runs = 50
    for _ in range(nmbr_of_runs):
        spmm_fun()

    end_event.record()
    torch.cuda.synchronize()
    wall_end = time.time()

    cuda_time = start_event.elapsed_time(end_event)/nmbr_of_runs
    wall_time = (wall_end - wall_start) * 1000/nmbr_of_runs

    return cuda_time, wall_time

import torch
import magicube_cuda
import importlib
importlib.reload(magicube_cuda)

def quantize_to_4bit(tensor, scale=15.0):
    """Quantize tensor values to 4-bit integers (0-15 range)"""
    scaled = (tensor.float() / scale * 15.0).round().clamp(0, 15)
    return scaled.to(torch.int32)



def main():
    filename = sys.argv[1]
    wall_start = time.time()
    sparse_tensor_quantized = smtx_file_to_torch_sparse_tensor(filename)
    dense_tensor = torch.randint(0, 15, (sparse_tensor_quantized.shape[1], 128), dtype=torch.int32)
    dense_tensor_quantized = quantize_to_4bit(dense_tensor).to("cuda")
    wall_end = time.time()
    print(f"Full initial matrix construction: {(wall_end-wall_start)*1000} ms")

    vec_length = 2       
    precisionA = 4       
    precisionB = 4      
    wall_start = time.time()
    adapter = magicube_cuda.MagicubeTorchAdapter(sparse_tensor_quantized, vec_length, precisionA, precisionB)
    wall_end = time.time()
    print(f"Full Preprocessing time for Magicube: {(wall_end-wall_start)*1000}")
    result = adapter.forward_Spmm(dense_tensor_quantized, precisionB, True)


    print("\nCustom CUDA SPMM result:")
    
    sparse_tensor_quantized = sparse_tensor_quantized.coalesce()
    sparse_tensor_float = torch.sparse_coo_tensor(sparse_tensor_quantized._indices(), sparse_tensor_quantized.values().to(dtype=torch.float32), sparse_tensor_quantized.size())
    dense_tensor_float = dense_tensor.float().to("cuda")
    sparse_tensor_float = sparse_tensor_float.to("cuda")

    sparse_tensor_float = sparse_tensor_float.coalesce().to_sparse_csr().cuda()
    torch_result = torch.sparse.mm(sparse_tensor_float, dense_tensor_float)

    result_float = result.float()

    cuda_time_magicube, wall_time_magicube = benchmark_spmm_operations(lambda: adapter.forward_Spmm(dense_tensor_quantized, precisionB, True))


    torch.cuda.synchronize()

    
    cuda_time_tensorflow, wall_time_tensorflow = benchmark_spmm_operations(lambda: torch.sparse.mm(sparse_tensor_float, dense_tensor_float))
    print(f"timing magicube: walltime: {wall_time_magicube} ms, cuda_time:{cuda_time_magicube} ms")
    print(f"timing pytorch: walltime: {wall_time_tensorflow} ms, cuda_time:{cuda_time_tensorflow} ms")

if __name__ == "__main__":
    main()

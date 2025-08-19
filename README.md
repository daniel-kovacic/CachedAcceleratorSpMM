
# CachedMagicubeSpMM

**CachedMagicubeSpMM** provides a high-performance and easy-to-use interface to [Magicube](https://github.com/ParCIS/Magicube), a quantized sparse matrix library using NVIDIA tensor cores. 
This Repository provides a simplified interface for Magicubes quantized sparse matrix matrix multiplication implementation.
It provides benchmarking C++ code as well as a pytorch binding to facilitate Magicubes usage.
It is specifically designed for **workloads where the sparse matrix is reused across many multiplications**, a common scenario in **quantized inference** (e.g., transformer models) and **graph neural networks (GNNs)**.

Magicube itself is based on the SC'22 paper:

> **Efficient Quantized Sparse Matrix Operations on Tensor Cores**  
> Shigang Li, Kazuki Osawa, Torsten Hoefler  
> *SC 2022 – International Conference for High Performance Computing, Networking, Storage and Analysis*  
> IEEE Press, Article 37, Dallas, Texas  
> ISBN: 9784665454445

The paper and the associated Github repository provides additional documentation about the functionality of Magicubes SpMM implementation.

> This repository is **not affiliated with the original Magicube authors**, but builds on their work to create a developer-friendly interface.

---

## What use cases was this library developed for

- **Caching the sparse matrix in GPU memory**, in a format optimized for Magicube.
- **Handling quantization and packing** of the dense matrix at runtime.
- **Accepting `int32` dense matrices already on the GPU**, making it suitable for chaining multiple SpMM operations (the output of Magicube is `int32`).
- Providing a **C++ wrapper (`CachedSpMM`)** to abstract Magicube’s low-level interface.
- Enabling **PyTorch integration** for easy use in ML pipelines.


---

## Design Overview

This project assumes the following usage model:

- The **sparse matrix** is used repeatedly and loaded once into GPU memory.
- The **dense matrix** (RHS) changes in each iteration.
- **Dense matrix is already in GPU memory and in `int32` format**, matching the output of previous SpMM operations, enabling fast pipeline execution.
- Sparse matrix is provided in **BCSR format** or as **Sparse Pytorch Tensor**, and converted to Magicube’s **SR-BCSR format**.
- Dense matrices are **truncated, scaled, and offset-adjusted (zero-point)** using a lightweight custom CUDA kernel.

---

## Components

### `CachedSpMM` (C++)

A facade class for Magicube’s low-level interface. It:

- Accepts a matrix in BCSR format and converts it to Magicube’s **SR-BCSR** format.
- Uses custom kernels to pack the dense RHS matrix (supports quantization and zero-point shifting).
- Assumes RHS is `int32` and already resides on the GPU (ideal for chaining).

### `csr_utils`

Utility functions to:

- Convert between **standard CSR and Magicube CSR** achieving structured sparsity using 0 padding.
- Apply **structured sparsity** by inserting zeros as needed for vector alignment.
- Use **OpenMP** for efficient preprocessing.

### `MagicubeAdapter` (Python)

- Wraps the `CachedSpMM` class in a Python interface.
- Accepts **PyTorch sparse and dense tensors**.
- Handles format conversion, memory allocation, and GPU kernel invocation.
- Enables easy benchmarking and experimentation in ML workflows.

---

## Benchmarks

### C++ Benchmarks
To facilitate benchmarking and comparison three c++ executibles are included which take .smtx files as input.

#### cuSPARSE

```bash
./benchmark_cusparse <sparse_matrix.smtx> <rhs_columns> <vec_length>
```

#### cuBLAS

```bash
./benchmark_cublas <sparse_matrix.smtx> <rhs_columns> <vec_length>
```

#### Magicube

```bash
./benchmark_magicube <sparse_matrix.smtx> <rhs_columns> <vec_length> <enable_sort> <verify_result> <precision_A> <precision_B>
```

* `rhs_columns`: Must be a multiple of 128 (Magicube requirement).
* `vec_length`: Determines block size and structured sparsity level.
* `enable_sort`: 1 to sort rows (may improve performance), 0 to skip.
* `verify_result`: 1 to compare output to cuSPARSE, 0 to skip validation.
* `precision_A`, `precision_B`: Precisions for sparse and dense matrices restricted to int4, int8 or int16. Generally mixed precisionbut with `precision_ B` restricted to be smaller

### Python Benchmark

```bash
python benchmark.py
```

Runs SpMM using:

* Magicube (via `MagicubeAdapter`)
* PyTorch’s default SpMM (likely backed by cuSPARSE)

Compares execution time and validates correctness.

---

## Getting Started

### Requirements

* CUDA 11.8+ 
* C++11 compiler
* Python 3.8+
* PyTorch (version compatible with your CUDA setup)
* As the Magicube code uses 
* Only tested on A100

Install Python dependencies:


### Building

#### Makefile
For building the C++ benchmarking executibles a Makefile is provided. If a different GPU than A100 is tested the Makefile needs to be adjusted accordingly. 

### Building PyTorch Module

To build the custom PyTorch CUDA extension:

1. **Install requirements**  
   ```bash
   pip install -r requirements.txt
   ```

2. **Compile the module**

   ```bash
   python setup.py build_ext --inplace
   ```

A simple benchmarking script is provided in **`benchmark_spmm_pytorch.py`**.  
It takes as input a `.smtx` file (sparse matrix format) and performs an **SpMM** (sparse × dense matrix multiplication) with a dense tensor of size **N=128**.  
This script demonstrates how to run the compiled PyTorch extension in practice.


---



## Acknowledgements
I’d like to thank Samir Moustafa for his guidance and continuous feedback during the project, and Professor Gansterer for his supervision and support.

This project is based on the [Magicube library](https://github.com/ParCIS/Magicube), developed by:

> **Efficient Quantized Sparse Matrix Operations on Tensor Cores**
> Shigang Li, Kazuki Osawa, Torsten Hoefler
> SC'22 – Article 37, IEEE Press
> Dallas, Texas



from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension
import os
from setuptools import setup
from torch.utils.cpp_extension import CppExtension, BuildExtension

current_dir = os.path.dirname(os.path.abspath(__file__))

ext_modules = [
    CUDAExtension(
        name='magicube_cuda',
        sources=[
            'src/pytorch_binding/magicube_torch_adapter.cpp',
            'src/wmma_spmm.cu',
            'src/magicube_spmm_facade/crs_structs.cpp',
            'src/benchmarking/spmm_class_benchmark.cpp',
            'src/truncate_pack.cu'
        ],
        include_dirs=[
            os.path.join(current_dir, 'include'),
        ],
        extra_compile_args={
            'cxx': ['-O3', '-fopenmp'],
            'nvcc': [
                '-O3',
                '-arch=sm_80',
                '-lineinfo',
                '-g',
                '-lcublas',
                '-lcusparse',
            ]
        },
        libraries=['cublas', 'cusparse'],
    )
]

setup(
    name='magicube_cuda',
    ext_modules=ext_modules,
    cmdclass={'build_ext': BuildExtension}
)
# CUDA Compiler
NVCC = nvcc

# Directories
DIR_BENCHMARK= benchmarking
DIR_MAGICUBE_FACADE = magicube_spmm_facade
SRC_DIR = src

OBJ_DIR = bin
INC_DIR = include

INCLUDES := $(shell find include -type d)
CXXFLAGS := $(addprefix -I,$(INCLUDES))

# Compiler Flags
NVCC_FLAGS = -std=c++11 -Xcompiler -fopenmp -arch=sm_80 -lineinfo -g \
             -lcublas -lcusparse \
             $(CXXFLAGS)


SRCS := $(shell find $(SRC_DIR) -name '*.cpp')
OBJS := $(patsubst %.cpp,$(OBJ_DIR)/%.o,$(notdir $(SRCS)))


$(OBJ_DIR)/%.o : $(SRC_DIR)/%.cpp
	@mkdir -p $(dir $@)
	$(NVCC) $(NVCC_FLAGS) -x c++ -c $< -o $@

# Create bin directory
$(shell mkdir -p $(OBJ_DIR))

##################################################################
## Targets ##
##################################################################

all: cusparse_benchmark spmm_class_benchmark test_crs_conversion

cusparse_benchmark: $(OBJ_DIR)/$(DIR_BENCHMARK)/cusparse_benchmark_main.o $(OBJ_DIR)/$(DIR_BENCHMARK)/cusparse_benchmark.o $(OBJ_DIR)/$(DIR_MAGICUBE_FACADE)/crs_structs.o
	$(NVCC) $(NVCC_FLAGS) $^ -o $@

cublas_benchmark: $(OBJ_DIR)/$(DIR_MAGICUBE_FACADE)/cublas_benchmark_main.o $(OBJ_DIR)/cublas_benchmark.o
	$(NVCC) $(NVCC_FLAGS) $^ -o $@

spmm_class_benchmark: $(OBJ_DIR)/$(DIR_BENCHMARK)/spmm_class_benchmark_main.o $(OBJ_DIR)/$(DIR_BENCHMARK)/spmm_class_benchmark.o $(OBJ_DIR)/wmma_spmm.o $(OBJ_DIR)/$(DIR_MAGICUBE_FACADE)/crs_structs.o
	$(NVCC) $(NVCC_FLAGS) $^ -o $@



##################################################################
## Compilation Rules ##
##################################################################

# CUDA source files
$(OBJ_DIR)/%.o : $(SRC_DIR)/%.cu $(INC_DIR)/%.cuh
	$(NVCC) $(NVCC_FLAGS) -x cu -c $< -o $@



##################################################################
## Clean ##
##################################################################

clean:
	rm -f $(OBJ_DIR)/*.o


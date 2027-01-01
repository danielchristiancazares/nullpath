# NullPath CUDA trajectories. No external trajectory solver is required.
.PHONY: all help cuda test validate compare directions trajectories reference-data accuracy benchmark clean

ifneq ($(findstring Windows,$(MAKE_HOST)),)
OS ?= Windows_NT
endif
ifeq ($(OS),Windows_NT)
EXE := .exe
OBJ := .obj
PYTHON ?= python
else
EXE :=
OBJ := .o
PYTHON ?= python3
endif

NVCC ?= nvcc
SM ?= 89
NVFLAGS = -O3 -arch=sm_$(SM) -std=c++17 -allow-unsupported-compiler -D_USE_MATH_DEFINES
NVLIBS = -lcudart
BUILD_DIR = build
CUDA_DIR = cuda
VALIDATION_DIR = validation
TRAJECTORIES ?= $(BUILD_DIR)/trajectories$(EXE)
ENDPOINT_HEADERS = cuda/nullpath.h cuda/geokerr_motion.cuh cuda/geokerr_affine.cuh
ENDPOINT_OBJECT = $(BUILD_DIR)/geokerr_complete$(OBJ)

all: cuda
cuda: trajectories $(BUILD_DIR)/carlson_validator$(EXE) $(BUILD_DIR)/geokerr_compare$(EXE) \
      $(BUILD_DIR)/geokerr_validation$(EXE) $(BUILD_DIR)/geokerr_final_validation$(EXE)
trajectories: $(TRAJECTORIES)

help:
	@echo "make SM=80 trajectories     Build the CUDA trajectory solver"
	@echo "make SM=80 cuda             Build the solver and CUDA tests"
	@echo "make SM=80 test             Run validate, compare and directions"
	@echo "make SM=80 accuracy         Compare CUDA with Hamiltonian trajectories on Linux"
	@echo "make SM=80 benchmark        Time the kernels and host calls on the same batches"
	@echo "make SM=80 reference-data   Regenerate FLINT values for the camera and Carlson tests"
	@echo "make SM=80 clean            Remove the local build directory"

$(BUILD_DIR):
ifeq ($(OS),Windows_NT)
	@pwsh -NoProfile -Command "New-Item -ItemType Directory -Force -Path '$(BUILD_DIR)' | Out-Null"
else
	mkdir -p $(BUILD_DIR)
endif

$(ENDPOINT_OBJECT): cuda/geokerr_complete.cu $(ENDPOINT_HEADERS) | $(BUILD_DIR)
	$(NVCC) $(NVFLAGS) --fmad=false -dc $< -o $@

$(TRAJECTORIES): cuda/trajectories.cu cuda/nullpath.h $(ENDPOINT_OBJECT) | $(BUILD_DIR)
	$(NVCC) $(NVFLAGS) $< $(ENDPOINT_OBJECT) -o $@ $(NVLIBS)

$(BUILD_DIR)/geokerr_compare$(EXE): cuda/geokerr_compare.cu cuda/nullpath.h $(ENDPOINT_OBJECT) | $(BUILD_DIR)
	$(NVCC) $(NVFLAGS) $< $(ENDPOINT_OBJECT) -o $@ $(NVLIBS)

$(BUILD_DIR)/carlson_validator$(EXE): $(CUDA_DIR)/carlson_combined.cu $(CUDA_DIR)/carlson_validator.cu $(CUDA_DIR)/carlson_elliptic.cu | $(BUILD_DIR)
	$(NVCC) $(NVFLAGS) -o $@ $< $(NVLIBS)

$(BUILD_DIR)/geokerr_validation$(EXE): $(CUDA_DIR)/geokerr_validation.cu $(CUDA_DIR)/geokerr_cuda.cu $(CUDA_DIR)/geokerr_motion.cuh $(CUDA_DIR)/geokerr_batch.cuh | $(BUILD_DIR)
	$(NVCC) $(NVFLAGS) -o $@ $(filter %.cu,$^) $(NVLIBS)

$(BUILD_DIR)/geokerr_final_validation$(EXE): $(CUDA_DIR)/geokerr_validation.cu $(CUDA_DIR)/geokerr_improved.cu $(CUDA_DIR)/geokerr_motion.cuh $(CUDA_DIR)/geokerr_batch.cuh | $(BUILD_DIR)
	$(NVCC) $(NVFLAGS) -DSOLVER=geokerr_improved_batch -o $@ $(filter %.cu,$^) $(NVLIBS)

$(BUILD_DIR)/libgeokerr_cuda.so: $(CUDA_DIR)/geokerr_complete.cu $(ENDPOINT_HEADERS) | $(BUILD_DIR)
	$(NVCC) $(NVFLAGS) --fmad=false -rdc=true -shared -Xcompiler -fPIC $< -o $@

accuracy: $(BUILD_DIR)/libgeokerr_cuda.so
	$(PYTHON) $(VALIDATION_DIR)/accuracy.py

$(BUILD_DIR)/benchmark$(OBJ): tests/benchmark.cu cuda/geokerr_complete.cu $(ENDPOINT_HEADERS) | $(BUILD_DIR)
	$(NVCC) $(NVFLAGS) --fmad=false -dc $< -o $@

$(BUILD_DIR)/benchmark$(EXE): $(BUILD_DIR)/benchmark$(OBJ)
	$(NVCC) $(NVFLAGS) $^ -o $@ $(NVLIBS)

benchmark: $(BUILD_DIR)/benchmark$(EXE)
	"$(BUILD_DIR)/benchmark$(EXE)"

validate: $(BUILD_DIR) $(BUILD_DIR)/carlson_validator$(EXE)
	@echo "Running CUDA Carlson validation..."
	cd $(BUILD_DIR) && "./carlson_validator$(EXE)"

compare: $(BUILD_DIR)/geokerr_compare$(EXE)
	cd $(BUILD_DIR) && "./geokerr_compare$(EXE)"

directions: $(BUILD_DIR)/geokerr_validation$(EXE) $(BUILD_DIR)/geokerr_final_validation$(EXE)
	cd $(BUILD_DIR) && "./geokerr_validation$(EXE)" --direction
	cd $(BUILD_DIR) && "./geokerr_final_validation$(EXE)" --direction
	cd $(BUILD_DIR) && "./geokerr_validation$(EXE)"
	cd $(BUILD_DIR) && "./geokerr_final_validation$(EXE)"

test: validate compare directions

reference-data:
	$(PYTHON) $(VALIDATION_DIR)/test_data/make_geodesic_inputs.py
	$(PYTHON) $(VALIDATION_DIR)/test_data/make_elliptic_reference.py

clean:
ifeq ($(OS),Windows_NT)
	@pwsh -NoProfile -Command "if (Test-Path -LiteralPath 'build') { Remove-Item -LiteralPath 'build' -Recurse -Force }"
else
	rm -rf $(BUILD_DIR)
endif

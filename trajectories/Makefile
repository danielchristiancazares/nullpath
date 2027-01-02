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
INCLUDES = -Iinclude -Isrc
TOOLS_DIR = ../tools
TRAJECTORIES ?= $(BUILD_DIR)/trajectories$(EXE)
ENDPOINT_HEADERS = include/nullpath.h src/motion.cuh src/affine.cuh
ENDPOINT_OBJECT = $(BUILD_DIR)/endpoints$(OBJ)

all: cuda
cuda: trajectories $(BUILD_DIR)/carlson_validator$(EXE) $(BUILD_DIR)/test_endpoints$(EXE) \
      $(BUILD_DIR)/test_directions$(EXE)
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

$(ENDPOINT_OBJECT): src/endpoints.cu $(ENDPOINT_HEADERS) | $(BUILD_DIR)
	$(NVCC) $(NVFLAGS) $(INCLUDES) --fmad=false -dc $< -o $@

$(TRAJECTORIES): src/cli.cu include/nullpath.h $(ENDPOINT_OBJECT) | $(BUILD_DIR)
	$(NVCC) $(NVFLAGS) $(INCLUDES) $< $(ENDPOINT_OBJECT) -o $@ $(NVLIBS)

$(BUILD_DIR)/test_endpoints$(EXE): tests/test_endpoints.cu include/nullpath.h $(ENDPOINT_OBJECT) | $(BUILD_DIR)
	$(NVCC) $(NVFLAGS) $(INCLUDES) $< $(ENDPOINT_OBJECT) -o $@ $(NVLIBS)

$(BUILD_DIR)/carlson_validator$(EXE): tests/test_carlson.cu ../include/nullpath/carlson.h | $(BUILD_DIR)
	$(NVCC) $(NVFLAGS) -I../include -o $@ $< $(NVLIBS)

$(BUILD_DIR)/test_directions$(EXE): tests/test_directions.cu src/motion.cuh src/batch.cuh | $(BUILD_DIR)
	$(NVCC) $(NVFLAGS) $(INCLUDES) -o $@ $< $(NVLIBS)

$(BUILD_DIR)/libnullpath.so: src/endpoints.cu $(ENDPOINT_HEADERS) | $(BUILD_DIR)
	$(NVCC) $(NVFLAGS) $(INCLUDES) --fmad=false -rdc=true -shared -Xcompiler -fPIC $< -o $@

accuracy: $(BUILD_DIR)/libnullpath.so
	$(PYTHON) validation/accuracy.py

$(BUILD_DIR)/benchmark$(OBJ): benchmarks/benchmark.cu src/endpoints.cu $(ENDPOINT_HEADERS) | $(BUILD_DIR)
	$(NVCC) $(NVFLAGS) $(INCLUDES) --fmad=false -dc $< -o $@

$(BUILD_DIR)/benchmark$(EXE): $(BUILD_DIR)/benchmark$(OBJ)
	$(NVCC) $(NVFLAGS) $^ -o $@ $(NVLIBS)

benchmark: $(BUILD_DIR)/benchmark$(EXE)
	"$(BUILD_DIR)/benchmark$(EXE)"

validate: $(BUILD_DIR) $(BUILD_DIR)/carlson_validator$(EXE)
	@echo "Running CUDA Carlson validation..."
	cd $(BUILD_DIR) && "./carlson_validator$(EXE)"

compare: $(BUILD_DIR)/test_endpoints$(EXE)
	cd $(BUILD_DIR) && "./test_endpoints$(EXE)"

directions: $(BUILD_DIR)/test_directions$(EXE)
	cd $(BUILD_DIR) && "./test_directions$(EXE)" --direction
	cd $(BUILD_DIR) && "./test_directions$(EXE)"

test: validate compare directions

reference-data:
	$(PYTHON) $(TOOLS_DIR)/make_camera_grid.py
	$(PYTHON) $(TOOLS_DIR)/make_elliptic_reference.py

clean:
ifeq ($(OS),Windows_NT)
	@pwsh -NoProfile -Command "if (Test-Path -LiteralPath 'build') { Remove-Item -LiteralPath 'build' -Recurse -Force }"
else
	rm -rf $(BUILD_DIR)
endif

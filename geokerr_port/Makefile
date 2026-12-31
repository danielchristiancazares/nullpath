# GEOKERR CUDA PORT MAKEFILE
# Builds FORTRAN reference, CUDA implementations, and validation tools

.PHONY: all clean fortran cuda test validate compare directions help ref-lib ref-lib-native reference-data accuracy

ifneq ($(findstring Windows,$(MAKE_HOST)),)
OS ?= Windows_NT
endif

# Compiler settings
FC = gfortran
# Support long fixed-form lines in legacy .f sources and default real kinds
FFLAGS = -O3 -fdefault-real-8 -fdefault-double-8 -ffixed-line-length-132

NVCC = nvcc
SM ?= 89
# _USE_MATH_DEFINES: M_PI on Windows
NVFLAGS = -O3 -arch=sm_$(SM) -std=c++17 -allow-unsupported-compiler -D_USE_MATH_DEFINES
NVLIBS = -lcudart

# Directories
BUILD_DIR = build
CUDA_DIR = cuda
REF_DIR = reference
SCRIPTS_DIR = scripts
VALIDATION_DIR = validation
REF_BUILD_DIR = $(REF_DIR)/build
REFLIB = $(REF_BUILD_DIR)/libgeokerr_ref.so

# Default target
all: fortran cuda

help:
	@echo "GEOKERR Build System"
	@echo "==================="
	@echo ""
	@echo "Targets:"
	@echo "  all        - Build FORTRAN and CUDA implementations"
	@echo "  fortran    - Build FORTRAN reference implementations"
	@echo "  ref-lib    - Build the extended precision affine reference"
	@echo "  ref-lib-native - Build the original double precision affine reference"
	@echo "  cuda       - Build CUDA implementations"
	@echo "  validate   - Compare the CUDA elliptic integrals with proven values"
	@echo "  compare    - Check orbit classes, Mino times and sky latitudes"
	@echo "  accuracy   - Compare CUDA and original Fortran with Hamilton's equations (Python and mpmath)"
	@echo "  directions - Check captures, turns and sky directions in both numerical solvers"
	@echo "  test       - Run validate, compare and directions"
	@echo "  reference-data - Ask the original GeoKerr again and check NullPath against it"
	@echo "  clean      - Clean build artifacts"
	@echo ""
	@echo "Files built in $(BUILD_DIR)/ and $(REF_BUILD_DIR)/"

# Create build directories
$(BUILD_DIR):
ifeq ($(OS),Windows_NT)
	@pwsh -NoProfile -Command "New-Item -ItemType Directory -Force -Path '$(BUILD_DIR)' | Out-Null"
else
	mkdir -p $(BUILD_DIR)
endif

$(REF_BUILD_DIR):
	mkdir -p $(REF_BUILD_DIR)

# FORTRAN reference implementations
fortran: $(BUILD_DIR) $(BUILD_DIR)/elliptic_batch $(BUILD_DIR)/geodesic_batch

$(BUILD_DIR)/elliptic_batch: $(REF_DIR)/geokerr_batch.f | $(BUILD_DIR)
	cd $(REF_DIR) && $(FC) $(FFLAGS) -o "../$(BUILD_DIR)/elliptic_batch" geokerr_batch.f

$(BUILD_DIR)/geodesic_batch: $(REF_DIR)/geodesic_batch.f $(REF_DIR)/geokerr_original.f | $(BUILD_DIR)
	$(FC) $(FFLAGS) -o $@ $^

# FORTRAN shared library (ISO_C_BINDING API)
ref-lib: $(REFLIB)
ref-lib-native: $(REF_BUILD_DIR)/libgeokerr_native.so

# Match the flags used by the original batch solver. Use a separate
# module directory so both libraries can build concurrently.
$(REF_BUILD_DIR)/libgeokerr_native.so: $(REF_DIR)/geokerr_eval_lambda.f90 $(REF_DIR)/geokerr_original.f Makefile | $(REF_BUILD_DIR)
	mkdir -p $(REF_BUILD_DIR)/native
	$(FC) -shared -fPIC $(FFLAGS) -cpp -DGEOKERR_NATIVE -J$(REF_BUILD_DIR)/native -o $@ $(filter %.f %.f90,$^)

# Keep the original source and batch tools unchanged. The affine sampler
# subtracts large elliptic integrals near the observer, and needs much
# more precise roots near a radial turn. Give the promoted reference its
# own iteration limits (SNCNDN, ZROOTS, LAGUER, and Carlson integrals).
# On a direct path the grid ends at UF. A turning point behind the
# camera would give DU the wrong sign and KMAX a negative count.
# Keep the initial latitude of radial Schwarzschild photons as well.
$(REF_BUILD_DIR)/geokerr_quad.f: $(REF_DIR)/geokerr_original.f Makefile | $(REF_BUILD_DIR)
	sed -e 's/CA=3[.]d-8/CA=1.d-17/' \
	    -e 's/EPS=1d-6/EPS=1d-15/' \
	    -e 's/EPSS=1[.]d-15/EPSS=1.d-31/' \
	    -e 's/ERRTOL=0[.]00[0-9]*d0/ERRTOL=1.d-5/' \
	    -e '/DU=SIGN(ONE,UB-UOUT)/i\        IF(TPR.EQ.0) UB=UF' \
	    -e '/ncase=4/,/^[ ]*else/ s/muf=0[.]d0/muf=merge(mu0,0.d0,a.eq.0.d0)/' $< > $@

$(REF_BUILD_DIR)/geokerr_quad.o: $(REF_BUILD_DIR)/geokerr_quad.f
	$(FC) -O3 -fPIC -ffp-contract=off -ffixed-line-length-132 -fdefault-real-16 -freal-8-real-16 -c $< -o $@

$(REFLIB): $(REF_DIR)/geokerr_eval_lambda.f90 $(REF_BUILD_DIR)/geokerr_quad.o
	$(FC) -shared -fPIC -cpp -O3 -ffp-contract=off -J$(REF_BUILD_DIR) -o $@ $^
	@echo "Built $@"

# CUDA implementations
cuda: $(BUILD_DIR) $(BUILD_DIR)/carlson_validator $(BUILD_DIR)/geokerr_test $(BUILD_DIR)/geokerr_validation $(BUILD_DIR)/geokerr_improved $(BUILD_DIR)/geokerr_final_validation $(BUILD_DIR)/blackhole_raytracer $(BUILD_DIR)/geokerr_compare

$(BUILD_DIR)/carlson_validator: $(CUDA_DIR)/carlson_combined.cu $(CUDA_DIR)/carlson_validator.cu $(CUDA_DIR)/carlson_elliptic.cu | $(BUILD_DIR)
	$(NVCC) $(NVFLAGS) -o $@ $< $(NVLIBS)

$(BUILD_DIR)/geokerr_test: $(CUDA_DIR)/geokerr_cuda.cu $(CUDA_DIR)/geokerr_motion.cuh $(CUDA_DIR)/geokerr_batch.cuh | $(BUILD_DIR)
	$(NVCC) $(NVFLAGS) -DTEST_MAIN -o $@ $< $(NVLIBS)

$(BUILD_DIR)/geokerr_validation: $(CUDA_DIR)/geokerr_validation.cu $(CUDA_DIR)/geokerr_cuda.cu $(CUDA_DIR)/geokerr_motion.cuh $(CUDA_DIR)/geokerr_batch.cuh | $(BUILD_DIR)
	$(NVCC) $(NVFLAGS) -o $@ $(filter %.cu,$^) $(NVLIBS)

$(BUILD_DIR)/geokerr_improved: $(CUDA_DIR)/geokerr_improved.cu $(CUDA_DIR)/geokerr_motion.cuh $(CUDA_DIR)/geokerr_batch.cuh | $(BUILD_DIR)
	$(NVCC) $(NVFLAGS) -DTEST_IMPROVED -o $@ $< $(NVLIBS)

$(BUILD_DIR)/geokerr_final_validation: $(CUDA_DIR)/geokerr_validation.cu $(CUDA_DIR)/geokerr_improved.cu $(CUDA_DIR)/geokerr_motion.cuh $(CUDA_DIR)/geokerr_batch.cuh | $(BUILD_DIR)
	$(NVCC) $(NVFLAGS) -DSOLVER=geokerr_improved_batch -o $@ $(filter %.cu,$^) $(NVLIBS)

$(BUILD_DIR)/blackhole_raytracer: $(CUDA_DIR)/blackhole_raytracer.cu $(CUDA_DIR)/geokerr_improved.cu $(CUDA_DIR)/geokerr_motion.cuh $(CUDA_DIR)/geokerr_batch.cuh | $(BUILD_DIR)
	$(NVCC) $(NVFLAGS) -o $@ $(filter %.cu,$^) $(NVLIBS)

$(BUILD_DIR)/geokerr_compare: $(CUDA_DIR)/geokerr_compare.cu $(CUDA_DIR)/geokerr_complete.cu $(CUDA_DIR)/carlson_elliptic.cu $(CUDA_DIR)/geokerr_motion.cuh $(CUDA_DIR)/geokerr_affine.cuh | $(BUILD_DIR)
	$(NVCC) $(NVFLAGS) -dc $(CUDA_DIR)/carlson_elliptic.cu -o $(BUILD_DIR)/carlson_elliptic.o
	$(NVCC) $(NVFLAGS) --fmad=false -dc $(CUDA_DIR)/geokerr_complete.cu -o $(BUILD_DIR)/geokerr_complete.o
	$(NVCC) $(NVFLAGS) $(CUDA_DIR)/geokerr_compare.cu $(BUILD_DIR)/carlson_elliptic.o $(BUILD_DIR)/geokerr_complete.o -o $@ $(NVLIBS)

# Validation and testing
$(BUILD_DIR)/geokerr_knots: $(VALIDATION_DIR)/geokerr_knots.f90 $(REF_DIR)/geokerr_original.f | $(BUILD_DIR)
	$(FC) $(FFLAGS) -o $@ $^

$(BUILD_DIR)/libgeokerr_cuda.so: $(CUDA_DIR)/geokerr_complete.cu $(CUDA_DIR)/carlson_elliptic.cu $(CUDA_DIR)/geokerr_motion.cuh $(CUDA_DIR)/geokerr_affine.cuh | $(BUILD_DIR)
	$(NVCC) $(NVFLAGS) --fmad=false -rdc=true -shared -Xcompiler -fPIC $(filter %.cu,$^) -o $@

accuracy: $(BUILD_DIR)/geokerr_knots $(BUILD_DIR)/libgeokerr_cuda.so
	python3 $(VALIDATION_DIR)/accuracy.py

validate: $(BUILD_DIR) $(BUILD_DIR)/carlson_validator
	@echo "Running CUDA Carlson validation..."
	cd $(BUILD_DIR) && "./carlson_validator"

compare: $(BUILD_DIR)/geokerr_compare
	cd $(BUILD_DIR) && "./geokerr_compare"

directions: $(BUILD_DIR)/geokerr_validation $(BUILD_DIR)/geokerr_final_validation
	cd $(BUILD_DIR) && "./geokerr_validation" --direction
	cd $(BUILD_DIR) && "./geokerr_final_validation" --direction
	cd $(BUILD_DIR) && "./geokerr_validation"
	cd $(BUILD_DIR) && "./geokerr_final_validation"

test: validate compare directions

# Reference data generation
reference-data:
	./$(SCRIPTS_DIR)/run_validation.sh

# Clean build artifacts
clean:
	rm -rf $(BUILD_DIR)
	rm -rf $(REF_BUILD_DIR)

# Performance benchmark (future)
benchmark: cuda
	@echo "Performance benchmark placeholder"

# Documentation generation (future)
docs:
	@echo "Documentation generation placeholder"

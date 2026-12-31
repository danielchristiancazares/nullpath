# GEOKERR VALIDATION FRAMEWORK MAKEFILE
# Builds the comprehensive validation system with cryptographic proofs

.PHONY: all clean test test-validator install native benchmark demo

# Compiler settings
CC = gcc
CFLAGS = -std=c99 -O3 -Wall -Wextra -fPIC
LDFLAGS = -lm

# For CUDA integration (optional)
NVCC = nvcc
# CUDA compilation flags: disable FMAD contraction and FTZ for determinism; keep precise div/sqrt
SM ?= 89
NVFLAGS = -O3 -arch=sm_$(SM) -std=c++17 --fmad=false --prec-div=true --prec-sqrt=true --ftz=false

# Directories
BUILD_DIR = build
SRC_DIR = .
INCLUDE_DIR = .
REFLIB_DIR = ../reference/build

# Source files
CORE_SRCS = gkval_core.c gkval_io.c
VALIDATOR_SRCS = gkval_validator.c gkval_adapters.c
CLI_SRCS = gkval_cli.c
ALL_SRCS = $(CORE_SRCS) $(VALIDATOR_SRCS) $(CLI_SRCS)
TEST_SRCS = gkval_fail_window_test.c

# Object files
CORE_OBJS = $(CORE_SRCS:%.c=$(BUILD_DIR)/%.o)
VALIDATOR_OBJS = $(VALIDATOR_SRCS:%.c=$(BUILD_DIR)/%.o)
CLI_OBJS = $(CLI_SRCS:%.c=$(BUILD_DIR)/%.o)
ALL_OBJS = $(ALL_SRCS:%.c=$(BUILD_DIR)/%.o)
TEST_OBJS = $(TEST_SRCS:%.c=$(BUILD_DIR)/%.o)

# Targets
GKVAL_CLI = $(BUILD_DIR)/gkval
LIBGKVAL_CORE = $(BUILD_DIR)/libgkval_core.a
LIBGKVAL_VALIDATOR = $(BUILD_DIR)/libgkval_validator.a
FAILWIN_TEST = $(BUILD_DIR)/gkval_fail_window_test
GRID_TEST = $(BUILD_DIR)/gkval_grid_test
REFERENCE_TEST = $(BUILD_DIR)/gkval_reference_test

# Default target
all: $(BUILD_DIR) $(GKVAL_CLI) $(LIBGKVAL_CORE) $(LIBGKVAL_VALIDATOR)

# Create build directory
$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

# Core library (hash, quantization, merkle)
$(LIBGKVAL_CORE): $(CORE_OBJS)
	ar rcs $@ $^

# Validator library (streaming validation, adapters)
$(LIBGKVAL_VALIDATOR): $(VALIDATOR_OBJS) $(LIBGKVAL_CORE)
	ar rcs $@ $(VALIDATOR_OBJS)

# Main CLI tool (with CUDA linking and rpath to reference lib)
$(REFLIB_DIR)/libgeokerr_ref.so: ../reference/geokerr_eval_lambda.f90 ../reference/geokerr_original.f ../Makefile
	$(MAKE) -C .. ref-lib

$(REFLIB_DIR)/libgeokerr_native.so: ../reference/geokerr_eval_lambda.f90 ../reference/geokerr_original.f ../Makefile
	$(MAKE) -C .. ref-lib-native

native: $(BUILD_DIR)/gkval-native

$(GKVAL_CLI): $(REFLIB_DIR)/libgeokerr_ref.so
$(BUILD_DIR)/gkval-native: $(REFLIB_DIR)/libgeokerr_native.so
$(GKVAL_CLI) $(BUILD_DIR)/gkval-native: $(CLI_OBJS) $(LIBGKVAL_VALIDATOR) $(LIBGKVAL_CORE) $(BUILD_DIR)/geokerr_complete.o $(BUILD_DIR)/carlson_elliptic.o
	$(NVCC) $(NVFLAGS) -o $@ $(filter %.o,$^) $(filter %.a,$^) $(LDFLAGS) -L$(REFLIB_DIR) \
	    -l:$(notdir $(filter %.so,$^)) -Xlinker -rpath -Xlinker $(abspath $(REFLIB_DIR))

# CUDA object compilation
$(BUILD_DIR)/geokerr_complete.o: ../cuda/geokerr_complete.cu ../cuda/geokerr_motion.cuh ../cuda/geokerr_affine.cuh | $(BUILD_DIR)
	$(NVCC) $(NVFLAGS) -dc $< -o $@

$(BUILD_DIR)/carlson_elliptic.o: ../cuda/carlson_elliptic.cu | $(BUILD_DIR)
	$(NVCC) $(NVFLAGS) -dc $< -o $@

# Object file compilation
$(BUILD_DIR)/%.o: $(SRC_DIR)/%.c | $(BUILD_DIR)
	$(CC) $(CFLAGS) -I$(INCLUDE_DIR) -c $< -o $@

# Installation
install: all
	install -D $(GKVAL_CLI) /usr/local/bin/gkval
	install -D $(LIBGKVAL_CORE) /usr/local/lib/libgkval_core.a
	install -D $(LIBGKVAL_VALIDATOR) /usr/local/lib/libgkval_validator.a
	install -D gkval_core.h /usr/local/include/gkval_core.h
	install -D gkval_validator.h /usr/local/include/gkval_validator.h
	install -D gkval_adapters.h /usr/local/include/gkval_adapters.h

# Testing
test-validator: $(FAILWIN_TEST) $(GRID_TEST)
	./$(FAILWIN_TEST)
	./$(GRID_TEST)

$(REFERENCE_TEST): $(BUILD_DIR)/gkval_reference_test.o $(REFLIB_DIR)/libgeokerr_ref.so
	$(CC) $(CFLAGS) -o $@ $< -L$(REFLIB_DIR) -lgeokerr_ref -Wl,-rpath,$(abspath $(REFLIB_DIR)) $(LDFLAGS)

test: all test-validator $(REFERENCE_TEST)
	./$(REFERENCE_TEST)
	@set -e; work=$$(mktemp -d "$(BUILD_DIR)/comparison-XXXXXX"); cd "$$work"; \
	    for arg in '--size -2' '--size 3foo' '--delta NaN' '--grid unknown' '--profile bogus' \
	            '--quant-lsb 256' '--rtol -1' '--max-ulps -1' '--size 0' '--grid uniform_affine --delta 0'; do \
	        if ../gkval init --run-id INVALID $$arg >/dev/null 2>&1 || test -d runs/INVALID; then \
	            echo "Accepted invalid argument $$arg"; exit 1; \
	        fi; \
	    done; \
	    ../gkval init --run-id DEFAULT; \
	    ../gkval validate DEFAULT; \
	    ../gkval init --run-id TURN --profile bitexact --size 4096 --grid uniform_affine --delta 0.026862026862026864; \
	    ../gkval validate TURN

# Demos and examples  
demo: all
	@echo "GEOKERR VALIDATION FRAMEWORK DEMO"
	@echo "================================="
	@echo ""
	@echo "1. Initialize validation run..."
	./$(GKVAL_CLI) init --run-id DEMO --size 128 --delta 1e-2 --atol 1e-10 --rtol 1e-10
	@echo ""
	@echo "2. Show generated manifest..."
	@cat runs/DEMO/manifest.json
	@echo ""
	./$(GKVAL_CLI) validate DEMO

# Time a full run in a separate directory, including both solvers.
benchmark: all
	@set -e; work=$$(mktemp -d "$(BUILD_DIR)/benchmark-XXXXXX"); cd "$$work"; \
	    ../gkval init --run-id BENCH; \
	    time ../gkval validate BENCH

# Development utilities
format:
	clang-format -i *.c *.h

lint:
	cppcheck --enable=all --std=c99 *.c *.h

# Documentation generation
docs:
	doxygen Doxyfile || echo "Install doxygen to generate documentation"

# Clean build artifacts
clean:
	rm -rf $(BUILD_DIR)

# Integration with parent project
integration: all
	@echo "Integrating with GEOKERR CUDA port..."
	mkdir -p ../build
	cp $(GKVAL_CLI) ../build/
	cp $(LIBGKVAL_CORE) ../build/
	cp $(LIBGKVAL_VALIDATOR) ../build/
	@echo "✅ Integration complete"

# Help
help:
	@echo "GEOKERR Validation Framework Build System"
	@echo "========================================"
	@echo ""
	@echo "Targets:"
	@echo "  all         - Build all components"
	@echo "  test        - Run basic functionality tests"
	@echo "  test-validator - Check grids and saved mismatches with C only"
	@echo "  demo        - Interactive demonstration"
	@echo "  benchmark   - Performance testing"
	@echo "  install     - Install to system directories"
	@echo "  integration - Copy to parent project build/"
	@echo "  clean       - Remove build artifacts"
	@echo "  help        - Show this help"
	@echo ""
	@echo "The main executable is: $(GKVAL_CLI)"
	@echo ""
	@echo "Usage examples:"
	@echo "  make test                    # Quick functionality test"
	@echo "  make demo                    # Interactive demo"
	@echo "  make benchmark              # Performance testing"
	@echo "  make integration            # Install to parent project"

# Dependencies
$(BUILD_DIR)/gkval_core.o: gkval_core.c gkval_core.h
$(BUILD_DIR)/gkval_io.o: gkval_io.c gkval_core.h gkval_validator.h
$(BUILD_DIR)/gkval_validator.o: gkval_validator.c gkval_validator.h gkval_core.h gkval_adapters.h gkval_options.h
$(BUILD_DIR)/gkval_adapters.o: gkval_adapters.c gkval_adapters.h gkval_validator.h gkval_core.h
$(BUILD_DIR)/gkval_cli.o: gkval_cli.c gkval_core.h gkval_validator.h gkval_adapters.h gkval_options.h
$(BUILD_DIR)/gkval_grid_test.o: gkval_grid_test.c gkval_adapters.h gkval_validator.h gkval_core.h
$(BUILD_DIR)/gkval_fail_window_test.o: gkval_core.h gkval_validator.h gkval_adapters.h
$(GRID_TEST): $(BUILD_DIR)/gkval_grid_test.o $(BUILD_DIR)/gkval_adapters.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

$(FAILWIN_TEST): $(TEST_OBJS) $(CORE_OBJS) $(BUILD_DIR)/gkval_validator.o
	$(CC) $(CFLAGS) -o $@ $(TEST_OBJS) $(CORE_OBJS) $(BUILD_DIR)/gkval_validator.o $(LDFLAGS)

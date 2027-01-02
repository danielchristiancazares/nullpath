# NullPath renderer, Schwarzschild demo and tests

NVCC ?= nvcc
STD ?= c++17
SM ?= 89
ARCH := sm_$(SM)
COMPAT := -allow-unsupported-compiler
CXXFLAGS ?= -O3 -std=$(STD) $(COMPAT) -Xcompiler -Wall
DBGFLAGS ?= -G -lineinfo -std=$(STD) $(COMPAT) -Xcompiler "-g -O0 -Wall -Wextra"

# Defaults for run targets (override like: make quick-test BH_NUM_RAYS=8192)
BH_NUM_RAYS ?= 4096
FPS ?= 24
OUT ?= out.mp4

ifneq ($(findstring Windows,$(MAKE_HOST)),)
OS ?= Windows_NT
endif
ifeq ($(OS),Windows_NT)
EXEEXT := .exe
PYTHON ?= python
else
EXEEXT :=
PYTHON ?= python3
endif

SCHWARZSCHILD_SRC := src/schwarzschild_precompute.cu
RENDER_SRC := src/render.cu
TEST_INCLUDES := -Iinclude -Itests -Isrc

BIN := bin
RENDER_DIR := results/renders
APP := $(BIN)/nullpath
TEST := $(BIN)/bh_sanity_test
TEST_DERIVS := $(BIN)/bh_kerr_derivs
TEST_EXACT := $(BIN)/schwarzschild_exact_test
TEST_CAPTURE := $(BIN)/bh_kerr_capture
TEST_SKY := $(BIN)/bh_kerr_sky
TEST_CAMERA_GRID := $(BIN)/bh_kerr_camera_grid
TEST_PICTURE := $(BIN)/render_test
TEST_PICTURE32 := $(BIN)/render_test32
TEST_PICTURE_FAST := $(BIN)/render_test_fast
RENDER := $(BIN)/render

APP_EXE := $(APP)$(EXEEXT)
TEST_EXE := $(TEST)$(EXEEXT)
TEST_DERIVS_EXE := $(TEST_DERIVS)$(EXEEXT)
TEST_EXACT_EXE := $(TEST_EXACT)$(EXEEXT)
TEST_CAPTURE_EXE := $(TEST_CAPTURE)$(EXEEXT)
TEST_SKY_EXE := $(TEST_SKY)$(EXEEXT)
TEST_CAMERA_GRID_EXE := $(TEST_CAMERA_GRID)$(EXEEXT)
TEST_PICTURE_EXE := $(TEST_PICTURE)$(EXEEXT)
TEST_PICTURE32_EXE := $(TEST_PICTURE32)$(EXEEXT)
TEST_PICTURE_FAST_EXE := $(TEST_PICTURE_FAST)$(EXEEXT)
RENDER_EXE := $(RENDER)$(EXEEXT)

.PHONY: all app test run-test quick-test clean debug render render-run render-fast render-4k

all: app test trajectories

.PHONY: trajectories run-trajectories
trajectories: $(BIN)
	$(MAKE) -C trajectories SM=$(SM) TRAJECTORIES=../$(BIN)/trajectories$(EXEEXT) trajectories

run-trajectories:
	$(MAKE) -C trajectories SM=$(SM) test

$(BIN) $(RENDER_DIR):
ifeq ($(OS),Windows_NT)
	@pwsh -NoProfile -Command "New-Item -ItemType Directory -Force -Path '$@' | Out-Null"
else
	@mkdir -p $@
endif

app: $(BIN)
	$(NVCC) $(CXXFLAGS) -arch=$(ARCH) -Iinclude $(SCHWARZSCHILD_SRC) -o $(APP)

debug: $(BIN)
	$(NVCC) $(DBGFLAGS) -arch=$(ARCH) -Iinclude $(SCHWARZSCHILD_SRC) -o $(APP)

test: $(BIN)
	$(NVCC) -O2 -std=$(STD) $(COMPAT) -arch=$(ARCH) $(TEST_INCLUDES) -DBLACKHOLE_NO_MAIN \
		tests/schwarzschild/test_precompute.cu $(SCHWARZSCHILD_SRC) -o $(TEST)

run-test: test
ifeq ($(OS),Windows_NT)
	@pwsh -NoProfile -Command "$$env:BH_NUM_RAYS='$(BH_NUM_RAYS)'; & '$(TEST_EXE)'"
else
	BH_NUM_RAYS=$(BH_NUM_RAYS) ./$(TEST_EXE)
endif

quick-test: test
ifeq ($(OS),Windows_NT)
	@pwsh -NoProfile -Command "$$env:BH_NUM_RAYS='$(BH_NUM_RAYS)'; & '$(TEST_EXE)'"
else
	BH_NUM_RAYS=$(BH_NUM_RAYS) ./$(TEST_EXE)
endif

# Closed-form scattering against proven values (tests/fixtures/schwarzschild_scattering.h)
.PHONY: test-exact run-exact
test-exact: $(BIN)
	$(NVCC) -O2 -std=$(STD) $(COMPAT) -arch=$(ARCH) $(TEST_INCLUDES) -DBLACKHOLE_NO_MAIN \
		tests/schwarzschild/test_scattering.cu $(SCHWARZSCHILD_SRC) -o $(TEST_EXACT)

run-exact: test-exact
ifeq ($(OS),Windows_NT)
	@pwsh -NoProfile -Command "& '$(TEST_EXACT_EXE)'"
else
	./$(TEST_EXACT_EXE)
endif

# Analytic derivative self-test (host-only)
.PHONY: test-derivs run-derivs
test-derivs: $(BIN)
	$(NVCC) -O2 -std=$(STD) $(COMPAT) -arch=$(ARCH) $(TEST_INCLUDES) tests/kerr/test_derivatives.cu -o $(TEST_DERIVS)

run-derivs: test-derivs
ifeq ($(OS),Windows_NT)
	@pwsh -NoProfile -Command "& '$(TEST_DERIVS_EXE)'"
else
	./$(TEST_DERIVS_EXE)
endif

# Closed-form Kerr shadow against published photon orbits (host-only)
.PHONY: test-capture run-capture
test-capture: $(BIN)
	$(NVCC) -O2 -std=$(STD) $(COMPAT) -arch=$(ARCH) $(TEST_INCLUDES) tests/kerr/test_capture.cu -o $(TEST_CAPTURE)

run-capture: test-capture
ifeq ($(OS),Windows_NT)
	@pwsh -NoProfile -Command "& '$(TEST_CAPTURE_EXE)'"
else
	./$(TEST_CAPTURE_EXE)
endif

# The point of the sky behind a pixel, against proven values in tests/fixtures/kerr_sky.h (host-only)
.PHONY: test-sky run-sky
test-sky: $(BIN)
	$(NVCC) -O2 -std=$(STD) $(COMPAT) -arch=$(ARCH) $(TEST_INCLUDES) tests/kerr/test_sky.cu -o $(TEST_SKY)

run-sky: test-sky
ifeq ($(OS),Windows_NT)
	@pwsh -NoProfile -Command "& '$(TEST_SKY_EXE)'"
else
	./$(TEST_SKY_EXE)
endif

# Shadow and sky against independent ball arithmetic (host only)
.PHONY: test-camera-grid run-camera-grid
test-camera-grid: $(BIN)
	$(NVCC) -O2 -std=$(STD) $(COMPAT) -arch=$(ARCH) $(TEST_INCLUDES) tests/kerr/test_camera_grid.cu -o $(TEST_CAMERA_GRID)

run-camera-grid: test-camera-grid
ifeq ($(OS),Windows_NT)
	@pwsh -NoProfile -Command "& '$(TEST_CAMERA_GRID_EXE)'"
else
	./$(TEST_CAMERA_GRID_EXE)
endif

# Rendered pictures against what an upright camera must see, with rays in FP64 and in FP32
.PHONY: test-picture run-picture
test-picture: $(BIN)
	$(NVCC) -O2 -std=$(STD) $(COMPAT) -arch=$(ARCH) $(TEST_INCLUDES) tests/renderer/test_picture.cu -o $(TEST_PICTURE)
	$(NVCC) -O2 -std=$(STD) $(COMPAT) -arch=$(ARCH) $(TEST_INCLUDES) -DBH_FP64_GEODESIC=0 tests/renderer/test_picture.cu -o $(TEST_PICTURE32)
	$(NVCC) -O3 -use_fast_math -std=$(STD) $(COMPAT) -arch=$(ARCH) $(TEST_INCLUDES) tests/renderer/test_picture.cu -o $(TEST_PICTURE_FAST)

run-picture: test-picture
ifeq ($(OS),Windows_NT)
	@pwsh -NoProfile -Command "& '$(TEST_PICTURE_EXE)'"
	@pwsh -NoProfile -Command "& '$(TEST_PICTURE32_EXE)'"
	@pwsh -NoProfile -Command "& '$(TEST_PICTURE_FAST_EXE)'"
else
	./$(TEST_PICTURE_EXE)
	./$(TEST_PICTURE32_EXE)
	./$(TEST_PICTURE_FAST_EXE)
endif

.PHONY: run-cli
run-cli: render-fast
	$(PYTHON) -B tests/renderer/test_cli.py $(RENDER_EXE)

.PHONY: docs
docs:
	doxygen Doxyfile

clean:
ifeq ($(OS),Windows_NT)
	@pwsh -NoProfile -Command "if (Test-Path '$(BIN)') { Remove-Item -Recurse -Force '$(BIN)' }"
else
	rm -rf $(BIN)
endif

render: $(BIN)
	$(NVCC) -O3 -std=$(STD) $(COMPAT) -arch=$(ARCH) -Iinclude $(RENDER_SRC) -o $(RENDER)

render-run: render | $(RENDER_DIR)
ifeq ($(OS),Windows_NT)
	@pwsh -NoProfile -Command "& '$(RENDER_EXE)' --out $(RENDER_DIR)/render.ppm --w 1280 --h 720 --fov 50 --mass 10 --rcam 50 --samples 1"
else
	./$(RENDER_EXE) --out $(RENDER_DIR)/render.ppm --w 1280 --h 720 --fov 50 --mass 10 --rcam 50 --samples 1
endif

render-fast: $(BIN)
	$(NVCC) -O3 -use_fast_math -std=$(STD) $(COMPAT) -arch=$(ARCH) -Iinclude $(RENDER_SRC) -o $(RENDER)

render-4k: render-fast | $(RENDER_DIR)
ifeq ($(OS),Windows_NT)
	@pwsh -NoProfile -Command "& '$(RENDER_EXE)' --out $(RENDER_DIR)/render_4k.ppm --w 3840 --h 2160 --fov 55 --mass 10 --rcam 50 --samples 2 --tile 256"
else
	./$(RENDER_EXE) --out $(RENDER_DIR)/render_4k.ppm --w 3840 --h 2160 --fov 55 --mass 10 --rcam 50 --samples 2 --tile 256
endif

# Query the GPU only when the caller requests automatic detection.
ifneq ($(filter auto auto-render auto-app auto-test,$(MAKECMDGOALS)),)
ifeq ($(OS),Windows_NT)
SM_DETECTED := $(shell pwsh -NoProfile -Command "$$cap = (nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>$$null | Select-Object -First 1); if ($$cap) { ($$cap.Trim()).Replace('.', '') }")
else
SM_DETECTED := $(shell nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n1 | tr -d '.' )
endif
endif

.PHONY: auto auto-render auto-app auto-test
auto:
ifneq ($(strip $(SM_DETECTED)),)
	@echo "[auto] Detected SM=$(SM_DETECTED)"
	@$(MAKE) SM=$(SM_DETECTED) all
else
	@echo "[auto] Could not detect SM; building with SM=$(SM)"
	@$(MAKE) all
endif

auto-render:
ifneq ($(strip $(SM_DETECTED)),)
	@echo "[auto] Detected SM=$(SM_DETECTED)"
	@$(MAKE) SM=$(SM_DETECTED) render
else
	@$(MAKE) render
endif

auto-app:
ifneq ($(strip $(SM_DETECTED)),)
	@echo "[auto] Detected SM=$(SM_DETECTED)"
	@$(MAKE) SM=$(SM_DETECTED) app
else
	@$(MAKE) app
endif

auto-test:
ifneq ($(strip $(SM_DETECTED)),)
	@echo "[auto] Detected SM=$(SM_DETECTED)"
	@$(MAKE) SM=$(SM_DETECTED) test
else
	@$(MAKE) test
endif

# Encode frames to MP4 using ffmpeg
.PHONY: encode
encode:
ifeq ($(strip $(PAT)),)
	@echo "Usage: make encode PAT=frame_%05d.ppm OUT=out.mp4 FPS=24"
	@echo "       PAT uses printf-style numbering (e.g., frame_%05d.ppm)"
	@exit 2
endif
ifeq ($(OS),Windows_NT)
	@pwsh -NoProfile -Command "if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) { Write-Error 'ffmpeg not found (not in PATH). Install it and try again.'; exit 1 }"
else
	@command -v ffmpeg >/dev/null 2>&1 || { echo "ffmpeg not found. Install it and try again."; exit 1; }
endif
	ffmpeg -y -framerate $(FPS) -i $(PAT) -c:v libx264 -preset slow -crf 18 -pix_fmt yuv420p $(OUT)

.PHONY: render-long
render-long: render-fast | $(RENDER_DIR)
	@echo "[info] Starting long render: 4K, spin=0.9, spp-total=64 (4 spp x 16 passes)"
ifeq ($(OS),Windows_NT)
	@pwsh -NoProfile -Command "& '$(RENDER_EXE)' --out $(RENDER_DIR)/kerr_4k.ppm --w 3840 --h 2160 --fov 55 --mass 10 --rcam 50 --theta 80 --spin 0.9 --spp-total 64 --samples 4 --checkpoint-every 4 --tile 256"
else
	./$(RENDER_EXE) \
	  --out $(RENDER_DIR)/kerr_4k.ppm --w 3840 --h 2160 --fov 55 \
	  --mass 10 --rcam 50 --theta 80 --spin 0.9 \
	  --spp-total 64 --samples 4 --checkpoint-every 4 --tile 256
endif

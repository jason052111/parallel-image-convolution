CXX ?= g++
NVCC ?= nvcc
PYTHON ?= python3
CPPFLAGS := -Iinclude
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra -Wpedantic -fopenmp
NVCCFLAGS ?= -O3 -std=c++17 -arch=sm_89

CPU_IMPL := src/convolution.cpp
CPU_HEADERS := include/convolution.hpp
CUDA_IMPL := src/convolution_cuda.cu $(CPU_IMPL)
CUDA_HEADERS := $(CPU_HEADERS) include/cuda_benchmark.hpp
BLOCK_32X8_FLAGS := -DCUDA_BLOCK_X=32 -DCUDA_BLOCK_Y=8

ifeq ($(OS),Windows_NT)
EXE := .exe
MAKE_BUILD_DIR := if not exist build mkdir build
else
EXE :=
MAKE_BUILD_DIR := mkdir -p build
endif

.PHONY: all test openmp-test cuda cuda-test cuda-shared-test cuda-blocks cuda-block-test \
        plots check-results check-report report-data report-package report-pdf openmp-study openmp-study-test

all: build/convolution$(EXE)

cuda-blocks: build/convolution_cuda build/convolution_cuda_32x8

build:
	$(MAKE_BUILD_DIR)

build/convolution$(EXE): src/main.cpp $(CPU_IMPL) $(CPU_HEADERS) | build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) src/main.cpp $(CPU_IMPL) -o $@

build/test_convolution$(EXE): tests/test_convolution.cpp $(CPU_IMPL) $(CPU_HEADERS) | build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) tests/test_convolution.cpp $(CPU_IMPL) -o $@

build/test_openmp_matrix$(EXE): tests/test_openmp_matrix.cpp $(CPU_IMPL) $(CPU_HEADERS) | build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) tests/test_openmp_matrix.cpp $(CPU_IMPL) -o $@

test: build/test_convolution$(EXE) build/test_openmp_matrix$(EXE)
	./build/test_convolution$(EXE)
	./build/test_openmp_matrix$(EXE)

openmp-test: build/test_openmp_matrix$(EXE)
	./build/test_openmp_matrix$(EXE)

# Separate schedule experiment: preserve the original schedule(static) kernel.
openmp-study: build/openmp_study$(EXE)

build/openmp_study$(EXE): src/benchmark_openmp.cpp $(CPU_IMPL) $(CPU_HEADERS) | build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) src/benchmark_openmp.cpp $(CPU_IMPL) -o $@

openmp-study-test: build/openmp_study$(EXE)
	./build/openmp_study$(EXE) self-test

build/test_cuda_basic: tests/test_cuda_basic.cpp $(CUDA_IMPL) $(CUDA_HEADERS) | build
	$(NVCC) $(CPPFLAGS) $(NVCCFLAGS) -Xcompiler=-fopenmp tests/test_cuda_basic.cpp $(CUDA_IMPL) -o $@

build/test_cuda_shared: tests/test_cuda_shared.cpp $(CUDA_IMPL) $(CUDA_HEADERS) | build
	$(NVCC) $(CPPFLAGS) $(NVCCFLAGS) -Xcompiler=-fopenmp tests/test_cuda_shared.cpp $(CUDA_IMPL) -o $@

build/convolution_cuda: src/main_cuda.cpp $(CUDA_IMPL) $(CUDA_HEADERS) | build
	$(NVCC) $(CPPFLAGS) $(NVCCFLAGS) -Xcompiler=-fopenmp src/main_cuda.cpp $(CUDA_IMPL) -o $@

build/convolution_cuda_32x8: src/main_cuda.cpp $(CUDA_IMPL) $(CUDA_HEADERS) | build
	$(NVCC) $(CPPFLAGS) $(NVCCFLAGS) $(BLOCK_32X8_FLAGS) -Xcompiler=-fopenmp src/main_cuda.cpp $(CUDA_IMPL) -o $@

build/test_cuda_shared_32x8: tests/test_cuda_shared.cpp $(CUDA_IMPL) $(CUDA_HEADERS) | build
	$(NVCC) $(CPPFLAGS) $(NVCCFLAGS) $(BLOCK_32X8_FLAGS) -Xcompiler=-fopenmp tests/test_cuda_shared.cpp $(CUDA_IMPL) -o $@

cuda-test: build/test_cuda_basic
	./build/test_cuda_basic

cuda-shared-test: build/test_cuda_shared
	./build/test_cuda_shared

cuda: build/convolution_cuda

cuda-block-test: build/test_cuda_shared build/test_cuda_shared_32x8
	./build/test_cuda_shared
	./build/test_cuda_shared_32x8

check-results:
	$(PYTHON) scripts/plot_results.py --check-only

plots:
	$(PYTHON) scripts/plot_results.py

check-report:
	$(PYTHON) scripts/prepare_report.py --check-only

report-data:
	$(PYTHON) scripts/prepare_report.py

report-package:
	$(PYTHON) scripts/package_report.py

# Run in WSL after report-data; requires XeLaTeX and the existing report fonts.
report-pdf:
	$(PYTHON) -c "from pathlib import Path; Path('output/pdf').mkdir(parents=True, exist_ok=True)"
	cd docs/final_report && xelatex -interaction=nonstopmode -halt-on-error -output-directory=../../output/pdf final_report.tex
	cd docs/final_report && xelatex -interaction=nonstopmode -halt-on-error -output-directory=../../output/pdf final_report.tex

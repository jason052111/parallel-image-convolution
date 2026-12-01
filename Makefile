CXX ?= g++
CPPFLAGS := -Iinclude
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra -Wpedantic

ifeq ($(OS),Windows_NT)
EXE := .exe
MAKE_BUILD_DIR := if not exist build mkdir build
else
EXE :=
MAKE_BUILD_DIR := mkdir -p build
endif

.PHONY: all test

all: build/convolution$(EXE)

build:
	$(MAKE_BUILD_DIR)

build/convolution$(EXE): src/main.cpp src/convolution.cpp include/convolution.hpp | build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) src/main.cpp src/convolution.cpp -o $@

build/test_convolution$(EXE): tests/test_convolution.cpp src/convolution.cpp include/convolution.hpp | build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) tests/test_convolution.cpp src/convolution.cpp -o $@

test: build/test_convolution$(EXE)
	./build/test_convolution$(EXE)

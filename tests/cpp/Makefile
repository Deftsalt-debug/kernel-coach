# Builds the C++ test runner: every .cu, translated and linked into one binary.
CXX ?= c++
PYTHON ?= python3
OUT := ../../build/cpp
SRC := $(wildcard ../../kernels/*/v*.cu)
OBJ := $(patsubst ../../kernels/%.cu,$(OUT)/%.o,$(SRC))
CXXFLAGS := -std=c++17 -O2 -Wall -Wno-deprecated-declarations -Wno-unknown-pragmas \
            -Ishim -I../../kernels/common -DKC_TEST_RUNNER
HEADERS := $(wildcard ../../kernels/*/*.h shim/*.h)

run: $(OUT)/runner
	$(OUT)/runner

$(OUT)/runner: $(OBJ) $(OUT)/runner.o
	$(CXX) -o $@ $^

$(OUT)/runner.o: runner.cpp $(HEADERS)
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(OUT)/%.o: ../../kernels/%.cu translate.py $(HEADERS)
	@mkdir -p $(@D)
	@$(PYTHON) translate.py $< $(OUT)/$*.cpp
	$(CXX) $(CXXFLAGS) -I$(<D) -c $(OUT)/$*.cpp -o $@

.PHONY: run

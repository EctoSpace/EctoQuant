BUILD := build
CXX := clang++
CC := clang
CXXFLAGS := -std=c++20 -O3 -fobjc-arc -Wall -Wextra -Wno-unused-parameter
CFLAGS := -std=c11 -O2 -Wall -Wextra
FRAMEWORKS := -framework Metal -framework Foundation
METALFLAGS := -std=metal3.1 -O3 -fno-fast-math

CORE := src/ecq_core.mm
HDRS := src/ecq_core.h src/ecq_tokenizer.h src/ectoquant.h

all: $(BUILD)/ectoquant.metallib $(BUILD)/libectoquant.dylib $(BUILD)/ectoquant $(BUILD)/ecq_m2

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/kernels.air: src/kernels.metal | $(BUILD)
	xcrun -sdk macosx metal $(METALFLAGS) -c $< -o $@

$(BUILD)/ectoquant.metallib: $(BUILD)/kernels.air
	xcrun -sdk macosx metallib $< -o $@

$(BUILD)/libectoquant.dylib: src/ecq_engine.mm src/ecq_tokenizer.mm $(CORE) $(HDRS) | $(BUILD)
	$(CXX) $(CXXFLAGS) -dynamiclib -install_name @rpath/libectoquant.dylib \
		src/ecq_engine.mm src/ecq_tokenizer.mm $(CORE) $(FRAMEWORKS) -lz -o $@

$(BUILD)/ectoquant: src/ectoquant_cli.c src/ectoquant.h $(BUILD)/libectoquant.dylib
	$(CC) $(CFLAGS) src/ectoquant_cli.c -Isrc -L$(BUILD) -lectoquant -Wl,-rpath,@loader_path -o $@

$(BUILD)/ecq_m2: src/m2_qlinear_proof.mm $(CORE) src/ecq_core.h | $(BUILD)
	$(CXX) $(CXXFLAGS) src/m2_qlinear_proof.mm $(CORE) $(FRAMEWORKS) -o $@

clean:
	rm -rf $(BUILD)

.PHONY: all clean

# Benchmark helpers. llama_ppl links the installed libllama (Homebrew llama.cpp by default).
LLAMA_PREFIX ?= /opt/homebrew
BUILD := build

all: $(BUILD)/llama_ppl

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/llama_ppl: llama_ppl.c | $(BUILD)
	cc -O2 -std=c11 -Wall -Wextra $< -I$(LLAMA_PREFIX)/include -L$(LLAMA_PREFIX)/lib -lllama \
		-Wl,-rpath,$(LLAMA_PREFIX)/lib -o $@

clean:
	rm -rf $(BUILD)

.PHONY: all clean

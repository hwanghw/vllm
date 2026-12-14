# Build the CUDA tutorial's programs. Change ARCH for your GPU (sm_80 A100, sm_89 RTX 40xx,
# sm_90 H100, sm_120 RTX 50xx); `nvidia-smi --query-gpu=compute_cap --format=csv` prints it.
NVCC  ?= /usr/local/cuda/bin/nvcc
ARCH  ?= sm_120
FLAGS ?= -O2 -lineinfo -arch=$(ARCH)

all: cuda_basics pitfalls paged_attention_demo run_original

cuda_basics: cuda_basics.cu
	$(NVCC) $(FLAGS) -o $@ $<

pitfalls: pitfalls.cu
	$(NVCC) $(FLAGS) -o $@ $<

paged_attention_demo: paged_attention_demo.cu running_example.h
	$(NVCC) $(FLAGS) -o $@ $<

# The original 2024 kernel (unmodified) + the torch shim, see original-2024/README.md.
run_original: original-2024/harness/run_original.cu running_example.h
	$(NVCC) $(FLAGS) -std=c++17 -Ioriginal-2024/harness/shim -o $@ $<

# Every input, score, weight and output of the running example (query head 5, KV head 1):
# the numbers in the tables of pages 03 and 05. Compare the two programs' outputs with
#   diff <(./paged_attention_demo --dump | grep 'out head') <(./run_original --dump | grep 'out head')
dump: paged_attention_demo run_original
	./paged_attention_demo --dump
	./run_original --dump | grep -E '^\[dump\] out|PASS|FAIL'

# Device-debug builds for cuda-gdb (-G turns off device optimizations).
debug: paged_attention_demo_dbg run_original_dbg
paged_attention_demo_dbg: paged_attention_demo.cu running_example.h
	$(NVCC) -G -g -arch=$(ARCH) -o $@ $<
run_original_dbg: original-2024/harness/run_original.cu running_example.h
	$(NVCC) -G -g -arch=$(ARCH) -std=c++17 -Ioriginal-2024/harness/shim -o $@ $<

# Registers, stack and shared memory per kernel, as the compiler reports them.
ptxas: paged_attention_demo.cu
	$(NVCC) $(FLAGS) -Xptxas -v -o /dev/null $< 2>&1 | grep -E "Compiling entry|Used"

clean:
	rm -f cuda_basics pitfalls paged_attention_demo run_original paged_attention_demo_dbg run_original_dbg

.PHONY: all dump debug ptxas clean

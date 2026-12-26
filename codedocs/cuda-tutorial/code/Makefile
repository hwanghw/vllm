# Build the CUDA tutorial's programs. Change ARCH for your GPU (sm_80 A100, sm_89 RTX 40xx,
# sm_90 H100, sm_120 RTX 50xx); `nvidia-smi --query-gpu=compute_cap --format=csv` prints it.
NVCC  ?= /usr/local/cuda/bin/nvcc
ARCH  ?= sm_120
FLAGS ?= -O2 -lineinfo -arch=$(ARCH)

all: cuda_basics pitfalls paged_attention_demo run_original moving_data tensor_cores warp_jobs fit_and_align

cuda_basics: cuda_basics.cu
	$(NVCC) $(FLAGS) -o $@ $<

pitfalls: pitfalls.cu
	$(NVCC) $(FLAGS) -o $@ $<

paged_attention_demo: paged_attention_demo.cu running_example.h
	$(NVCC) $(FLAGS) -o $@ $<

FLAGS_A ?= -O2 -lineinfo -gencode arch=$(ARCH:sm_%=compute_%)a,code=$(ARCH)a
# Pages 02 (two sections), 03 and 03b. tensor_cores and warp_jobs need sm_120a: block-scaled MMAs and Cluster
# Launch Control exist only on architecture-specific targets (page 03b explains the letter).
fit_and_align: fit_and_align.cu
	$(NVCC) $(FLAGS) -std=c++17 -o $@ $<
moving_data: moving_data.cu
	$(NVCC) $(FLAGS) -std=c++17 -o $@ $<
tensor_cores: tensor_cores.cu
	$(NVCC) $(FLAGS_A) -std=c++17 -o $@ $<
warp_jobs: warp_jobs.cu
	$(NVCC) $(FLAGS_A) -std=c++17 -o $@ $<

# The original 2024 kernel (unmodified) + the torch shim, see original-2024/README.md.
run_original: original-2024/harness/run_original.cu running_example.h
	$(NVCC) $(FLAGS) -std=c++17 -Ioriginal-2024/harness/shim -o $@ $<

# Every input, score, weight and output of the running example (query head 5, KV head 1):
# the numbers in the tables of page 06. Compare the two programs' outputs with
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
	rm -f cuda_basics pitfalls paged_attention_demo run_original moving_data tensor_cores warp_jobs fit_and_align paged_attention_demo_dbg run_original_dbg

.PHONY: all dump debug ptxas clean

# Pages 01 and 02: the first program, one sum written four ways, and attention built in four steps.
all: first_program sum_four_ways small_attention
first_program: first_program.cu
	$(NVCC) $(FLAGS) -std=c++17 -o $@ $<
sum_four_ways: sum_four_ways.cu
	$(NVCC) $(FLAGS) -std=c++17 -o $@ $<
small_attention: small_attention.cu
	$(NVCC) $(FLAGS) -std=c++17 -o $@ $<
clean: clean_concepts
clean_concepts:
	rm -f first_program sum_four_ways small_attention
.PHONY: clean_concepts

# Page 02: memory-bound or compute-bound, warm or cold L2; and the small attention kernel for cuda-gdb.
all: bound_and_cache
bound_and_cache: bound_and_cache.cu
	$(NVCC) $(FLAGS) -std=c++17 -o $@ $<
debug: small_attention_dbg
small_attention_dbg: small_attention.cu
	$(NVCC) -G -g -arch=$(ARCH) -std=c++17 -o $@ $<
clean: clean_page02
clean_page02:
	rm -f bound_and_cache small_attention_dbg
.PHONY: clean_page02

# Page 01: blocks and threads in x, y and z.
all: grid_dim3
grid_dim3: grid_dim3.cu
	$(NVCC) $(FLAGS) -std=c++17 -o $@ $<
clean: clean_dim3
clean_dim3:
	rm -f grid_dim3
.PHONY: clean_dim3

# Page 03: CUDA graphs.
all: cuda_graphs
cuda_graphs: cuda_graphs.cu
	$(NVCC) $(FLAGS) -std=c++17 -o $@ $<
clean: clean_graphs
clean_graphs:
	rm -f cuda_graphs
.PHONY: clean_graphs

# Page 07: the 2024 kernel, unmodified, with its shuffles and barriers written down.
all: kernel_phases
kernel_phases: kernel_phases.cu running_example.h
	$(NVCC) $(FLAGS) -std=c++17 -Ioriginal-2024/harness/shim -o $@ $<
clean: clean_page07
clean_page07:
	rm -f kernel_phases
.PHONY: clean_page07

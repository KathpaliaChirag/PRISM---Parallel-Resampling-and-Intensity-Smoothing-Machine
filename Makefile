# PRISM - Parallel Resampling and Intensity Smoothing Machine
#
# submission: make       -> sm_35, executable = a2
# local test: make local -> sm_75, executable = a2
#
# usage:
#   make           -> builds for HPC submission (sm_35)
#   make local     -> builds for local testing (sm_75)
#   make seq       -> builds sequential reference
#   make compare   -> runs both, prints speedup table + correctness
#   make mae       -> checks approx KNN MAE against threshold
#   make clean     -> removes binaries and output files

NVCC       = nvcc
CC         = gcc
CUDA_FLAGS = -Xcompiler -fopenmp -O2
SEQ_FLAGS  = -O2 -Wall -fopenmp

all: a2

a2: cuda/main.cu
	$(NVCC) -arch=sm_35 $(CUDA_FLAGS) -o a2 cuda/main.cu

local: cuda/main.cu
	$(NVCC) -arch=sm_75 $(CUDA_FLAGS) -o a2 cuda/main.cu

seq: sequential/main.c
	$(CC) $(SEQ_FLAGS) -o prism_seq sequential/main.c

compare: local seq
	@mkdir -p seq_out
	@./prism_seq input.txt 2>/tmp/seq_times.txt || true
	@./a2 input.txt knn       2>/tmp/gpu_knn.txt    || true
	@./a2 input.txt approx_knn 2>/tmp/gpu_approx.txt || true
	@./a2 input.txt kmeans    2>/tmp/gpu_kmeans.txt || true
	@echo ""
	@echo "part             | sequential   | gpu          | speedup"
	@echo "-----------------|--------------|--------------|----------"
	@python3 tools/speedup.py
	@echo ""
	@diff -q seq_out/knn.txt knn.txt               > /dev/null 2>&1 && echo "KNN:        MATCH" || echo "KNN:        MISMATCH"
	@diff -q seq_out/approx_knn.txt approx_knn.txt > /dev/null 2>&1 && echo "approx KNN: MATCH (approximate - see make mae)" || echo "approx KNN: MISMATCH (approximate - see make mae)"
	@diff -q seq_out/kmeans.txt kmeans.txt         > /dev/null 2>&1 && echo "k-means:    MATCH" || echo "k-means:    MISMATCH"

mae: local
	@./a2 input.txt knn       2>/dev/null || true
	@./a2 input.txt approx_knn 2>/dev/null || true
	@python3 tools/mae_check.py

compare-d:
	@echo "--- KNN diff ---"
	@diff seq_out/knn.txt knn.txt || true
	@echo "--- approx KNN diff ---"
	@diff seq_out/approx_knn.txt approx_knn.txt || true
	@echo "--- k-means diff ---"
	@diff seq_out/kmeans.txt kmeans.txt || true

clean:
	rm -f a2 prism_seq
	rm -f knn.txt approx_knn.txt kmeans.txt
	rm -rf seq_out/
# PRISM - Parallel Resampling and Intensity Smoothing Machine
PRISM - Parallel Resampling and Intensity Smoothing Machine  CUDA + OpenMP accelerated local histogram equalization on 3D point clouds using exact KNN, approximate KNN, and K-Means clustering.


RESEARCH HELP USED CLAUDE 
# CUDA BUILD BIBLE — COL380 Assignment 2: Local Histogram Equalization on 3D Point Clouds

**What this doc is**: The single source of truth for building this assignment. It contains the corrected problem spec, algorithm choices with justification, CUDA kernel designs with code sketches, a phased 45-hour learning+build roadmap, and every correctness trap identified. A new chat session should read ONLY this doc — it supersedes all prior research docs.

**Who the builder is**: MCS student at IIT Delhi, strong C/C++/systems background, comfortable with OpenMP, familiar with cache coherence and memory models, but **zero prior CUDA experience**. Learning CUDA on the go is a first-class goal — not just shipping code, but understanding why each design decision works.

**Hardware**: Tesla K40 — Kepler GK110b, sm_35, 2880 CUDA cores, 12 GB GDDR5, 288 GB/s bandwidth, 48 KB shared memory per SM, 65536 registers per SM, max 2048 threads per SM, warp size 32. Warp shuffle (`__shfl_down_sync`) available. Dynamic parallelism available but NOT recommended (5-10 μs launch overhead per child kernel).

**Toolchain**: CUDA 11.0, GCC 9.1.0, compile with `nvcc -arch=sm_35 -Xcompiler -fopenmp`. No Thrust, cuML, FAISS, or other high-level GPU libraries.

**Deadline**: March 27, 2026. Budget: ~45 hours.

---

## TABLE OF CONTENTS

1. [Problem Spec (Corrected)](#1-problem-spec-corrected)
2. [Critical Correctness Traps](#2-critical-correctness-traps)
3. [CUDA Concepts You Need (Learning Guide)](#3-cuda-concepts-you-need)
4. [Part 1: Exact KNN — Algorithm + Kernel Design](#4-part-1-exact-knn)
5. [Part 2: Approximate KNN — Algorithm + Kernel Design](#5-part-2-approximate-knn)
6. [Part 3: K-Means — Algorithm + Kernel Design](#6-part-3-k-means)
7. [Shared: Histogram Equalization Kernel](#7-histogram-equalization-kernel)
8. [Kepler K40 Optimization Playbook](#8-kepler-k40-optimization-playbook)
9. [OpenMP Integration](#9-openmp-integration)
10. [Phased 45-Hour Roadmap](#10-phased-45-hour-roadmap)
11. [File Structure](#11-file-structure)
12. [Testing Strategy](#12-testing-strategy)
13. [Expected Speedups](#13-expected-speedups)
14. [Emergency Fallbacks](#14-emergency-fallbacks)

---

## 1. PROBLEM SPEC (CORRECTED)

### Input
```
Line 1: n (number of points, ≤ 10^5)
Line 2: k (neighbors for KNN, clusters for k-means; k < n)
Line 3: T (max k-means iterations)
Next n lines: x y z I   (coords, intensity 0-255)
```

Coordinates: the PDF says (x,y,z) ∈ R³. **Check the actual test input** — if values have decimal points, parse as float/double. If they're whole numbers, parse as int. The rest of this doc assumes integer coords in [-10^4, 10^4] (most likely case given the tiebreaking rules require exact comparison). If coords are float, use double for distance computation to avoid precision issues.

### Three parts, each produces a separate output file

**Part 1 — Exact KNN (25 pts: 25% correctness, 75% perf vs unoptimized sequential)**
- For each point p_i, find its k nearest neighbors by Euclidean distance (point itself EXCLUDED from neighbors)
- Tiebreak: if two points are equidistant, the lexicographically smaller point (compare x, then y, then z) wins
- Neighborhood for histogram = the k neighbors (NOT including self)
- **m = k** (NOT k+1 — the PDF explicitly states this on page 3)
- Output: `knn.txt`

**Part 2 — Approximate KNN (30 pts: 30% correctness via MAE, 70% perf vs YOUR OWN exact KNN)**
- Same as Part 1 but using an approximate algorithm
- Correctness = MAE of output intensities vs exact KNN output, threshold set after submissions
- Performance = speedup over your own Part 1 implementation (NOT sequential baseline)
- **m = k** (same as exact KNN)
- Output: `approx_knn.txt`

**Part 3 — K-Means (30 pts: 25% correctness, 75% perf vs unoptimized sequential)**
- Initialize k clusters using first k input points as centroids
- Run Lloyd's algorithm until convergence (no assignment change) or T iterations
- Centroid update: integer division (truncation toward zero, standard C behavior)
- Tiebreak for equidistant centroids: lexicographically smaller centroid wins
- Each point's neighborhood = all points in its cluster
- **m = cluster_size** (number of points in the cluster)
- Output: `kmeans.txt`

**Report (10 pts)**: Implementation details, design decisions, runtime comparison across all three approaches.

### Histogram Equalization (shared across all three parts)

For each point p_i with neighborhood of m points:

```
Step 1: Histogram
  H_i[v] = count of points in the neighborhood with intensity v, for v ∈ {0..255}
  NOTE: count the NEIGHBORS, not the point itself (for KNN)
  NOTE: count ALL cluster members including self (for k-means, since self ∈ cluster)

Step 2: CDF
  C_i[v] = H_i[0] + H_i[1] + ... + H_i[v]   (prefix sum)
  C_i_min = smallest nonzero value in C_i

Step 3: Remap
  I'_i = FLOOR( (C_i[I_i] - C_i_min) / (m - C_i_min) × 255 )

  *** FLOOR, not round. The PDF uses ⌊⌋ explicitly. ***

  Edge case: if m == C_i_min, keep I'_i = I_i
  Clamp I'_i to [0, 255]
```

**Integer-only formula** (avoids all floating point):
```c
int num = cdf[my_intensity] - cdf_min;
int den = m - cdf_min;
int new_I;
if (den == 0) {
    new_I = my_intensity;  // m == cdf_min edge case
} else {
    new_I = (int)((long long)num * 255 / den);  // floor via integer division
    if (new_I < 0) new_I = 0;
    if (new_I > 255) new_I = 255;
}
```

Why `(long long)`: num can be up to m (up to 10^5), times 255 = 2.55×10^7. Fits int32, but the cast is safety insurance.

Why clamp to [0,255]: if point's intensity is below all neighbors' intensities, cdf[I_i] could be 0 while cdf_min > 0, making numerator negative.

### Output Format

Each file: n lines, same order as input, format: `x y z I'` (original coords, new intensity).

---

## 2. CRITICAL CORRECTNESS TRAPS

These are ranked by "hours of debugging saved if you get them right from the start."

### Trap 1: m = k for KNN, m = cluster_size for k-means

The research doc had this wrong as k+1. The PDF is unambiguous:
- KNN: neighborhood Nk(i) = k nearest neighbors, self excluded. Histogram over Nk(i). **m = k.**
- K-means: neighborhood = entire cluster (self included). **m = |cluster|.**

### Trap 2: Floor, not round

The equalization formula uses ⌊⌋. Using `round()` or `(int)(x + 0.5)` gives different results for approximately half of all points. Use pure integer arithmetic as shown above.

### Trap 3: Integer overflow in distance computation

Coords up to ±10^4 → squared difference per axis up to (2×10^4)² = 4×10^8 → total squared distance up to 3×4×10^8 = 1.2×10^9. This fits in int32 (max 2.147×10^9) but just barely — about 56% of the range. Using `unsigned int` for distances gives 2× headroom (max 4.29×10^9). But signed int works if coords are truly in [-10^4, 10^4].

**float32 is dangerous**: 24-bit mantissa can only represent integers exactly up to 16,777,216. A distance of 1,200,000,001 and 1,200,000,002 would map to the same float, corrupting tiebreaking. **Use int32 for all distance computations if coords are integers.**

### Trap 4: Integer division semantics for k-means centroids

C/CUDA truncate toward zero: `-7 / 2 = -3` (not -4). This is the correct behavior for this assignment. Don't use `floorf()` or any other floor-division variant — standard integer division gives the right answer.

For empty clusters (count = 0): guard against division by zero. Keep the centroid unchanged.

### Trap 5: Self-exclusion in KNN vs self-inclusion in k-means

- KNN: skip self when computing neighbors. In the brute-force kernel: `if (ref_idx == query_id) continue;`
- K-means: the point IS in its own cluster. The histogram counts all cluster members including self.

### Trap 6: Negative coordinate integer division for spatial hashing (Part 2)

C integer division truncates toward zero: `-5000 / 1000 = -5`, `-4999 / 1000 = -4`. This means cell boundaries are asymmetric around zero. Use floor division for consistent cells:
```c
int floor_div(int a, int b) {
    return a / b - (a % b != 0 && (a ^ b) < 0);
}
```

### Trap 7: Output point order

Output must be in the same order as input. If you sort points for any reason (lexicographic sort, Morton code sort, etc.), maintain the original index mapping to write output in correct order.

### Trap 8: K-means centroid initialization

"Initialise the centroids using first k points" — this means literally the first k points in the input file, using their coordinates as initial centroids. Not random, not k-means++.

---

## 3. CUDA CONCEPTS YOU NEED (LEARNING GUIDE)

This section teaches CUDA from scratch, covering only what you need for this assignment. Read this, write the small exercises, then move to the build phases.

### 3.1 The Execution Model (Hour 0-1)

**The hardware**: A GPU has many **Streaming Multiprocessors (SMs)**. K40 has 15 SMs. Each SM has 192 CUDA cores (total 2880). Each SM can run up to 2048 threads concurrently.

**The software abstraction**:
- **Thread**: Smallest unit. Has its own registers and program counter.
- **Warp**: 32 threads that execute the SAME instruction at the SAME time (SIMT — Single Instruction Multiple Thread). On Kepler, warps are truly lockstep.
- **Block** (aka thread block): A group of threads (you choose the size, typically 128-512). All threads in a block run on the same SM and can share data via shared memory.
- **Grid**: A collection of blocks. You launch a grid of blocks, each containing the same number of threads.

**A kernel** is a function that runs on the GPU. You write it with `__global__`:
```c
__global__ void myKernel(int *data, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;  // global thread index
    if (i < n) data[i] *= 2;
}

// Launch: <<<numBlocks, threadsPerBlock>>>
int blocks = (n + 255) / 256;
myKernel<<<blocks, 256>>>(d_data, n);
```

`blockIdx.x` = which block this thread is in (0 to numBlocks-1)
`threadIdx.x` = which thread within the block (0 to 255)
`blockDim.x` = threads per block (256 in this case)

**Exercise 1**: Write a kernel that adds two arrays element-wise. Allocate device memory with `cudaMalloc`, copy data with `cudaMemcpy`, launch kernel, copy result back, verify on CPU.

### 3.2 Memory Hierarchy (Hour 1-2)

From fastest to slowest:

1. **Registers** (per-thread): ~1 cycle latency. Each thread gets up to 255 registers on Kepler. Local variables go here automatically.

2. **Shared memory** (per-block): ~5 cycles. 48 KB per SM on K40. Declared with `__shared__`. ALL threads in a block can read/write the same shared memory. You MUST use `__syncthreads()` to ensure all threads have finished writing before others read.

3. **L2 cache** (chip-wide): Automatic, 1.5 MB on K40.

4. **Global memory** (device DRAM): ~400-600 cycles. 12 GB on K40. This is where your input/output arrays live. **Coalesced access is critical**: when 32 threads in a warp access 32 consecutive 4-byte addresses, it's ONE memory transaction. When they access scattered addresses, it can be up to 32 separate transactions (32× slower).

5. **Read-only data cache** (per-SM): 48 KB, separate from L1. Accessed via `__ldg()` intrinsic or `const __restrict__` pointers. Excellent for scattered reads (like looking up neighbor intensities by index). **Use this on Kepler.**

**SoA vs AoS**: For coalesced access, use Structure of Arrays:
```c
// GOOD: SoA — threads accessing x[0], x[1], ..., x[31] = one transaction
int *x, *y, *z, *intensity;

// BAD: AoS — threads accessing point[0].x, point[1].x, ... = strided access
struct Point { int x, y, z, intensity; } *points;
```

**Exercise 2**: Implement tiled matrix transpose using shared memory. This teaches the core pattern: cooperative load → `__syncthreads()` → compute → write.

### 3.3 Shared Memory and Synchronization (Hour 2-2.5)

```c
__global__ void tiledExample(int *input, int *output, int n) {
    __shared__ int tile[256];  // shared across all 256 threads in this block
    
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    
    // All threads cooperatively load data into shared memory
    if (i < n) tile[threadIdx.x] = input[i];
    __syncthreads();  // BARRIER: wait for ALL threads to finish loading
    
    // Now every thread can read any element of tile[]
    // ... do computation ...
    
    __syncthreads();  // if you're going to reuse tile[] for another purpose
}
```

**Rules**:
- `__syncthreads()` must be reached by ALL threads in the block (no divergent branches around it)
- Shared memory is partitioned into 32 banks (4 bytes each). If two threads access the same bank, it's a "bank conflict" — serialized access. Exception: if all threads read the same address, it's a "broadcast" (free).

### 3.4 Atomics (Hour 2.5-3)

When multiple threads write to the same memory location, you need atomics:
```c
atomicAdd(&counter, 1);    // thread-safe increment
atomicMin(&min_val, my_val); // thread-safe minimum
atomicOr(&flag, 1);         // thread-safe bitwise OR
```

On Kepler:
- Global memory atomics are resolved in the L2 cache — reasonably fast (~100 cycles)
- Shared memory int32 atomics ARE hardware-supported (not software-emulated), but slower than on newer architectures
- **No signed 64-bit atomicAdd on sm_35**. Unsigned 64-bit is available. For signed, use int32 or offset encoding.

**Exercise 3**: Build a 256-bin histogram of 10^6 random values using shared memory atomics per block, then atomicAdd to merge into a global histogram. This is directly relevant to the assignment.

### 3.5 Warp-Level Primitives (Hour 3-3.5)

On Kepler sm_35, warps execute in lockstep. You can use **warp shuffle** to exchange data between lanes without shared memory:

```c
// Sum all 32 lanes' values into lane 0
__inline__ __device__ int warpReduceSum(int val) {
    for (int offset = 16; offset > 0; offset /= 2)
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    return val;  // only lane 0 has the correct total
}
```

`__shfl_down_sync(mask, val, offset)` — each lane gets the value from the lane `offset` positions below it. The `0xFFFFFFFF` mask means all 32 lanes participate. **Always use the `_sync` variants** — the non-sync versions are deprecated in CUDA 9.0+.

### 3.6 Error Checking (Hour 3.5-4)

CUDA calls can fail silently. Always check:
```c
#define CUDA_CHECK(call) do { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d: %s\n", \
                __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(1); \
    } \
} while(0)

// Usage:
CUDA_CHECK(cudaMalloc(&d_x, n * sizeof(int)));
CUDA_CHECK(cudaMemcpy(d_x, h_x, n * sizeof(int), cudaMemcpyHostToDevice));

// After kernel launch:
myKernel<<<grid, block>>>(...);
CUDA_CHECK(cudaGetLastError());       // check launch errors
CUDA_CHECK(cudaDeviceSynchronize());  // check execution errors
```

### 3.7 Timing (Hour 4 — learn when you need it)

```c
cudaEvent_t start, stop;
cudaEventCreate(&start);
cudaEventCreate(&stop);

cudaEventRecord(start);
myKernel<<<grid, block>>>(...);
cudaEventRecord(stop);
cudaEventSynchronize(stop);

float ms = 0;
cudaEventElapsedTime(&ms, start, stop);
printf("Kernel took %.3f ms\n", ms);
```

---

## 4. PART 1: EXACT KNN

### Algorithm: Tiled brute-force with streaming top-k

For n ≤ 10^5, brute-force O(n²) is optimal on GPU. The key insight: never store the n×n distance matrix. Process reference points in tiles through shared memory, maintaining only the top-k per query point.

### Kernel design

**Single kernel**, one thread per query point. Each block cooperatively loads tiles of reference points into shared memory. Each thread computes distances to all points in the tile and updates its private top-k list.

```c
#define TILE_SIZE 256  // tune this: 128, 256, 512
#define MAX_K 256      // compile-time max; actual k passed as parameter

__global__ void brute_force_knn(
    const int* __restrict__ px, const int* __restrict__ py, const int* __restrict__ pz,
    int *knn_indices,      // output [n * k], column-major: knn_indices[j * n + i]
    int n, int k
) {
    int qid = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Query point coords (stays in registers for the entire kernel)
    int qx, qy, qz;
    if (qid < n) { qx = px[qid]; qy = py[qid]; qz = pz[qid]; }
    
    // Top-k in registers: sorted by (distance ASC, then lex order of the point)
    // For k ≤ 32, this uses 32 × 2 = 64 registers — feasible
    int best_dist[MAX_K];
    int best_idx[MAX_K];
    for (int j = 0; j < k; j++) { best_dist[j] = INT_MAX; best_idx[j] = INT_MAX; }
    
    // Shared memory for reference tile
    __shared__ int tile_x[TILE_SIZE];
    __shared__ int tile_y[TILE_SIZE];
    __shared__ int tile_z[TILE_SIZE];
    
    for (int tile_start = 0; tile_start < n; tile_start += TILE_SIZE) {
        // Cooperative tile load
        int load_idx = tile_start + threadIdx.x;
        if (load_idx < n) {
            tile_x[threadIdx.x] = px[load_idx];
            tile_y[threadIdx.x] = py[load_idx];
            tile_z[threadIdx.x] = pz[load_idx];
        }
        __syncthreads();
        
        if (qid < n) {
            int tile_end = min(TILE_SIZE, n - tile_start);
            for (int j = 0; j < tile_end; j++) {
                int rid = tile_start + j;
                if (rid == qid) continue;  // skip self
                
                int dx = qx - tile_x[j];
                int dy = qy - tile_y[j];
                int dz = qz - tile_z[j];
                int dist = dx*dx + dy*dy + dz*dz;
                
                // Compare against worst in top-k (last element, since sorted)
                if (dist < best_dist[k-1] || 
                    (dist == best_dist[k-1] && 
                     lex_less(tile_x[j], tile_y[j], tile_z[j],
                              /* coords of point best_idx[k-1] — need to store or recompute */))) {
                    // Insertion sort into correct position
                    insert_into_topk(best_dist, best_idx, k, dist, rid,
                                     tile_x[j], tile_y[j], tile_z[j]);
                }
            }
        }
        __syncthreads();
    }
    
    // Write results — column-major for coalesced writes
    if (qid < n) {
        for (int j = 0; j < k; j++) {
            knn_indices[j * n + qid] = best_idx[j];
        }
    }
}
```

### Tiebreaking implementation

For lexicographic tiebreaking, you need to compare coordinates of the candidate vs the current k-th best. Problem: once a point is in the top-k list, you only stored its index, not its coordinates. Options:

**Option A (simplest)**: Store a lex_key per point. Before uploading to GPU, compute `lex_key[i]` that encodes lexicographic order as a single comparable integer. Pre-sort points by (x,y,z), assign lex_key[i] = sort_rank. Then tiebreaking is just `lex_key[rid] < lex_key[best_idx[k-1]]`. This uses one extra int per point in the top-k list.

**Option B (no pre-sort)**: Encode coordinates into a 64-bit composite:
```c
// Offset coords to [0, 20001], pack into 64 bits
// Each coord needs 15 bits (2^15 = 32768 > 20001)
long long lex_key = ((long long)(x + 10001) << 30) | ((long long)(y + 10001) << 15) | (z + 10001);
```
Store this as the tie-breaking key. 64-bit comparison is native on K40.

**Option C (in-register coords)**: Store (dist, x, y, z, idx) tuples in the top-k list. For k=32, that's 32 × 5 × 4 = 640 bytes = 160 registers — too many (Kepler limit 255). Only works for very small k.

**Recommendation**: Option A. Pre-sort on CPU with OpenMP, O(n log n), takes < 1ms for n=10^5. Upload `lex_rank[n]` array to GPU. Top-k comparison:
```c
bool is_better = (dist < best_dist[k-1]) ||
                 (dist == best_dist[k-1] && lex_rank[rid] < best_lex[k-1]);
```

Each top-k entry stores: `(dist, lex_rank, original_index)` — 3 ints = 12 bytes. For k=32: 384 bytes = 96 registers. Tight but feasible.

### Memory layout

- Input: SoA — `d_px[n]`, `d_py[n]`, `d_pz[n]`, `d_intensity[n]`, `d_lex_rank[n]`
- Output: column-major `knn_indices[k * n]` — so `knn_indices[j * n + i]` = j-th neighbor of point i
- Column-major ensures that when all threads write their j-th neighbor simultaneously, they write to consecutive addresses (coalesced)

### Grid sizing

`blocks = (n + TILE_SIZE - 1) / TILE_SIZE`, `threads = TILE_SIZE`. Each thread = one query point.

For TILE_SIZE=256: 391 blocks, 256 threads/block = 100,096 threads. K40 has 15 SMs × 2048 max threads = 30,720 concurrent threads. So blocks execute in waves of ~120 blocks, ~3.3 waves total.

---

## 5. PART 2: APPROXIMATE KNN

### Algorithm: Grid-based spatial hashing with expanding shell search

For 3D integer coordinates, spatial hashing crushes all alternatives:
- **LSH**: designed for high dimensions; overkill and memory-heavy for d=3
- **KD-trees**: GPU-unfriendly (divergent traversal paths, scattered memory access)
- **Morton code sort**: simpler fallback (see Emergency Fallbacks), 90-98% recall

Spatial hashing: divide space into uniform cells of size s×s×s. Each point hashes to a cell. To find KNN, search the query's cell + expanding shells of neighbor cells until k neighbors are found.

### Build phase (3 kernels)

**Kernel 1: Compute cell hash per point**
```c
__global__ void compute_hash(
    const int *px, const int *py, const int *pz,
    unsigned int *hashes,   // output: hash per point
    int *point_ids,          // output: initialized to 0..n-1
    int n, int cell_size, int table_size
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    
    // Floor division for consistent cell boundaries with negative coords
    int cx = floor_div(px[i], cell_size);
    int cy = floor_div(py[i], cell_size);
    int cz = floor_div(pz[i], cell_size);
    
    // Teschner spatial hash
    unsigned int h = ((unsigned int)(cx * 73856093) ^
                      (unsigned int)(cy * 19349663) ^
                      (unsigned int)(cz * 83492791)) % table_size;
    
    hashes[i] = h;
    point_ids[i] = i;
}
```

**Kernel 2: Sort (hash, point_id) pairs by hash**

For n = 10^5 with bounded hash range, **counting sort** is simplest:
1. Histogram: count points per hash bucket
2. Prefix sum on histogram → starting offsets per bucket
3. Scatter: place each point at its bucket's offset

This is 3 simple kernels (or one kernel + two passes). Avoids implementing a full radix sort.

Alternatively, implement a simple **radix sort** on the 32-bit hash: 4 passes × 8 bits each. Each pass does a per-block histogram, prefix sum, and scatter. Well-documented pattern.

**Kernel 3: Find cell boundaries**
```c
__global__ void find_cell_bounds(
    const unsigned int *sorted_hashes,
    int *cell_start, int *cell_end,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    
    unsigned int h = sorted_hashes[i];
    if (i == 0 || h != sorted_hashes[i-1]) cell_start[h] = i;
    if (i == n-1 || h != sorted_hashes[i+1]) cell_end[h] = i + 1;
}
// Initialize cell_start to -1 before this kernel (marks empty cells)
```

### Query phase (1 kernel)

```c
__global__ void approx_knn_query(
    const int *sorted_px, const int *sorted_py, const int *sorted_pz,
    const int *sorted_orig_idx,   // original index of each sorted point
    const int *cell_start, const int *cell_end,
    const int *qx, const int *qy, const int *qz,
    const int *lex_rank,
    int *knn_indices,   // output [n * k]
    int n, int k, int cell_size, int table_size
) {
    int qid = blockIdx.x * blockDim.x + threadIdx.x;
    if (qid >= n) return;
    
    int x = qx[qid], y = qy[qid], z = qz[qid];
    int cx = floor_div(x, cell_size);
    int cy = floor_div(y, cell_size);
    int cz = floor_div(z, cell_size);
    
    // Top-k in registers (same as brute-force)
    int best_dist[MAX_K], best_idx[MAX_K], best_lex[MAX_K];
    for (int j = 0; j < k; j++) { best_dist[j] = INT_MAX; best_idx[j] = -1; best_lex[j] = INT_MAX; }
    
    for (int shell = 0; shell <= MAX_SHELLS; shell++) {
        for (int dx = -shell; dx <= shell; dx++) {
            for (int dy = -shell; dy <= shell; dy++) {
                for (int dz = -shell; dz <= shell; dz++) {
                    // Only process cells on the shell boundary
                    if (abs(dx) < shell && abs(dy) < shell && abs(dz) < shell)
                        continue;
                    
                    unsigned int h = hash_func(cx+dx, cy+dy, cz+dz, table_size);
                    int start = cell_start[h];
                    if (start < 0) continue;
                    int end = cell_end[h];
                    
                    for (int j = start; j < end; j++) {
                        int orig = sorted_orig_idx[j];
                        if (orig == qid) continue;
                        int ddx = x - sorted_px[j];
                        int ddy = y - sorted_py[j];
                        int ddz = z - sorted_pz[j];
                        int dist = ddx*ddx + ddy*ddy + ddz*ddz;
                        // Insert into top-k if better...
                    }
                }
            }
        }
        
        // Early termination: if k-th best distance < min possible distance to next shell
        // Next shell's closest point is at least (shell * cell_size) away in one axis
        // So squared distance ≥ (shell * cell_size)²
        long long min_next = (long long)shell * cell_size;
        if (best_idx[k-1] >= 0 && best_dist[k-1] <= (int)(min_next * min_next))
            break;
    }
    
    // Write results
    for (int j = 0; j < k; j++)
        knn_indices[j * n + qid] = best_idx[j];
}
```

### Cell size selection

The critical tuning parameter. For uniform random data in [-10^4, 10^4]:
- Average nearest-neighbor distance ≈ (volume/n)^(1/3) ≈ (8×10^12 / 10^5)^(1/3) ≈ 4300
- Cell size of 1000-3000 places 1-10 points per occupied cell
- Usually need 2-4 shells (27-343 cells searched) to find k=32 neighbors
- Larger cell size → fewer shells needed → faster, but more points per cell to scan

**Sweep values**: s = 500, 1000, 2000, 3000, 5000. Measure MAE and runtime for each. Report the tradeoff curve.

### Hash table sizing

`table_size` should be a prime number, roughly 2-4× the number of occupied cells. For n=10^5 points in cells of size 1000: space is 20000/1000 = 20 cells per axis, max 8000 occupied cells. Use `table_size = 32749` (prime near 2^15). Larger table → fewer hash collisions (false positives in cell lookup) → better accuracy at cost of memory.

---

## 6. PART 3: K-MEANS

### Algorithm: GPU Lloyd's with per-iteration assign + update

Two kernels per iteration, plus a convergence check.

### Assignment kernel

Each thread = one point, finds nearest centroid. Centroids loaded into shared memory for fast broadcast access.

```c
__global__ void kmeans_assign(
    const int* __restrict__ px, const int* __restrict__ py, const int* __restrict__ pz,
    const int *cx, const int *cy, const int *cz,  // current centroids [k_clusters]
    int *assignments,       // output: cluster id per point [n]
    int *old_assignments,   // previous assignments for convergence check
    int *changed_flag,      // single int, atomicOr if any change
    int n, int k_clusters
) {
    extern __shared__ int smem[];  // size: 3 * k_clusters * sizeof(int)
    int *scx = smem;
    int *scy = smem + k_clusters;
    int *scz = smem + 2 * k_clusters;
    
    // Cooperative centroid load
    for (int j = threadIdx.x; j < k_clusters; j += blockDim.x) {
        scx[j] = cx[j]; scy[j] = cy[j]; scz[j] = cz[j];
    }
    __syncthreads();
    
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    
    int x = px[i], y = py[i], z = pz[i];
    int best_c = 0, best_dist = INT_MAX;
    
    for (int c = 0; c < k_clusters; c++) {
        int dx = x - scx[c], dy = y - scy[c], dz = z - scz[c];
        int dist = dx*dx + dy*dy + dz*dz;
        
        if (dist < best_dist) {
            best_dist = dist;
            best_c = c;
        } else if (dist == best_dist) {
            // Tiebreak: lexicographically smaller centroid
            if (scx[c] < scx[best_c] ||
                (scx[c] == scx[best_c] && (scy[c] < scy[best_c] ||
                (scy[c] == scy[best_c] && scz[c] < scz[best_c])))) {
                best_c = c;
            }
        }
    }
    
    int old = old_assignments[i];
    assignments[i] = best_c;
    if (old != best_c) atomicOr(changed_flag, 1);
}
```

Shared memory needed: `3 * k * sizeof(int)`. For k=1000: 12 KB — fits in 48 KB easily. For k > 4000, tile centroids through shared memory.

### Update kernel (accumulate + divide)

```c
// Phase 1: Accumulate sums and counts
__global__ void kmeans_accumulate(
    const int *px, const int *py, const int *pz,
    const int *assignments,
    int *sum_x, int *sum_y, int *sum_z,   // [k_clusters], zeroed before launch
    int *counts,                             // [k_clusters], zeroed before launch
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int c = assignments[i];
    atomicAdd(&sum_x[c], px[i]);
    atomicAdd(&sum_y[c], py[i]);
    atomicAdd(&sum_z[c], pz[i]);
    atomicAdd(&counts[c], 1);
}

// Phase 2: Divide (tiny kernel — k threads)
__global__ void kmeans_divide(
    int *cx, int *cy, int *cz,
    const int *sum_x, const int *sum_y, const int *sum_z,
    const int *counts, int k_clusters
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= k_clusters) return;
    if (counts[c] > 0) {
        cx[c] = sum_x[c] / counts[c];  // integer truncation toward zero — correct
        cy[c] = sum_y[c] / counts[c];
        cz[c] = sum_z[c] / counts[c];
    }
    // else: keep centroid unchanged (empty cluster)
}
```

Overflow check for sums: max |sum| = 10^4 × 10^5 = 10^9. Fits in int32 (max 2.1×10^9). Safe.

### Convergence detection

```c
// Host loop
int h_changed = 1;
int *d_changed, *d_assignments, *d_old_assignments;
// ... allocate ...

for (int iter = 0; iter < T && h_changed; iter++) {
    // Swap assignment buffers
    int *temp = d_old_assignments;
    d_old_assignments = d_assignments;
    d_assignments = temp;
    
    cudaMemset(d_changed, 0, sizeof(int));
    
    int smem_bytes = 3 * k * sizeof(int);
    kmeans_assign<<<(n+255)/256, 256, smem_bytes>>>(
        d_px, d_py, d_pz, d_cx, d_cy, d_cz,
        d_assignments, d_old_assignments, d_changed, n, k);
    
    cudaMemset(d_sum_x, 0, k * sizeof(int));
    cudaMemset(d_sum_y, 0, k * sizeof(int));
    cudaMemset(d_sum_z, 0, k * sizeof(int));
    cudaMemset(d_counts, 0, k * sizeof(int));
    
    kmeans_accumulate<<<(n+255)/256, 256>>>(
        d_px, d_py, d_pz, d_assignments,
        d_sum_x, d_sum_y, d_sum_z, d_counts, n);
    
    kmeans_divide<<<(k+255)/256, 256>>>(
        d_cx, d_cy, d_cz, d_sum_x, d_sum_y, d_sum_z, d_counts, k);
    
    // Copy just 4 bytes for convergence check
    cudaMemcpy(&h_changed, d_changed, sizeof(int), cudaMemcpyDeviceToHost);
}
```

### After convergence: compute cluster sizes for histogram equalization

```c
// d_counts already has cluster sizes from the last update kernel.
// But we need to copy it to be used by the histogram equalization.
// For each point i: m = counts[assignments[i]]
// Pass both arrays to the histogram EQ kernel.
```

---

## 7. HISTOGRAM EQUALIZATION KERNEL

This kernel is shared by all three parts. It takes a list of neighbor indices per point and produces equalized intensities.

### Two variants needed

**Variant A: For KNN (Parts 1 & 2)** — fixed k neighbors per point, stored as `knn_indices[j * n + i]`

**Variant B: For K-means (Part 3)** — variable-size neighborhoods (entire clusters). Different data structure: for each point, the "neighborhood" is all points with the same cluster assignment.

For Variant B, the neighbor list is implicit: point i's neighbors are all points j where `assignments[j] == assignments[i]`. Building explicit neighbor lists would be wasteful. Instead:

1. Sort points by cluster assignment → points in the same cluster become contiguous
2. Build cluster_start/cluster_end arrays (same pattern as spatial hash cell boundaries)
3. Each point's neighborhood = `sorted_indices[cluster_start[c]..cluster_end[c]]`

### Kernel (Variant A — KNN)

```c
__global__ void histogram_eq_knn(
    const int *intensity,          // [n]
    int *new_intensity,            // output [n]
    const int *knn_indices,        // [k * n], column-major
    int n, int k
) {
    // One warp per point
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;
    int warp_in_block = (threadIdx.x / 32);
    
    if (warp_id >= n) return;
    
    // Shared histogram: one per warp, 256 ints = 1 KB
    __shared__ int hist[8][256];  // 8 warps per block (blockDim=256)
    
    int m = k;  // for KNN, m = k
    
    // Clear histogram
    for (int v = lane; v < 256; v += 32)
        hist[warp_in_block][v] = 0;
    __syncwarp(0xFFFFFFFF);
    
    // Build histogram from neighbors
    for (int j = lane; j < k; j += 32) {
        int neighbor = knn_indices[j * n + warp_id];
        int val = __ldg(&intensity[neighbor]);  // read-only cache for scattered access
        atomicAdd(&hist[warp_in_block][val], 1);
    }
    __syncwarp(0xFFFFFFFF);
    
    // Lane 0: prefix sum + equalization
    if (lane == 0) {
        int my_I = intensity[warp_id];
        int cdf_min = 0;
        int cumsum = 0;
        int cdf_at_I = 0;
        
        for (int v = 0; v < 256; v++) {
            cumsum += hist[warp_in_block][v];
            if (cumsum > 0 && cdf_min == 0) cdf_min = cumsum;
            if (v == my_I) cdf_at_I = cumsum;
        }
        
        int result;
        if (m == cdf_min || m == 0) {
            result = my_I;
        } else {
            result = (int)((long long)(cdf_at_I - cdf_min) * 255 / (m - cdf_min));
            if (result < 0) result = 0;
            if (result > 255) result = 255;
        }
        new_intensity[warp_id] = result;
    }
}
```

Launch: `<<<(n * 32 + 255) / 256, 256>>>` — each warp of 32 threads handles one point, 8 warps per block.

Actually, simpler way to compute grid:
```c
int total_threads = n * 32;  // one warp per point
int block_size = 256;        // 8 warps per block
int grid_size = (total_threads + block_size - 1) / block_size;
```

### Kernel (Variant B — K-means)

```c
__global__ void histogram_eq_kmeans(
    const int *intensity,           // [n], original order
    int *new_intensity,             // output [n]
    const int *assignments,         // [n], cluster id per point
    const int *sorted_by_cluster,   // [n], point indices sorted by cluster
    const int *cluster_start,       // [k], start offset per cluster
    const int *cluster_end,         // [k], end offset per cluster (exclusive)
    int n
) {
    // For k-means with potentially large clusters, use one BLOCK per point
    // (not one warp) — more threads to iterate over large neighborhoods
    int point_id = blockIdx.x;
    if (point_id >= n) return;
    
    int my_cluster = assignments[point_id];
    int c_start = cluster_start[my_cluster];
    int c_end = cluster_end[my_cluster];
    int m = c_end - c_start;  // cluster size
    
    __shared__ int hist[256];
    
    // Clear histogram — all threads in block cooperate
    for (int v = threadIdx.x; v < 256; v += blockDim.x)
        hist[v] = 0;
    __syncthreads();
    
    // Build histogram — all threads cooperate over cluster members
    for (int j = c_start + threadIdx.x; j < c_end; j += blockDim.x) {
        int member = sorted_by_cluster[j];
        int val = __ldg(&intensity[member]);
        atomicAdd(&hist[val], 1);
    }
    __syncthreads();
    
    // Thread 0: prefix sum + equalization
    if (threadIdx.x == 0) {
        int my_I = intensity[point_id];
        int cdf_min = 0, cumsum = 0, cdf_at_I = 0;
        
        for (int v = 0; v < 256; v++) {
            cumsum += hist[v];
            if (cumsum > 0 && cdf_min == 0) cdf_min = cumsum;
            if (v == my_I) cdf_at_I = cumsum;
        }
        
        int result;
        if (m == cdf_min || m == 0) {
            result = my_I;
        } else {
            result = (int)((long long)(cdf_at_I - cdf_min) * 255 / (m - cdf_min));
            if (result < 0) result = 0;
            if (result > 255) result = 255;
        }
        new_intensity[point_id] = result;
    }
}
```

Launch: `<<<n, 256>>>` — one block per point. This wastes threads for small clusters but correctly handles large clusters. For optimization, you could dispatch different block sizes for different cluster size ranges, but one-block-per-point is simplest and correct.

**Important optimization for k-means histogram EQ**: Many points in the same cluster share the same histogram. Instead of recomputing per-point, compute ONE histogram per cluster, then apply equalization to all points in that cluster. This reduces work from O(n × avg_cluster_size) to O(total_points + n × 256):

```c
// Better approach:
// 1. Compute one histogram per cluster (k histograms total)
// 2. For each cluster, compute CDF (sequential, 256 elements)
// 3. For each point, look up its cluster's CDF and apply the formula
```

This is significantly faster for k-means since cluster sizes can be large. Implementation:

```c
// Kernel 1: Build histograms per cluster
__global__ void build_cluster_histograms(
    const int *intensity, const int *assignments,
    int *cluster_histograms,  // [k * 256]
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int c = assignments[i];
    int val = intensity[i];
    atomicAdd(&cluster_histograms[c * 256 + val], 1);
}

// Kernel 2: Compute CDF per cluster and equalize each point
__global__ void equalize_from_cluster_hist(
    const int *intensity,
    int *new_intensity,
    const int *assignments,
    const int *cluster_histograms,  // [k * 256]
    const int *cluster_sizes,        // [k]
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    
    int c = assignments[i];
    int m = cluster_sizes[c];
    const int *hist = &cluster_histograms[c * 256];
    
    // Compute CDF up to my intensity (sequential per-thread, 256 max)
    int my_I = intensity[i];
    int cdf_min = 0, cumsum = 0, cdf_at_I = 0;
    for (int v = 0; v < 256; v++) {
        cumsum += hist[v];
        if (cumsum > 0 && cdf_min == 0) cdf_min = cumsum;
        if (v == my_I) cdf_at_I = cumsum;
    }
    
    int result;
    if (m == cdf_min || m == 0) result = my_I;
    else {
        result = (int)((long long)(cdf_at_I - cdf_min) * 255 / (m - cdf_min));
        if (result < 0) result = 0;
        if (result > 255) result = 255;
    }
    new_intensity[i] = result;
}
```

This is much cleaner. Each thread redundantly computes the CDF for its cluster (256 iterations of addition), but that's cheap and avoids all the complexity of per-cluster shared memory management.

---

## 8. KEPLER K40 OPTIMIZATION PLAYBOOK

### Use `__ldg()` for scattered reads

On Kepler, the standard L1 cache only caches **local memory** (register spills), not global memory. Global loads go through L2 only — unless you use the **read-only data cache** (48 KB per SM, separate from L1). Access it with:
```c
int val = __ldg(&array[scattered_index]);
```
Or declare pointers as `const __restrict__`:
```c
__global__ void kernel(const int* __restrict__ data, ...) {
    // all reads from 'data' automatically use read-only cache
}
```

Use this for: intensity lookups by neighbor index, coordinate lookups by sorted index — any scattered access pattern.

### Shared memory configuration

```c
cudaFuncSetCacheConfig(myKernel, cudaFuncCachePreferShared);  // 48KB shared, 16KB L1
```
Since L1 only caches local memory on Kepler, 16 KB L1 is fine. Use this for all kernels that use shared memory.

### Launch bounds for occupancy

```c
__global__ __launch_bounds__(256, 6)  // max 256 threads/block, min 6 blocks/SM
void myKernel(...) { ... }
```
6 blocks × 256 threads = 1536 threads/SM (75% of 2048 max). This tells the compiler to use ≤ 42 registers/thread (65536 / 1536 = 42.6).

Compile with `nvcc -Xptxas=-v` to see actual register usage. If it exceeds 42, add `--maxrregcount=42` to force spilling.

### Warp shuffle for reductions

```c
__inline__ __device__ int warpReduceSum(int val) {
    for (int offset = 16; offset > 0; offset /= 2)
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    return val;
}
```
Use for: convergence flag aggregation within warps before block-level reduction.

---

## 9. OPENMP INTEGRATION

OpenMP adds minimal speedup for n=10^5 on GPU, but the assignment encourages it and graders likely check for it.

### Where to use it

```c
// 1. Data loading — parse input lines in parallel
#pragma omp parallel for
for (int i = 0; i < n; i++) {
    // parse line i from pre-read buffer
}

// 2. Pre-sorting for lex_rank computation
// Use OpenMP-parallel merge sort, or just std::sort (which may use OpenMP internally with -fopenmp)

// 3. Output writing
#pragma omp parallel for
for (int i = 0; i < n; i++) {
    // format output line i into pre-allocated buffer
}

// 4. CPU-side verification during development
#pragma omp parallel for
for (int i = 0; i < n; i++) {
    // brute-force KNN for point i on CPU
}
```

### Compilation

`nvcc -arch=sm_35 -Xcompiler -fopenmp main.cu -o main`

The `-Xcompiler` flag passes `-fopenmp` to the host compiler (GCC). CUDA kernels are unaffected; OpenMP only applies to host code.

---

## 10. PHASED 45-HOUR ROADMAP

### Day 1 (March 23): Foundation — 10 hours

| Hours | Task | What you learn |
|-------|------|----------------|
| 0–4 | CUDA fundamentals (Section 3 of this doc) | Execution model, memory, shared mem, atomics |
| 4–6 | Project scaffold + data loader + SoA layout | cudaMalloc, cudaMemcpy, file I/O |
| 6–8 | Histogram EQ kernel (KNN variant) | Warp-level programming, `__syncwarp`, shared mem atomics |
| 8–10 | Test histogram EQ with synthetic data | CPU reference, edge cases, debugging skills |

### Day 2 (March 24): K-Means — 10 hours

| Hours | Task | What you learn |
|-------|------|----------------|
| 10–11 | Read parallel reduction whitepaper | Reduction patterns, warp shuffle |
| 11–14 | K-means assignment kernel | Shared memory broadcast, distance tiebreaking |
| 14–16 | K-means update kernel (atomicAdd) | Global atomics, convergence detection |
| 16–18 | Iteration loop + convergence | Host-device synchronization, minimal data transfer |
| 18–20 | K-means histogram EQ (cluster-based) + end-to-end test | Cluster histogram optimization, output verification |

### Day 3 (March 25): Exact KNN — 12 hours

| Hours | Task | What you learn |
|-------|------|----------------|
| 20–22 | Tiled matrix computation pattern | The core GPU compute pattern |
| 22–26 | Brute-force KNN kernel with streaming top-k | Tiling, register management, insertion sort in registers |
| 26–28 | Lexicographic tiebreaking (lex_rank approach) | Pre-sorting, multi-key comparison |
| 28–30 | End-to-end KNN: kernel → histogram EQ → output | Integration, coalesced output writes |
| 30–32 | Correctness verification + performance tuning | Profiling, launch bounds, cache config |

### Day 4 (March 26): Approx KNN + Polish — 13 hours

| Hours | Task | What you learn |
|-------|------|----------------|
| 32–34 | Spatial hashing concepts + counting sort on GPU | Hash functions, histogram-scatter pattern |
| 34–37 | Build phase kernels (hash + sort + cell bounds) | Multi-kernel pipelines |
| 37–39 | Query kernel (expanding shell search) | Nested loops in kernels, early termination |
| 39–41 | Cell size tuning + MAE measurement | Parameter sweeping, accuracy evaluation |
| 41–43 | Performance optimization pass (all parts) | Profiling, bottleneck identification |
| 43–44 | Report writing | Analysis, figures, tradeoff discussion |
| 44–45 | Final testing + edge cases | Robustness, output format verification |

### Risk-adjusted priority (if running behind)

1. **K-means first** (30 pts, cleanest GPU mapping, lowest risk)
2. **Exact KNN second** (25 pts, well-understood algorithm)
3. **Approximate KNN third** (30 pts, highest risk — see Emergency Fallbacks)
4. **Report always** (10 pts, never skip free marks)

---

## 11. FILE STRUCTURE

```
project/
├── main.cu              — entry point, file I/O, memory management, orchestration
├── knn.cu / knn.cuh     — Part 1: brute-force KNN kernel
├── approx_knn.cu / .cuh — Part 2: spatial hash build + query kernels
├── kmeans.cu / .cuh     — Part 3: assign + update kernels
├── histogram_eq.cu/.cuh — shared equalization kernels (KNN and k-means variants)
├── utils.cu / utils.cuh — sorting, lex_rank, CUDA_CHECK macro, timing helpers
├── Makefile
└── report.pdf
```

**Makefile**:
```makefile
NVCC = nvcc
NVCC_FLAGS = -arch=sm_35 -Xcompiler -fopenmp -O2

all: main

main: main.cu knn.cu approx_knn.cu kmeans.cu histogram_eq.cu utils.cu
	$(NVCC) $(NVCC_FLAGS) -o $@ $^

clean:
	rm -f main *.o knn.txt approx_knn.txt kmeans.txt
```

---

## 12. TESTING STRATEGY

### Unit tests (build these as you go)

**Histogram EQ**:
- All same intensity → output = 0 (or original if m == cdf_min)
- All 256 intensities equally represented → output ≈ input
- 2-element neighborhood: intensity 0 and 255 → work through formula by hand
- Negative numerator case: point's intensity below all neighbors

**KNN**:
- n=10, k=3: verify against CPU brute-force
- Equidistant points: stress-test tiebreaking
- All points at same location: all distances = 0, pure tiebreaking

**K-means**:
- k=1: one cluster, centroid = mean of all coords (integer division)
- k=n: each point is its own cluster, m=1, intensity unchanged
- k=2 with two obvious clusters: verify assignments
- Convergence in 1 iteration: already-optimal initial centroids

**Approx KNN**:
- Compare output intensities against exact KNN for small n
- Verify MAE decreases as cell size decreases (more shells searched)

### CPU reference implementation

Write a simple O(n²) CPU KNN + histogram EQ. Use this as ground truth. Run with OpenMP for speed during development:
```c
#pragma omp parallel for
for (int i = 0; i < n; i++) {
    // compute all n-1 distances, sort, take top k
    // build histogram, equalize
}
```

---

## 13. EXPECTED SPEEDUPS

| Part | Sequential (no -O3) | GPU estimate | Speedup |
|------|---------------------|-------------|---------|
| Exact KNN (n=10^5, k=32) | ~10-30 s | 5-50 ms | **200×–6000×** |
| Approx KNN vs own exact | — | 1-5 ms vs 5-50 ms | **5×–50×** |
| K-means (n=10^5, k=100, ~50 iter) | ~5-15 s | ~25 ms | **200×–600×** |

---

## 14. EMERGENCY FALLBACKS

### If spatial hashing is too hard (Part 2):

**Fallback A — Random subsampling**: Use your exact KNN kernel but on a random subset of n/R reference points. Speedup = R× with some accuracy loss. R=4 gives ~4× speedup with ~90% recall for uniform data. Implementation: 5 minutes of code changes.

**Fallback B — Morton code sort**: 
1. Compute Morton code for each point (interleave bits of offset coordinates)
2. Sort by Morton code (spatially nearby points become adjacent)
3. For each query, check ±W neighbors in sorted order (W > k)
4. Take the k nearest from those 2W candidates
- ~90-98% recall, simple sequential access pattern, no hash table
- Implementation: 2-3 hours

### If k is too large for register-based top-k (Part 1):

Use a **shared-memory max-heap** per thread. Each thread has a k-element heap in shared memory. Insertion is O(log k) instead of O(k). For k=256 with 64 threads/block: 64 × 256 × 8 bytes = 128 KB — exceeds 48 KB shared. Solution: reduce to 16 threads/block, or switch to a different strategy.

Alternative for large k: **two-pass approach**:
1. First pass: compute all n×n distances and find the k-th smallest distance per query (using a streaming quantile estimator or partial sort)
2. Second pass: collect all neighbors with distance ≤ threshold

### If running out of time:

The 10 report points are free — write the report even if code is incomplete. Describe what you would have done, what you learned, and include any partial results.

---

## APPENDIX: QUICK REFERENCE

### CUDA API cheat sheet
```c
// Memory
cudaMalloc(&d_ptr, bytes);
cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice);  // or DeviceToHost
cudaMemset(d_ptr, 0, bytes);
cudaFree(d_ptr);

// Launch
kernel<<<gridDim, blockDim, sharedMemBytes>>>(args...);
cudaDeviceSynchronize();

// Error checking
cudaGetLastError();  // after kernel launch
cudaGetErrorString(err);

// Timing
cudaEventCreate(&event);
cudaEventRecord(event);
cudaEventSynchronize(event);
cudaEventElapsedTime(&ms, start, stop);

// Device query
cudaGetDeviceProperties(&prop, 0);
printf("SMs: %d, Shared/SM: %d\n", prop.multiProcessorCount, prop.sharedMemPerMultiprocessor);
```

### Key compile flags
```bash
nvcc -arch=sm_35           # target Kepler
     -Xcompiler -fopenmp   # OpenMP for host
     -O2                   # optimize
     -Xptxas=-v            # show register usage
     --maxrregcount=42     # limit registers (if needed)
     -lineinfo             # for profiling with nvprof
```

### Common pitfalls
- Forgetting `__syncthreads()` after shared memory writes → race condition
- Forgetting `if (i < n) return;` guard → out-of-bounds access
- Forgetting `cudaDeviceSynchronize()` before reading results → garbage data
- Using `printf` in kernels — works but slow, use only for debugging small launches
- Integer overflow in `blockIdx.x * blockDim.x` for large grids → use `(long long)blockIdx.x * blockDim.x` if needed (not an issue for n=10^5)
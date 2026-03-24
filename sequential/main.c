// PRISM - Parallel Resampling and Intensity Smoothing Machine
// sequential/main.c
//
// okay so this is the CPU reference version. no CUDA, no parallelism yet.
// i'm writing this first because i want to actually understand the algorithm
// before i try to throw it onto a GPU and make it fast.
// also this becomes my ground truth later - if the GPU output matches this, i'm correct.
//
// three approaches, three output files:
//   exact KNN       -> knn.txt
//   approximate KNN -> approx_knn.txt
//   k-means         -> kmeans.txt

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>

// i'm using SoA (Structure of Arrays) layout instead of AoS (Array of Structures)
// the difference matters a lot on GPU so i want to build the habit here
//
// AoS would be: struct Point { int x, y, z, I; } points[N];
// problem: if i want points[0].x, points[1].x, points[2].x...
// they're 16 bytes apart (sizeof Point) so cache can't prefetch them nicely
//
// SoA is: int px[N], py[N], pz[N], pI[N];
// now all x values sit together in memory... one cache line gives me 16 of them
// on GPU this is the difference between coalesced (fast) and scattered (dead slow) access

#define MAX_N 100001
#define MAX_K 129           // test generator says k <= 128, so 129 is safe
#define MAX_INTENSITY 256

int px[MAX_N], py[MAX_N], pz[MAX_N], pI[MAX_N];
int n, k, T;

// squared euclidean distance between points i and j
// i'm NOT doing sqrt here... why would i? if d1 < d2 then d1^2 < d2^2 too
// sqrt is expensive and adds floating point precision issues for no reason
//
// overflow check because i've been burned before:
// coords are in [-10000, 10000], so worst case diff per axis = 20000
// 20000^2 = 4*10^8, times 3 axes = 1.2*10^9
// INT_MAX = 2.1*10^9 ... so we're fine with int32
static inline int dist_sq(int i, int j) {
    int dx = px[i] - px[j];
    int dy = py[i] - py[j];
    int dz = pz[i] - pz[j];
    return dx*dx + dy*dy + dz*dz;
}

// tiebreak: is point a lexicographically smaller than point b?
// spec says when two points are equidistant, pick the lex-smaller one
// lex order means: compare x first, if equal compare y, if equal compare z
static inline int lex_less(int a, int b) {
    if (px[a] != px[b]) return px[a] < px[b];
    if (py[a] != py[b]) return py[a] < py[b];
    return pz[a] < pz[b];
}

// ── histogram equalization ────────────────────────────────────────────────────
//
// this is the actual thing the assignment is about. everything else (KNN, k-means)
// is just a way to define "neighborhood"... this function is what does the real work.
//
// the idea: given a point and its m neighbors, remap the point's intensity
// to improve local contrast. think of it like adjusting brightness/contrast
// on a photo but only using nearby pixels, not the whole image.
//
// how it works in 3 steps:
//   1. histogram: count how many neighbors have each intensity value (0-255)
//   2. CDF: running sum of histogram... C[v] = how many neighbors have intensity <= v
//   3. remap: new_I = floor( (C[my_I] - C_min) / (m - C_min) * 255 )
//
// C_min is the first nonzero value in the CDF
// m is the neighborhood size (k for KNN, cluster size for k-means)
static int histogram_eq(int *neighbors, int m, int my_I) {

    // step 1: build histogram
    int H[MAX_INTENSITY] = {0};
    for (int j = 0; j < m; j++) H[pI[neighbors[j]]]++;

    // step 2: CDF... just a running sum over the histogram
    // also tracking cdf_min = first nonzero cumulative value
    int C[MAX_INTENSITY];
    int cdf_min = 0;
    int cumsum  = 0;
    for (int v = 0; v < MAX_INTENSITY; v++) {
        cumsum += H[v];
        C[v]    = cumsum;
        if (cumsum > 0 && cdf_min == 0) cdf_min = cumsum;
    }

    // edge case: if m == cdf_min the denominator is zero, keep original intensity
    // this happens when all m neighbors have the exact same intensity value
    // (the CDF jumps straight from 0 to m at that value, so cdf_min = m)
    if (m == cdf_min) return my_I;

    // step 3: remap formula
    // long long cast is just safety... (m * 255) could be 10^5 * 255 = 2.5*10^7
    // that fits int32 fine but i don't want to think about it, cast is free
    int num   = C[my_I] - cdf_min;
    int den   = m - cdf_min;
    int new_I = (int)((long long)num * 255 / den);

    // can new_I go negative? yes actually
    // if my_I is below all neighbors' intensities, C[my_I] = 0
    // so num = 0 - cdf_min which is negative... clamp it
    if (new_I < 0)   new_I = 0;
    if (new_I > 255) new_I = 255;

    return new_I;
}

// ── PART 1: exact KNN ─────────────────────────────────────────────────────────
//
// for each point i, find its k nearest neighbors by euclidean distance
// self is excluded. tiebreak equidistant points by lex order.
//
// algorithm: pure brute force O(n^2)
// for each query, check every other point and keep the k best
// yes it's slow, that's intentional... GPU version will be 1000x faster
//
// i'm keeping a sorted array of size k (sorted by distance ascending)
// so the worst current neighbor is always at index k-1
// if a new candidate beats index k-1, insert it in the right place

typedef struct {
    int dist;
    int idx;
} Neighbor;

// try to insert candidate (d, j) into the top-k list
// if it doesn't beat the current worst, just return
static void try_insert(Neighbor *best, int k_size, int d, int j) {
    int last = k_size - 1;

    // does this candidate beat the worst in our current top-k?
    int beats = 0;
    if (d < best[last].dist) {
        beats = 1;
    } else if (d == best[last].dist && best[last].idx >= 0 && lex_less(j, best[last].idx)) {
        beats = 1;  // same distance but j is lex-smaller... j wins
    }
    if (!beats) return;

    // walk left to find where this candidate belongs in sorted order
    int pos = last;
    while (pos > 0) {
        int prev = pos - 1;
        int go_left = 0;
        if (d < best[prev].dist) {
            go_left = 1;
        } else if (d == best[prev].dist && best[prev].idx >= 0 && lex_less(j, best[prev].idx)) {
            go_left = 1;
        }
        if (go_left) pos--;
        else break;
    }

    // shift everything right from pos to last-1, then insert at pos
    for (int s = last; s > pos; s--) best[s] = best[s-1];
    best[pos].dist = d;
    best[pos].idx  = j;
}

void run_exact_knn(int *new_intensity) {
    Neighbor best[MAX_K];

    for (int i = 0; i < n; i++) {
        // start with infinity sentinels so any real point beats them
        for (int j = 0; j < k; j++) { best[j].dist = INT_MAX; best[j].idx = -1; }

        for (int j = 0; j < n; j++) {
            if (j == i) continue;   // skip self... obvious but easy to forget
            try_insert(best, k, dist_sq(i, j), j);
        }

        int neighbors[MAX_K];
        for (int j = 0; j < k; j++) neighbors[j] = best[j].idx;

        // spec page 3: "in case of KNN algorithms, m = k"
        // not k+1, not anything else... just k
        new_intensity[i] = histogram_eq(neighbors, k, pI[i]);
    }
}

// ── PART 2: approximate KNN (morton code sort) ────────────────────────────────
//
// brute force is O(n^2)... fine for n=100 but painful for n=100000
// approximate KNN trades a bit of accuracy for a lot of speed
//
// i'm using morton codes (Z-order curve) for this
// idea: take the binary bits of x, y, z and interleave them into one 64-bit number
//
// example:  x = b2 b1 b0
//           y = c2 c1 c0
//           z = d2 d1 d0
// morton  = d2 c2 b2  d1 c1 b1  d0 c0 b0
//
// the cool property: points that are close in 3D tend to have similar morton codes
// so if i sort all points by morton code, spatially nearby points end up adjacent
// then to find k neighbors of point i, i just check ±W positions in sorted order
// instead of all n points... way faster
//
// accuracy isn't perfect (~90-95% recall for uniform data) but good enough
// the report section covers the accuracy vs speed tradeoff in detail

// expand a 21-bit int so each bit has 2 zeros padding after it
// before: b2 b1 b0
// after:  b2 00 b1 00 b0
// this lets me interleave 3 of these without any bit overlap
static unsigned long long expand_bits(unsigned int v) {
    unsigned long long x = v & 0x1fffff;   // need at most 21 bits (2^21 > 20001)
    x = (x | x << 32) & 0x1f00000000ffff;
    x = (x | x << 16) & 0x1f0000ff0000ff;
    x = (x | x <<  8) & 0x100f00f00f00f00f;
    x = (x | x <<  4) & 0x10c30c30c30c30c3;
    x = (x | x <<  2) & 0x1249249249249249;
    return x;
}

static unsigned long long morton_code(int x, int y, int z) {
    // offset to [0, 20000] first so everything is non-negative before bit tricks
    unsigned int ux = (unsigned int)(x + 10000);
    unsigned int uy = (unsigned int)(y + 10000);
    unsigned int uz = (unsigned int)(z + 10000);
    // x gets bit positions 0,3,6,...  y gets 1,4,7,...  z gets 2,5,8,...
    return expand_bits(ux) | (expand_bits(uy) << 1) | (expand_bits(uz) << 2);
}

typedef struct {
    unsigned long long code;
    int orig_idx;
} MortonEntry;

static int cmp_morton(const void *a, const void *b) {
    const MortonEntry *ma = (const MortonEntry *)a;
    const MortonEntry *mb = (const MortonEntry *)b;
    if (ma->code < mb->code) return -1;
    if (ma->code > mb->code) return  1;
    return 0;
}

void run_approx_knn(int *new_intensity) {

    // compute morton code for each point
    MortonEntry *entries = malloc(n * sizeof(MortonEntry));
    for (int i = 0; i < n; i++) {
        entries[i].code     = morton_code(px[i], py[i], pz[i]);
        entries[i].orig_idx = i;
    }

    // sort by morton code
    // after this, spatially close points are (mostly) next to each other in the array
    qsort(entries, n, sizeof(MortonEntry), cmp_morton);

    // i need to know: for original point i, where does it sit in sorted order?
    // build a reverse lookup for that
    int *sorted_pos = malloc(n * sizeof(int));
    for (int i = 0; i < n; i++) sorted_pos[entries[i].orig_idx] = i;

    // window size: how many positions left and right to search
    // W = 4*k is empirically decent... bigger W = better recall but slower
    // i'll experiment with this for the report
    int W = 4 * k;
    if (W > n - 1) W = n - 1;

    Neighbor best[MAX_K];

    for (int i = 0; i < n; i++) {
        for (int j = 0; j < k; j++) { best[j].dist = INT_MAX; best[j].idx = -1; }

        int my_pos = sorted_pos[i];
        int lo = my_pos - W; if (lo < 0)  lo = 0;
        int hi = my_pos + W; if (hi >= n) hi = n - 1;

        for (int p = lo; p <= hi; p++) {
            int j = entries[p].orig_idx;
            if (j == i) continue;
            try_insert(best, k, dist_sq(i, j), j);
        }

        int neighbors[MAX_K];
        for (int j = 0; j < k; j++) {
            // shouldn't happen with W=4k but if window was too small, fall back to 0
            neighbors[j] = (best[j].idx >= 0) ? best[j].idx : 0;
        }

        new_intensity[i] = histogram_eq(neighbors, k, pI[i]);
    }

    free(entries);
    free(sorted_pos);
}

// ── PART 3: k-means clustering ────────────────────────────────────────────────
//
// instead of finding the k nearest points, i'm grouping all n points into k clusters
// then each point's neighborhood = everyone else in its cluster
// so m = cluster size, which varies per point (unlike KNN where m is always k)
//
// lloyd's algorithm, the classic:
//   1. init: centroid[c] = coords of input point c (first k points, spec says so)
//   2. assign: each point joins the cluster of its nearest centroid
//   3. update: each centroid moves to the integer mean of its assigned points
//   4. repeat until nothing changes or T iterations are done
//
// two things to be careful about:
//   - tiebreak for equidistant centroids: lex-smaller centroid wins
//   - integer division in C truncates toward zero: -7/2 = -3, not -4
//     spec says "integer division" so C's default behavior is exactly right

void run_kmeans(int *new_intensity) {
    int *cx = malloc(k * sizeof(int));
    int *cy = malloc(k * sizeof(int));
    int *cz = malloc(k * sizeof(int));

    int *assignments     = malloc(n * sizeof(int));
    int *old_assignments = malloc(n * sizeof(int));

    long long *sum_x = malloc(k * sizeof(long long));
    long long *sum_y = malloc(k * sizeof(long long));
    long long *sum_z = malloc(k * sizeof(long long));
    int       *counts = malloc(k * sizeof(int));

    // init: first k points become the initial centroids
    for (int c = 0; c < k; c++) { cx[c] = px[c]; cy[c] = py[c]; cz[c] = pz[c]; }

    for (int i = 0; i < n; i++) old_assignments[i] = -1;

    for (int iter = 0; iter < T; iter++) {

        // assign: each point finds its nearest centroid
        int changed = 0;
        for (int i = 0; i < n; i++) {
            int best_c = 0;
            long long best_d = LLONG_MAX;

            for (int c = 0; c < k; c++) {
                long long dx = px[i] - cx[c];
                long long dy = py[i] - cy[c];
                long long dz = pz[i] - cz[c];
                long long d  = dx*dx + dy*dy + dz*dz;

                if (d < best_d) {
                    best_d = d; best_c = c;
                } else if (d == best_d) {
                    // tiebreak: lex-smaller centroid wins
                    if (cx[c] < cx[best_c] ||
                       (cx[c] == cx[best_c] && cy[c] < cy[best_c]) ||
                       (cx[c] == cx[best_c] && cy[c] == cy[best_c] && cz[c] < cz[best_c])) {
                        best_c = c;
                    }
                }
            }

            assignments[i] = best_c;
            if (assignments[i] != old_assignments[i]) changed = 1;
        }

        if (!changed) break;  // converged, nothing moved

        memcpy(old_assignments, assignments, n * sizeof(int));

        // update: move each centroid to mean of its cluster
        memset(sum_x,  0, k * sizeof(long long));
        memset(sum_y,  0, k * sizeof(long long));
        memset(sum_z,  0, k * sizeof(long long));
        memset(counts, 0, k * sizeof(int));

        for (int i = 0; i < n; i++) {
            int c = assignments[i];
            sum_x[c] += px[i]; sum_y[c] += py[i]; sum_z[c] += pz[i];
            counts[c]++;
        }

        for (int c = 0; c < k; c++) {
            if (counts[c] > 0) {
                cx[c] = (int)(sum_x[c] / counts[c]);
                cy[c] = (int)(sum_y[c] / counts[c]);
                cz[c] = (int)(sum_z[c] / counts[c]);
            }
            // empty cluster: centroid stays where it is, no div by zero
        }
    }

    // now histogram equalization
    // m = cluster size for each point, NOT k
    //
    // smart thing to do here: build ONE histogram per cluster, reuse it for all
    // points in that cluster. instead of recomputing the histogram for every
    // single point (which would be O(n * cluster_size)), i do it once per cluster
    // and each point just reads from it. O(n + k*256) total instead.

    int *cluster_size = malloc(k * sizeof(int));
    memset(cluster_size, 0, k * sizeof(int));
    for (int i = 0; i < n; i++) cluster_size[assignments[i]]++;

    // flat 2D array: cluster_hist[c * 256 + v] = count of intensity v in cluster c
    int *cluster_hist = calloc(k * MAX_INTENSITY, sizeof(int));
    for (int i = 0; i < n; i++) cluster_hist[assignments[i] * MAX_INTENSITY + pI[i]]++;

    for (int i = 0; i < n; i++) {
        int c    = assignments[i];
        int m    = cluster_size[c];
        int *H   = &cluster_hist[c * MAX_INTENSITY];
        int my_I = pI[i];

        // walk 256 buckets to get the CDF at my_I
        // yes this is redundant for points in the same cluster but it's only 256 adds
        int cdf_min = 0, cumsum = 0, cdf_at_I = 0;
        for (int v = 0; v < MAX_INTENSITY; v++) {
            cumsum += H[v];
            if (cumsum > 0 && cdf_min == 0) cdf_min = cumsum;
            if (v == my_I) { cdf_at_I = cumsum; break; }
        }

        if (m == cdf_min || m == 0) { new_intensity[i] = my_I; continue; }

        int new_I = (int)((long long)(cdf_at_I - cdf_min) * 255 / (m - cdf_min));
        if (new_I < 0)   new_I = 0;
        if (new_I > 255) new_I = 255;
        new_intensity[i] = new_I;
    }

    free(cx); free(cy); free(cz);
    free(assignments); free(old_assignments);
    free(sum_x); free(sum_y); free(sum_z); free(counts);
    free(cluster_size); free(cluster_hist);
}

// ── main ──────────────────────────────────────────────────────────────────────

static void write_output(const char *filename, int *new_intensity) {
    FILE *f = fopen(filename, "w");
    if (!f) { perror("fopen"); exit(1); }
    for (int i = 0; i < n; i++)
        fprintf(f, "%d %d %d %d\n", px[i], py[i], pz[i], new_intensity[i]);
    fclose(f);
}

int main(int argc, char **argv) {
    const char *input_file = (argc > 1) ? argv[1] : "input.txt";

    FILE *f = fopen(input_file, "r");
    if (!f) { perror("fopen input"); return 1; }

    if (fscanf(f, "%d %d %d", &n, &k, &T) != 3) { fprintf(stderr, "bad header\n"); return 1; }
    for (int i = 0; i < n; i++) {
        if (fscanf(f, "%d %d %d %d", &px[i], &py[i], &pz[i], &pI[i]) != 4) {
            fprintf(stderr, "bad point %d\n", i); return 1;
        }
    }
    fclose(f);

    printf("n=%d k=%d T=%d\n", n, k, T);
    int *new_intensity = malloc(n * sizeof(int));

    printf("running exact KNN...\n");
    run_exact_knn(new_intensity);
    write_output("knn.txt", new_intensity);
    printf("done -> knn.txt\n");

    printf("running approximate KNN (morton sort)...\n");
    run_approx_knn(new_intensity);
    write_output("approx_knn.txt", new_intensity);
    printf("done -> approx_knn.txt\n");

    printf("running k-means...\n");
    run_kmeans(new_intensity);
    write_output("kmeans.txt", new_intensity);
    printf("done -> kmeans.txt\n");

    free(new_intensity);
    return 0;
}
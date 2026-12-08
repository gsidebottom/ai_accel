/* fmm.c: fast matrix multiplication on Apple silicon (fmm.h), and the core of bench_fmm.
 *
 * A plan is a sequence of fused levels from the top -- SW (the <2x2x2:7> level: DPS's most
 * accurate point, in Q(sqrt 3), Eq. (36) of their ISSAC 2024 paper, or Strassen-Winograd with
 * gen_kernels.py --sw winograd), D48 (the rank-48 <4x4x4:48> scheme of Dumas, Pernet and Sedoglavic, as their
 * 262-operation accurate program; see gen_kernels.py), SW2 (the 2x2 level's Kronecker square) --
 * ending in a leaf: G (one GEMM, Accelerate), its products
 * as k single-threaded GEMM streams (Gk) or with NEON products (GkNj), or classical blocked
 * (B2/B4/B8).  A fused level streams once over its input and output blocks with the scheme's
 * linear program evaluated per element position in registers (kernels.h, from gen_kernels.py);
 * a level over a level over GEMM streams can pipeline its sub-problems (X+p: their passes on p
 * threads while the GEMMs run), two such levels nest (X+/Z+p/...).
 *
 * The planner: a level costs its passes plus r times its sub-plan at n/g, a GEMM leaf its time
 * inside the level above it (or alone, on top), a pipelined level its passes plus r times the
 * steady time per sub-problem plus fill and drain; all measured once per machine and precision
 * (the calibration) and cached; dynamic programming picks the cheapest plan, optionally within
 * an error-growth budget (a per-level error model measured with the calibration).
 */
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>
#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <time.h>

#include "fmm.h"
#include "kernels.h"
#include "neon_gemm.h"
#ifdef FMM_GPU
#include "gpu_leaf.h"
#endif

/* R = A B (A m x k, B k x n, row-major) with every entry a compensated dot product (Ogita, Rump
 * and Oishi's Dot2: each product split exactly by an FMA, the sum accumulated with an error-free
 * TwoSum), as accurate as the product in twice the precision, then rounded to double: the exact
 * reference of the f64 error model and of bench_fmm's FMM_EXACT.  Blocks of 16 rows by 256
 * columns reuse each row of B across 16 rows of A. */
static void dd_gemm(size_t m, size_t kk, size_t n, const double *A, const double *B, double *R) {
    enum { IB = 16, JB = 256 };
    dispatch_apply((m + IB - 1) / IB, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t bi) {
        double *s = malloc(IB * JB * sizeof(double)), *c = malloc(IB * JB * sizeof(double));
        size_t i0 = bi * IB, i1 = i0 + IB < m ? i0 + IB : m;
        for (size_t j0 = 0; j0 < n; j0 += JB) {
            size_t w = j0 + JB < n ? JB : n - j0;
            memset(s, 0, IB * JB * sizeof(double));
            memset(c, 0, IB * JB * sizeof(double));
            for (size_t k = 0; k < kk; k++) {
                const double *restrict b = B + k * n + j0;
                for (size_t i = i0; i < i1; i++) {
                    const double a = A[i * kk + k];
                    double *restrict si = s + (i - i0) * JB, *restrict ci = c + (i - i0) * JB;
                    for (size_t j = 0; j < w; j++) {
                        const double p = a * b[j], e = fma(a, b[j], -p);
                        const double t = si[j] + p, z = t - si[j];
                        ci[j] += ((si[j] - (t - z)) + (p - z)) + e;
                        si[j] = t;
                    }
                }
            }
            for (size_t i = i0; i < i1; i++)
                for (size_t j = 0; j < w; j++) R[i * n + j0 + j] = s[(i - i0) * JB + j] + c[(i - i0) * JB + j];
        }
        free(s);
        free(c);
    });
}

static double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static void *alloc_t(size_t bytes) {
    void *p = NULL;
    if (posix_memalign(&p, 16384, bytes ? bytes : 16) != 0) {
        perror("posix_memalign");
        exit(1);
    }
    return p;
}

/* extra elements between scratch blocks (FMM_PAD, default 1040: blocks of power-of-two size
 * would otherwise start at one offset modulo the cache's set span, and the 64 streams of a
 * fused 4x4 pass would fight over one set; measured 2.5x on the fused passes) */
static size_t fmm_pad(void) {
    const char *e = getenv("FMM_PAD");
    return e ? (size_t)atol(e) : 1040;
}

/* the f64 passes of the f32 path (FMM_F64PASS=1): the 4x4 scheme's passes read and write float
 * blocks but add in double, so a pass rounds only where it stores a block for the GEMM or the
 * output, once per element, instead of at every addition; the GEMMs are unchanged */
static int fmm_f64pass(void) {
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("FMM_F64PASS");
        v = e && atoi(e) > 0;
    }
    return v;
}

/* the passes claim their output lines with DC ZVA before writing them (FMM_ZVA=0: off).  A store
 * to a line that is not in the cache first reads the line from memory, although the pass will
 * overwrite all of it: a pass that writes 48 blocks and reads 16 so moves 112 blocks through the
 * memory system instead of 64 (measured: 123 GB/s of its own words, where the P pass, 48 in and 16
 * out, moves 155).  DC ZVA zeroes a whole line without reading it; claimed just ahead of the
 * kernel, tile by tile, the same pass moves 168 GB/s (probe_strip.c).  Returns the block size in
 * bytes that DC ZVA zeroes (64 on Apple silicon), or 0 if it is switched off or prohibited. */
static size_t fmm_zva(void) {
    static long v = -1;
    if (v < 0) {
        const char *e = getenv("FMM_ZVA");
        uint64_t id = 0;
#if defined(__aarch64__)
        __asm__("mrs %0, dczid_el0" : "=r"(id));
#else
        id = 16;
#endif
        v = (e && !atoi(e)) || (id & 16) ? 0 : (long)(4u << (id & 15));
    }
    return (size_t)v;
}

/* the smallest block size the planner considers (FMM_MINB, default 256) */
static size_t fmm_minb(void) {
    const char *e = getenv("FMM_MINB");
    return e ? (size_t)atol(e) : 256;
}

/* write 128 MB from every core: the next timed run starts with cold caches in both clusters,
 * as a sub-product does inside a plan (its factors were written long before) */
static void evict(void) {
    static unsigned char *buf;
    static unsigned char val;
    size_t len = (size_t)128 << 20, chunks = 64, step = len / chunks;
    if (!buf) buf = alloc_t(len);
    val++;
    dispatch_apply(chunks, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t ch) {
        memset(buf + ch * step, val, step);
    });
}

/* ---- plans: fused levels from the top, ending in a leaf -------------------------------- */
/* leaves: G = one GEMM; B2, B4, B8 = classical as g^3 block GEMMs of n/g accumulating into C.
 * fused levels: SW = the <2x2x2:7> level (DPS's Q(sqrt 3) point by default, Strassen-Winograd
 * with gen_kernels.py --sw winograd), D48 = DPS's <4x4x4:48>, SW2 = the 2x2 level's Kronecker
 * square <4x4x4:49>.  NONE (calibration only) skips the products, leaving a level's passes.  A plan
 * entry is a level code; the G leaf below a fused level may add k << 8 (written Gk): the
 * level's products as k single-threaded GEMM streams taking products in turn.  Plain G runs
 * them one at a time with Accelerate's own threading, which drives each SME unit (one per
 * cluster) from one thread; two or three threads per unit keep it busier.  Adding j << 16
 * (written GkNj) gives the level's last j products to NEON GEMMs on fmm_neon_threads() more
 * cores, in row slabs, while the streams take the others.  A fused level whose sub-plan is a
 * fused level over a G leaf may add 1 << 24 (written with +, e.g. D48+/D48/G6): its products
 * are pipelined, the passes of the neighbouring products on fmm_pass_threads() cores (or on
 * p cores, with p << 25, written D48+p) while the GEMMs of one product run. */
enum { LV_NONE = -1, LV_G = 0, LV_B2, LV_B4, LV_B8, LV_SW, LV_D48, LV_SW2, LV_R336, LV_R363, LV_R633,
       LV_T336, LV_T363, LV_T633, LV_K16, LV_K32, LV_K64, LV_N };
static const char *LV_NAME[LV_N] = {"G", "B2", "B4", "B8", "SW", "D48", "SW2", "R336", "R363", "R633", "T336", "T363", "T633",
                                    "K16", "K32", "K64"};
/* a level's grid g1 x g2 x g3 (A split into g1 x g2 blocks, B into g2 x g3, C into g1 x g3) and
 * its rank; the R levels are the three orientations of the accurate <3x3x6:40> scheme of
 * Dumas, Pernet and Sedoglavic (PLinOpt's 3x3x6_40_DPS-accurate and transposes; schemes/); the T
 * levels the three orientations of the ternary <3x3x6:42> scheme 3x3x6_m42_cr139 of Perminov's
 * catalogue (coefficients 0, +-1, 139 additions in its three programs: cheap passes, two products
 * more and about 2.8x the amplification of the R levels), available to named plans as a trial */
typedef struct { int g1, g2, g3, r; } lvdef_t;
static const lvdef_t LVDEF[LV_N] = {{1, 1, 1, 1},  {2, 2, 2, 8},  {4, 4, 4, 64}, {8, 8, 8, 512}, {2, 2, 2, 7},
                                    {4, 4, 4, 48}, {4, 4, 4, 49}, {3, 3, 6, 40}, {3, 6, 3, 40},  {6, 3, 3, 40},
                                    {3, 3, 6, 42}, {3, 6, 3, 42}, {6, 3, 3, 42},
                                    {16, 1, 1, 16}, {32, 1, 1, 32}, {64, 1, 1, 64}};
/* the K levels are the classical product cut into g strips of rows, C_i = A_i B: no passes and no
 * scratch (the strips are the operands, in place), g independent products of (m/g x k)(k x n) for
 * the engines below to share (named plans; the result is the GEMM's own, bit for bit) */
static int lv_split(int lv) { return lv >= LV_K16 && lv <= LV_K64; }
/* the fused levels the planner uses (SW2 has D48's passes and one product more; the T levels are
 * not in the menu: named plans only, until the trial says they pay) */
static const int FUSED[] = {LV_SW, LV_D48, LV_R336, LV_R363, LV_R633};
#define NFUSED ((int)(sizeof FUSED / sizeof FUSED[0]))
/* the shape of a product: (m x k) (k x n); a level divides it by its grid */
typedef struct { size_t m, k, n; } shape_t;
static shape_t sq(size_t n) { shape_t s = {n, n, n}; return s; }
static int shape_sq(shape_t s) { return s.m == s.k && s.k == s.n; }
static int shape_eq(shape_t a, shape_t b) { return a.m == b.m && a.k == b.k && a.n == b.n; }
/* the larger halves of every dimension: the blocks of the classical split (fmm_impl.h, exec_split) */
static shape_t shape_half(shape_t s) { return (shape_t){(s.m + 1) / 2, (s.k + 1) / 2, (s.n + 1) / 2}; }
static size_t shape_min(shape_t s) { size_t x = s.m < s.k ? s.m : s.k; return x < s.n ? x : s.n; }
static int lv_divides(int lv, shape_t s) {
    return s.m % LVDEF[lv].g1 == 0 && s.k % LVDEF[lv].g2 == 0 && s.n % LVDEF[lv].g3 == 0;
}
static shape_t lv_sub(int lv, shape_t s) {     /* the shape of the level's products */
    shape_t t = {s.m / LVDEF[lv].g1, s.k / LVDEF[lv].g2, s.n / LVDEF[lv].g3};
    return t;
}
static shape_t lv_up(int lv, shape_t t) {      /* the problem whose products have shape t */
    shape_t s = {t.m * LVDEF[lv].g1, t.k * LVDEF[lv].g2, t.n * LVDEF[lv].g3};
    return s;
}
#define PLAN_MAX 16
#define PLV(e) ((e) < 0 ? (e) : (e) & 0xff)     /* the level code of a plan entry */
#define PST(e) ((e) < 0 ? 0 : ((e) >> 8) & 0xff)  /* its GEMM streams */
#define PNE(e) ((e) < 0 ? 0 : ((e) >> 16) & 0xff) /* its products on NEON */
#define PPI(e) ((e) < 0 ? 0 : ((e) >> 24) & 1)    /* its sub-problems pipelined */
#define PPW(e) ((e) < 0 ? 0 : ((e) >> 25) & 0xf)  /* on this many pass threads (0: the default) */
#define PGP(e) ((e) < 0 ? 0 : ((e) >> 29) & 1)    /* its products shared with the GPU (f32, FMM_GPU builds) */
static const int STREAMS[] = {0, 3, 4, 6};       /* the stream counts the planner considers */
#define NSTREAMS ((int)(sizeof STREAMS / sizeof STREAMS[0]))
static int lv_leaf(int lv) { return lv <= LV_B8; }

/* pass threads beside the GEMM streams of a pipelined level (FMM_PASS_THREADS, default 2) */
static int fmm_pass_threads(void) {
    const char *e = getenv("FMM_PASS_THREADS");
    return e ? atoi(e) : 2;
}

/* NEON GEMM threads beside the streams of a GkNj leaf (FMM_NEON_THREADS, default 4) */
static int fmm_neon_threads(void) {
    const char *e = getenv("FMM_NEON_THREADS");
    return e ? atoi(e) : 4;
}
static int lv_grid(int lv) { return lv < 0 ? 1 : LVDEF[lv].g1; }     /* the square leaves' grid */
static int lv_rank(int lv) { return LVDEF[lv].r; }

/* scratch elements a plan needs on a problem of shape s: each fused level r blocks of each of its
 * three block shapes, pad apart (S, T, M); the levels below reuse their scratch product after
 * product */
static size_t plan_work(const int *plan, shape_t s) {
    int lv = PLV(plan[0]);
    if (lv_leaf(lv)) return 0;
    shape_t t = lv_sub(lv, s);
    if (lv_split(lv)) return plan_work(plan + 1, t);
    size_t pad = fmm_pad(), blocks = (size_t)lv_rank(lv) * ((t.m * t.k + pad) + (t.k * t.n + pad) + (t.m * t.n + pad));
    /* a pipelined level double-buffers the scratch of the level below */
    return blocks + (PPI(plan[0]) ? 2 : 1) * plan_work(plan + 1, t);
}

/* scratch elements of the classical split `depth` times over a plan run at the padded block shape S
 * (exec_split): at each split one block of C's larger half, at the bottom the padded copies of a
 * block's A, B and C and the plan's scratch */
static size_t split_work(int depth, const int *plan, shape_t s, shape_t S) {
    if (depth == 0) return S.m * S.k + S.k * S.n + S.m * S.n + plan_work(plan, S);
    shape_t h = shape_half(s);
    return h.m * h.n + split_work(depth - 1, plan, h, S);
}

static void plan_str(const int *plan, char *buf, size_t len) {
    buf[0] = 0;
    for (int i = 0; i < PLAN_MAX; i++) {
        int lv = PLV(plan[i]);
        char e[16];
        if (PNE(plan[i])) snprintf(e, sizeof e, "%s%dN%d", LV_NAME[lv], PST(plan[i]), PNE(plan[i]));
        else if (PGP(plan[i]) && PST(plan[i])) snprintf(e, sizeof e, "%s%dM", LV_NAME[lv], PST(plan[i]));
        else if (PGP(plan[i])) snprintf(e, sizeof e, "%sM", LV_NAME[lv]);
        else if (PST(plan[i])) snprintf(e, sizeof e, "%s%d", LV_NAME[lv], PST(plan[i]));
        else if (PPW(plan[i])) snprintf(e, sizeof e, "%s+%d", LV_NAME[lv], PPW(plan[i]));
        else snprintf(e, sizeof e, "%s%s", lv < 0 ? "NONE" : LV_NAME[lv], PPI(plan[i]) ? "+" : "");
        strncat(buf, e, len - strlen(buf) - 1);
        if (lv_leaf(lv)) break;
        strncat(buf, "/", len - strlen(buf) - 1);
    }
}

/* the named methods as plans, or "plan=D48/SW/G3"; a suffix @k gives the plan's G leaf k
 * streams; 0 if the method is not a plan or the plan does not divide the shape */
static int parse_plan(const char *meth, shape_t n, int *plan) {
    static const struct { const char *name, *levels; } NAMED[] = {
        {"classical", "G"},        {"blk2", "B2"},         {"blk4", "B4"},
        {"blk8", "B8"},            {"sw1", "SW/G"},        {"sw2rec", "SW/SW/G"},
        {"sw3rec", "SW/SW/SW/G"},  {"sw4rec", "SW/SW/SW/SW/G"},
        {"sw2", "SW2/G"},          {"sw2sw", "SW2/SW/G"},  {"dps48", "D48/G"},
        {"dps48sw", "D48/SW/G"},   {"dps48x2", "D48/D48/G"},
        {"r336", "R336/G"},        {"r363", "R363/G"},     {"r633", "R633/G"},
        {"r336x2", "R336/R363/G"}, {"r336x3", "R336/R363/R633/G"},
        {"swr336", "SW/R336/G"},   {"r336sw", "R336/SW/G"},
    };
    char name[128], buf[128];
    strncpy(name, meth, sizeof name - 1);
    name[sizeof name - 1] = 0;
    char *at = strchr(name, '@');
    int streams = at ? atoi(at + 1) : -1;
    if (at) *at = 0;
    const char *lv = NULL;
    for (size_t i = 0; i < sizeof NAMED / sizeof NAMED[0]; i++)
        if (!strcmp(name, NAMED[i].name)) lv = NAMED[i].levels;
    if (!lv && !strncmp(name, "plan=", 5)) lv = name + 5;
    if (!lv) return 0;
    strncpy(buf, lv, sizeof buf - 1);
    buf[sizeof buf - 1] = 0;
    int k = 0;
    shape_t sz = n;
    char *save = NULL;
    for (char *t = strtok_r(buf, "/", &save); t && k < PLAN_MAX; t = strtok_r(NULL, "/", &save)) {
        int found = -1, st = 0, ne = 0, pipe = 0, pw = 0, gp = 0;
        char *plus = strchr(t, '+');
        if (plus && plus > t) {
            pipe = 1;
            pw = atoi(plus + 1);
            *plus = 0;
        }
        for (int j = 0; j < LV_N; j++)
            if (!strcmp(t, LV_NAME[j])) found = j;
        if (found < 0 && t[0] == 'G' && isdigit((unsigned char)t[1])) {
            found = LV_G;
            char *rest;
            st = (int)strtol(t + 1, &rest, 10);
            if (*rest == 'N') ne = atoi(rest + 1);
            else if (*rest == 'M') gp = 1;      /* GkM: the products shared between k streams and the GPU */
        }
        if (found < 0 && !strcmp(t, "GM")) {    /* GM: between Accelerate's own threading and the GPU */
            found = LV_G;
            gp = 1;
        }
        if (found < 0 || !lv_divides(found, sz)) return 0;
        sz = lv_sub(found, sz);
        if (found == LV_G && streams >= 0 && k > 0) st = streams;
        if ((st || ne || gp) && k == 0) return 0;     /* streams need a level whose products they share */
        if (ne && !st) return 0;
        if (pipe && lv_leaf(found)) return 0;
        plan[k++] = found | (st << 8) | (ne << 16) | (pipe << 24) | ((pw & 0xf) << 25) | (gp << 29);
        if (lv_leaf(found)) return 1;
    }
    return 0;
}

/* ---- calibration and the planner ------------------------------------------------------- */
/* measured seconds per (kind, m).  A plan's top leaf alone: G m = one GEMM of size m, B2 m =
 * classical blocked 2x2 at size m (one call each, cold caches).  A fused level whose blocks have
 * size m: SW m, D48 m = its three passes; GSW m, GD48 m = its GEMM time per product run one at a
 * time (back to back: below about 1 ms a GEMM so takes 13-27% longer than alone), GkSW m, GkD48
 * m = the same with k streams.  Sub-problems of a pipelined level, each a level Y with blocks m
 * over k GEMM streams (3, 6) with p pass threads (2, 3, 4): PYkKpPs m = the steady time per sub-problem, PYkKpPo
 * m = the pipeline's fill and drain (a pipeline of q sub-problems takes q s + o) */
#define K_GIN 100   /* K_GIN + 16 k + level: GEMM per product inside that level, k streams */
#define K_GGPU 300  /* K_GGPU + 16 k + level: the same with the products shared with the GPU (GkM, k = 0: GM) */
#define K_PIPE 1000 /* K_PIPE + ((16 k + p) 2 + part) 16 + level: pipelined sub-problems */
#define K_PIPEG 5000 /* K_PIPEG + the same: pipelined sub-problems whose products are shared with the GPU */
#define K_ERR 9000  /* K_ERR + i: the error against the exact product, at n = N_E, of the GEMM alone (XG, i = 0), of
                     * each fused level of ERR_LV over the GEMM (XSW, ...; i = 1 + a) and of each ordered pair of
                     * them (XSW/D48: SW on top; i = 1 + NERR_LV + NERR_LV a + b): the root mean square over
                     * ERR_SEEDS random instances, since the max-norm error of one instance scatters 10-20% */
#define N_E 2304    /* divisible by 16 (D48/D48) and by 36 (the R levels in pairs); leaves of 64 and up */
#define NERR_LV 5
static const int ERR_LV[NERR_LV] = {LV_SW, LV_D48, LV_R336, LV_R363, LV_R633};
#define NERR (1 + NERR_LV + NERR_LV * NERR_LV)
#define ERR_SEEDS 4
/* the plan of error entry i */
static void err_plan(int i, int *plan) {
    memset(plan, 0, PLAN_MAX * sizeof *plan);       /* all leaves, LV_G */
    if (i > NERR_LV) {
        plan[0] = ERR_LV[(i - 1 - NERR_LV) / NERR_LV];
        plan[1] = ERR_LV[(i - 1 - NERR_LV) % NERR_LV];
    } else if (i > 0)
        plan[0] = ERR_LV[i - 1];
}
static void err_name(int i, char *buf, size_t len) {
    if (i > NERR_LV)
        snprintf(buf, len, "X%s/%s", LV_NAME[ERR_LV[(i - 1 - NERR_LV) / NERR_LV]], LV_NAME[ERR_LV[(i - 1 - NERR_LV) % NERR_LV]]);
    else
        snprintf(buf, len, "X%s", i > 0 ? LV_NAME[ERR_LV[i - 1]] : "G");
}
#define FMM_DEFAULT_GROWTH 1.0  /* the budget max_growth = 0 means: no less accurate than the GEMM */
#define PLAN_TIE 0.03           /* plans predicted within 3% of the fastest are ties (2% until 2026-11-23: at 3456 f64
                                 * a 2x2 plan predicted 2.1% faster, measured 1.3% faster, displaced a single level
                                 * with 0.84 of its error; results/tie3_picks_2026-11-23.txt) ... */
#define PLAN_TIE_GAIN 0.10      /* ... which a plan predicted at least 10% more accurate wins: the error model
                                 * resolves the ratio between two plans of one size to about 10% (it was 25%
                                 * with the model of one factor per level, which was good to about that) */
#define PLAN_TIE_GAIN_GPU 0.25  /* with the GPU the gain asked for is 25%, in proportion to its wider window: at 10% the
                                 * rule took R363/GM at 13824 f32, predicted 2.5% slower than R363+4/R336/G6M and
                                 * measured 16-20% slower (results/gpu_errmodel_2026-11-23.txt) */
#define PLAN_TIE_GPU 0.08       /* the window with the GPU, whose plans repeat to 10-20% only (the same plan runs
                                 * slower right after CPU-only work than after another GPU plan): at 13824 the
                                 * two-level pipeline predicted 0.50 s and the single level predicted 0.53 ran
                                 * 0.50-0.54 and 0.53, and the single level has 18% less error */
#define CALIB_FORMAT 5
static const int PIPE_K[] = {3, 6}, PIPE_P[] = {2, 3, 4};  /* the pipelines the planner considers */
#define NPIPE_K ((int)(sizeof PIPE_K / sizeof PIPE_K[0]))
#define NPIPE_P ((int)(sizeof PIPE_P / sizeof PIPE_P[0]))
/* with the GPU (f32, FMM_GPU builds): a level's products shared between the GPU and Accelerate's
 * own threading (GM) or six streams (G6M), on products whose smallest dimension is at least
 * GPU_MINB (below, a command buffer's overhead is the product's time, and plans interpolated
 * between calibrated sizes ran slower than the GEMM: 2048 f32, D48/G6M with 512-blocks, 0.86x);
 * pipelines of six streams and the GPU with 3 or 4 pass threads (the passes are what the faster
 * leaf waits for; 6 pass threads were calibrated too and dropped: the synthetic pipeline predicted
 * 0.48 s at 13824 where the plan ran 0.52-0.57, behind the 4-thread plan's 0.50); and on top the
 * K levels, the classical product in strips of rows.  A plan's
 * time depends on what ran just before by some 10-15% at 13824 (0.50 s after another GPU plan,
 * 0.58 after 1.5 s of the classical GEMM; keeping the GPU busy with throwaway products during the
 * first passes changed nothing, so it is not the GPU's clock) */
static const int GSTREAMS[] = {0, 6}, GPIPE_P[] = {3, 4};
#define NGSTREAMS ((int)(sizeof GSTREAMS / sizeof GSTREAMS[0]))
#define NGPIPE_P ((int)(sizeof GPIPE_P / sizeof GPIPE_P[0]))
#define GPIPE_K 6
#define GPU_MINB 576
static const int KLEVELS[] = {LV_K16, LV_K32, LV_K64};
#define K_MINROWS 48
/* the table's capacity: a square calibration to 13824 fills about 950 entries, each rectangular
 * shape calibrated for adds about 120 */
#define CALIB_MAX 4096
typedef struct {
    int kind[CALIB_MAX], n;
    shape_t s[CALIB_MAX];
    double t[CALIB_MAX];
    int gpu;    /* the planner may share products with the GPU (f32, an FMM_GPU build, a GPU, FMM_GPU != 0) */
    int nok;    /* ... but not through a K level (the caller's matrices cannot be wrapped for the GPU) */
} calib_t;

static int kind_gin(int lv, int streams) { return K_GIN + 16 * streams + lv; }
static int kind_ggpu(int lv, int streams) { return K_GGPU + 16 * streams + lv; }
static int kind_pipeg(int lv, int streams, int passes, int over) {
    return K_PIPEG + ((16 * streams + passes) * 2 + over) * 16 + lv;
}
static int kind_is_gpu(int kind) { return (kind >= K_GGPU && kind < K_PIPE) || (kind >= K_PIPEG && kind < K_ERR); }
static int kind_pipe(int lv, int streams, int passes, int over) {
    return K_PIPE + ((16 * streams + passes) * 2 + over) * 16 + lv;
}

static const char *kind_name(int kind) {
    static char buf[4][24];
    static int k;
    if (kind < K_GIN) return LV_NAME[kind];
    k = (k + 1) % 4;
    if (kind >= K_ERR) {
        err_name(kind - K_ERR, buf[k], sizeof buf[k]);
        return buf[k];
    }
    if (kind >= K_PIPE) {
        int g = kind >= K_PIPEG, x = kind - (g ? K_PIPEG : K_PIPE), lv = x % 16, over = (x / 16) % 2, sp = x / 32;
        snprintf(buf[k], sizeof buf[k], "P%sk%dp%d%s%c", LV_NAME[lv], sp / 16, sp % 16, g ? "M" : "", over ? 'o' : 's');
        return buf[k];
    }
    if (kind >= K_GGPU) {
        int st = (kind - K_GGPU) / 16, lv = (kind - K_GGPU) % 16;
        if (st) snprintf(buf[k], sizeof buf[k], "G%dM%s", st, LV_NAME[lv]);
        else snprintf(buf[k], sizeof buf[k], "GM%s", LV_NAME[lv]);
        return buf[k];
    }
    int st = (kind - K_GIN) / 16, lv = (kind - K_GIN) % 16;
    if (st) snprintf(buf[k], sizeof buf[k], "G%d%s", st, LV_NAME[lv]);
    else snprintf(buf[k], sizeof buf[k], "G%s", LV_NAME[lv]);
    return buf[k];
}

static int kind_parse(const char *s) {
    for (int v = 0; v < LV_N; v++)
        if (!strcmp(s, LV_NAME[v])) return v;
    if (s[0] == 'X')
        for (int i = 0; i < NERR; i++) {
            char name[24];
            err_name(i, name, sizeof name);
            if (!strcmp(s, name)) return K_ERR + i;
        }
    if (s[0] == 'P') {                      /* PD48k6p2s */
        const char *kp = strchr(s, 'k');
        if (!kp) return -1;
        char name[8] = {0};
        if (kp - s - 1 <= 0 || kp - s - 1 >= (int)sizeof name) return -1;
        memcpy(name, s + 1, (size_t)(kp - s - 1));
        int st, pw;
        char tail[4] = {0};
        if (sscanf(kp, "k%dp%d%3s", &st, &pw, tail) != 3) return -1;
        int g = tail[0] == 'M';
        const char *part = tail + g;
        if ((part[0] != 's' && part[0] != 'o') || part[1]) return -1;
        for (int v = 0; v < LV_N; v++)
            if (!strcmp(name, LV_NAME[v]))
                return g ? kind_pipeg(v, st, pw, part[0] == 'o') : kind_pipe(v, st, pw, part[0] == 'o');
        return -1;
    }
    if (s[0] != 'G') return -1;
    const char *p = s + 1;
    int st = 0;
    while (isdigit((unsigned char)*p)) st = 10 * st + (*p++ - '0');
    for (int v = 0; v < LV_N; v++)
        if (!strcmp(p, LV_NAME[v])) return kind_gin(v, st);
    if (*p == 'M')
        for (int v = 0; v < LV_N; v++)
            if (!strcmp(p + 1, LV_NAME[v])) return kind_ggpu(v, st);
    return -1;
}

static double calib_get(const calib_t *c, int kind, shape_t s) {
    for (int i = 0; i < c->n; i++)
        if (c->kind[i] == kind && shape_eq(c->s[i], s)) return c->t[i];
    return -1;
}

/* the square size whose entry of this kind costs what a rectangular shape's would, for a shape
 * that was not measured: GEMM-like entries (a leaf, the GEMM per product, a pipeline's steady and
 * fill times) go by flops, cbrt(m k n) (Accelerate runs rectangular shapes within 5% of the square
 * rate), the passes of a level by their traffic, (g1 g2 + r) m k + (g2 g3 + r) k n + (g1 g3 + r) m n
 * words for its blocks of each operand against (g1 g2 + g2 g3 + g1 g3 + 3 r) m'^2 for a square m' */
static double shape_equiv(int kind, shape_t s) {
    if (shape_sq(s)) return (double)s.m;
    if (kind < K_GIN && !lv_leaf(kind)) {
        lvdef_t d = LVDEF[kind];
        double w = (d.g1 * d.g2 + d.r) * ((double)s.m * s.k) + (d.g2 * d.g3 + d.r) * ((double)s.k * s.n) +
                   (d.g1 * d.g3 + d.r) * ((double)s.m * s.n);
        return sqrt(w / (d.g1 * d.g2 + d.g2 * d.g3 + d.g1 * d.g3 + 3 * d.r));
    }
    return cbrt((double)s.m * s.k * s.n);
}

/* a cost-model entry at any shape: the measured value, else log-log interpolation between the
 * nearest measured square sizes below and above the shape's equivalent square size (times go like
 * m^3 for GEMMs and m^2 for passes, so a straight line in log-log; for a rectangular shape an
 * estimate, which fmm_calibrate_mkn replaces by measurements); -1 outside the measured range */
static double calib_cost(const calib_t *c, int kind, shape_t s) {
    double m = shape_equiv(kind, s), tlo = -1, thi = -1, teq = -1;
    size_t lo = 0, hi = 0;
    for (int i = 0; i < c->n; i++) {
        if (c->kind[i] != kind) continue;
        if (shape_eq(c->s[i], s)) return c->t[i];
        if (!shape_sq(c->s[i])) continue;
        size_t cm = c->s[i].m;
        if ((double)cm == m) { teq = c->t[i]; continue; }
        if ((double)cm < m && cm > lo) { lo = cm; tlo = c->t[i]; }
        if ((double)cm > m && (hi == 0 || cm < hi)) { hi = cm; thi = c->t[i]; }
    }
    if (teq >= 0) return teq;
    if (lo == 0 || hi == 0 || tlo <= 0 || thi <= 0) return -1;
    double x = log(m / (double)lo) / log((double)hi / (double)lo);
    return tlo * pow(thi / tlo, x);
}

static void calib_put(calib_t *c, int kind, shape_t s, double t) {
    for (int i = 0; i < c->n; i++)
        if (c->kind[i] == kind && shape_eq(c->s[i], s)) { c->t[i] = t; return; }
    if (c->n == CALIB_MAX) {                /* dropped: the planner then lacks it (and re-measures it) */
        static int warned;
        if (!warned++) fprintf(stderr, "fmm: calibration table full (%d entries), entries dropped\n", CALIB_MAX);
        return;
    }
    c->kind[c->n] = kind;
    c->s[c->n] = s;
    c->t[c->n++] = t;
}

/* the entries plan_best needs for a problem of shape s (t = 0 placeholders): the leaves alone
 * at s, and for each fused level dividing s its passes and per-product GEMM (every stream count)
 * at its product shape, and the needs of that shape; the error model once, for square problems
 * of N_E and up */
static void calib_need(calib_t *need, shape_t s) {
    if (shape_sq(s) && s.m >= N_E)
        for (int i = 0; i < NERR; i++) calib_put(need, K_ERR + i, sq(N_E), 0);
    calib_put(need, LV_G, s, 0);
    if (shape_sq(s) && s.m % 2 == 0 && s.m / 2 >= fmm_minb()) calib_put(need, LV_B2, s, 0);
    for (int f = 0; f < NFUSED; f++) {
        int lv = FUSED[f];
        if (!lv_divides(lv, s) || shape_min(lv_sub(lv, s)) < fmm_minb()) continue;
        shape_t t = lv_sub(lv, s);
        calib_put(need, lv, t, 0);
        for (int i = 0; i < NSTREAMS; i++) calib_put(need, kind_gin(lv, STREAMS[i]), t, 0);
        if (need->gpu && shape_min(t) >= GPU_MINB)
            for (int i = 0; i < NGSTREAMS; i++) calib_put(need, kind_ggpu(lv, GSTREAMS[i]), t, 0);
        /* a pipelined level at s: its sub-problems are levels ly on products of shape t */
        for (int fy = 0; fy < NFUSED; fy++) {
            int ly = FUSED[fy];
            if (!lv_divides(ly, t) || shape_min(lv_sub(ly, t)) < fmm_minb()) continue;
            shape_t ty = lv_sub(ly, t);
            for (int a = 0; a < NPIPE_K; a++)
                for (int b = 0; b < NPIPE_P; b++)
                    for (int o = 0; o < 2; o++) calib_put(need, kind_pipe(ly, PIPE_K[a], PIPE_P[b], o), ty, 0);
            if (need->gpu && shape_min(ty) >= GPU_MINB)
                for (int b = 0; b < NGPIPE_P; b++)
                    for (int o = 0; o < 2; o++) calib_put(need, kind_pipeg(ly, GPIPE_K, GPIPE_P[b], o), ty, 0);
        }
        calib_need(need, t);
    }
}

/* the same for the problem itself: with the GPU also the K levels on top (their products are strips
 * of the problem, so they are measured for this shape only and are not interpolated) */
static void calib_need_top(calib_t *need, shape_t s) {
    calib_need(need, s);
    if (!need->gpu) return;
    for (int i = 0; i < (int)(sizeof KLEVELS / sizeof KLEVELS[0]); i++) {
        int lv = KLEVELS[i];
        if (!lv_divides(lv, s) || lv_sub(lv, s).m < K_MINROWS) continue;
        calib_put(need, lv, lv_sub(lv, s), 0);
        for (int j = 0; j < NGSTREAMS; j++) calib_put(need, kind_ggpu(lv, GSTREAMS[j]), lv_sub(lv, s), 0);
    }
}

static const char *machine(void) {
    static char buf[128];
    size_t len = sizeof buf;
    if (!buf[0] && sysctlbyname("machdep.cpu.brand_string", buf, &len, NULL, 0) != 0)
        strcpy(buf, "unknown");
    return buf;
}

/* the cache: FMM_CALIB_DIR (bench_fmm: results), default ~/Library/Caches/fmm */
static void calib_path(char *buf, size_t len, int f64) {
    const char *dir = getenv("FMM_CALIB_DIR");
    char def[1024];
    if (!dir) {
        const char *home = getenv("HOME");
        snprintf(def, sizeof def, "%s/Library/Caches/fmm", home ? home : ".");
        dir = def;
    }
    snprintf(buf, len, "%s/calib5_%s.txt", dir, f64 ? "f64" : "f32");
}

/* the GPU's entries live in their own file beside the cache (calib5gpu_f32.txt): builds without
 * the GPU and the Rust port read and rewrite the cache without knowing them */
static void calib_path_gpu(char *buf, size_t len) {
    calib_path(buf, len, 0);
    char *u = strrchr(buf, '_');
    if (u && (size_t)(u - buf) + 16 < len) strcpy(u, "gpu_f32.txt");
}

/* whether the planner may use the GPU in this precision */
static int gpu_mode(int f64) {
#ifdef FMM_GPU
    const char *e = getenv("FMM_GPU");
    return !f64 && !(e && !atoi(e)) && fmm_gpu_available();
#else
    (void)f64;
    return 0;
#endif
}

/* the cache, if it was measured on this machine with this padding, format and D48 program */
static void calib_load(calib_t *c, int f64) {
    char path[256], line[256], kind[16];
    memset(c, 0, sizeof *c);
    c->gpu = gpu_mode(f64);
    const char *re = getenv("FMM_RECALIB");
    if (re && atoi(re)) return;
    calib_path(path, sizeof path, f64);
    FILE *f = fopen(path, "r");
    if (!f) return;
    int ok_machine = 0, ok_pad = 0, ok_format = 0, ok_kernels = 0;
    char kernels[96];
    snprintf(kernels, sizeof kernels, "%s %d R %d SW %s %d", DPS48_PROGRAM, (int)DPS48_OPS,
             (int)(R336_OPS + R363_OPS + R633_OPS), SW_PROGRAM, (int)SW_OPS);
    shape_t s;
    double t;
    while (fgets(line, sizeof line, f)) {
        line[strcspn(line, "\n")] = 0;
        if (!strncmp(line, "# machine ", 10)) ok_machine = !strcmp(line + 10, machine());
        else if (!strncmp(line, "# pad ", 6)) ok_pad = (size_t)atol(line + 6) == fmm_pad();
        else if (!strncmp(line, "# format ", 9)) ok_format = atoi(line + 9) == CALIB_FORMAT;
        else if (!strncmp(line, "# kernels ", 10)) ok_kernels = !strcmp(line + 10, kernels);
        else if (line[0] != '#' && sscanf(line, "%15s %zu %zu %zu %lf", kind, &s.m, &s.k, &s.n, &t) == 5 &&
                 kind_parse(kind) >= 0)
            calib_put(c, kind_parse(kind), s, t);
    }
    fclose(f);
    if (!ok_machine || !ok_pad || !ok_format || !ok_kernels) {
        printf("# calibration %s is from another machine, padding, format or kernels: remeasuring\n", path);
        memset(c, 0, sizeof *c);
        c->gpu = gpu_mode(f64);
        return;
    }
    if (!c->gpu) return;
    /* the GPU's entries, valid with the cache they were measured beside (same header) */
    calib_path_gpu(path, sizeof path);
    f = fopen(path, "r");
    if (!f) return;
    int n0 = c->n;
    ok_machine = ok_pad = ok_format = ok_kernels = 0;
    while (fgets(line, sizeof line, f)) {
        line[strcspn(line, "\n")] = 0;
        if (!strncmp(line, "# machine ", 10)) ok_machine = !strcmp(line + 10, machine());
        else if (!strncmp(line, "# pad ", 6)) ok_pad = (size_t)atol(line + 6) == fmm_pad();
        else if (!strncmp(line, "# format ", 9)) ok_format = atoi(line + 9) == CALIB_FORMAT;
        else if (!strncmp(line, "# kernels ", 10)) ok_kernels = !strcmp(line + 10, kernels);
        else if (line[0] != '#' && sscanf(line, "%15s %zu %zu %zu %lf", kind, &s.m, &s.k, &s.n, &t) == 5 &&
                 kind_parse(kind) >= 0 && (kind_is_gpu(kind_parse(kind)) || lv_split(kind_parse(kind))))
            calib_put(c, kind_parse(kind), s, t);
    }
    fclose(f);
    if (!ok_machine || !ok_pad || !ok_format || !ok_kernels) c->n = n0;
}

/* one of the cache's two files: the entries with (gpu 1) or without (gpu 0) the GPU */
static void calib_save_file(const calib_t *c, int f64, int gpu) {
    char path[256];
    if (gpu) calib_path_gpu(path, sizeof path);
    else calib_path(path, sizeof path, f64);
    char *slash = strrchr(path, '/');
    if (slash) {                            /* the cache's directory, if it is new */
        *slash = 0;
        if (mkdir(path, 0755) != 0 && errno != EEXIST) perror(path);
        *slash = '/';
    }
    FILE *f = fopen(path, "w");
    if (!f) { perror(path); return; }
    if (gpu)
        fprintf(f, "# bench_fmm calibration, f32, the GPU's entries (beside calib5_f32.txt): GMX, GkMX = the GEMM time per "
                   "product of level X with its products shared between Accelerate's own threading (k streams) and the "
                   "GPU; PYkKpPMs, PYkKpPMo = pipelined sub-problems of level Y so shared; K16, K32, K64 = the classical "
                   "product in strips of rows (no passes: 0)\n");
    else
        fprintf(f, "# bench_fmm calibration, %s, seconds; entries kind m k n t for a product of shape (m x k)(k x n): "
                   "G = one GEMM of that shape, B2 = classical blocked 2x2 (one call each); SW, D48, R336, R363, R633 = "
                   "the three passes of one such level whose products have that shape; GSW, GD48, ... = its GEMM time "
                   "per product, GkSW, GkD48, ... = the same with k GEMM streams; PYkKpPs, PYkKpPo = pipelined "
                   "sub-problems of level Y (steady time, fill and drain); E... = errors at n = N_E\n",
                f64 ? "f64" : "f32");
    fprintf(f, "# machine %s\n# pad %zu\n# format %d\n# kernels %s %d R %d SW %s %d\n", machine(), fmm_pad(), CALIB_FORMAT,
            DPS48_PROGRAM, (int)DPS48_OPS, (int)(R336_OPS + R363_OPS + R633_OPS), SW_PROGRAM, (int)SW_OPS);
    int idx[CALIB_MAX];
    for (int i = 0; i < c->n; i++) idx[i] = i;
    for (int a = 0; a < c->n; a++)          /* by kind, then shape */
        for (int b = a + 1; b < c->n; b++) {
            int i = idx[a], j = idx[b];
            const shape_t *si = &c->s[i], *sj = &c->s[j];
            int before = c->kind[j] < c->kind[i] ||
                         (c->kind[j] == c->kind[i] &&
                          (sj->m < si->m || (sj->m == si->m && (sj->k < si->k || (sj->k == si->k && sj->n < si->n)))));
            if (before) { idx[a] = j; idx[b] = i; }
        }
    for (int a = 0; a < c->n; a++) {
        int i = idx[a];
        if ((kind_is_gpu(c->kind[i]) || lv_split(c->kind[i])) != gpu) continue;
        fprintf(f, "%s %zu %zu %zu %.9g\n", kind_name(c->kind[i]), c->s[i].m, c->s[i].k, c->s[i].n, c->t[i]);
    }
    fclose(f);
}

static void calib_save(const calib_t *c, int f64) {
    calib_save_file(c, f64, 0);
    int any = 0;
    for (int i = 0; i < c->n; i++) any |= kind_is_gpu(c->kind[i]) || lv_split(c->kind[i]);
    if (any) calib_save_file(c, f64, 1);
}

/* predicted seconds for a plan on a problem of shape s below a fused level of type parent (-1:
 * the top), -1 if the calibration lacks an entry it needs (B4, B8 and SW2 are not calibrated, B2
 * only on top) */
static double plan_cost_in(const calib_t *c, const int *plan, shape_t s, int parent) {
    int lv = PLV(plan[0]);
    if (lv == LV_G) {
        if (PNE(plan[0])) return -1;    /* NEON products are not calibrated */
        if (PGP(plan[0]))
            return parent < 0 || !c->gpu || (!lv_split(parent) && shape_min(s) < GPU_MINB)
                       ? -1 : calib_cost(c, kind_ggpu(parent, PST(plan[0])), s);
        if (parent < 0) return PST(plan[0]) ? -1 : calib_cost(c, LV_G, s);
        return calib_cost(c, kind_gin(parent, PST(plan[0])), s);
    }
    if (lv == LV_B2) return parent < 0 && shape_sq(s) ? calib_cost(c, LV_B2, s) : -1;
    if (lv_leaf(lv)) return -1;
    if (!lv_divides(lv, s)) return -1;
    shape_t m = lv_sub(lv, s);
    if (lv_split(lv)) {     /* a K level: on top, with the GPU, its strips shared by the leaf below; no passes */
        if (parent >= 0 || !c->gpu || c->nok || PPI(plan[0]) || PLV(plan[1]) != LV_G || !PGP(plan[1])) return -1;
        double below = plan_cost_in(c, plan + 1, m, lv);
        return below < 0 ? -1 : lv_rank(lv) * below;
    }
    if (PPI(plan[0])) {     /* its passes, then a pipeline of r sub-problems Y over Gk */
        int ly = PLV(plan[1]), lf = plan[2];
        if (lv_leaf(ly) || lv_split(ly) || PLV(lf) != LV_G || PST(lf) == 0 || PNE(lf) || !lv_divides(ly, m)) return -1;
        shape_t my = lv_sub(ly, m);
        if (PGP(lf) && (!c->gpu || shape_min(my) < GPU_MINB)) return -1;
        int pw = PPW(plan[0]) ? PPW(plan[0]) : fmm_pass_threads();
        double px = calib_cost(c, lv, m),
               st = calib_cost(c, PGP(lf) ? kind_pipeg(ly, PST(lf), pw, 0) : kind_pipe(ly, PST(lf), pw, 0), my),
               ov = calib_cost(c, PGP(lf) ? kind_pipeg(ly, PST(lf), pw, 1) : kind_pipe(ly, PST(lf), pw, 1), my);
        /* sub-problems under 1 ms are not pipelined: each step costs tens of microseconds of
         * dispatch and their calibration is noisy (2048 f64: 0.3 ms SW sub-problems were
         * predicted 2% faster than the best plan and ran 10% slower) */
        if (st >= 0 && st < 1e-3) return -1;
        return px < 0 || st < 0 || ov < 0 ? -1 : px + lv_rank(lv) * st + ov;
    }
    double p = calib_cost(c, lv, m), below = plan_cost_in(c, plan + 1, m, lv);
    return p < 0 || below < 0 ? -1 : p + lv_rank(lv) * below;
}

static double plan_cost(const calib_t *c, const int *plan, shape_t s) { return plan_cost_in(c, plan, s, -1); }

/* the first entries a plan below parent (-1: the top) can start with: G with every stream count
 * (on top: G alone and B2), then the fused levels; SW2 has the passes of D48 and one product
 * more, and B4, B8 are not calibrated */
static int plan_firsts(const calib_t *c, int parent, int *out) {
    int k = 0;
    if (parent >= 0 && lv_split(parent)) {  /* below a K level: the leaves that share with the GPU */
        for (int i = 0; i < NGSTREAMS; i++) out[k++] = LV_G | (GSTREAMS[i] << 8) | (1 << 29);
        return k;
    }
    for (int i = 0; i < NSTREAMS; i++)
        if (parent >= 0 || STREAMS[i] == 0) out[k++] = LV_G | (STREAMS[i] << 8);
    if (c->gpu && parent >= 0)
        for (int i = 0; i < NGSTREAMS; i++) out[k++] = LV_G | (GSTREAMS[i] << 8) | (1 << 29);
    if (parent < 0) out[k++] = LV_B2;
    for (int i = 0; i < NFUSED; i++) out[k++] = FUSED[i];
    if (c->gpu && !c->nok && parent < 0)
        for (int i = 0; i < (int)(sizeof KLEVELS / sizeof KLEVELS[0]); i++) out[k++] = KLEVELS[i];
    return k;
}

/* the cheapest plan for a problem of shape s below a level of type parent (-1: the top) under
 * the calibration: dynamic programming over the first entry, a leaf or a fused level over the
 * cheapest plan for its products below it; -1 if nothing is calibrated */
static double plan_best_in(const calib_t *c, shape_t s, int parent, int *plan) {
    double best = -1;
    int firsts[24], nf = plan_firsts(c, parent, firsts);
    for (int f = 0; f < nf; f++) {
        int e = firsts[f], lv = PLV(e);
        int cand[PLAN_MAX] = {e};
        double t;
        if (lv_leaf(lv)) {
            t = plan_cost_in(c, cand, s, parent);
        } else if (lv_split(lv)) {
            if (!lv_divides(lv, s) || lv_sub(lv, s).m < K_MINROWS) continue;
            int sub[PLAN_MAX] = {0};
            double below = plan_best_in(c, lv_sub(lv, s), lv, sub);
            memcpy(cand + 1, sub, (PLAN_MAX - 1) * sizeof(int));
            t = below < 0 ? -1 : lv_rank(lv) * below;
        } else {
            if (!lv_divides(lv, s) || shape_min(lv_sub(lv, s)) < fmm_minb()) continue;
            shape_t m = lv_sub(lv, s);
            int sub[PLAN_MAX] = {0};
            double below = plan_best_in(c, m, lv, sub), p = calib_cost(c, lv, m);
            memcpy(cand + 1, sub, (PLAN_MAX - 1) * sizeof(int));
            t = below < 0 || p < 0 ? -1 : p + lv_rank(lv) * below;
        }
        if (t >= 0 && (best < 0 || t < best)) {
            best = t;
            memcpy(plan, cand, sizeof cand);
        }
    }
    /* pipelined levels: X+p over Y over Gk, and over GkM with the GPU */
    if (parent >= 0 && lv_split(parent)) return best;
    for (int fx = 0; fx < NFUSED; fx++)
        for (int fy = 0; fy < NFUSED; fy++) {
            for (int a = 0; a < NPIPE_K; a++)
                for (int b = 0; b < NPIPE_P; b++) {
                    int cand[PLAN_MAX] = {FUSED[fx] | (1 << 24) | (PIPE_P[b] << 25), FUSED[fy], LV_G | (PIPE_K[a] << 8)};
                    double t = plan_cost_in(c, cand, s, parent);
                    if (t >= 0 && (best < 0 || t < best)) {
                        best = t;
                        memcpy(plan, cand, sizeof cand);
                    }
                }
            for (int b = 0; c->gpu && b < NGPIPE_P; b++) {
                int cand[PLAN_MAX] = {FUSED[fx] | (1 << 24) | (GPIPE_P[b] << 25), FUSED[fy],
                                      LV_G | (GPIPE_K << 8) | (1 << 29)};
                double t = plan_cost_in(c, cand, s, parent);
                if (t >= 0 && (best < 0 || t < best)) {
                    best = t;
                    memcpy(plan, cand, sizeof cand);
                }
            }
        }
    return best;
}

static double plan_best(const calib_t *c, shape_t s, int *plan) { return plan_best_in(c, s, -1, plan); }

/* every plan for n down to blocks of fmm_minb() with its predicted time, cheapest first;
 * returns the count (at most max) */
typedef struct {
    int plan[PLAN_MAX];
    double t;
} ranked_t;

static void plan_enum_rec(const calib_t *c, shape_t n0, shape_t n, int *plan, int depth, ranked_t *out, int *cnt,
                          int max) {
    int firsts[24], nf = plan_firsts(c, depth ? PLV(plan[depth - 1]) : -1, firsts);
    static const int ALLP[] = {2, 3, 4, 4};     /* the pass-thread counts of the pipelines, with and without the GPU */
    for (int f = 0; f < nf && *cnt < max && depth < PLAN_MAX - 1; f++) {
        int lv = PLV(firsts[f]);
        plan[depth] = firsts[f];
        if (lv_leaf(lv)) {
            double t = plan_cost(c, plan, n0);
            if (t > 0) {
                memcpy(out[*cnt].plan, plan, sizeof out[*cnt].plan);
                out[(*cnt)++].t = t;
            }
            /* the same with the level two above the leaf pipelined */
            if (depth >= 2 && PST(firsts[f]) > 0 && !lv_leaf(PLV(plan[depth - 1])) && !lv_leaf(PLV(plan[depth - 2])))
                for (int b = 0; b < 3 && *cnt < max; b++) {
                    int keep = plan[depth - 2];
                    plan[depth - 2] = PLV(keep) | (1 << 24) | (ALLP[b] << 25);
                    double tp = plan_cost(c, plan, n0);
                    if (tp > 0) {
                        memcpy(out[*cnt].plan, plan, sizeof out[*cnt].plan);
                        out[(*cnt)++].t = tp;
                    }
                    plan[depth - 2] = keep;
                }
        } else if (lv_split(lv) ? lv_divides(lv, n) && lv_sub(lv, n).m >= K_MINROWS
                                : lv_divides(lv, n) && shape_min(lv_sub(lv, n)) >= fmm_minb()) {
            plan_enum_rec(c, n0, lv_sub(lv, n), plan, depth + 1, out, cnt, max);
        }
    }
}

static int plan_enum(const calib_t *c, shape_t n, ranked_t *out, int max) {
    int plan[PLAN_MAX] = {0}, cnt = 0;
    plan_enum_rec(c, n, n, plan, 0, out, &cnt, max);
    for (int a = 0; a < cnt; a++)
        for (int b = a + 1; b < cnt; b++)
            if (out[b].t < out[a].t) { ranked_t x = out[a]; out[a] = out[b]; out[b] = x; }
    return cnt;
}

/* ---- the accuracy budget ---------------------------------------------------------------- */
/* A plan's error (max-norm, relative, against the exact product on uniform random inputs: the f64 product of
 * the f32 inputs, the compensated product of the f64 inputs) is modelled level by level.  For a plan with the
 * fused levels X_1 (top) .. X_d over a GEMM leaf, on a problem of inner dimension k,
 *
 *     E^2 = (x + y / N^(3/4)) k_leaf A_d^2  +  sum_i z_{X_i} A_{i-1}^2,
 *
 * with k_leaf = k / (g2 of every level), A_i = a_{X_1} .. a_{X_i} and N = nu_{X_1} .. nu_{X_d}.
 *   - The first term is the leaf GEMM's error, which grows like sqrt(k_leaf), multiplied by every level's
 *     amplification ratio a_X (kernels.h, from the scheme: how a level's output error follows from the relative
 *     error of its products).  The factor in front is the tail of the GEMM's error distribution: an output of
 *     a level averages the errors of nu_X products (the scheme's participation number, kernels.h), which makes
 *     the largest error of a block smaller against its typical error than it is in the GEMM alone; x is the
 *     fully averaged constant, y the excess of a single product.
 *   - The second is each level's own rounding in its three passes, z_X, a constant of its programs, which every
 *     level above it amplifies.  This is what makes the order matter: a level with a large z (R336, whose P
 *     program cancels) costs little on top and much at the bottom of a deep plan.
 * x, y and the z_X are fitted, per machine and precision, to the errors of the levels alone and in ordered pairs
 * measured at n = N_E: a weighted linear least squares on the squared errors (the equation is linear in them),
 * with negative unknowns set to zero.  The GEMM alone is measured too and extrapolated as sqrt(k).  Fitted at
 * 2304, the model predicts the plans' errors at 3456-13824, one to three levels deep, within 0.8-1.25, and the
 * ratio between two plans of one size to about 10% (results/errmodel_data_2026-11-23.txt).  Streams, pipelines
 * and the K levels leave the arithmetic unchanged. */
static const double LV_AMP[LV_N] = {[LV_SW] = SW_AMP,     [LV_D48] = DPS48_AMP, [LV_R336] = R336_AMP, [LV_R363] = R363_AMP,
                                    [LV_R633] = R633_AMP, [LV_T336] = T336_AMP, [LV_T363] = T363_AMP, [LV_T633] = T633_AMP};
static const double LV_NU[LV_N] = {[LV_SW] = SW_NU,     [LV_D48] = DPS48_NU, [LV_R336] = R336_NU, [LV_R363] = R363_NU,
                                   [LV_R633] = R633_NU, [LV_T336] = T336_NU, [LV_T363] = T363_NU, [LV_T633] = T633_NU};
#define ERR_NP (2 + NERR_LV)
typedef struct {
    double eg2;             /* the GEMM alone: E^2 = eg2 k */
    double x, y, z[LV_N];
    int ok;
} errmod_t;

/* the coefficients of x, y and of every level's z in a plan's squared error; the number of fused levels */
static int err_row(const int *plan, shape_t s, double *cx, double *cy, double *cz) {
    double kl = (double)s.k, a2 = 1, nn = 1;
    int levels = 0;
    for (int i = 0; i < LV_N; i++) cz[i] = 0;
    for (int i = 0; i < PLAN_MAX && !lv_leaf(PLV(plan[i])); i++) {
        int lv = PLV(plan[i]);
        if (lv_split(lv)) continue;             /* a K level's strips are the GEMM's own sums */
        int reps = lv == LV_SW2 ? 2 : 1;        /* two 2x2 levels in one */
        if (lv == LV_SW2) lv = LV_SW;
        for (int r = 0; r < reps; r++) {
            cz[lv] += a2;
            a2 *= LV_AMP[lv] * LV_AMP[lv];
            kl /= LVDEF[lv].g2;
            nn *= LV_NU[lv];
            levels++;
        }
    }
    *cx = kl * a2;
    *cy = kl * a2 / (sqrt(nn) * sqrt(sqrt(nn)));    /* N^(3/4), in operations that round the same everywhere */
    return levels;
}

static errmod_t err_model(const calib_t *c) {
    errmod_t e;
    memset(&e, 0, sizeof e);
    double v[NERR];
    for (int i = 0; i < NERR; i++) {
        v[i] = calib_get(c, K_ERR + i, sq(N_E));
        if (v[i] <= 0) return e;
    }
    e.eg2 = v[0] * v[0] / N_E;
    /* rows scaled by the measured squared errors, so that every plan counts by its relative error */
    static double row[NERR][ERR_NP];
    for (int i = 1; i < NERR; i++) {
        int plan[PLAN_MAX];
        double cx, cy, cz[LV_N], w = 1 / (v[i] * v[i]);
        err_plan(i, plan);
        err_row(plan, sq(N_E), &cx, &cy, cz);
        row[i][0] = cx * w;
        row[i][1] = cy * w;
        for (int j = 0; j < NERR_LV; j++) row[i][2 + j] = cz[ERR_LV[j]] * w;
    }
    int on[ERR_NP];
    double p[ERR_NP];
    for (int a = 0; a < ERR_NP; a++) on[a] = 1;
    for (;;) {
        /* the normal equations over the unknowns still in, by Gaussian elimination with partial pivoting */
        int idx[ERR_NP], n = 0;
        for (int a = 0; a < ERR_NP; a++)
            if (on[a]) idx[n++] = a;
        double m[ERR_NP][ERR_NP + 1];
        for (int a = 0; a < n; a++) {
            for (int b = 0; b <= n; b++) m[a][b] = 0;
            for (int i = 1; i < NERR; i++) {
                for (int b = 0; b < n; b++) m[a][b] += row[i][idx[a]] * row[i][idx[b]];
                m[a][n] += row[i][idx[a]];
            }
        }
        for (int a = 0; a < n; a++) {
            int piv = a;
            for (int r = a + 1; r < n; r++)
                if (fabs(m[r][a]) > fabs(m[piv][a])) piv = r;
            if (m[piv][a] == 0) return e;
            for (int b = 0; b <= n; b++) { double t = m[a][b]; m[a][b] = m[piv][b]; m[piv][b] = t; }
            for (int r = a + 1; r < n; r++) {
                double f = m[r][a] / m[a][a];
                for (int b = a; b <= n; b++) m[r][b] -= f * m[a][b];
            }
        }
        int neg = 0;
        for (int a = n - 1; a >= 0; a--) {
            double t = m[a][n];
            for (int b = a + 1; b < n; b++) t -= m[a][b] * p[idx[b]];
            p[idx[a]] = t / m[a][a];
        }
        for (int a = 0; a < n; a++)
            if (p[idx[a]] < 0) { on[idx[a]] = 0; neg = 1; }
        if (!neg) break;
    }
    for (int a = 0; a < ERR_NP; a++)
        if (!on[a]) p[a] = 0;
    e.x = p[0];
    e.y = p[1];
    for (int j = 0; j < NERR_LV; j++) e.z[ERR_LV[j]] = p[2 + j];
    e.ok = e.x + e.y > 0;
    return e;
}

/* the fitted model in units of the precision's unit roundoff u: the GEMM's constant c_G (its error is c_G u
 * sqrt(k)), the fully averaged leaf constant c = sqrt(x) / u, the excess beta = y / x of a single product, and
 * every level's own rounding pi = sqrt(z) / u */
static void print_errmodel(const calib_t *c, double u) {
    errmod_t e = err_model(c);
    if (!e.ok) return;
    printf("# error model: GEMM %.3f u sqrt(k); leaf %.3f u sqrt(k_leaf), tail excess %.2f; the levels' own rounding "
           "(u): SW %.1f, D48 %.1f, R336 %.1f, R363 %.1f, R633 %.1f\n", sqrt(e.eg2) / u, sqrt(e.x) / u,
           e.x > 0 ? e.y / e.x : 0.0, sqrt(e.z[LV_SW]) / u, sqrt(e.z[LV_D48]) / u, sqrt(e.z[LV_R336]) / u,
           sqrt(e.z[LV_R363]) / u, sqrt(e.z[LV_R633]) / u);
}

/* a plan's predicted error on a problem of shape s */
static double plan_err(const errmod_t *e, const int *plan, shape_t s) {
    double cx, cy, cz[LV_N];
    if (!err_row(plan, s, &cx, &cy, cz)) return sqrt(e->eg2 * (double)s.k);    /* the GEMM alone */
    double q = e->x * cx + e->y * cy;
    for (int i = 0; i < LV_N; i++) q += e->z[i] * cz[i];
    return sqrt(q);
}

/* the factor by which a plan's error exceeds the classical GEMM's on a problem of shape s */
static double plan_growth(const errmod_t *e, const int *plan, shape_t s) {
    double cx, cy, cz[LV_N];
    if (!err_row(plan, s, &cx, &cy, cz)) return 1;
    return plan_err(e, plan, s) / sqrt(e->eg2 * (double)s.k);
}

static double fmm_max_growth(void) {
    const char *v = getenv("FMM_MAX_GROWTH");
    return v ? atof(v) : 0;
}

/* a call's max_growth: a positive value is that budget, 0 the default FMM_DEFAULT_GROWTH, a
 * negative value no budget (the fastest plan whatever its error) */
static double resolve_growth(double g) { return g == 0 ? FMM_DEFAULT_GROWTH : g; }

/* the cheapest plan with growth at most gmax (> 0), or with tie: faster first, more accurate
 * second -- of the admissible plans predicted within PLAN_TIE of the fastest (the predictions are
 * good to about that), one whose predicted error is at least PLAN_TIE_GAIN lower than the
 * fastest's (smaller differences are below what the error model resolves, about 10%), the most
 * accurate of those, else the fastest; so near-ties no longer flip the choice between plans of
 * clearly different accuracy from one calibration to the next.
 * -1 if no plan is admissible. */
static double plan_pick(const calib_t *c, const errmod_t *e, shape_t s, double gmax, int tie, int *plan) {
    static ranked_t rk[8192];
    int cnt = plan_enum(c, s, rk, 8192);
    for (int i = 0; i < cnt; i++)
        if (plan_growth(e, rk[i].plan, s) <= gmax * (1 + 1e-9)) {
            int pick = i;
            double gbest = plan_growth(e, rk[i].plan, s) * (1 - (c->gpu ? PLAN_TIE_GAIN_GPU : PLAN_TIE_GAIN));
            for (int j = i + 1; tie && j < cnt && rk[j].t <= rk[i].t * (1 + (c->gpu ? PLAN_TIE_GPU : PLAN_TIE)); j++) {
                double g = plan_growth(e, rk[j].plan, s);
                if (g < gbest * (1 - 1e-9)) { gbest = g; pick = j; }
            }
            memcpy(plan, rk[pick].plan, sizeof rk[pick].plan);
            return rk[pick].t;
        }
    return -1;
}

/* the plan for a budget: see plan_pick; else (a budget below 1 that no plan meets) the classical
 * GEMM; -1 if nothing is calibrated */
static double plan_best_budget(const calib_t *c, shape_t s, double gmax, int *plan) {
    gmax = resolve_growth(gmax);
    if (gmax < 0) return plan_best(c, s, plan);
    errmod_t e = err_model(c);
    if (!e.ok) return -1;
    if (c->gpu) {
        /* the GPU must not cost accuracy: its plans are held to the predicted error of the fastest
         * plan the same budget admits without it (with a faster leaf the fastest plans have fewer
         * levels, so this usually binds nothing; it keeps the classical product in strips, as
         * accurate as the GEMM and no more, from replacing a more accurate level it merely ties) */
        calib_t *cm = (calib_t *)c;
        int p0[PLAN_MAX];
        cm->gpu = 0;
        double t0 = plan_pick(c, &e, s, gmax, 0, p0);
        cm->gpu = 1;
        if (t0 >= 0 && plan_growth(&e, p0, s) < gmax) gmax = plan_growth(&e, p0, s);
    }
    double t = plan_pick(c, &e, s, gmax, 1, plan);
    if (t >= 0) return t;
    memset(plan, 0, PLAN_MAX * sizeof *plan);
    plan[0] = LV_G;
    return calib_cost(c, LV_G, s);
}

/* ---- padding ------------------------------------------------------------------------------ */
/* A plan runs at a shape its levels divide; any other shape is padded: A and B copied into
 * zeroed matrices of the padded shape, the plan run there, the top-left m x n of the result
 * copied to C.  The block sizes need no alignment (Accelerate's GEMM runs within 5% at sizes off
 * multiples of 16, 32, 64), so each dimension rounded up to a multiple of 2^a 3^b (a <= 10, b <=
 * 3) suffices: what plans of 2x2 and 4x4 levels and of the 3x3x6 family divide.  The copies
 * cost about twice the padded matrices' elements of memory traffic (6 N^2 for a square). */
#define PAD_BW 80e9     /* bytes per second of the padding copies */

static double pad_cost(shape_t s, shape_t S, int f64) {
    if (shape_eq(s, S)) return 0;
    double words = (double)S.m * S.k + (double)S.k * S.n + (double)S.m * S.n;
    return 2.0 * words * (f64 ? 8 : 4) / PAD_BW;
}

/* the cheapest plan for s over the padded shapes S >= s (every dimension rounded up to the same
 * multiple), with the padding priced; *spad = S */
static double plan_best_padded(const calib_t *c, shape_t s, double gmax, int f64, int *plan, shape_t *spad) {
    double best = -1;
    shape_t tried[64];
    int nt = 0;
    for (int j = -1; j < 44; j++) {
        size_t d = 1;
        if (j >= 0) {
            for (int a = 0; a < j % 11; a++) d *= 2;
            for (int b = 0; b < j / 11; b++) d *= 3;
        }
        shape_t S = s;
        if (j >= 0) {
            S.m = (s.m + d - 1) / d * d;
            S.k = (s.k + d - 1) / d * d;
            S.n = (s.n + d - 1) / d * d;
        }
        int seen = 0;
        for (int i = 0; i < nt; i++) seen |= shape_eq(tried[i], S);
        if (seen || nt == 64) continue;
        tried[nt++] = S;
        int p[PLAN_MAX];
        double t = plan_best_budget(c, S, gmax, p);
        if (t < 0) continue;
        t += pad_cost(s, S, f64);
        if (best < 0 || t < best) {
            best = t;
            memcpy(plan, p, sizeof p);
            *spad = S;
        }
    }
    return best;
}

/* ---- the entry points (fmm.h) ---------------------------------------------------------- */
static pthread_mutex_t api_lock = PTHREAD_MUTEX_INITIALIZER;
static calib_t *api_cal[2];
static int api_loaded[2];
static void *api_ws;
static size_t api_ws_bytes;
typedef struct {
    shape_t s, spad;
    int f64, nok, plan[PLAN_MAX];
    double gmax, t;
} api_entry;
static api_entry api_plans[64];
static int api_nplans, api_next;

static calib_t *api_calib(int f64) {
    if (!api_loaded[f64]) {
        api_cal[f64] = calloc(1, sizeof(calib_t));
        if (api_cal[f64]) calib_load(api_cal[f64], f64);
        api_loaded[f64] = 1;
    }
    return api_cal[f64];
}

/* the plan for (shape, precision, budget) and the shape S >= s it runs at (padded if S > s):
 * from the plans already made, else the planner (the classical GEMM where the calibration does
 * not cover the shape); t: its predicted time, -1 if none */
static void api_plan(shape_t s, int f64, double gmax, int nok, int *plan, shape_t *spad, double *t) {
    for (int i = 0; i < api_nplans; i++)
        if (shape_eq(api_plans[i].s, s) && api_plans[i].f64 == f64 && api_plans[i].gmax == gmax && api_plans[i].nok == nok) {
            memcpy(plan, api_plans[i].plan, sizeof api_plans[i].plan);
            *spad = api_plans[i].spad;
            if (t) *t = api_plans[i].t;
            return;
        }
    calib_t *c = api_calib(f64);
    int p[PLAN_MAX] = {LV_G};
    shape_t S = s;
    if (c) c->nok = nok;        /* the plan without a K level, for matrices the GPU cannot wrap */
    double tt = c ? plan_best_padded(c, s, gmax, f64, p, &S) : -1;
    if (c) c->nok = 0;
    if (tt < 0) {
        memset(p, 0, sizeof p);
        p[0] = LV_G;
        S = s;
    }
    api_entry *e = &api_plans[api_next];
    api_next = (api_next + 1) % 64;
    if (api_nplans < 64) api_nplans++;
    e->s = s;
    e->spad = S;
    e->f64 = f64;
    e->nok = nok;
    e->gmax = gmax;
    e->t = tt;
    memcpy(e->plan, p, sizeof p);
    memcpy(plan, p, sizeof p);
    *spad = S;
    if (t) *t = tt;
}

/* whether a call's matrices and scratch fit in the machine's memory with room to spare (the
 * allocation itself always succeeds on this system, and a product that swaps is slower than any
 * GEMM); FMM_MEM_FRACTION changes the 0.85 */
static int api_fits(shape_t s, size_t work, size_t es) {
    static double limit;
    if (limit == 0) {
        uint64_t mem = 0;
        size_t len = sizeof mem;
        const char *e = getenv("FMM_MEM_FRACTION");
        if (sysctlbyname("hw.memsize", &mem, &len, NULL, 0) != 0 || mem == 0) mem = (uint64_t)1 << 62;
        limit = (e && atof(e) > 0 ? atof(e) : 0.85) * (double)mem;
    }
    return ((double)s.m * s.k + (double)s.k * s.n + (double)s.m * s.n + (double)work) * (double)es <= limit;
}

#define SPLIT_MAX 3
/* how a call on shape s runs.  0: the planner's plan, as api_plan gives it (the classical GEMM
 * where nothing is calibrated).  d > 0: the shape is beyond the calibrated range, or its plan's
 * scratch does not fit in memory, and the classical product over 2x2x2 blocks, d times over, with
 * the planner's plan for the blocks (plan, run at the padded block shape S) is predicted faster
 * than the GEMM on the whole (its largest calibrated time, scaled by the flops).  t: the
 * predicted time, -1 if none. */
static int api_route(shape_t s, int f64, double gmax, int *plan, shape_t *S, double *t) {
    size_t es = f64 ? sizeof(double) : sizeof(float);
    double tt;
    api_plan(s, f64, gmax, 0, plan, S, &tt);
    if (t) *t = tt;
    calib_t *c = api_calib(f64);
    if (!c) return 0;
    int fits = api_fits(s, shape_eq(s, *S) ? plan_work(plan, s) : split_work(0, plan, s, *S), es);
    if (tt >= 0 && fits) return 0;
    /* the GEMM on the whole: measured, or the largest measured square scaled by the flops */
    double tg = calib_cost(c, LV_G, s);
    if (tg < 0) {
        size_t cm = 0;
        for (int i = 0; i < c->n; i++)
            if (c->kind[i] == LV_G && shape_sq(c->s[i]) && c->s[i].m > cm && c->t[i] > 0) {
                cm = c->s[i].m;
                tg = c->t[i] * ((double)s.m * s.k * (double)s.n) / ((double)cm * cm * (double)cm);
            }
        if (cm == 0 || shape_equiv(LV_G, s) < (double)cm) tg = -1;    /* nothing calibrated, or s below the range */
    }
    shape_t h = s;
    double f = 1;
    for (int d = 1; d <= SPLIT_MAX && tg > 0; d++) {
        h = shape_half(h);
        f *= 8;
        int p[PLAN_MAX];
        shape_t Sh;
        double th;
        api_plan(h, f64, gmax, 1, p, &Sh, &th);     /* without K levels: the blocks are not page-aligned */
        if (th < 0) continue;                       /* the blocks are still beyond the range */
        if (lv_leaf(PLV(p[0])) || f * th >= 0.97 * tg) break;       /* no gain over the GEMM on the whole */
        if (!api_fits(s, split_work(d, p, s, Sh), es)) continue;
        memcpy(plan, p, sizeof p);
        *S = Sh;
        if (t) *t = f * th;
        return d;
    }
    if (!fits || tt < 0) {      /* the GEMM on the whole */
        memset(plan, 0, PLAN_MAX * sizeof *plan);
        plan[0] = LV_G;
        *S = s;
        if (t) *t = tg > 0 ? tg : -1;
    }
    return 0;
}

#define T float
#define SUF f
#define GEMM cblas_sgemm
#define NEON_GEMM_ROWS neon_sgemm_rows
#define FMM_FLOAT 1
#include "fmm_impl.h"
#undef FMM_FLOAT
#undef T
#undef SUF
#undef GEMM
#undef NEON_GEMM_ROWS
#define T double
#define SUF d
#define GEMM cblas_dgemm
#define NEON_GEMM_ROWS neon_dgemm_rows
#include "fmm_impl.h"
#undef T
#undef SUF
#undef GEMM
#undef NEON_GEMM_ROWS

int fmm_sgemm(size_t n, const float *A, size_t lda, const float *B, size_t ldb, float *C, size_t ldc,
              double max_growth) {
    return api_gemmf(sq(n), A, lda, B, ldb, C, ldc, max_growth);
}

int fmm_dgemm(size_t n, const double *A, size_t lda, const double *B, size_t ldb, double *C, size_t ldc,
              double max_growth) {
    return api_gemmd(sq(n), A, lda, B, ldb, C, ldc, max_growth);
}

int fmm_sgemm_mkn(size_t m, size_t k, size_t n, const float *A, size_t lda, const float *B, size_t ldb, float *C,
                  size_t ldc, double max_growth) {
    shape_t s = {m, k, n};
    return api_gemmf(s, A, lda, B, ldb, C, ldc, max_growth);
}

int fmm_dgemm_mkn(size_t m, size_t k, size_t n, const double *A, size_t lda, const double *B, size_t ldb, double *C,
                  size_t ldc, double max_growth) {
    shape_t s = {m, k, n};
    return api_gemmd(s, A, lda, B, ldb, C, ldc, max_growth);
}

int fmm_calibrate(size_t n, int f64) { return f64 ? api_calibrated(sq(n)) : api_calibratef(sq(n)); }

int fmm_calibrate_mkn(size_t m, size_t k, size_t n, int f64) {
    shape_t s = {m, k, n};
    return f64 ? api_calibrated(s) : api_calibratef(s);
}

static const char *plan_of_shape(shape_t s, int f64, double max_growth, double *predicted) {
    static char buf[160];
    int plan[PLAN_MAX];
    shape_t S;
    double t;
    pthread_mutex_lock(&api_lock);
    int depth = api_route(s, f64 != 0, max_growth, plan, &S, &t);
    buf[0] = 0;
    shape_t h = s;
    for (int d = 0; d < depth; d++) {           /* the classical split: C2/ per split, then the blocks' plan */
        strncat(buf, "C2/", sizeof buf - strlen(buf) - 1);
        h = shape_half(h);
    }
    plan_str(plan, buf + strlen(buf), sizeof buf - strlen(buf));
    if (!shape_eq(S, h)) {
        const char *what = depth ? " blocks padded to " : " padded to ";
        if (shape_sq(S)) snprintf(buf + strlen(buf), sizeof buf - strlen(buf), "%s%zu", what, S.m);
        else snprintf(buf + strlen(buf), sizeof buf - strlen(buf), "%s%zux%zux%zu", what, S.m, S.k, S.n);
    }
    pthread_mutex_unlock(&api_lock);
    if (predicted) *predicted = t;
    return buf;
}

const char *fmm_plan(size_t n, int f64, double max_growth, double *predicted) {
    return plan_of_shape(sq(n), f64, max_growth, predicted);
}

const char *fmm_plan_mkn(size_t m, size_t k, size_t n, int f64, double max_growth, double *predicted) {
    shape_t s = {m, k, n};
    return plan_of_shape(s, f64, max_growth, predicted);
}

void fmm_release(void) {
    pthread_mutex_lock(&api_lock);
#ifdef FMM_GPU
    fmm_gpu_detach_all();
#endif
    free(api_ws);
    api_ws = NULL;
    api_ws_bytes = 0;
    for (int f = 0; f < 2; f++) {
        free(api_cal[f]);
        api_cal[f] = NULL;
        api_loaded[f] = 0;
    }
    api_nplans = api_next = 0;
    pthread_mutex_unlock(&api_lock);
}

/* testing (not in fmm.h): C = A B for contiguous n x n matrices by a named plan ("R336/R363/G6"), the
 * Rust port's crosscheck runs the same plan in both libraries; 0, or -1 if the plan does not parse */
int fmm_run_plan(const char *plan, size_t n, int f64, const void *A, const void *B, void *C) {
    int p[PLAN_MAX];
    char name[160];
    snprintf(name, sizeof name, "plan=%s", plan);
    if (!parse_plan(name, sq(n), p)) return -1;
    size_t w = plan_work(p, sq(n)) + 16, es = f64 ? sizeof(double) : sizeof(float);
    void *work = NULL;
    if (posix_memalign(&work, 16384, w * es) != 0) return -1;
    memset(work, 0, w * es);
#ifdef FMM_GPU
    if (!f64) fmm_gpu_attach(work, w * es);
#endif
    if (f64) execd(p, sq(n), A, n, B, n, C, n, work, NULL);
    else execf(p, sq(n), A, n, B, n, C, n, work, NULL);
#ifdef FMM_GPU
    if (!f64) fmm_gpu_detach(work);
#endif
    free(work);
    return 0;
}

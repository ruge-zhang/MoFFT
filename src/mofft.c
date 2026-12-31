#include "mofft.h"
#include "mofft_generated_kernels.h"
#include "mofft_generated_wisdom.h"
#ifdef MOFFT_HAVE_KERNEL_PORTFOLIO
#include "mofft_kernel_portfolio.h"
#endif
#include <arm_sve.h>
#include <arm_sme.h>

#include <float.h>
#include <errno.h>
#include <math.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef __APPLE__
#include <sys/sysctl.h>
#elif defined(__linux__)
#include <sys/auxv.h>
#include <sys/prctl.h>
#endif

#define MOFFT_MAX_DEPTH MOFFT_MAX_PLAN_DEPTH
#define MOFFT_PI 3.141592653589793238462643383279502884
#define MOFFT_DEFAULT_SEARCH_CANDIDATES 16
#define MOFFT_DEFAULT_TIMING_SAMPLES 5
#define MOFFT_MAX_SEARCH_CANDIDATES 64
#define MOFFT_MAX_TIMING_SAMPLES 31
#define MOFFT_ND_PANEL_COLS 48
#define MOFFT_ND_DIRECT_LIMIT 32768
#define MOFFT_ND_MEASURE_MAX_BYTES ((size_t)(64ULL << 20))

static const int k_radices[] = {64, 32, 16, 15, 14, 13, 12, 11, 10,
                                9, 8, 7, 6, 5, 4, 3, 2};

static mofft_status set_specific_factors(size_t length, const int *radices,
                                         size_t radix_count, int *factors,
                                         size_t *lengths, int *depth,
                                         size_t *workspace_count);

static size_t saturating_multiply_size(size_t a, size_t b) {
  return a != 0 && b > SIZE_MAX / a ? SIZE_MAX : a * b;
}

static size_t saturating_add_size(size_t a, size_t b) {
  return b > SIZE_MAX - a ? SIZE_MAX : a + b;
}

struct mofft_plan_f32 {
  size_t length;
  int direction;
  mofft_placement placement;
  int depth;
  int factors[MOFFT_MAX_DEPTH];
  size_t level_lengths[MOFFT_MAX_DEPTH];
  size_t offsets[MOFFT_MAX_DEPTH];
  mofft_complex_f32 *scratch;
  mofft_complex_f32 *twiddles;
  size_t workspace_count;
  uint64_t blocked_transpose_mask;
  int direct_input;
  mofft_stage_layout stage_layout;
  const mofft_complex_f32 *bound_input;
  mofft_complex_f32 *bound_output;
  int has_bound_arrays;
  unsigned int kernel_bank;
  size_t rank;
  size_t dimensions[MOFFT_MAX_RANK];
  struct mofft_plan_f32 *axis_plans[MOFFT_MAX_RANK];
  int inner_axis_tiled;
  int borrows_scratch;
};

struct mofft_plan_f64 {
  size_t length;
  int direction;
  mofft_placement placement;
  int depth;
  int factors[MOFFT_MAX_DEPTH];
  size_t level_lengths[MOFFT_MAX_DEPTH];
  size_t offsets[MOFFT_MAX_DEPTH];
  mofft_complex_f64 *scratch;
  mofft_complex_f64 *twiddles;
  size_t workspace_count;
  uint64_t blocked_transpose_mask;
  int direct_input;
  mofft_stage_layout stage_layout;
  const mofft_complex_f64 *bound_input;
  mofft_complex_f64 *bound_output;
  int has_bound_arrays;
  unsigned int kernel_bank;
  size_t rank;
  size_t dimensions[MOFFT_MAX_RANK];
  struct mofft_plan_f64 *axis_plans[MOFFT_MAX_RANK];
  int inner_axis_tiled;
  int borrows_scratch;
};

static void *aligned_allocate(size_t alignment, size_t bytes) {
  void *result = NULL;
  if (bytes == 0) return NULL;
  return posix_memalign(&result, alignment, bytes) == 0 ? result : NULL;
}

#ifdef __APPLE__
static int apple_feature_enabled(const char *name) {
  int value = 0;
  size_t size = sizeof(value);
  return sysctlbyname(name, &value, &size, NULL, 0) == 0 &&
         size == sizeof(value) && value != 0;
}
#endif

static int mofft_hardware_supports(int precision_bits) {
  static atomic_int f32_support = ATOMIC_VAR_INIT(-1);
  static atomic_int f64_support = ATOMIC_VAR_INIT(-1);
  atomic_int *cached = precision_bits == 32 ? &f32_support : &f64_support;
  int value = atomic_load_explicit(cached, memory_order_acquire);
  if (value >= 0) return value;
#ifdef __APPLE__
  const int supports_sme = apple_feature_enabled("hw.optional.arm.FEAT_SME");
  const int supports_sme2 = apple_feature_enabled("hw.optional.arm.FEAT_SME2");
  int supported = supports_sme && supports_sme2;
  if (precision_bits == 64)
    supported = supported &&
        apple_feature_enabled("hw.optional.arm.FEAT_SME_F64F64");
#elif defined(__linux__)
  const unsigned long hwcap = getauxval(AT_HWCAP);
  const unsigned long hwcap2 = getauxval(AT_HWCAP2);
  const long sme_vl = prctl(64 /* PR_SME_GET_VL */, 0, 0, 0, 0);
  int supported = ((hwcap & (1UL << 22)) != 0) &&
                  ((hwcap2 & (1UL << 23)) != 0) &&
                  sme_vl >= 0 && ((sme_vl & 0xffffL) == 64L);
#ifndef MOFFT_SME1_PORT
  supported = supported && ((hwcap2 & (1UL << 37)) != 0);
#endif
  if (precision_bits == 32)
    supported = supported && ((hwcap2 & (1UL << 29)) != 0);
  else
    supported = supported && ((hwcap2 & (1UL << 25)) != 0);
#else
  int supported = 0;
#endif
  int expected = -1;
  atomic_compare_exchange_strong_explicit(
      cached, &expected, supported, memory_order_release,
      memory_order_relaxed);
  return atomic_load_explicit(cached, memory_order_acquire);
}

static unsigned int mofft_kernel_bank_count(void) {
#ifdef MOFFT_HAVE_KERNEL_PORTFOLIO
  const unsigned int count = mofft_generated_kernel_bank_count();
  return count == 0 ? 1 : count;
#else
  return 1;
#endif
}

typedef struct {
  double kernel_cost;
  double memory_cost;
  double total_cost;
  size_t logical_read_bytes;
  size_t logical_write_bytes;
  size_t working_set_bytes;
} mofft_stage_cost;

static int estimate_stage_cost(int radix, int precision_bits, int first_stage,
                               size_t transform_length, size_t stage_length,
                               size_t extra_read_bytes,
                               mofft_stage_cost *result) {
  if (radix < 2 || (precision_bits != 32 && precision_bits != 64) ||
      transform_length == 0 || stage_length == 0 ||
      stage_length > transform_length ||
      transform_length % (size_t)radix != 0 || !result)
    return 0;
  const size_t lanes = precision_bits == 32 ? 16 : 8;
  const size_t independent = transform_length / (size_t)radix;
  const double batches = (double)((independent + lanes - 1) / lanes);
  result->kernel_cost = mofft_generated_radix_cost_stage(
      radix, precision_bits, first_stage != 0) * batches;
  const size_t complex_bytes = precision_bits == 32 ? 8 : 16;
  const size_t data_bytes = saturating_multiply_size(
      transform_length, complex_bytes);
  /* Every stage traverses all N inputs and outputs. Later stages additionally
   * consume a compact twiddle table whose live extent is stage_length. Using
   * stage_length for the data arrays incorrectly classified late stages of a
   * large FFT as L1/L2-resident. */
  const size_t twiddle_bytes = first_stage
      ? 0 : saturating_multiply_size(stage_length, complex_bytes);
  result->logical_read_bytes = saturating_add_size(data_bytes, twiddle_bytes);
  result->logical_write_bytes = data_bytes;
  result->working_set_bytes = saturating_add_size(
      saturating_multiply_size(data_bytes, 2), twiddle_bytes);
  const size_t transferred_reads = saturating_add_size(
      result->logical_read_bytes, extra_read_bytes);
  result->memory_cost = mofft_generated_memory_cost(
      result->working_set_bytes, transferred_reads,
      result->logical_write_bytes);
  result->total_cost = result->kernel_cost > result->memory_cost
      ? result->kernel_cost : result->memory_cost;
  return 1;
}

double mofft_estimated_stage_cost(int radix, int precision_bits,
                                  int first_stage, size_t transform_length,
                                  size_t stage_length) {
  mofft_stage_cost cost;
  return estimate_stage_cost(radix, precision_bits, first_stage,
                             transform_length, stage_length, 0, &cost)
             ? cost.total_cost : DBL_MAX;
}

static size_t saturating_divide_by_utilization(size_t bytes,
                                                size_t useful_line_bytes,
                                                size_t cache_line_bytes) {
  if (useful_line_bytes >= cache_line_bytes) return bytes;
  if (useful_line_bytes == 0 || bytes > SIZE_MAX / cache_line_bytes)
    return SIZE_MAX;
  const size_t product = bytes * cache_line_bytes;
  if (product > SIZE_MAX - (useful_line_bytes - 1)) return SIZE_MAX;
  return (product + useful_line_bytes - 1) / useful_line_bytes;
}

mofft_status mofft_estimated_plan_cost_breakdown_with_layout(
    size_t length, int precision_bits, const int *radices, size_t radix_count,
    uint64_t blocked_transpose_mask, int direct_input,
    mofft_stage_layout layout, mofft_plan_cost_breakdown *breakdown) {
  if (!radices || radix_count == 0 || radix_count > MOFFT_MAX_DEPTH ||
      length < 2 || (precision_bits != 32 && precision_bits != 64) ||
      (direct_input != 0 && direct_input != 1) ||
      (layout != MOFFT_STAGE_LAYOUT_TRANSPOSE &&
       layout != MOFFT_STAGE_LAYOUT_SECTION) ||
      blocked_transpose_mask >> (radix_count - 1) || !breakdown)
    return MOFFT_INVALID_ARGUMENT;
  memset(breakdown, 0, sizeof(*breakdown));
  const size_t lanes = precision_bits == 32 ? 16 : 8;
  const size_t complex_bytes = precision_bits == 32 ? 8 : 16;
  const size_t cache_line_bytes = mofft_generated_cache_line_bytes();
  const size_t data_bytes = saturating_multiply_size(length, complex_bytes);
  size_t n = length;
  for (size_t level = 0; level < radix_count; ++level) {
    const int radix = radices[level];
    int supported = 0;
    for (size_t i = 0; i < sizeof(k_radices) / sizeof(k_radices[0]); ++i)
      supported |= k_radices[i] == radix;
    if (!supported || n % (size_t)radix != 0)
      return MOFFT_INVALID_ARGUMENT;
    const size_t remainder = n / (size_t)radix;
    size_t extra_read_bytes = 0;
    const int fused_layout =
#ifdef MOFFT_FUSE_FIRST_TRANSPOSE
        radix_count == 2 && level == 0;
#else
        0;
#endif
    if (remainder != 1 && layout == MOFFT_STAGE_LAYOUT_SECTION) {
      /* A section remains contiguous through every stage.  The kernel reads
       * radix rows separated by the number of sections, but each row consumes
       * `remainder` adjacent complex values.  Charge cache-line overfetch for
       * short rows; unlike the transpose layout there is no materialization
       * pass, so its read/write bandwidth is already in the stage cost. */
      const size_t useful_line_bytes = saturating_multiply_size(
          remainder, complex_bytes);
      const size_t transferred = saturating_divide_by_utilization(
          data_bytes, useful_line_bytes, cache_line_bytes);
      extra_read_bytes = transferred > data_bytes
                             ? transferred - data_bytes : 0;
    } else if (remainder != 1 && !fused_layout) {
      const size_t parent_batch = length / n;
      const size_t useful_line_bytes = saturating_multiply_size(
          parent_batch, complex_bytes);
      const int use_direct =
#ifdef MOFFT_BROADCAST_REPEATED_TWIDDLES
          direct_input && parent_batch >= lanes / 2;
#else
          0;
#endif
      if (use_direct) {
        /* The stage cost already includes one useful input read. Charge only
         * cache-line overfetch caused by its strided direct-input layout. */
        const size_t transferred = saturating_divide_by_utilization(
            data_bytes, useful_line_bytes, cache_line_bytes);
        extra_read_bytes = transferred > data_bytes
                               ? transferred - data_bytes : 0;
      } else {
        /* Materialization is a distinct pass before the matrix kernel. The
         * generated model uses measured layout efficiency when calibration
         * data is available, and a cache-line utilization bound otherwise. */
        const int blocked =
            (blocked_transpose_mask >> level) & UINT64_C(1);
        const size_t layout_working_set = saturating_multiply_size(
            data_bytes, 2);
        const double layout_cost = mofft_generated_transpose_cost(
            layout_working_set, data_bytes,
            (size_t)radix, parent_batch, complex_bytes, blocked);
        breakdown->layout_cost += layout_cost;
        breakdown->logical_read_bytes = saturating_add_size(
            breakdown->logical_read_bytes, data_bytes);
        breakdown->logical_write_bytes = saturating_add_size(
            breakdown->logical_write_bytes, data_bytes);
        const size_t useful_line_bytes = saturating_multiply_size(
            parent_batch, complex_bytes);
        const size_t layout_reads = blocked
            ? data_bytes : saturating_divide_by_utilization(
                               data_bytes, useful_line_bytes,
                               cache_line_bytes);
        breakdown->transferred_read_bytes = saturating_add_size(
            breakdown->transferred_read_bytes, layout_reads);
        breakdown->transferred_write_bytes = saturating_add_size(
            breakdown->transferred_write_bytes, data_bytes);
        if (layout_working_set > breakdown->peak_working_set_bytes)
          breakdown->peak_working_set_bytes = layout_working_set;
      }
    }
    mofft_stage_cost stage;
    if (!estimate_stage_cost(radix, precision_bits, remainder == 1,
                             length, n, extra_read_bytes, &stage))
      return MOFFT_INVALID_ARGUMENT;
    breakdown->kernel_cost += stage.kernel_cost;
    breakdown->memory_cost += stage.memory_cost;
    breakdown->total_cost += stage.total_cost;
    breakdown->logical_read_bytes = saturating_add_size(
        breakdown->logical_read_bytes, stage.logical_read_bytes);
    breakdown->logical_write_bytes = saturating_add_size(
        breakdown->logical_write_bytes, stage.logical_write_bytes);
    breakdown->transferred_read_bytes = saturating_add_size(
        breakdown->transferred_read_bytes,
        saturating_add_size(stage.logical_read_bytes, extra_read_bytes));
    breakdown->transferred_write_bytes = saturating_add_size(
        breakdown->transferred_write_bytes, stage.logical_write_bytes);
    if (stage.working_set_bytes > breakdown->peak_working_set_bytes)
      breakdown->peak_working_set_bytes = stage.working_set_bytes;
    n = remainder;
  }
  if (n != 1) return MOFFT_INVALID_ARGUMENT;
  breakdown->total_cost += breakdown->layout_cost;
  return MOFFT_SUCCESS;
}

double mofft_estimated_plan_cost_with_layout(
    size_t length, int precision_bits, const int *radices, size_t radix_count,
    uint64_t blocked_transpose_mask, int direct_input,
    mofft_stage_layout layout) {
  mofft_plan_cost_breakdown breakdown;
  return mofft_estimated_plan_cost_breakdown_with_layout(
             length, precision_bits, radices, radix_count,
             blocked_transpose_mask, direct_input, layout, &breakdown) ==
         MOFFT_SUCCESS
             ? breakdown.total_cost : DBL_MAX;
}

double mofft_estimated_plan_cost(size_t length, int precision_bits,
                                 const int *radices, size_t radix_count,
                                 uint64_t blocked_transpose_mask,
                                 int direct_input) {
  return mofft_estimated_plan_cost_with_layout(
      length, precision_bits, radices, radix_count, blocked_transpose_mask,
      direct_input, MOFFT_STAGE_LAYOUT_TRANSPOSE);
}

static double choose_factorization(size_t n, size_t transform_length,
                                   int precision_bits,
                                   double *memo, int *choice) {
  if (n == 1) return 0.0;
  if (memo[n] >= 0.0) return memo[n];
  double best = DBL_MAX;
  int best_radix = 0;
  for (size_t i = 0; i < sizeof(k_radices) / sizeof(k_radices[0]); ++i) {
    int radix = k_radices[i];
    if (n % (size_t)radix != 0) continue;
    size_t remainder = n / (size_t)radix;
    double suffix = choose_factorization(remainder, transform_length,
                                         precision_bits, memo, choice);
    if (suffix == DBL_MAX) continue;
    double score = mofft_estimated_stage_cost(
        radix, precision_bits, remainder == 1, transform_length, n) + suffix;
    if (score < best) {
      best = score;
      best_radix = radix;
    }
  }
  memo[n] = best;
  choice[n] = best_radix;
  return best;
}

static mofft_status make_factors(size_t length, int precision_bits,
                                 int *factors, size_t *lengths, int *depth,
                                 size_t *workspace_count,
                                 uint64_t *blocked_transpose_mask,
                                 int *direct_input,
                                 mofft_stage_layout *stage_layout,
                                 unsigned int *kernel_bank) {
  if (length < 2 || length > SIZE_MAX / sizeof(double))
    return MOFFT_UNSUPPORTED_SIZE;
  int wisdom[MOFFT_MAX_DEPTH];
  uint64_t wisdom_transpose_mask = 0;
  int wisdom_direct_input =
#ifdef MOFFT_BROADCAST_REPEATED_TWIDDLES
      1;
#else
      0;
#endif
  int wisdom_stage_layout = MOFFT_STAGE_LAYOUT_TRANSPOSE;
  unsigned int wisdom_kernel_bank = 0;
  size_t wisdom_count = mofft_generated_wisdom_lookup(
      length, precision_bits, wisdom, MOFFT_MAX_DEPTH, &wisdom_transpose_mask,
      &wisdom_direct_input, &wisdom_stage_layout, &wisdom_kernel_bank);
  if (kernel_bank) *kernel_bank = 0;
  *blocked_transpose_mask = wisdom_transpose_mask;
  *direct_input = wisdom_direct_input;
  *stage_layout = (mofft_stage_layout)wisdom_stage_layout;
  if (wisdom_count != 0) {
    if (wisdom_kernel_bank >= mofft_kernel_bank_count())
      return MOFFT_WISDOM_NOT_FOUND;
    if (kernel_bank) *kernel_bank = wisdom_kernel_bank;
    return set_specific_factors(length, wisdom, wisdom_count, factors, lengths,
                                depth, workspace_count);
  }
  double *memo = (double *)malloc((length + 1) * sizeof(double));
  int *choice = (int *)calloc(length + 1, sizeof(int));
  if (!memo || !choice) {
    free(memo); free(choice);
    return MOFFT_ALLOCATION_FAILURE;
  }
  for (size_t i = 0; i <= length; ++i) memo[i] = -1.0;
  memo[1] = 0.0;
  double score = choose_factorization(length, length, precision_bits,
                                      memo, choice);
  if (score == DBL_MAX || choice[length] == 0) {
    free(memo); free(choice);
    return MOFFT_UNSUPPORTED_SIZE;
  }
  size_t n = length;
  int d = 0;
  while (n > 1 && d < MOFFT_MAX_DEPTH) {
    int radix = choice[n];
    if (radix == 0 || n % (size_t)radix != 0) break;
    factors[d] = radix;
    lengths[d] = n;
    n /= (size_t)radix;
    ++d;
  }
  free(memo); free(choice);
  if (n != 1 || d == 0) return MOFFT_UNSUPPORTED_SIZE;
  if (length > SIZE_MAX / 2)
    return MOFFT_ALLOCATION_FAILURE;
  *depth = d;
  *workspace_count = d == 1 ? 0 : length * 2;
  return MOFFT_SUCCESS;
}

typedef struct {
  int factors[MOFFT_MAX_DEPTH];
  size_t depth;
  double model_cost;
} mofft_factor_path;

typedef struct {
  mofft_factor_path *items;
  size_t count;
} mofft_factor_path_list;

typedef struct {
  size_t length;
  int precision_bits;
  size_t limit;
  mofft_factor_path_list **memo;
  int allocation_failed;
} mofft_factor_search;

typedef struct {
  int factors[MOFFT_MAX_DEPTH];
  size_t depth;
  uint64_t blocked_transpose_mask;
  int direct_input;
  mofft_stage_layout stage_layout;
  unsigned int kernel_bank;
  double model_cost;
  double samples[MOFFT_MAX_TIMING_SAMPLES];
  double median_seconds;
  void *plan;
} mofft_measured_candidate;

typedef struct {
  uint64_t blocked_transpose_mask;
  int direct_input;
  mofft_stage_layout stage_layout;
} mofft_plan_variant;

static int factor_path_compare(const mofft_factor_path *a,
                               const mofft_factor_path *b) {
  if (a->model_cost < b->model_cost) return -1;
  if (a->model_cost > b->model_cost) return 1;
  const size_t common = a->depth < b->depth ? a->depth : b->depth;
  for (size_t i = 0; i < common; ++i) {
    if (a->factors[i] < b->factors[i]) return -1;
    if (a->factors[i] > b->factors[i]) return 1;
  }
  if (a->depth < b->depth) return -1;
  if (a->depth > b->depth) return 1;
  return 0;
}

static void insert_factor_path(mofft_factor_path_list *list, size_t limit,
                               const mofft_factor_path *path) {
  size_t position = 0;
  for (; position < list->count; ++position) {
    mofft_factor_path *existing = &list->items[position];
    if (existing->depth == path->depth &&
        memcmp(existing->factors, path->factors,
               path->depth * sizeof(path->factors[0])) == 0) {
      if (path->model_cost < existing->model_cost) *existing = *path;
      while (position > 0 && factor_path_compare(existing,
                                                  &list->items[position - 1]) < 0) {
        mofft_factor_path temporary = list->items[position - 1];
        list->items[position - 1] = list->items[position];
        list->items[position] = temporary;
        --position;
      }
      return;
    }
    if (factor_path_compare(path, existing) < 0) break;
  }
  if (position >= limit) return;
  size_t new_count = list->count < limit ? list->count + 1 : list->count;
  if (new_count > position)
    memmove(&list->items[position + 1], &list->items[position],
            (new_count - position - 1) * sizeof(list->items[0]));
  list->items[position] = *path;
  list->count = new_count;
}

/* Keep only the best modeled suffixes at each divisor. This is a bounded
 * dynamic-programming beam: it explores alternative radix orders without
 * enumerating every permutation of a smooth length. */
static mofft_factor_path_list *factor_paths_for(mofft_factor_search *search,
                                                size_t n) {
  if (search->memo[n]) return search->memo[n];
  mofft_factor_path_list *list =
      (mofft_factor_path_list *)calloc(1, sizeof(*list));
  if (!list) {
    search->allocation_failed = 1;
    return NULL;
  }
  list->items = (mofft_factor_path *)calloc(search->limit, sizeof(*list->items));
  if (!list->items) {
    free(list);
    search->allocation_failed = 1;
    return NULL;
  }
  if (n == 1) {
    list->count = 1;
    list->items[0].model_cost = 0.0;
    search->memo[n] = list;
    return list;
  }
  for (size_t i = 0; i < sizeof(k_radices) / sizeof(k_radices[0]); ++i) {
    const int radix = k_radices[i];
    if (n % (size_t)radix != 0) continue;
    const size_t remainder = n / (size_t)radix;
    mofft_factor_path_list *suffixes = factor_paths_for(search, remainder);
    if (!suffixes) break;
    const double stage_cost = mofft_estimated_stage_cost(
        radix, search->precision_bits, remainder == 1, search->length, n);
    for (size_t j = 0; j < suffixes->count; ++j) {
      if (suffixes->items[j].depth >= MOFFT_MAX_DEPTH) continue;
      mofft_factor_path candidate = suffixes->items[j];
      memmove(&candidate.factors[1], &candidate.factors[0],
              candidate.depth * sizeof(candidate.factors[0]));
      candidate.factors[0] = radix;
      ++candidate.depth;
      candidate.model_cost += stage_cost;
      insert_factor_path(list, search->limit, &candidate);
    }
  }
  search->memo[n] = list;
  return list;
}

static void destroy_factor_search(mofft_factor_search *search) {
  if (!search || !search->memo) return;
  for (size_t n = 0; n <= search->length; ++n) {
    if (!search->memo[n]) continue;
    free(search->memo[n]->items);
    free(search->memo[n]);
  }
  free(search->memo);
  search->memo = NULL;
}

static size_t make_plan_variants(size_t depth, mofft_plan_variant *variants,
                                 size_t capacity) {
  if (depth == 0 || !variants || capacity == 0) return 0;
  const size_t transpose_count = depth - 1;
  const uint64_t all = transpose_count == 0
      ? 0 : (UINT64_C(1) << transpose_count) - UINT64_C(1);
  uint64_t even = 0, odd = 0;
  for (size_t level = 0; level < transpose_count; ++level) {
    if (level & 1) odd |= UINT64_C(1) << level;
    else even |= UINT64_C(1) << level;
  }
  const mofft_plan_variant proposed[] = {
      {0, 0, MOFFT_STAGE_LAYOUT_TRANSPOSE},
      {all, 0, MOFFT_STAGE_LAYOUT_TRANSPOSE},
      {even, 0, MOFFT_STAGE_LAYOUT_TRANSPOSE},
      {odd, 0, MOFFT_STAGE_LAYOUT_TRANSPOSE},
      {0, 1, MOFFT_STAGE_LAYOUT_TRANSPOSE},
      {all, 1, MOFFT_STAGE_LAYOUT_TRANSPOSE},
      {0, 0, MOFFT_STAGE_LAYOUT_SECTION}};
  size_t count = 0;
  for (size_t i = 0; i < sizeof(proposed) / sizeof(proposed[0]); ++i) {
    int duplicate = 0;
    for (size_t j = 0; j < count; ++j)
      if (variants[j].blocked_transpose_mask ==
              proposed[i].blocked_transpose_mask &&
          variants[j].direct_input == proposed[i].direct_input &&
          variants[j].stage_layout == proposed[i].stage_layout) {
        duplicate = 1;
        break;
      }
    if (!duplicate && count < capacity) variants[count++] = proposed[i];
  }
  return count;
}

static int candidate_same_plan(const mofft_measured_candidate *a,
                               const mofft_measured_candidate *b) {
  return a->depth == b->depth &&
         memcmp(a->factors, b->factors,
                a->depth * sizeof(a->factors[0])) == 0 &&
         a->blocked_transpose_mask == b->blocked_transpose_mask &&
         a->direct_input == b->direct_input &&
         a->stage_layout == b->stage_layout &&
         a->kernel_bank == b->kernel_bank;
}

static int candidate_model_compare(const void *left, const void *right) {
  const mofft_measured_candidate *a =
      (const mofft_measured_candidate *)left;
  const mofft_measured_candidate *b =
      (const mofft_measured_candidate *)right;
  if (a->model_cost < b->model_cost) return -1;
  if (a->model_cost > b->model_cost) return 1;
  const size_t common = a->depth < b->depth ? a->depth : b->depth;
  for (size_t i = 0; i < common; ++i) {
    if (a->factors[i] < b->factors[i]) return -1;
    if (a->factors[i] > b->factors[i]) return 1;
  }
  if (a->depth < b->depth) return -1;
  if (a->depth > b->depth) return 1;
  if (a->blocked_transpose_mask < b->blocked_transpose_mask) return -1;
  if (a->blocked_transpose_mask > b->blocked_transpose_mask) return 1;
  if (a->direct_input != b->direct_input)
    return a->direct_input < b->direct_input ? -1 : 1;
  if (a->stage_layout != b->stage_layout)
    return a->stage_layout < b->stage_layout ? -1 : 1;
  if (a->kernel_bank != b->kernel_bank)
    return a->kernel_bank < b->kernel_bank ? -1 : 1;
  return 0;
}

static int candidate_time_compare(const void *left, const void *right) {
  const mofft_measured_candidate *a =
      (const mofft_measured_candidate *)left;
  const mofft_measured_candidate *b =
      (const mofft_measured_candidate *)right;
  if (a->median_seconds < b->median_seconds) return -1;
  if (a->median_seconds > b->median_seconds) return 1;
  return candidate_model_compare(left, right);
}

static double scalar_median(double *values, size_t count) {
  if (count == 0) return DBL_MAX;
  for (size_t i = 1; i < count; ++i) {
    const double value = values[i];
    size_t j = i;
    while (j > 0 && value < values[j - 1]) {
      values[j] = values[j - 1];
      --j;
    }
    values[j] = value;
  }
  return count & 1 ? values[count / 2]
                   : 0.5 * (values[count / 2 - 1] + values[count / 2]);
}

static double monotonic_seconds(void) {
  struct timespec now;
  if (clock_gettime(CLOCK_MONOTONIC, &now) != 0) return -1.0;
  return (double)now.tv_sec + (double)now.tv_nsec * 1e-9;
}

static mofft_status execute_measured_candidate(
    void *plan, int precision_bits, const void *input, void *output) {
  if (precision_bits == 32)
    return mofft_execute_f32((const mofft_plan_f32 *)plan,
        (const mofft_complex_f32 *)input, (mofft_complex_f32 *)output);
  return mofft_execute_f64((const mofft_plan_f64 *)plan,
      (const mofft_complex_f64 *)input, (mofft_complex_f64 *)output);
}

static void destroy_measured_candidate(mofft_measured_candidate *candidate,
                                       int precision_bits) {
  if (!candidate || !candidate->plan) return;
  if (precision_bits == 32)
    mofft_plan_destroy_f32((mofft_plan_f32 *)candidate->plan);
  else
    mofft_plan_destroy_f64((mofft_plan_f64 *)candidate->plan);
  candidate->plan = NULL;
}

static mofft_status create_measured_candidate(
    mofft_measured_candidate *candidate, size_t length,
    mofft_direction direction, mofft_placement placement, int precision_bits) {
  mofft_status status;
  if (precision_bits == 32) {
    mofft_plan_f32 *plan = NULL;
    status = mofft_plan_create_with_radices_f32(
        &plan, length, direction, placement, candidate->factors,
        candidate->depth);
    if (status == MOFFT_SUCCESS)
      status = mofft_plan_set_blocked_transpose_mask_f32(
          plan, candidate->blocked_transpose_mask);
    if (status == MOFFT_SUCCESS)
      status = mofft_plan_set_direct_input_f32(plan, candidate->direct_input);
    if (status == MOFFT_SUCCESS)
      status = mofft_plan_set_stage_layout_f32(plan, candidate->stage_layout);
    if (status == MOFFT_SUCCESS)
      status = mofft_plan_set_kernel_bank_f32(plan, candidate->kernel_bank);
    if (status != MOFFT_SUCCESS) {
      mofft_plan_destroy_f32(plan);
      return status;
    }
    candidate->plan = plan;
    return MOFFT_SUCCESS;
  }
  mofft_plan_f64 *plan = NULL;
  status = mofft_plan_create_with_radices_f64(
      &plan, length, direction, placement, candidate->factors,
      candidate->depth);
  if (status == MOFFT_SUCCESS)
    status = mofft_plan_set_blocked_transpose_mask_f64(
        plan, candidate->blocked_transpose_mask);
  if (status == MOFFT_SUCCESS)
    status = mofft_plan_set_direct_input_f64(plan, candidate->direct_input);
  if (status == MOFFT_SUCCESS)
    status = mofft_plan_set_stage_layout_f64(plan, candidate->stage_layout);
  if (status == MOFFT_SUCCESS)
    status = mofft_plan_set_kernel_bank_f64(plan, candidate->kernel_bank);
  if (status != MOFFT_SUCCESS) {
    mofft_plan_destroy_f64(plan);
    return status;
  }
  candidate->plan = plan;
  return MOFFT_SUCCESS;
}

static int measured_output_is_finite(const void *output, size_t length,
                                     int precision_bits) {
  if (precision_bits == 32) {
    const mofft_complex_f32 *values = (const mofft_complex_f32 *)output;
    for (size_t i = 0; i < length; ++i)
      if (!isfinite(values[i].real) || !isfinite(values[i].imag)) return 0;
  } else {
    const mofft_complex_f64 *values = (const mofft_complex_f64 *)output;
    for (size_t i = 0; i < length; ++i)
      if (!isfinite(values[i].real) || !isfinite(values[i].imag)) return 0;
  }
  return 1;
}

static mofft_status validate_options(const mofft_plan_options *given,
                                     mofft_plan_options *resolved) {
  if (!resolved) return MOFFT_INVALID_ARGUMENT;
  if (given) *resolved = *given;
  else {
    resolved->mode = MOFFT_PLANNER_PRETUNED;
    resolved->flags = 0;
    resolved->candidate_limit = 0;
    resolved->timing_samples = 0;
  }
  if ((resolved->mode != MOFFT_PLANNER_PRETUNED &&
       resolved->mode != MOFFT_PLANNER_MEASURE) ||
      (resolved->flags & ~((uint32_t)MOFFT_PLAN_STRICT_WISDOM)) != 0 ||
      (resolved->mode == MOFFT_PLANNER_MEASURE && resolved->flags != 0))
    return MOFFT_INVALID_ARGUMENT;
  if (resolved->candidate_limit == 0)
    resolved->candidate_limit = MOFFT_DEFAULT_SEARCH_CANDIDATES;
  if (resolved->timing_samples == 0)
    resolved->timing_samples = MOFFT_DEFAULT_TIMING_SAMPLES;
  if (resolved->candidate_limit > MOFFT_MAX_SEARCH_CANDIDATES ||
      resolved->timing_samples > MOFFT_MAX_TIMING_SAMPLES)
    return MOFFT_INVALID_ARGUMENT;
  return MOFFT_SUCCESS;
}

/* Returns 1 for a compatible exact entry, 0 for a miss, and -1 for a stale
 * entry that names a generated bank absent from this binary. */
static int exact_wisdom_lookup(size_t length, int precision_bits,
                               unsigned int *selected_bank) {
  int factors[MOFFT_MAX_DEPTH];
  uint64_t transpose_mask = 0;
  int direct_input = 0, stage_layout = MOFFT_STAGE_LAYOUT_TRANSPOSE;
  unsigned int bank = 0;
  const size_t count = mofft_generated_wisdom_lookup(
      length, precision_bits, factors, MOFFT_MAX_DEPTH, &transpose_mask,
      &direct_input, &stage_layout, &bank);
  if (count == 0) return 0;
  if (bank >= mofft_kernel_bank_count()) return -1;
  if (selected_bank) *selected_bank = bank;
  return 1;
}

static void copy_plan_diagnostics(mofft_plan_diagnostics *diagnostics,
                                  const int *factors, size_t depth,
                                  uint64_t blocked_transpose_mask,
                                  int direct_input,
                                  mofft_stage_layout stage_layout,
                                  unsigned int kernel_bank) {
  if (!diagnostics) return;
  diagnostics->radix_count = depth;
  if (depth > 0)
    memcpy(diagnostics->radices, factors, depth * sizeof(factors[0]));
  diagnostics->blocked_transpose_mask = blocked_transpose_mask;
  diagnostics->direct_input = direct_input;
  diagnostics->stage_layout = stage_layout;
  diagnostics->kernel_bank = kernel_bank;
  diagnostics->kernel_bank_count = mofft_kernel_bank_count();
}

static mofft_status search_best_plan(
    void **out_plan, size_t length, mofft_direction direction,
    mofft_placement placement, int precision_bits,
    const mofft_plan_options *options,
    mofft_plan_diagnostics *diagnostics) {
  mofft_status status = MOFFT_SUCCESS;
  mofft_factor_search search;
  memset(&search, 0, sizeof(search));
  search.length = length;
  search.precision_bits = precision_bits;
  search.limit = options->candidate_limit;
  if (length > (SIZE_MAX / sizeof(*search.memo)) - 1)
    return MOFFT_ALLOCATION_FAILURE;
  search.memo = (mofft_factor_path_list **)calloc(
      length + 1, sizeof(*search.memo));
  if (!search.memo) return MOFFT_ALLOCATION_FAILURE;
  mofft_factor_path_list *paths = factor_paths_for(&search, length);
  if (search.allocation_failed) {
    destroy_factor_search(&search);
    return MOFFT_ALLOCATION_FAILURE;
  }
  if (!paths || paths->count == 0) {
    destroy_factor_search(&search);
    return MOFFT_UNSUPPORTED_SIZE;
  }

  /* Generate several empirically distinct data layouts for each modeled
   * factorization, then retain a bounded global shortlist. */
  const unsigned int bank_count = mofft_kernel_bank_count();
  if (bank_count > MOFFT_MAX_SEARCH_CANDIDATES) {
    destroy_factor_search(&search);
    return MOFFT_INTERNAL_ERROR;
  }
  const size_t pool_capacity = search.limit * 7 * bank_count;
  mofft_measured_candidate *pool = (mofft_measured_candidate *)calloc(
      pool_capacity, sizeof(*pool));
  if (!pool) {
    destroy_factor_search(&search);
    return MOFFT_ALLOCATION_FAILURE;
  }
  size_t pool_count = 0;
  for (size_t p = 0; p < paths->count; ++p) {
    mofft_plan_variant variants[7];
    const size_t variant_count = make_plan_variants(
        paths->items[p].depth, variants, sizeof(variants) / sizeof(variants[0]));
    for (size_t v = 0; v < variant_count; ++v) {
      for (unsigned int bank = 0; bank < bank_count; ++bank) {
        mofft_measured_candidate candidate;
        memset(&candidate, 0, sizeof(candidate));
        candidate.depth = paths->items[p].depth;
        memcpy(candidate.factors, paths->items[p].factors,
               candidate.depth * sizeof(candidate.factors[0]));
        candidate.blocked_transpose_mask = variants[v].blocked_transpose_mask;
        candidate.direct_input = variants[v].direct_input;
        candidate.stage_layout = variants[v].stage_layout;
        candidate.kernel_bank = bank;
        candidate.model_cost = mofft_estimated_plan_cost_with_layout(
            length, precision_bits, candidate.factors, candidate.depth,
            candidate.blocked_transpose_mask, candidate.direct_input,
            candidate.stage_layout);
        int duplicate = 0;
        for (size_t i = 0; i < pool_count; ++i)
          if (candidate_same_plan(&pool[i], &candidate)) {
            duplicate = 1;
            break;
          }
        if (!duplicate && pool_count < pool_capacity)
          pool[pool_count++] = candidate;
      }
    }
  }
  destroy_factor_search(&search);
  if (pool_count == 0) {
    free(pool);
    return MOFFT_UNSUPPORTED_SIZE;
  }
  qsort(pool, pool_count, sizeof(pool[0]), candidate_model_compare);

  /* Include at least one measured candidate from every compiled kernel bank
   * before spending the remaining budget on additional factorizations/layouts. */
  mofft_measured_candidate *selected = (mofft_measured_candidate *)calloc(
      options->candidate_limit, sizeof(*selected));
  if (!selected) {
    free(pool);
    return MOFFT_ALLOCATION_FAILURE;
  }
  size_t selected_count = 0;
  for (unsigned int bank = 0; bank < bank_count &&
       selected_count < options->candidate_limit; ++bank) {
    for (size_t i = 0; i < pool_count; ++i) {
      if (pool[i].kernel_bank == bank) {
        selected[selected_count++] = pool[i];
        break;
      }
    }
  }
  /* Then include one model-best candidate for each distinct radix chain in
   * each bank, so tuning can choose both its decomposition and kernel bank. */
  for (unsigned int bank = 0; bank < bank_count &&
       selected_count < options->candidate_limit; ++bank) {
    for (size_t i = 0; i < pool_count &&
         selected_count < options->candidate_limit; ++i) {
      if (pool[i].kernel_bank != bank) continue;
      int seen_factorization = 0;
      for (size_t j = 0; j < selected_count; ++j)
        if (selected[j].kernel_bank == bank &&
            selected[j].depth == pool[i].depth &&
            memcmp(selected[j].factors, pool[i].factors,
                   pool[i].depth * sizeof(pool[i].factors[0])) == 0) {
          seen_factorization = 1;
          break;
        }
      if (!seen_factorization) selected[selected_count++] = pool[i];
    }
  }
  for (size_t i = 0; i < pool_count &&
       selected_count < options->candidate_limit; ++i) {
    int seen = 0;
    for (size_t j = 0; j < selected_count; ++j)
      if (candidate_same_plan(&selected[j], &pool[i])) {
        seen = 1;
        break;
      }
    if (!seen) selected[selected_count++] = pool[i];
  }
  free(pool);
  if (selected_count == 0) {
    free(selected);
    return MOFFT_UNSUPPORTED_SIZE;
  }

  /* Vary measurement order so the first modeled candidate is not always
   * favored by startup/cache effects. Keep this deterministic for reproducible
   * plan choices on a stable machine. */
  uint32_t shuffle_state = (uint32_t)length ^
      ((uint32_t)precision_bits << 16) ^ UINT32_C(0x9e3779b9);
  for (size_t i = selected_count; i > 1; --i) {
    shuffle_state ^= shuffle_state << 13;
    shuffle_state ^= shuffle_state >> 17;
    shuffle_state ^= shuffle_state << 5;
    const size_t j = (size_t)shuffle_state % i;
    mofft_measured_candidate temporary = selected[i - 1];
    selected[i - 1] = selected[j];
    selected[j] = temporary;
  }

  const size_t complex_bytes = precision_bits == 32
      ? sizeof(mofft_complex_f32) : sizeof(mofft_complex_f64);
  if (length > SIZE_MAX / complex_bytes) {
    free(selected);
    return MOFFT_ALLOCATION_FAILURE;
  }
  const size_t bytes = length * complex_bytes;
  void *input = aligned_allocate(64, bytes);
  void *output = aligned_allocate(64, bytes);
  void *working = placement == MOFFT_IN_PLACE
      ? aligned_allocate(64, bytes) : NULL;
  if (!input || !output || (placement == MOFFT_IN_PLACE && !working)) {
    free(input); free(output); free(working); free(selected);
    return MOFFT_ALLOCATION_FAILURE;
  }
  uint32_t state = UINT32_C(0x7f4a7c15);
  for (size_t i = 0; i < length; ++i) {
    state ^= state << 13; state ^= state >> 17; state ^= state << 5;
    const double real = ((double)(state & UINT32_C(0xffff)) / 32768.0) - 1.0;
    state ^= state << 13; state ^= state >> 17; state ^= state << 5;
    const double imag = ((double)(state & UINT32_C(0xffff)) / 32768.0) - 1.0;
    if (precision_bits == 32) {
      ((mofft_complex_f32 *)input)[i].real = (float)real;
      ((mofft_complex_f32 *)input)[i].imag = (float)imag;
    } else {
      ((mofft_complex_f64 *)input)[i].real = real;
      ((mofft_complex_f64 *)input)[i].imag = imag;
    }
  }
  const uint32_t sample_count = options->timing_samples;
  const size_t iterations = length < 256 ? 8 : (length < 4096 ? 4 : 1);
  for (size_t i = 0; i < selected_count; ++i) {
    mofft_measured_candidate *candidate = &selected[i];
    status = create_measured_candidate(candidate, length, direction,
                                       placement, precision_bits);
    if (status != MOFFT_SUCCESS) goto cleanup_search;

    /* Warm the candidate once, outside the timed region. Only one full plan
     * workspace remains live at a time, so peak planner workspace is O(N),
     * independent of candidate_limit. */
    if (placement == MOFFT_IN_PLACE) memcpy(working, input, bytes);
    void *execution_input = placement == MOFFT_IN_PLACE ? working : input;
    void *execution_output = placement == MOFFT_IN_PLACE ? working : output;
    status = execute_measured_candidate(candidate->plan, precision_bits,
                                        execution_input, execution_output);
    if (status != MOFFT_SUCCESS) goto cleanup_search;
    if (!measured_output_is_finite(execution_output, length, precision_bits)) {
      status = MOFFT_INTERNAL_ERROR;
      goto cleanup_search;
    }

    for (uint32_t sample = 0; sample < sample_count; ++sample) {
      double execution_times[8];
      for (size_t iteration = 0; iteration < iterations; ++iteration) {
        /* Reset in-place input outside the timed interval, ensuring every
         * measurement runs the same deterministic transform. */
        if (placement == MOFFT_IN_PLACE) memcpy(working, input, bytes);
        const double start = monotonic_seconds();
        if (start < 0.0) { status = MOFFT_INTERNAL_ERROR; goto cleanup_search; }
        status = execute_measured_candidate(candidate->plan, precision_bits,
                                            execution_input, execution_output);
        const double finish = monotonic_seconds();
        if (status != MOFFT_SUCCESS) goto cleanup_search;
        if (finish < start) { status = MOFFT_INTERNAL_ERROR; goto cleanup_search; }
        execution_times[iteration] = finish - start;
      }
      if (!measured_output_is_finite(execution_output, length, precision_bits)) {
        status = MOFFT_INTERNAL_ERROR;
        goto cleanup_search;
      }
      candidate->samples[sample] = scalar_median(execution_times, iterations);
    }
    candidate->median_seconds = scalar_median(candidate->samples,
                                               sample_count);
    if (!isfinite(candidate->median_seconds)) {
      status = MOFFT_INTERNAL_ERROR;
      goto cleanup_search;
    }
    destroy_measured_candidate(candidate, precision_bits);
  }
  qsort(selected, selected_count, sizeof(selected[0]), candidate_time_compare);
  status = create_measured_candidate(&selected[0], length, direction,
                                     placement, precision_bits);
  if (status != MOFFT_SUCCESS) goto cleanup_search;
  *out_plan = selected[0].plan;
  selected[0].plan = NULL;
  if (diagnostics) {
    diagnostics->measured = 1;
    diagnostics->candidates_measured = selected_count;
    diagnostics->selected_median_seconds = selected[0].median_seconds;
    diagnostics->length = length;
    diagnostics->precision_bits = precision_bits;
    diagnostics->direction = direction;
    diagnostics->placement = placement;
    diagnostics->rank = 1;
    diagnostics->dimensions[0] = length;
    copy_plan_diagnostics(diagnostics, selected[0].factors,
                         selected[0].depth,
                         selected[0].blocked_transpose_mask,
                         selected[0].direct_input,
                         selected[0].stage_layout,
                         selected[0].kernel_bank);
  }
  status = MOFFT_SUCCESS;

cleanup_search:
  for (size_t i = 0; i < selected_count; ++i)
    destroy_measured_candidate(&selected[i], precision_bits);
  free(input); free(output); free(working); free(selected);
  return status;
}

static int is_supported_radix(int radix) {
  for (size_t i = 0; i < sizeof(k_radices) / sizeof(k_radices[0]); ++i)
    if (k_radices[i] == radix) return 1;
  return 0;
}

static mofft_status set_specific_factors(size_t length, const int *radices,
                                         size_t radix_count, int *factors,
                                         size_t *lengths, int *depth,
                                         size_t *workspace_count) {
  if (!radices || radix_count == 0 || radix_count > MOFFT_MAX_DEPTH ||
      length < 2 || length > SIZE_MAX / 2)
    return MOFFT_INVALID_ARGUMENT;
  size_t remaining = length;
  for (size_t level = 0; level < radix_count; ++level) {
    int radix = radices[level];
    if (!is_supported_radix(radix) || remaining % (size_t)radix != 0)
      return MOFFT_INVALID_ARGUMENT;
    factors[level] = radix;
    lengths[level] = remaining;
    remaining /= (size_t)radix;
  }
  if (remaining != 1) return MOFFT_INVALID_ARGUMENT;
  *depth = (int)radix_count;
  *workspace_count = radix_count == 1 ? 0 : length * 2;
  return MOFFT_SUCCESS;
}

static void fill_twiddles_f32(mofft_plan_f32 *plan) {
  for (int level = 0; level < plan->depth - 1; ++level) {
    size_t n = plan->level_lengths[level];
    int radix = plan->factors[level];
    size_t m = n / (size_t)radix;
    size_t parent_batch = plan->length / n;
    size_t stage_batch = m * parent_batch;
    mofft_complex_f32 *table = plan->twiddles + plan->offsets[level];
#ifdef MOFFT_BROADCAST_REPEATED_TWIDDLES
    const int compact = parent_batch > 1;
#else
    const int compact = 0;
#endif
    for (int k1 = 0; k1 < radix; ++k1) {
      for (size_t b = 0; b < m; ++b) {
        double a = (double)plan->direction * 2.0 * MOFFT_PI
                 * (double)k1 * (double)b / (double)n;
        const size_t transform_count = compact ? 1 : parent_batch;
        for (size_t transform = 0; transform < transform_count; ++transform) {
          size_t index = compact ? (size_t)k1 * m + b
                                 : (size_t)k1 * stage_batch +
                                       b * parent_batch + transform;
          table[index].real = (float)cos(a);
          table[index].imag = (float)sin(a);
        }
      }
    }
  }
}

static void fill_twiddles_f64(mofft_plan_f64 *plan) {
  for (int level = 0; level < plan->depth - 1; ++level) {
    size_t n = plan->level_lengths[level];
    int radix = plan->factors[level];
    size_t m = n / (size_t)radix;
    size_t parent_batch = plan->length / n;
    size_t stage_batch = m * parent_batch;
    mofft_complex_f64 *table = plan->twiddles + plan->offsets[level];
#ifdef MOFFT_BROADCAST_REPEATED_TWIDDLES
    const int compact = parent_batch > 1;
#else
    const int compact = 0;
#endif
    for (int k1 = 0; k1 < radix; ++k1) {
      for (size_t b = 0; b < m; ++b) {
        double a = (double)plan->direction * 2.0 * MOFFT_PI
                 * (double)k1 * (double)b / (double)n;
        const size_t transform_count = compact ? 1 : parent_batch;
        for (size_t transform = 0; transform < transform_count; ++transform) {
          size_t index = compact ? (size_t)k1 * m + b
                                 : (size_t)k1 * stage_batch +
                                       b * parent_batch + transform;
          table[index].real = cos(a);
          table[index].imag = sin(a);
        }
      }
    }
  }
}

static mofft_status finish_plan_internal_f32(mofft_plan_f32 *plan,
                                             int allocate_scratch,
                                             mofft_plan_f32 **out) {
  if (plan->length > SIZE_MAX / (size_t)plan->depth) {
    free(plan);
    return MOFFT_ALLOCATION_FAILURE;
  }
  plan->rank = 1;
  plan->dimensions[0] = plan->length;
  size_t twiddle_count = 0;
  for (int i = 0; i < plan->depth - 1; ++i) {
    plan->offsets[i] = twiddle_count;
    const size_t parent_batch = plan->length / plan->level_lengths[i];
#ifdef MOFFT_BROADCAST_REPEATED_TWIDDLES
    const int compact = parent_batch > 1;
#else
    const int compact = 0;
#endif
    const size_t stage_count = compact ? plan->level_lengths[i] : plan->length;
    if (twiddle_count > SIZE_MAX - stage_count) {
      free(plan); return MOFFT_ALLOCATION_FAILURE;
    }
    twiddle_count += stage_count;
  }
  const size_t scratch_count = !allocate_scratch ? 0
      : (plan->workspace_count != 0
             ? plan->workspace_count
             : (plan->depth == 1 && plan->placement == MOFFT_IN_PLACE
                    ? plan->length : 0));
  if (scratch_count > SIZE_MAX / sizeof(*plan->scratch)) {
    free(plan); return MOFFT_ALLOCATION_FAILURE;
  }
  plan->scratch = scratch_count == 0 ? NULL : aligned_allocate(
      64, scratch_count * sizeof(*plan->scratch));
  if (twiddle_count > SIZE_MAX / sizeof(*plan->twiddles)) {
    mofft_plan_destroy_f32(plan); return MOFFT_ALLOCATION_FAILURE;
  }
  plan->twiddles = twiddle_count == 0 ? NULL : aligned_allocate(
      64, twiddle_count * sizeof(*plan->twiddles));
  if ((scratch_count != 0 && !plan->scratch) ||
      (twiddle_count != 0 && !plan->twiddles)) {
    mofft_plan_destroy_f32(plan);
    return MOFFT_ALLOCATION_FAILURE;
  }
  fill_twiddles_f32(plan);
  *out = plan;
  return MOFFT_SUCCESS;
}

static mofft_status finish_plan_f32(mofft_plan_f32 *plan,
                                    mofft_plan_f32 **out) {
  return finish_plan_internal_f32(plan, 1, out);
}

static mofft_status finish_plan_internal_f64(mofft_plan_f64 *plan,
                                             int allocate_scratch,
                                             mofft_plan_f64 **out) {
  if (plan->length > SIZE_MAX / (size_t)plan->depth) {
    free(plan);
    return MOFFT_ALLOCATION_FAILURE;
  }
  plan->rank = 1;
  plan->dimensions[0] = plan->length;
  size_t twiddle_count = 0;
  for (int i = 0; i < plan->depth - 1; ++i) {
    plan->offsets[i] = twiddle_count;
    const size_t parent_batch = plan->length / plan->level_lengths[i];
#ifdef MOFFT_BROADCAST_REPEATED_TWIDDLES
    const int compact = parent_batch > 1;
#else
    const int compact = 0;
#endif
    const size_t stage_count = compact ? plan->level_lengths[i] : plan->length;
    if (twiddle_count > SIZE_MAX - stage_count) {
      free(plan); return MOFFT_ALLOCATION_FAILURE;
    }
    twiddle_count += stage_count;
  }
  const size_t scratch_count = !allocate_scratch ? 0
      : (plan->workspace_count != 0
             ? plan->workspace_count
             : (plan->depth == 1 && plan->placement == MOFFT_IN_PLACE
                    ? plan->length : 0));
  if (scratch_count > SIZE_MAX / sizeof(*plan->scratch)) {
    free(plan); return MOFFT_ALLOCATION_FAILURE;
  }
  plan->scratch = scratch_count == 0 ? NULL : aligned_allocate(
      64, scratch_count * sizeof(*plan->scratch));
  if (twiddle_count > SIZE_MAX / sizeof(*plan->twiddles)) {
    mofft_plan_destroy_f64(plan); return MOFFT_ALLOCATION_FAILURE;
  }
  plan->twiddles = twiddle_count == 0 ? NULL : aligned_allocate(
      64, twiddle_count * sizeof(*plan->twiddles));
  if ((scratch_count != 0 && !plan->scratch) ||
      (twiddle_count != 0 && !plan->twiddles)) {
    mofft_plan_destroy_f64(plan);
    return MOFFT_ALLOCATION_FAILURE;
  }
  fill_twiddles_f64(plan);
  *out = plan;
  return MOFFT_SUCCESS;
}

static mofft_status finish_plan_f64(mofft_plan_f64 *plan,
                                    mofft_plan_f64 **out) {
  return finish_plan_internal_f64(plan, 1, out);
}

mofft_status mofft_plan_create_f32(mofft_plan_f32 **out, size_t length,
                                   mofft_direction direction,
                                   mofft_placement placement) {
  if (!out || (direction != MOFFT_FORWARD && direction != MOFFT_BACKWARD) ||
      (placement != MOFFT_IN_PLACE && placement != MOFFT_OUT_OF_PLACE))
    return MOFFT_INVALID_ARGUMENT;
  *out = NULL;
  mofft_plan_f32 *plan = (mofft_plan_f32 *)calloc(1, sizeof(*plan));
  if (!plan) return MOFFT_ALLOCATION_FAILURE;
  plan->length = length; plan->direction = direction; plan->placement = placement;
  mofft_status status = make_factors(length, 32, plan->factors,
                                     plan->level_lengths, &plan->depth,
                                     &plan->workspace_count,
                                     &plan->blocked_transpose_mask,
                                     &plan->direct_input,
                                     &plan->stage_layout,
                                     &plan->kernel_bank);
  if (status != MOFFT_SUCCESS) { free(plan); return status; }
  return finish_plan_f32(plan, out);
}

mofft_status mofft_plan_create_f64(mofft_plan_f64 **out, size_t length,
                                   mofft_direction direction,
                                   mofft_placement placement) {
  if (!out || (direction != MOFFT_FORWARD && direction != MOFFT_BACKWARD) ||
      (placement != MOFFT_IN_PLACE && placement != MOFFT_OUT_OF_PLACE))
    return MOFFT_INVALID_ARGUMENT;
  *out = NULL;
  mofft_plan_f64 *plan = (mofft_plan_f64 *)calloc(1, sizeof(*plan));
  if (!plan) return MOFFT_ALLOCATION_FAILURE;
  plan->length = length; plan->direction = direction; plan->placement = placement;
  mofft_status status = make_factors(length, 64, plan->factors,
                                     plan->level_lengths, &plan->depth,
                                     &plan->workspace_count,
                                     &plan->blocked_transpose_mask,
                                     &plan->direct_input,
                                     &plan->stage_layout,
                                     &plan->kernel_bank);
  if (status != MOFFT_SUCCESS) { free(plan); return status; }
  return finish_plan_f64(plan, out);
}

void mofft_plan_options_init(mofft_plan_options *options) {
  if (!options) return;
  options->mode = MOFFT_PLANNER_PRETUNED;
  options->flags = 0;
  options->candidate_limit = 0;
  options->timing_samples = 0;
}

mofft_status mofft_plan_create_with_options_f32(
    mofft_plan_f32 **out, size_t length, mofft_direction direction,
    mofft_placement placement, const mofft_plan_options *given_options,
    mofft_plan_diagnostics *diagnostics) {
  if (!out) return MOFFT_INVALID_ARGUMENT;
  *out = NULL;
  if (diagnostics) memset(diagnostics, 0, sizeof(*diagnostics));
  if ((direction != MOFFT_FORWARD && direction != MOFFT_BACKWARD) ||
      (placement != MOFFT_IN_PLACE && placement != MOFFT_OUT_OF_PLACE))
    return MOFFT_INVALID_ARGUMENT;
  mofft_plan_options options;
  mofft_status status = validate_options(given_options, &options);
  if (status != MOFFT_SUCCESS) return status;
  if (!mofft_hardware_supports(32)) return MOFFT_UNSUPPORTED_HARDWARE;
  const double start = monotonic_seconds();
  if (start < 0.0) return MOFFT_INTERNAL_ERROR;
  if (options.mode == MOFFT_PLANNER_MEASURE) {
    if (!mofft_hardware_supports(32)) return MOFFT_UNSUPPORTED_HARDWARE;
    void *measured = NULL;
    status = search_best_plan(&measured, length, direction, placement, 32,
                              &options, diagnostics);
    if (status != MOFFT_SUCCESS) return status;
    *out = (mofft_plan_f32 *)measured;
    if (diagnostics) {
      diagnostics->planning_seconds = monotonic_seconds() - start;
      diagnostics->kernel_bank_count = mofft_kernel_bank_count();
    }
    return MOFFT_SUCCESS;
  }
  const int wisdom_state = exact_wisdom_lookup(length, 32, NULL);
  if (wisdom_state < 0) return MOFFT_WISDOM_NOT_FOUND;
  const int has_wisdom = wisdom_state > 0;
  if (!has_wisdom && (options.flags & MOFFT_PLAN_STRICT_WISDOM))
    return MOFFT_WISDOM_NOT_FOUND;
  status = mofft_plan_create_f32(out, length, direction, placement);
  if (status == MOFFT_SUCCESS && diagnostics) {
    diagnostics->used_wisdom = has_wisdom;
    diagnostics->used_model_fallback = !has_wisdom;
    diagnostics->length = length;
    diagnostics->precision_bits = 32;
    diagnostics->direction = direction;
    diagnostics->placement = placement;
    diagnostics->rank = 1;
    diagnostics->dimensions[0] = length;
    copy_plan_diagnostics(diagnostics, (*out)->factors, (*out)->depth,
                          (*out)->blocked_transpose_mask,
                          (*out)->direct_input, (*out)->stage_layout,
                          (*out)->kernel_bank);
    diagnostics->planning_seconds = monotonic_seconds() - start;
  }
  return status;
}

mofft_status mofft_plan_create_with_options_f64(
    mofft_plan_f64 **out, size_t length, mofft_direction direction,
    mofft_placement placement, const mofft_plan_options *given_options,
    mofft_plan_diagnostics *diagnostics) {
  if (!out) return MOFFT_INVALID_ARGUMENT;
  *out = NULL;
  if (diagnostics) memset(diagnostics, 0, sizeof(*diagnostics));
  if ((direction != MOFFT_FORWARD && direction != MOFFT_BACKWARD) ||
      (placement != MOFFT_IN_PLACE && placement != MOFFT_OUT_OF_PLACE))
    return MOFFT_INVALID_ARGUMENT;
  mofft_plan_options options;
  mofft_status status = validate_options(given_options, &options);
  if (status != MOFFT_SUCCESS) return status;
  if (!mofft_hardware_supports(64)) return MOFFT_UNSUPPORTED_HARDWARE;
  const double start = monotonic_seconds();
  if (start < 0.0) return MOFFT_INTERNAL_ERROR;
  if (options.mode == MOFFT_PLANNER_MEASURE) {
    if (!mofft_hardware_supports(64)) return MOFFT_UNSUPPORTED_HARDWARE;
    void *measured = NULL;
    status = search_best_plan(&measured, length, direction, placement, 64,
                              &options, diagnostics);
    if (status != MOFFT_SUCCESS) return status;
    *out = (mofft_plan_f64 *)measured;
    if (diagnostics) {
      diagnostics->planning_seconds = monotonic_seconds() - start;
      diagnostics->kernel_bank_count = mofft_kernel_bank_count();
    }
    return MOFFT_SUCCESS;
  }
  const int wisdom_state = exact_wisdom_lookup(length, 64, NULL);
  if (wisdom_state < 0) return MOFFT_WISDOM_NOT_FOUND;
  const int has_wisdom = wisdom_state > 0;
  if (!has_wisdom && (options.flags & MOFFT_PLAN_STRICT_WISDOM))
    return MOFFT_WISDOM_NOT_FOUND;
  status = mofft_plan_create_f64(out, length, direction, placement);
  if (status == MOFFT_SUCCESS && diagnostics) {
    diagnostics->used_wisdom = has_wisdom;
    diagnostics->used_model_fallback = !has_wisdom;
    diagnostics->length = length;
    diagnostics->precision_bits = 64;
    diagnostics->direction = direction;
    diagnostics->placement = placement;
    diagnostics->rank = 1;
    diagnostics->dimensions[0] = length;
    copy_plan_diagnostics(diagnostics, (*out)->factors, (*out)->depth,
                          (*out)->blocked_transpose_mask,
                          (*out)->direct_input, (*out)->stage_layout,
                          (*out)->kernel_bank);
    diagnostics->planning_seconds = monotonic_seconds() - start;
  }
  return status;
}

static int options_from_bound_flags(uint32_t flags,
                                    mofft_plan_options *options) {
  if ((flags & ~((uint32_t)MOFFT_FLAG_MEASURE |
                 (uint32_t)MOFFT_FLAG_WISDOM_ONLY)) != 0 ||
      (flags & MOFFT_FLAG_MEASURE && flags & MOFFT_FLAG_WISDOM_ONLY))
    return 0;
  mofft_plan_options_init(options);
  options->mode = flags & MOFFT_FLAG_MEASURE
      ? MOFFT_PLANNER_MEASURE : MOFFT_PLANNER_PRETUNED;
  if (flags & MOFFT_FLAG_WISDOM_ONLY)
    options->flags |= MOFFT_PLAN_STRICT_WISDOM;
  return 1;
}

mofft_plan_f32 *mofft_plan_dft_1d_f32(
    size_t length, const mofft_complex_f32 *input,
    mofft_complex_f32 *output, mofft_direction direction, uint32_t flags) {
  if (!input || !output) return NULL;
  mofft_plan_options options;
  if (!options_from_bound_flags(flags, &options)) return NULL;
  mofft_plan_f32 *plan = NULL;
  const mofft_placement placement = input == output
      ? MOFFT_IN_PLACE : MOFFT_OUT_OF_PLACE;
  if (mofft_plan_create_with_options_f32(&plan, length, direction, placement,
                                         &options, NULL) != MOFFT_SUCCESS)
    return NULL;
  plan->bound_input = input;
  plan->bound_output = output;
  plan->has_bound_arrays = 1;
  return plan;
}

mofft_plan_f64 *mofft_plan_dft_1d_f64(
    size_t length, const mofft_complex_f64 *input,
    mofft_complex_f64 *output, mofft_direction direction, uint32_t flags) {
  if (!input || !output) return NULL;
  mofft_plan_options options;
  if (!options_from_bound_flags(flags, &options)) return NULL;
  mofft_plan_f64 *plan = NULL;
  const mofft_placement placement = input == output
      ? MOFFT_IN_PLACE : MOFFT_OUT_OF_PLACE;
  if (mofft_plan_create_with_options_f64(&plan, length, direction, placement,
                                         &options, NULL) != MOFFT_SUCCESS)
    return NULL;
  plan->bound_input = input;
  plan->bound_output = output;
  plan->has_bound_arrays = 1;
  return plan;
}

mofft_status mofft_execute_plan_f32(const mofft_plan_f32 *plan) {
  if (!plan || !plan->has_bound_arrays) return MOFFT_INVALID_ARGUMENT;
  return mofft_execute_f32(plan, plan->bound_input, plan->bound_output);
}

mofft_status mofft_execute_plan_f64(const mofft_plan_f64 *plan) {
  if (!plan || !plan->has_bound_arrays) return MOFFT_INVALID_ARGUMENT;
  return mofft_execute_f64(plan, plan->bound_input, plan->bound_output);
}

mofft_status mofft_plan_create_with_radices_f32(
    mofft_plan_f32 **out, size_t length, mofft_direction direction,
    mofft_placement placement, const int *radices, size_t radix_count) {
  if (!out || (direction != MOFFT_FORWARD && direction != MOFFT_BACKWARD) ||
      (placement != MOFFT_IN_PLACE && placement != MOFFT_OUT_OF_PLACE))
    return MOFFT_INVALID_ARGUMENT;
  *out = NULL;
  mofft_plan_f32 *plan = (mofft_plan_f32 *)calloc(1, sizeof(*plan));
  if (!plan) return MOFFT_ALLOCATION_FAILURE;
  plan->length = length;
  plan->direction = direction;
  plan->placement = placement;
  plan->blocked_transpose_mask = 0;
  plan->stage_layout = MOFFT_STAGE_LAYOUT_TRANSPOSE;
#ifdef MOFFT_BROADCAST_REPEATED_TWIDDLES
  plan->direct_input = 1;
#endif
  mofft_status status = set_specific_factors(
      length, radices, radix_count, plan->factors, plan->level_lengths,
      &plan->depth, &plan->workspace_count);
  if (status != MOFFT_SUCCESS) {
    free(plan);
    return status;
  }
  return finish_plan_f32(plan, out);
}

mofft_status mofft_plan_create_with_radices_f64(
    mofft_plan_f64 **out, size_t length, mofft_direction direction,
    mofft_placement placement, const int *radices, size_t radix_count) {
  if (!out || (direction != MOFFT_FORWARD && direction != MOFFT_BACKWARD) ||
      (placement != MOFFT_IN_PLACE && placement != MOFFT_OUT_OF_PLACE))
    return MOFFT_INVALID_ARGUMENT;
  *out = NULL;
  mofft_plan_f64 *plan = (mofft_plan_f64 *)calloc(1, sizeof(*plan));
  if (!plan) return MOFFT_ALLOCATION_FAILURE;
  plan->length = length;
  plan->direction = direction;
  plan->placement = placement;
  plan->blocked_transpose_mask = 0;
  plan->stage_layout = MOFFT_STAGE_LAYOUT_TRANSPOSE;
#ifdef MOFFT_BROADCAST_REPEATED_TWIDDLES
  plan->direct_input = 1;
#endif
  mofft_status status = set_specific_factors(
      length, radices, radix_count, plan->factors, plan->level_lengths,
      &plan->depth, &plan->workspace_count);
  if (status != MOFFT_SUCCESS) {
    free(plan);
    return status;
  }
  return finish_plan_f64(plan, out);
}

mofft_status mofft_plan_set_transpose_strategy_f32(
    mofft_plan_f32 *plan, mofft_transpose_strategy strategy) {
  if (!plan || (strategy != MOFFT_TRANSPOSE_LINEAR &&
                strategy != MOFFT_TRANSPOSE_BLOCKED))
    return MOFFT_INVALID_ARGUMENT;
  if (plan->rank > 1) {
    for (size_t a = 0; a < plan->rank; ++a)
      if (plan->axis_plans[a]) {
        const mofft_status st = mofft_plan_set_transpose_strategy_f32(
            plan->axis_plans[a], strategy);
        if (st != MOFFT_SUCCESS) return st;
      }
    return MOFFT_SUCCESS;
  }
  plan->blocked_transpose_mask = strategy == MOFFT_TRANSPOSE_BLOCKED
      ? (plan->depth <= 1 ? 0 : (UINT64_C(1) << (plan->depth - 1)) - 1) : 0;
  return MOFFT_SUCCESS;
}

mofft_status mofft_plan_set_transpose_strategy_f64(
    mofft_plan_f64 *plan, mofft_transpose_strategy strategy) {
  if (!plan || (strategy != MOFFT_TRANSPOSE_LINEAR &&
                strategy != MOFFT_TRANSPOSE_BLOCKED))
    return MOFFT_INVALID_ARGUMENT;
  if (plan->rank > 1) {
    for (size_t a = 0; a < plan->rank; ++a)
      if (plan->axis_plans[a]) {
        const mofft_status st = mofft_plan_set_transpose_strategy_f64(
            plan->axis_plans[a], strategy);
        if (st != MOFFT_SUCCESS) return st;
      }
    return MOFFT_SUCCESS;
  }
  plan->blocked_transpose_mask = strategy == MOFFT_TRANSPOSE_BLOCKED
      ? (plan->depth <= 1 ? 0 : (UINT64_C(1) << (plan->depth - 1)) - 1) : 0;
  return MOFFT_SUCCESS;
}

mofft_status mofft_plan_set_blocked_transpose_mask_f32(
    mofft_plan_f32 *plan, uint64_t blocked_levels) {
  if (!plan || plan->rank > 1) return MOFFT_INVALID_ARGUMENT;
  const int transpose_count = plan->depth > 1 ? plan->depth - 1 : 0;
  if (transpose_count < 64 && blocked_levels >> transpose_count)
    return MOFFT_INVALID_ARGUMENT;
  plan->blocked_transpose_mask = blocked_levels;
  return MOFFT_SUCCESS;
}

mofft_status mofft_plan_set_blocked_transpose_mask_f64(
    mofft_plan_f64 *plan, uint64_t blocked_levels) {
  if (!plan || plan->rank > 1) return MOFFT_INVALID_ARGUMENT;
  const int transpose_count = plan->depth > 1 ? plan->depth - 1 : 0;
  if (transpose_count < 64 && blocked_levels >> transpose_count)
    return MOFFT_INVALID_ARGUMENT;
  plan->blocked_transpose_mask = blocked_levels;
  return MOFFT_SUCCESS;
}

mofft_status mofft_plan_set_direct_input_f32(mofft_plan_f32 *plan,
                                              int enabled) {
  if (!plan || (enabled != 0 && enabled != 1)) return MOFFT_INVALID_ARGUMENT;
  plan->direct_input = enabled;
  if (plan->rank > 1) {
    for (size_t a = 0; a < plan->rank; ++a)
      if (plan->axis_plans[a]) plan->axis_plans[a]->direct_input = enabled;
  }
  return MOFFT_SUCCESS;
}

mofft_status mofft_plan_set_direct_input_f64(mofft_plan_f64 *plan,
                                              int enabled) {
  if (!plan || (enabled != 0 && enabled != 1)) return MOFFT_INVALID_ARGUMENT;
  plan->direct_input = enabled;
  if (plan->rank > 1) {
    for (size_t a = 0; a < plan->rank; ++a)
      if (plan->axis_plans[a]) plan->axis_plans[a]->direct_input = enabled;
  }
  return MOFFT_SUCCESS;
}

mofft_status mofft_plan_set_stage_layout_f32(mofft_plan_f32 *plan,
                                              mofft_stage_layout layout) {
  if (!plan || plan->rank > 1 ||
      (layout != MOFFT_STAGE_LAYOUT_TRANSPOSE &&
       layout != MOFFT_STAGE_LAYOUT_SECTION))
    return MOFFT_INVALID_ARGUMENT;
  plan->stage_layout = layout;
  return MOFFT_SUCCESS;
}

mofft_status mofft_plan_set_stage_layout_f64(mofft_plan_f64 *plan,
                                              mofft_stage_layout layout) {
  if (!plan || plan->rank > 1 ||
      (layout != MOFFT_STAGE_LAYOUT_TRANSPOSE &&
       layout != MOFFT_STAGE_LAYOUT_SECTION))
    return MOFFT_INVALID_ARGUMENT;
  plan->stage_layout = layout;
  return MOFFT_SUCCESS;
}

mofft_status mofft_plan_set_kernel_bank_f32(mofft_plan_f32 *plan,
                                             unsigned int bank) {
  if (!plan || bank >= mofft_kernel_bank_count())
    return MOFFT_INVALID_ARGUMENT;
  plan->kernel_bank = bank;
  if (plan->rank > 1) {
    for (size_t a = 0; a < plan->rank; ++a)
      if (plan->axis_plans[a]) plan->axis_plans[a]->kernel_bank = bank;
  }
  return MOFFT_SUCCESS;
}

mofft_status mofft_plan_set_kernel_bank_f64(mofft_plan_f64 *plan,
                                             unsigned int bank) {
  if (!plan || bank >= mofft_kernel_bank_count())
    return MOFFT_INVALID_ARGUMENT;
  plan->kernel_bank = bank;
  if (plan->rank > 1) {
    for (size_t a = 0; a < plan->rank; ++a)
      if (plan->axis_plans[a]) plan->axis_plans[a]->kernel_bank = bank;
  }
  return MOFFT_SUCCESS;
}

mofft_status mofft_plan_get_kernel_bank_f32(const mofft_plan_f32 *plan,
                                             unsigned int *bank) {
  if (!plan || !bank) return MOFFT_INVALID_ARGUMENT;
  *bank = plan->kernel_bank;
  return MOFFT_SUCCESS;
}

mofft_status mofft_plan_get_kernel_bank_f64(const mofft_plan_f64 *plan,
                                             unsigned int *bank) {
  if (!plan || !bank) return MOFFT_INVALID_ARGUMENT;
  *bank = plan->kernel_bank;
  return MOFFT_SUCCESS;
}

typedef struct {
  int depth;
  int factors[MOFFT_MAX_DEPTH];
  unsigned int kernel_bank;
  uint64_t blocked_transpose_mask;
  int direct_input;
  mofft_stage_layout stage_layout;
} mofft_nd_axis_spec;

typedef struct {
  size_t rank;
  size_t dimensions[MOFFT_MAX_RANK];
  int inner_axis_tiled;
  mofft_nd_axis_spec axes[MOFFT_MAX_RANK];
  double median_seconds;
  void *plan;
} mofft_nd_candidate;

static mofft_status validate_nd_dimensions(size_t rank, const size_t *lengths,
                                           size_t complex_bytes,
                                           size_t *total_length) {
  if (rank == 0 || rank > MOFFT_MAX_RANK || !lengths || !total_length)
    return MOFFT_INVALID_ARGUMENT;
  size_t total = 1;
  for (size_t a = 0; a < rank; ++a) {
    if (lengths[a] == 0) return MOFFT_INVALID_ARGUMENT;
    total = saturating_multiply_size(total, lengths[a]);
    if (total == SIZE_MAX || total > SIZE_MAX / complex_bytes)
      return MOFFT_ALLOCATION_FAILURE;
  }
  *total_length = total;
  return MOFFT_SUCCESS;
}

static void nd_axis_outer_inner(size_t rank, const size_t *dims, size_t axis,
                                size_t *outer_count, size_t *inner_count) {
  size_t outer = 1, inner = 1;
  for (size_t i = 0; i < axis; ++i) outer *= dims[i];
  for (size_t i = axis + 1; i < rank; ++i) inner *= dims[i];
  *outer_count = outer;
  *inner_count = inner;
}

static size_t nd_axis_scratch_required(size_t n, int depth, size_t outer_count,
                                       size_t inner_count,
                                       int inner_axis_tiled) {
  if (n < 2) return 0;
  if (inner_count == 1) {
    if (inner_axis_tiled && outer_count > 1) {
      const size_t t_max = outer_count < MOFFT_ND_PANEL_COLS
                               ? outer_count : MOFFT_ND_PANEL_COLS;
      return saturating_multiply_size(saturating_multiply_size(n, t_max), 2);
    }
    return depth == 1 ? n : saturating_multiply_size(n, 2);
  }
#ifdef MOFFT_BROADCAST_REPEATED_TWIDDLES
  if (depth == 1) {
    const size_t b_max = inner_count < MOFFT_ND_PANEL_COLS
                             ? inner_count : MOFFT_ND_PANEL_COLS;
    return saturating_multiply_size(n, b_max);
  }
  const size_t slab = saturating_multiply_size(n, inner_count);
  if (slab <= MOFFT_ND_DIRECT_LIMIT)
    return saturating_multiply_size(slab, 2);
  return saturating_multiply_size(
      saturating_multiply_size(n, MOFFT_ND_PANEL_COLS), 2);
#else
  const size_t b_max = inner_count < MOFFT_ND_PANEL_COLS
                           ? inner_count : MOFFT_ND_PANEL_COLS;
  return saturating_add_size(saturating_multiply_size(n, b_max),
                             saturating_multiply_size(n, 2));
#endif
}

static double estimate_batched_stage_cost(int radix, int precision_bits,
                                          int first_stage, size_t axis_length,
                                          size_t stage_length,
                                          size_t batch_width) {
  if (radix < 2 || (precision_bits != 32 && precision_bits != 64) ||
      axis_length == 0 || stage_length == 0 || stage_length > axis_length ||
      axis_length % (size_t)radix != 0 || batch_width == 0)
    return DBL_MAX;
  const size_t lanes = precision_bits == 32 ? 16 : 8;
  const size_t complex_bytes = precision_bits == 32 ? 8 : 16;
  const size_t independent =
      saturating_multiply_size(axis_length / (size_t)radix, batch_width);
  const double batches = (double)((independent + lanes - 1) / lanes);
  const double kernel_cost =
      mofft_generated_radix_cost_stage(radix, precision_bits, first_stage != 0) *
      batches;
  const size_t panel_bytes = saturating_multiply_size(
      saturating_multiply_size(axis_length, batch_width), complex_bytes);
  const size_t twiddle_bytes =
      first_stage ? 0 : saturating_multiply_size(stage_length, complex_bytes);
  const size_t working_set = saturating_add_size(
      saturating_multiply_size(panel_bytes, 2), twiddle_bytes);
  const double mem_cost = mofft_generated_memory_cost(
      working_set, saturating_add_size(panel_bytes, twiddle_bytes), panel_bytes);
  return kernel_cost > mem_cost ? kernel_cost : mem_cost;
}

static double choose_batched_factorization(size_t n, size_t axis_length,
                                           size_t batch_width,
                                           int precision_bits, double *memo,
                                           int *choice) {
  if (n == 1) return 0.0;
  if (memo[n] >= 0.0) return memo[n];
  const size_t complex_bytes = precision_bits == 32 ? 8 : 16;
  const size_t panel_bytes = saturating_multiply_size(
      saturating_multiply_size(axis_length, batch_width), complex_bytes);
  const double multi_stage_overhead =
      (n == axis_length && batch_width > 1)
          ? mofft_generated_memory_cost(
                saturating_multiply_size(panel_bytes, 2), panel_bytes,
                panel_bytes)
          : 0.0;
  double best = DBL_MAX;
  int best_radix = 0;
  for (size_t i = 0; i < sizeof(k_radices) / sizeof(k_radices[0]); ++i) {
    const int radix = k_radices[i];
    if (n % (size_t)radix != 0) continue;
    const size_t remainder = n / (size_t)radix;
    const double suffix = choose_batched_factorization(
        remainder, axis_length, batch_width, precision_bits, memo, choice);
    if (suffix == DBL_MAX) continue;
    double score = estimate_batched_stage_cost(
                       radix, precision_bits, remainder == 1, axis_length, n,
                       batch_width) +
                   suffix;
    if (n == axis_length && remainder > 1) score += multi_stage_overhead;
    if (score < best) {
      best = score;
      best_radix = radix;
    }
  }
  memo[n] = best;
  choice[n] = best_radix;
  return best;
}

static mofft_status make_nd_axis_factors(size_t length, size_t batch_width,
                                         int precision_bits,
                                         mofft_nd_axis_spec *spec,
                                         double *out_cost) {
  if (length < 2 || length > SIZE_MAX / sizeof(double) || batch_width == 0 ||
      !spec)
    return MOFFT_UNSUPPORTED_SIZE;
  memset(spec, 0, sizeof(*spec));
  spec->stage_layout = MOFFT_STAGE_LAYOUT_TRANSPOSE;
  spec->direct_input =
#ifdef MOFFT_BROADCAST_REPEATED_TWIDDLES
      1;
#else
      0;
#endif
  unsigned int wisdom_bank = 0;
  const int wisdom_state = exact_wisdom_lookup(length, precision_bits, &wisdom_bank);
  if (wisdom_state < 0) return MOFFT_WISDOM_NOT_FOUND;
  if (wisdom_state > 0) spec->kernel_bank = wisdom_bank;

  if (batch_width == 1 && wisdom_state > 0) {
    int wisdom[MOFFT_MAX_DEPTH];
    uint64_t wmask = 0;
    int wdirect = spec->direct_input;
    int wlayout = MOFFT_STAGE_LAYOUT_TRANSPOSE;
    unsigned int wbank = 0;
    const size_t wcount = mofft_generated_wisdom_lookup(
        length, precision_bits, wisdom, MOFFT_MAX_DEPTH, &wmask, &wdirect,
        &wlayout, &wbank);
    if (wcount > 0 && wbank < mofft_kernel_bank_count()) {
      spec->depth = (int)wcount;
      memcpy(spec->factors, wisdom, wcount * sizeof(wisdom[0]));
      spec->kernel_bank = wbank;
      spec->blocked_transpose_mask = wmask;
      spec->direct_input = wdirect;
      spec->stage_layout = (mofft_stage_layout)wlayout;
      if (out_cost) {
        double c = mofft_estimated_plan_cost_with_layout(
            length, precision_bits, spec->factors, (size_t)spec->depth,
            spec->blocked_transpose_mask, spec->direct_input,
            spec->stage_layout);
        *out_cost = c;
      }
      return MOFFT_SUCCESS;
    }
  }

  double *memo = (double *)malloc((length + 1) * sizeof(double));
  int *choice = (int *)calloc(length + 1, sizeof(int));
  if (!memo || !choice) {
    free(memo); free(choice);
    return MOFFT_ALLOCATION_FAILURE;
  }
  for (size_t i = 0; i <= length; ++i) memo[i] = -1.0;
  memo[1] = 0.0;
  const double score = choose_batched_factorization(
      length, length, batch_width, precision_bits, memo, choice);
  if (score == DBL_MAX || choice[length] == 0) {
    free(memo); free(choice);
    return MOFFT_UNSUPPORTED_SIZE;
  }
  size_t n = length;
  int d = 0;
  while (n > 1 && d < MOFFT_MAX_DEPTH) {
    const int radix = choice[n];
    if (radix == 0 || n % (size_t)radix != 0) break;
    spec->factors[d++] = radix;
    n /= (size_t)radix;
  }
  free(memo); free(choice);
  if (n != 1 || d == 0) return MOFFT_UNSUPPORTED_SIZE;
  spec->depth = d;
  spec->blocked_transpose_mask =
      d <= 1 ? 0 : (UINT64_C(1) << (d - 1)) - UINT64_C(1);
  if (out_cost) *out_cost = score;
  return MOFFT_SUCCESS;
}

static int nd_broadcast_enabled(void) {
#ifdef MOFFT_BROADCAST_REPEATED_TWIDDLES
  return 1;
#else
  return 0;
#endif
}

static int nd_default_inner_tiled(size_t rank, const size_t *dims,
                                  const int *axis_first_radices,
                                  int precision_bits) {
#ifdef MOFFT_BROADCAST_REPEATED_TWIDDLES
  const size_t lanes = precision_bits == 32 ? 16 : 8;
  for (size_t a = 0; a < rank; ++a) {
    if (dims[a] < 2) continue;
    size_t outer = 1, inner = 1;
    nd_axis_outer_inner(rank, dims, a, &outer, &inner);
    if (inner == 1) {
      const int first_radix = axis_first_radices[a];
      if (first_radix <= 0) return 0;
      const size_t first_batch = dims[a] / (size_t)first_radix;
      return (outer > 1 && first_batch < lanes) ? 1 : 0;
    }
  }
#else
  (void)rank; (void)dims; (void)axis_first_radices; (void)precision_bits;
#endif
  return 0;
}

#define MOFFT_DEFINE_ND_BUILDERS(SUFFIX, PLAN_TYPE, COMPLEX_TYPE, PRECISION)   \
  static mofft_status create_axis_subplan_from_spec_##SUFFIX(                  \
      PLAN_TYPE **out, size_t length, mofft_direction direction,               \
      mofft_placement placement, const mofft_nd_axis_spec *spec) {             \
    *out = NULL;                                                               \
    PLAN_TYPE *sub = (PLAN_TYPE *)calloc(1, sizeof(*sub));                     \
    if (!sub) return MOFFT_ALLOCATION_FAILURE;                                 \
    sub->length = length;                                                      \
    sub->direction = direction;                                                \
    sub->placement = placement;                                                \
    sub->blocked_transpose_mask = spec->blocked_transpose_mask;                \
    sub->direct_input = spec->direct_input;                                    \
    sub->stage_layout = spec->stage_layout;                                    \
    sub->kernel_bank = spec->kernel_bank;                                      \
    mofft_status st = set_specific_factors(                                    \
        length, spec->factors, (size_t)spec->depth, sub->factors,              \
        sub->level_lengths, &sub->depth, &sub->workspace_count);               \
    if (st != MOFFT_SUCCESS) { free(sub); return st; }                         \
    return finish_plan_internal_##SUFFIX(sub, 0, out);                         \
  }                                                                            \
  static mofft_status finalize_nd_plan_##SUFFIX(                               \
      PLAN_TYPE *plan, int inner_axis_tiled, PLAN_TYPE **out) {                \
    plan->inner_axis_tiled = inner_axis_tiled;                                 \
    size_t max_scratch = 0;                                                    \
    unsigned int first_bank = 0;                                               \
    int have_bank = 0;                                                         \
    for (size_t a = 0; a < plan->rank; ++a) {                                  \
      PLAN_TYPE *sub = plan->axis_plans[a];                                    \
      if (!sub) continue;                                                      \
      if (!have_bank) { first_bank = sub->kernel_bank; have_bank = 1; }        \
      size_t outer = 1, inner = 1;                                             \
      nd_axis_outer_inner(plan->rank, plan->dimensions, a, &outer, &inner);    \
      const size_t need = nd_axis_scratch_required(                            \
          sub->length, sub->depth, outer, inner, inner_axis_tiled);            \
      if (need == SIZE_MAX || need > SIZE_MAX / sizeof(COMPLEX_TYPE)) {        \
        mofft_plan_destroy_##SUFFIX(plan);                                     \
        return MOFFT_ALLOCATION_FAILURE;                                       \
      }                                                                        \
      if (need > max_scratch) max_scratch = need;                              \
    }                                                                          \
    plan->kernel_bank = first_bank;                                            \
    plan->workspace_count = max_scratch;                                       \
    plan->scratch = max_scratch == 0 ? NULL : aligned_allocate(                \
        64, max_scratch * sizeof(COMPLEX_TYPE));                               \
    if (max_scratch != 0 && !plan->scratch) {                                  \
      mofft_plan_destroy_##SUFFIX(plan);                                       \
      return MOFFT_ALLOCATION_FAILURE;                                         \
    }                                                                          \
    for (size_t a = 0; a < plan->rank; ++a) {                                  \
      if (plan->axis_plans[a]) {                                               \
        plan->axis_plans[a]->scratch = plan->scratch;                          \
        plan->axis_plans[a]->borrows_scratch = 1;                              \
      }                                                                        \
    }                                                                          \
    *out = plan;                                                               \
    return MOFFT_SUCCESS;                                                      \
  }                                                                            \
  static mofft_status create_nd_plan_from_specs_##SUFFIX(                      \
      PLAN_TYPE **out, size_t rank, const size_t *lengths,                     \
      mofft_direction direction, mofft_placement placement,                    \
      const mofft_nd_axis_spec *specs, int inner_axis_tiled) {                 \
    *out = NULL;                                                               \
    size_t total = 0;                                                          \
    mofft_status st = validate_nd_dimensions(                                  \
        rank, lengths, sizeof(COMPLEX_TYPE), &total);                          \
    if (st != MOFFT_SUCCESS) return st;                                        \
    PLAN_TYPE *plan = (PLAN_TYPE *)calloc(1, sizeof(*plan));                   \
    if (!plan) return MOFFT_ALLOCATION_FAILURE;                                \
    plan->length = total;                                                      \
    plan->direction = direction;                                               \
    plan->placement = placement;                                               \
    plan->rank = rank;                                                         \
    memcpy(plan->dimensions, lengths, rank * sizeof(lengths[0]));              \
    for (size_t a = 0; a < rank; ++a) {                                        \
      if (lengths[a] < 2) continue;                                            \
      st = create_axis_subplan_from_spec_##SUFFIX(                             \
          &plan->axis_plans[a], lengths[a], direction, placement, &specs[a]);  \
      if (st != MOFFT_SUCCESS) {                                               \
        mofft_plan_destroy_##SUFFIX(plan);                                     \
        return st;                                                             \
      }                                                                        \
    }                                                                          \
    return finalize_nd_plan_##SUFFIX(plan, inner_axis_tiled, out);             \
  }                                                                            \
  static void fill_nd_diagnostics_##SUFFIX(                                    \
      mofft_plan_diagnostics *diagnostics, const PLAN_TYPE *plan,              \
      int used_wisdom, int used_model_fallback, int measured,                  \
      size_t candidates_measured, double planning_seconds,                     \
      double selected_median_seconds) {                                        \
    if (!diagnostics || !plan) return;                                         \
    diagnostics->measured = measured;                                          \
    diagnostics->used_wisdom = used_wisdom;                                    \
    diagnostics->used_model_fallback = used_model_fallback;                    \
    diagnostics->candidates_measured = candidates_measured;                    \
    diagnostics->planning_seconds = planning_seconds;                          \
    diagnostics->selected_median_seconds = selected_median_seconds;            \
    diagnostics->length = plan->length;                                        \
    diagnostics->precision_bits = PRECISION;                                   \
    diagnostics->direction = (mofft_direction)plan->direction;                 \
    diagnostics->placement = plan->placement;                                  \
    diagnostics->rank = plan->rank;                                            \
    memcpy(diagnostics->dimensions, plan->dimensions,                          \
           plan->rank * sizeof(plan->dimensions[0]));                          \
    diagnostics->kernel_bank = plan->kernel_bank;                              \
    diagnostics->kernel_bank_count = mofft_kernel_bank_count();                \
    size_t rpos = 0;                                                           \
    int have_meta = 0;                                                         \
    for (size_t a = 0; a < plan->rank; ++a) {                                  \
      const PLAN_TYPE *sub = plan->axis_plans[a];                              \
      if (!sub) continue;                                                      \
      if (!have_meta) {                                                        \
        diagnostics->blocked_transpose_mask = sub->blocked_transpose_mask;     \
        diagnostics->direct_input = sub->direct_input;                         \
        diagnostics->stage_layout = sub->stage_layout;                         \
        have_meta = 1;                                                         \
      }                                                                        \
      for (int i = 0; i < sub->depth && rpos < MOFFT_MAX_PLAN_DEPTH; ++i)      \
        diagnostics->radices[rpos++] = sub->factors[i];                        \
    }                                                                          \
    diagnostics->radix_count = rpos;                                           \
  }

MOFFT_DEFINE_ND_BUILDERS(f32, mofft_plan_f32, mofft_complex_f32, 32)
MOFFT_DEFINE_ND_BUILDERS(f64, mofft_plan_f64, mofft_complex_f64, 64)
#undef MOFFT_DEFINE_ND_BUILDERS

static double batched_factor_path_cost(size_t axis_length, size_t batch_width,
                                       int precision_bits, const int *factors,
                                       size_t depth) {
  if (depth == 0 || axis_length < 2 || batch_width == 0) return DBL_MAX;
  size_t n = axis_length;
  double total = 0.0;
  for (size_t level = 0; level < depth; ++level) {
    const int radix = factors[level];
    if (radix < 2 || n % (size_t)radix != 0) return DBL_MAX;
    const size_t remainder = n / (size_t)radix;
    total += estimate_batched_stage_cost(radix, precision_bits, remainder == 1,
                                         axis_length, n, batch_width);
    n = remainder;
  }
  if (n != 1) return DBL_MAX;
  if (depth > 1 && batch_width > 1) {
    const size_t complex_bytes = precision_bits == 32 ? 8 : 16;
    const size_t panel_bytes = saturating_multiply_size(
        saturating_multiply_size(axis_length, batch_width), complex_bytes);
    total += mofft_generated_memory_cost(
        saturating_multiply_size(panel_bytes, 2), panel_bytes, panel_bytes);
  }
  return total;
}

static int factor_path_qsort_compare(const void *left, const void *right) {
  return factor_path_compare((const mofft_factor_path *)left,
                             (const mofft_factor_path *)right);
}

static int nd_candidate_same(const mofft_nd_candidate *a,
                             const mofft_nd_candidate *b) {
  if (a->rank != b->rank || a->inner_axis_tiled != b->inner_axis_tiled)
    return 0;
  for (size_t i = 0; i < a->rank; ++i) {
    if (a->dimensions[i] != b->dimensions[i]) return 0;
    if (a->dimensions[i] < 2) continue;
    const mofft_nd_axis_spec *sa = &a->axes[i], *sb = &b->axes[i];
    if (sa->depth != sb->depth || sa->kernel_bank != sb->kernel_bank ||
        sa->blocked_transpose_mask != sb->blocked_transpose_mask ||
        sa->direct_input != sb->direct_input ||
        sa->stage_layout != sb->stage_layout ||
        memcmp(sa->factors, sb->factors,
               (size_t)sa->depth * sizeof(sa->factors[0])) != 0)
      return 0;
  }
  return 1;
}

static int nd_candidate_time_compare(const void *left, const void *right) {
  const mofft_nd_candidate *a = (const mofft_nd_candidate *)left;
  const mofft_nd_candidate *b = (const mofft_nd_candidate *)right;
  if (a->median_seconds < b->median_seconds) return -1;
  if (a->median_seconds > b->median_seconds) return 1;
  return 0;
}

static mofft_status create_nd_candidate_plan(mofft_nd_candidate *cand,
                                             mofft_direction direction,
                                             mofft_placement placement,
                                             int precision_bits) {
  if (precision_bits == 32) {
    mofft_plan_f32 *p = NULL;
    mofft_status st = create_nd_plan_from_specs_f32(
        &p, cand->rank, cand->dimensions, direction, placement, cand->axes,
        cand->inner_axis_tiled);
    if (st == MOFFT_SUCCESS) cand->plan = p;
    return st;
  }
  mofft_plan_f64 *p = NULL;
  mofft_status st = create_nd_plan_from_specs_f64(
      &p, cand->rank, cand->dimensions, direction, placement, cand->axes,
      cand->inner_axis_tiled);
  if (st == MOFFT_SUCCESS) cand->plan = p;
  return st;
}

static void destroy_nd_candidate_plan(mofft_nd_candidate *cand,
                                      int precision_bits) {
  if (!cand || !cand->plan) return;
  if (precision_bits == 32)
    mofft_plan_destroy_f32((mofft_plan_f32 *)cand->plan);
  else
    mofft_plan_destroy_f64((mofft_plan_f64 *)cand->plan);
  cand->plan = NULL;
}

static void add_nd_candidate(mofft_nd_candidate *pool, size_t *count,
                             size_t capacity, const mofft_nd_candidate *cand) {
  if (*count >= capacity) return;
  for (size_t i = 0; i < *count; ++i)
    if (nd_candidate_same(&pool[i], cand)) return;
  pool[(*count)++] = *cand;
}

static mofft_status search_best_nd_plan(
    void **out_plan, size_t rank, const size_t *lengths,
    mofft_direction direction, mofft_placement placement, int precision_bits,
    const mofft_plan_options *options, mofft_plan_diagnostics *diagnostics) {
  const size_t complex_bytes = precision_bits == 32
      ? sizeof(mofft_complex_f32) : sizeof(mofft_complex_f64);
  size_t total_length = 0;
  mofft_status status = validate_nd_dimensions(
      rank, lengths, complex_bytes, &total_length);
  if (status != MOFFT_SUCCESS) return status;

  /* Trivial all-1 shape needs no measurement. */
  if (total_length == 1) {
    mofft_nd_axis_spec empty_specs[MOFFT_MAX_RANK];
    memset(empty_specs, 0, sizeof(empty_specs));
    if (precision_bits == 32) {
      mofft_plan_f32 *p = NULL;
      status = create_nd_plan_from_specs_f32(
          &p, rank, lengths, direction, placement, empty_specs, 0);
      if (status == MOFFT_SUCCESS) {
        *out_plan = p;
        fill_nd_diagnostics_f32(diagnostics, p, 1, 0, 0, 0, 0.0, 0.0);
      }
      return status;
    }
    mofft_plan_f64 *p = NULL;
    status = create_nd_plan_from_specs_f64(
        &p, rank, lengths, direction, placement, empty_specs, 0);
    if (status == MOFFT_SUCCESS) {
      *out_plan = p;
      fill_nd_diagnostics_f64(diagnostics, p, 1, 0, 0, 0, 0.0, 0.0);
    }
    return status;
  }

  /* For tensors larger than 64 MB, measure each distinct axis length in O(N_a)
   * memory rather than allocating multi-hundred-MB scratch buffers during
   * planning. */
  if (total_length * complex_bytes > MOFFT_ND_MEASURE_MAX_BYTES) {
    mofft_nd_axis_spec specs[MOFFT_MAX_RANK];
    int first_radices[MOFFT_MAX_RANK];
    memset(specs, 0, sizeof(specs));
    memset(first_radices, 0, sizeof(first_radices));
    size_t total_candidates = 0;
    for (size_t a = 0; a < rank; ++a) {
      if (lengths[a] < 2) continue;
      int reused = 0;
      for (size_t prev = 0; prev < a; ++prev) {
        if (lengths[prev] == lengths[a]) {
          specs[a] = specs[prev];
          first_radices[a] = first_radices[prev];
          reused = 1;
          break;
        }
      }
      if (reused) continue;
      void *axis_measured = NULL;
      mofft_plan_diagnostics axis_diag;
      memset(&axis_diag, 0, sizeof(axis_diag));
      status = search_best_plan(&axis_measured, lengths[a], direction,
                                placement, precision_bits, options, &axis_diag);
      if (status != MOFFT_SUCCESS) return status;
      total_candidates += axis_diag.candidates_measured;
      if (precision_bits == 32) {
        mofft_plan_f32 *ap = (mofft_plan_f32 *)axis_measured;
        specs[a].depth = ap->depth;
        memcpy(specs[a].factors, ap->factors,
               (size_t)ap->depth * sizeof(ap->factors[0]));
        specs[a].kernel_bank = ap->kernel_bank;
        specs[a].blocked_transpose_mask = ap->blocked_transpose_mask;
        specs[a].direct_input = ap->direct_input;
        specs[a].stage_layout = ap->stage_layout;
        first_radices[a] = ap->factors[ap->depth - 1];
        mofft_plan_destroy_f32(ap);
      } else {
        mofft_plan_f64 *ap = (mofft_plan_f64 *)axis_measured;
        specs[a].depth = ap->depth;
        memcpy(specs[a].factors, ap->factors,
               (size_t)ap->depth * sizeof(ap->factors[0]));
        specs[a].kernel_bank = ap->kernel_bank;
        specs[a].blocked_transpose_mask = ap->blocked_transpose_mask;
        specs[a].direct_input = ap->direct_input;
        specs[a].stage_layout = ap->stage_layout;
        first_radices[a] = ap->factors[ap->depth - 1];
        mofft_plan_destroy_f64(ap);
      }
    }
    const int tiled = nd_default_inner_tiled(rank, lengths, first_radices,
                                             precision_bits);
    if (precision_bits == 32) {
      mofft_plan_f32 *p = NULL;
      status = create_nd_plan_from_specs_f32(
          &p, rank, lengths, direction, placement, specs, tiled);
      if (status == MOFFT_SUCCESS) {
        *out_plan = p;
        fill_nd_diagnostics_f32(diagnostics, p, 0, 0, 1, total_candidates,
                                0.0, 0.0);
      }
      return status;
    }
    mofft_plan_f64 *p = NULL;
    status = create_nd_plan_from_specs_f64(
        &p, rank, lengths, direction, placement, specs, tiled);
    if (status == MOFFT_SUCCESS) {
      *out_plan = p;
      fill_nd_diagnostics_f64(diagnostics, p, 0, 0, 1, total_candidates,
                              0.0, 0.0);
    }
    return status;
  }

  /* Collect up to 4 top modeled radix paths for each active axis. */
  mofft_factor_path axis_paths[MOFFT_MAX_RANK][4];
  size_t axis_path_counts[MOFFT_MAX_RANK];
  memset(axis_paths, 0, sizeof(axis_paths));
  memset(axis_path_counts, 0, sizeof(axis_path_counts));
  int any_multi_stage = 0;
  int has_inner_outer_gt1 = 0;
  int default_first_radices[MOFFT_MAX_RANK];
  memset(default_first_radices, 0, sizeof(default_first_radices));

  for (size_t a = 0; a < rank; ++a) {
    if (lengths[a] < 2) continue;
    size_t outer = 1, inner = 1;
    nd_axis_outer_inner(rank, lengths, a, &outer, &inner);
    if (inner == 1 && outer > 1) has_inner_outer_gt1 = 1;

    int reused = 0;
    for (size_t prev = 0; prev < a; ++prev) {
      if (lengths[prev] == lengths[a]) {
        axis_path_counts[a] = axis_path_counts[prev];
        memcpy(axis_paths[a], axis_paths[prev], sizeof(axis_paths[a]));
        default_first_radices[a] = default_first_radices[prev];
        reused = 1;
        break;
      }
    }
    if (!reused) {
      mofft_factor_search search;
      memset(&search, 0, sizeof(search));
      search.length = lengths[a];
      search.precision_bits = precision_bits;
      search.limit = 8;
      if (lengths[a] > (SIZE_MAX / sizeof(*search.memo)) - 1)
        return MOFFT_ALLOCATION_FAILURE;
      search.memo = (mofft_factor_path_list **)calloc(
          lengths[a] + 1, sizeof(*search.memo));
      if (!search.memo) return MOFFT_ALLOCATION_FAILURE;
      mofft_factor_path_list *list = factor_paths_for(&search, lengths[a]);
      if (search.allocation_failed) {
        destroy_factor_search(&search);
        return MOFFT_ALLOCATION_FAILURE;
      }
      if (!list || list->count == 0) {
        destroy_factor_search(&search);
        return MOFFT_UNSUPPORTED_SIZE;
      }
      mofft_factor_path local_paths[9];
      size_t local_count = list->count < 8 ? list->count : 8;
      for (size_t i = 0; i < local_count; ++i) local_paths[i] = list->items[i];
      if (lengths[a] <= 64 && is_supported_radix((int)lengths[a])) {
        int has_single = 0;
        for (size_t i = 0; i < local_count; ++i) {
          if (local_paths[i].depth == 1 &&
              local_paths[i].factors[0] == (int)lengths[a]) {
            has_single = 1;
            break;
          }
        }
        if (!has_single) {
          memset(&local_paths[local_count], 0, sizeof(local_paths[local_count]));
          local_paths[local_count].depth = 1;
          local_paths[local_count].factors[0] = (int)lengths[a];
          ++local_count;
        }
      }
      const size_t batch_eff =
          inner > 1 ? (inner < MOFFT_ND_PANEL_COLS ? inner : MOFFT_ND_PANEL_COLS)
                    : (outer > 1 ? (outer < MOFFT_ND_PANEL_COLS
                                        ? outer : MOFFT_ND_PANEL_COLS)
                                 : 1);
      for (size_t i = 0; i < local_count; ++i) {
        local_paths[i].model_cost = batched_factor_path_cost(
            lengths[a], batch_eff, precision_bits, local_paths[i].factors,
            local_paths[i].depth);
      }
      qsort(local_paths, local_count, sizeof(local_paths[0]),
            factor_path_qsort_compare);
      const size_t take = local_count < 4 ? local_count : 4;
      axis_path_counts[a] = take;
      for (size_t i = 0; i < take; ++i) axis_paths[a][i] = local_paths[i];
      default_first_radices[a] =
          axis_paths[a][0].factors[axis_paths[a][0].depth - 1];
      destroy_factor_search(&search);
    }
    if (axis_paths[a][0].depth >= 2) any_multi_stage = 1;
  }

  const unsigned int bank_count = mofft_kernel_bank_count();
  const int default_tiled = nd_default_inner_tiled(
      rank, lengths, default_first_radices, precision_bits);
  const size_t pool_cap = MOFFT_MAX_SEARCH_CANDIDATES;
  mofft_nd_candidate *pool = (mofft_nd_candidate *)calloc(
      pool_cap, sizeof(*pool));
  if (!pool) return MOFFT_ALLOCATION_FAILURE;
  size_t pool_count = 0;

  /* Pass 1: one baseline candidate per compiled kernel bank so every bank is
   * represented even when candidate_limit is small. */
  for (unsigned int bank = 0; bank < bank_count && pool_count < pool_cap;
       ++bank) {
    mofft_nd_candidate cand;
    memset(&cand, 0, sizeof(cand));
    cand.rank = rank;
    memcpy(cand.dimensions, lengths, rank * sizeof(lengths[0]));
    cand.inner_axis_tiled = default_tiled;
    for (size_t a = 0; a < rank; ++a) {
      if (lengths[a] < 2) continue;
      const mofft_factor_path *fp = &axis_paths[a][0];
      cand.axes[a].depth = (int)fp->depth;
      memcpy(cand.axes[a].factors, fp->factors,
             fp->depth * sizeof(fp->factors[0]));
      cand.axes[a].kernel_bank = bank;
      cand.axes[a].blocked_transpose_mask =
          fp->depth <= 1 ? 0 : (UINT64_C(1) << (fp->depth - 1)) - UINT64_C(1);
      cand.axes[a].direct_input =
#ifdef MOFFT_BROADCAST_REPEATED_TWIDDLES
          1;
#else
          0;
#endif
      cand.axes[a].stage_layout = MOFFT_STAGE_LAYOUT_TRANSPOSE;
    }
    add_nd_candidate(pool, &pool_count, pool_cap, &cand);
  }

  /* Pass 1b: synchronized rank-wide alternative factorizations across all
   * compiled kernel banks before single-axis tweaks. */
  const size_t base_count = pool_count;
  for (size_t p = 1; p <= 2 && pool_count < pool_cap; ++p) {
    for (size_t i = 0; i < base_count && pool_count < pool_cap; ++i) {
      mofft_nd_candidate alt = pool[i];
      int changed = 0;
      for (size_t a = 0; a < rank; ++a) {
        if (lengths[a] < 2 || axis_path_counts[a] <= p) continue;
        const mofft_factor_path *fp = &axis_paths[a][p];
        alt.axes[a].depth = (int)fp->depth;
        memcpy(alt.axes[a].factors, fp->factors,
               fp->depth * sizeof(fp->factors[0]));
        alt.axes[a].blocked_transpose_mask =
            fp->depth <= 1 ? 0 : (UINT64_C(1) << (fp->depth - 1)) - UINT64_C(1);
        changed = 1;
      }
      if (changed) add_nd_candidate(pool, &pool_count, pool_cap, &alt);
    }
  }

  /* Pass 2: toggle inner-axis tiling and direct_input across banks. */
  for (size_t i = 0; i < base_count && pool_count < pool_cap; ++i) {
#ifdef MOFFT_BROADCAST_REPEATED_TWIDDLES
    if (has_inner_outer_gt1) {
      mofft_nd_candidate alt = pool[i];
      alt.inner_axis_tiled = !alt.inner_axis_tiled;
      add_nd_candidate(pool, &pool_count, pool_cap, &alt);
    }
    if (any_multi_stage) {
      mofft_nd_candidate alt = pool[i];
      for (size_t a = 0; a < rank; ++a) alt.axes[a].direct_input = 0;
      add_nd_candidate(pool, &pool_count, pool_cap, &alt);
    }
#endif
  }

  /* Pass 3: alternative per-axis radix factorizations across banks. */
  for (size_t a = 0; a < rank && pool_count < pool_cap; ++a) {
    if (lengths[a] < 2 || axis_path_counts[a] <= 1) continue;
    for (size_t p = 1; p < axis_path_counts[a] && pool_count < pool_cap; ++p) {
      for (size_t i = 0; i < base_count && pool_count < pool_cap; ++i) {
        mofft_nd_candidate alt = pool[i];
        const mofft_factor_path *fp = &axis_paths[a][p];
        alt.axes[a].depth = (int)fp->depth;
        memcpy(alt.axes[a].factors, fp->factors,
               fp->depth * sizeof(fp->factors[0]));
        alt.axes[a].blocked_transpose_mask =
            fp->depth <= 1 ? 0 : (UINT64_C(1) << (fp->depth - 1)) - UINT64_C(1);
        add_nd_candidate(pool, &pool_count, pool_cap, &alt);
      }
    }
  }

  const size_t selected_count =
      pool_count < options->candidate_limit ? pool_count : options->candidate_limit;
  if (selected_count == 0) {
    free(pool);
    return MOFFT_UNSUPPORTED_SIZE;
  }

  uint32_t shuffle_state = (uint32_t)total_length ^ ((uint32_t)rank << 24) ^
                           ((uint32_t)precision_bits << 16) ^ UINT32_C(0x9e3779b9);
  for (size_t i = selected_count; i > 1; --i) {
    shuffle_state ^= shuffle_state << 13;
    shuffle_state ^= shuffle_state >> 17;
    shuffle_state ^= shuffle_state << 5;
    const size_t j = (size_t)shuffle_state % i;
    mofft_nd_candidate tmp = pool[i - 1];
    pool[i - 1] = pool[j];
    pool[j] = tmp;
  }

  const size_t bytes = total_length * complex_bytes;
  void *input = aligned_allocate(64, bytes);
  void *output = aligned_allocate(64, bytes);
  void *working = placement == MOFFT_IN_PLACE
      ? aligned_allocate(64, bytes) : NULL;
  if (!input || !output || (placement == MOFFT_IN_PLACE && !working)) {
    free(input); free(output); free(working); free(pool);
    return MOFFT_ALLOCATION_FAILURE;
  }
  uint32_t state = UINT32_C(0x7f4a7c15);
  for (size_t i = 0; i < total_length; ++i) {
    state ^= state << 13; state ^= state >> 17; state ^= state << 5;
    const double real = ((double)(state & UINT32_C(0xffff)) / 32768.0) - 1.0;
    state ^= state << 13; state ^= state >> 17; state ^= state << 5;
    const double imag = ((double)(state & UINT32_C(0xffff)) / 32768.0) - 1.0;
    if (precision_bits == 32) {
      ((mofft_complex_f32 *)input)[i].real = (float)real;
      ((mofft_complex_f32 *)input)[i].imag = (float)imag;
    } else {
      ((mofft_complex_f64 *)input)[i].real = real;
      ((mofft_complex_f64 *)input)[i].imag = imag;
    }
  }

  const uint32_t sample_count = options->timing_samples;
  const size_t iterations = total_length < 256 ? 8 : (total_length < 4096 ? 4 : 1);
  for (size_t i = 0; i < selected_count; ++i) {
    mofft_nd_candidate *cand = &pool[i];
    status = create_nd_candidate_plan(cand, direction, placement, precision_bits);
    if (status != MOFFT_SUCCESS) goto cleanup_nd_search;
    if (placement == MOFFT_IN_PLACE) memcpy(working, input, bytes);
    void *exec_in = placement == MOFFT_IN_PLACE ? working : input;
    void *exec_out = placement == MOFFT_IN_PLACE ? working : output;
    status = execute_measured_candidate(cand->plan, precision_bits, exec_in,
                                        exec_out);
    if (status != MOFFT_SUCCESS) goto cleanup_nd_search;
    if (!measured_output_is_finite(exec_out, total_length, precision_bits)) {
      status = MOFFT_INTERNAL_ERROR;
      goto cleanup_nd_search;
    }
    double samples[MOFFT_MAX_TIMING_SAMPLES];
    for (uint32_t sample = 0; sample < sample_count; ++sample) {
      double iter_times[8];
      for (size_t it = 0; it < iterations; ++it) {
        if (placement == MOFFT_IN_PLACE) memcpy(working, input, bytes);
        const double start = monotonic_seconds();
        if (start < 0.0) { status = MOFFT_INTERNAL_ERROR; goto cleanup_nd_search; }
        status = execute_measured_candidate(cand->plan, precision_bits,
                                            exec_in, exec_out);
        const double finish = monotonic_seconds();
        if (status != MOFFT_SUCCESS) goto cleanup_nd_search;
        if (finish < start) { status = MOFFT_INTERNAL_ERROR; goto cleanup_nd_search; }
        iter_times[it] = finish - start;
      }
      if (!measured_output_is_finite(exec_out, total_length, precision_bits)) {
        status = MOFFT_INTERNAL_ERROR;
        goto cleanup_nd_search;
      }
      samples[sample] = scalar_median(iter_times, iterations);
    }
    cand->median_seconds = scalar_median(samples, sample_count);
    if (!isfinite(cand->median_seconds)) {
      status = MOFFT_INTERNAL_ERROR;
      goto cleanup_nd_search;
    }
    destroy_nd_candidate_plan(cand, precision_bits);
  }

  qsort(pool, selected_count, sizeof(pool[0]), nd_candidate_time_compare);
  status = create_nd_candidate_plan(&pool[0], direction, placement,
                                    precision_bits);
  if (status != MOFFT_SUCCESS) goto cleanup_nd_search;
  *out_plan = pool[0].plan;
  pool[0].plan = NULL;
  if (precision_bits == 32) {
    fill_nd_diagnostics_f32(diagnostics, (const mofft_plan_f32 *)*out_plan,
                            0, 0, 1, selected_count, 0.0,
                            pool[0].median_seconds);
  } else {
    fill_nd_diagnostics_f64(diagnostics, (const mofft_plan_f64 *)*out_plan,
                            0, 0, 1, selected_count, 0.0,
                            pool[0].median_seconds);
  }
  status = MOFFT_SUCCESS;

cleanup_nd_search:
  for (size_t i = 0; i < selected_count; ++i)
    destroy_nd_candidate_plan(&pool[i], precision_bits);
  free(input); free(output); free(working); free(pool);
  return status;
}

#define MOFFT_DEFINE_ND_PUBLIC_API(SUFFIX, PLAN_TYPE, COMPLEX_TYPE, PRECISION) \
  mofft_status mofft_plan_create_nd_##SUFFIX(                                  \
      PLAN_TYPE **out, size_t rank, const size_t *lengths,                     \
      mofft_direction direction, mofft_placement placement) {                  \
    if (!out || (direction != MOFFT_FORWARD && direction != MOFFT_BACKWARD) || \
        (placement != MOFFT_IN_PLACE && placement != MOFFT_OUT_OF_PLACE))      \
      return MOFFT_INVALID_ARGUMENT;                                           \
    *out = NULL;                                                               \
    if (rank == 1 && lengths)                                                  \
      return mofft_plan_create_##SUFFIX(out, lengths[0], direction,            \
                                        placement);                            \
    size_t total = 0;                                                          \
    mofft_status status = validate_nd_dimensions(                              \
        rank, lengths, sizeof(COMPLEX_TYPE), &total);                          \
    if (status != MOFFT_SUCCESS) return status;                                \
    mofft_nd_axis_spec specs[MOFFT_MAX_RANK];                                  \
    memset(specs, 0, sizeof(specs));                                           \
    int inner_tiled = 0;                                                       \
    for (size_t a = 0; a < rank; ++a) {                                        \
      if (lengths[a] < 2) continue;                                            \
      size_t outer = 1, inner = 1;                                             \
      nd_axis_outer_inner(rank, lengths, a, &outer, &inner);                   \
      if (inner > 1) {                                                         \
        const size_t batch_eff = inner < MOFFT_ND_PANEL_COLS                   \
                                     ? inner : MOFFT_ND_PANEL_COLS;            \
        status = make_nd_axis_factors(lengths[a], batch_eff, PRECISION,        \
                                      &specs[a], NULL);                        \
        if (status != MOFFT_SUCCESS) return status;                            \
      } else {                                                                 \
        double cost_untiled = DBL_MAX;                                         \
        mofft_nd_axis_spec untiled_spec;                                       \
        status = make_nd_axis_factors(lengths[a], 1, PRECISION, &untiled_spec, \
                                      &cost_untiled);                          \
        if (status != MOFFT_SUCCESS) return status;                            \
        specs[a] = untiled_spec;                                               \
        if (outer > 1 && nd_broadcast_enabled()) {                             \
          const size_t t_eff = outer < MOFFT_ND_PANEL_COLS                     \
                                   ? outer : MOFFT_ND_PANEL_COLS;              \
          double batched_cost = DBL_MAX;                                       \
          mofft_nd_axis_spec tiled_spec;                                       \
          if (make_nd_axis_factors(lengths[a], t_eff, PRECISION, &tiled_spec,  \
                                   &batched_cost) == MOFFT_SUCCESS) {          \
            const size_t panel_bytes = saturating_multiply_size(               \
                saturating_multiply_size(lengths[a], t_eff),                   \
                sizeof(COMPLEX_TYPE));                                         \
            const double transpose_cost =                                      \
                2.0 * mofft_generated_memory_cost(                             \
                          saturating_multiply_size(panel_bytes, 2),            \
                          panel_bytes, panel_bytes);                           \
            const double cost_tiled =                                          \
                (batched_cost + transpose_cost) / (double)t_eff;               \
            if (cost_tiled < cost_untiled) {                                   \
              specs[a] = tiled_spec;                                           \
              inner_tiled = 1;                                                 \
            }                                                                  \
          }                                                                    \
        }                                                                      \
      }                                                                        \
    }                                                                          \
    return create_nd_plan_from_specs_##SUFFIX(                                 \
        out, rank, lengths, direction, placement, specs, inner_tiled);         \
  }                                                                            \
  mofft_status mofft_plan_create_2d_##SUFFIX(                                  \
      PLAN_TYPE **out, size_t n0, size_t n1, mofft_direction direction,        \
      mofft_placement placement) {                                             \
    const size_t dims[2] = {n0, n1};                                           \
    return mofft_plan_create_nd_##SUFFIX(out, 2, dims, direction, placement);  \
  }                                                                            \
  mofft_status mofft_plan_create_3d_##SUFFIX(                                  \
      PLAN_TYPE **out, size_t n0, size_t n1, size_t n2,                        \
      mofft_direction direction, mofft_placement placement) {                  \
    const size_t dims[3] = {n0, n1, n2};                                       \
    return mofft_plan_create_nd_##SUFFIX(out, 3, dims, direction, placement);  \
  }                                                                            \
  mofft_status mofft_plan_create_nd_with_options_##SUFFIX(                     \
      PLAN_TYPE **out, size_t rank, const size_t *lengths,                     \
      mofft_direction direction, mofft_placement placement,                    \
      const mofft_plan_options *given_options,                                 \
      mofft_plan_diagnostics *diagnostics) {                                   \
    if (!out) return MOFFT_INVALID_ARGUMENT;                                   \
    *out = NULL;                                                               \
    if (diagnostics) memset(diagnostics, 0, sizeof(*diagnostics));             \
    if (rank == 1 && lengths)                                                  \
      return mofft_plan_create_with_options_##SUFFIX(                          \
          out, lengths[0], direction, placement, given_options, diagnostics);  \
    if ((direction != MOFFT_FORWARD && direction != MOFFT_BACKWARD) ||         \
        (placement != MOFFT_IN_PLACE && placement != MOFFT_OUT_OF_PLACE))      \
      return MOFFT_INVALID_ARGUMENT;                                           \
    mofft_plan_options options;                                                \
    mofft_status status = validate_options(given_options, &options);           \
    if (status != MOFFT_SUCCESS) return status;                                \
    size_t total = 0;                                                          \
    status = validate_nd_dimensions(rank, lengths, sizeof(COMPLEX_TYPE),       \
                                    &total);                                   \
    if (status != MOFFT_SUCCESS) return status;                                \
    if (!mofft_hardware_supports(PRECISION)) return MOFFT_UNSUPPORTED_HARDWARE;\
    const double start = monotonic_seconds();                                  \
    if (start < 0.0) return MOFFT_INTERNAL_ERROR;                              \
    if (options.mode == MOFFT_PLANNER_MEASURE) {                               \
      void *measured = NULL;                                                   \
      status = search_best_nd_plan(&measured, rank, lengths, direction,        \
                                   placement, PRECISION, &options,             \
                                   diagnostics);                               \
      if (status != MOFFT_SUCCESS) return status;                              \
      *out = (PLAN_TYPE *)measured;                                            \
      if (diagnostics) {                                                       \
        diagnostics->planning_seconds = monotonic_seconds() - start;           \
        diagnostics->kernel_bank_count = mofft_kernel_bank_count();            \
      }                                                                        \
      return MOFFT_SUCCESS;                                                    \
    }                                                                          \
    int all_wisdom = 1;                                                        \
    int any_fallback = 0;                                                      \
    for (size_t a = 0; a < rank; ++a) {                                        \
      if (lengths[a] < 2) continue;                                            \
      const int ws = exact_wisdom_lookup(lengths[a], PRECISION, NULL);         \
      if (ws < 0) return MOFFT_WISDOM_NOT_FOUND;                               \
      if (ws == 0) {                                                           \
        all_wisdom = 0;                                                        \
        any_fallback = 1;                                                      \
        if (options.flags & MOFFT_PLAN_STRICT_WISDOM)                          \
          return MOFFT_WISDOM_NOT_FOUND;                                       \
      }                                                                        \
    }                                                                          \
    status = mofft_plan_create_nd_##SUFFIX(out, rank, lengths, direction,      \
                                           placement);                         \
    if (status == MOFFT_SUCCESS && diagnostics) {                              \
      fill_nd_diagnostics_##SUFFIX(diagnostics, *out, all_wisdom,              \
                                   any_fallback, 0, 0,                         \
                                   monotonic_seconds() - start, 0.0);          \
    }                                                                          \
    return status;                                                             \
  }                                                                            \
  mofft_status mofft_plan_create_2d_with_options_##SUFFIX(                     \
      PLAN_TYPE **out, size_t n0, size_t n1, mofft_direction direction,        \
      mofft_placement placement, const mofft_plan_options *options,            \
      mofft_plan_diagnostics *diagnostics) {                                   \
    const size_t dims[2] = {n0, n1};                                           \
    return mofft_plan_create_nd_with_options_##SUFFIX(                         \
        out, 2, dims, direction, placement, options, diagnostics);             \
  }                                                                            \
  mofft_status mofft_plan_create_3d_with_options_##SUFFIX(                     \
      PLAN_TYPE **out, size_t n0, size_t n1, size_t n2,                        \
      mofft_direction direction, mofft_placement placement,                    \
      const mofft_plan_options *options,                                       \
      mofft_plan_diagnostics *diagnostics) {                                   \
    const size_t dims[3] = {n0, n1, n2};                                       \
    return mofft_plan_create_nd_with_options_##SUFFIX(                         \
        out, 3, dims, direction, placement, options, diagnostics);             \
  }                                                                            \
  PLAN_TYPE *mofft_plan_dft_##SUFFIX(                                          \
      size_t rank, const size_t *lengths, const COMPLEX_TYPE *input,           \
      COMPLEX_TYPE *output, mofft_direction direction, uint32_t flags) {       \
    if (!input || !output || !lengths) return NULL;                            \
    if (rank == 1)                                                             \
      return mofft_plan_dft_1d_##SUFFIX(lengths[0], input, output, direction,  \
                                        flags);                                \
    mofft_plan_options options;                                                \
    if (!options_from_bound_flags(flags, &options)) return NULL;               \
    PLAN_TYPE *plan = NULL;                                                    \
    const mofft_placement placement =                                          \
        input == output ? MOFFT_IN_PLACE : MOFFT_OUT_OF_PLACE;                 \
    if (mofft_plan_create_nd_with_options_##SUFFIX(                            \
            &plan, rank, lengths, direction, placement, &options, NULL) !=     \
        MOFFT_SUCCESS)                                                         \
      return NULL;                                                             \
    plan->bound_input = input;                                                 \
    plan->bound_output = output;                                               \
    plan->has_bound_arrays = 1;                                                \
    return plan;                                                               \
  }                                                                            \
  PLAN_TYPE *mofft_plan_dft_2d_##SUFFIX(                                       \
      size_t n0, size_t n1, const COMPLEX_TYPE *input, COMPLEX_TYPE *output,   \
      mofft_direction direction, uint32_t flags) {                             \
    const size_t dims[2] = {n0, n1};                                           \
    return mofft_plan_dft_##SUFFIX(2, dims, input, output, direction, flags);  \
  }                                                                            \
  PLAN_TYPE *mofft_plan_dft_3d_##SUFFIX(                                       \
      size_t n0, size_t n1, size_t n2, const COMPLEX_TYPE *input,              \
      COMPLEX_TYPE *output, mofft_direction direction, uint32_t flags) {       \
    const size_t dims[3] = {n0, n1, n2};                                       \
    return mofft_plan_dft_##SUFFIX(3, dims, input, output, direction, flags);  \
  }

MOFFT_DEFINE_ND_PUBLIC_API(f32, mofft_plan_f32, mofft_complex_f32, 32)
MOFFT_DEFINE_ND_PUBLIC_API(f64, mofft_plan_f64, mofft_complex_f64, 64)
#undef MOFFT_DEFINE_ND_PUBLIC_API

#ifndef MOFFT_BINARY_ID
#error "Build MoFFT with CMake to provide a content-derived MOFFT_BINARY_ID"
#endif

#define MOFFT_RECIPE_MAX_BYTES 2048

typedef struct {
  uint32_t cpu_family;
  size_t length;
  mofft_direction direction;
  mofft_placement placement;
  unsigned int kernel_bank;
  uint64_t blocked_transpose_mask;
  int direct_input;
  mofft_stage_layout stage_layout;
  size_t radix_count;
  int radices[MOFFT_MAX_DEPTH];
} mofft_recipe_fields;

const char *mofft_build_id(void) { return MOFFT_BINARY_ID; }

static int mofft_get_cpu_family(uint32_t *family) {
  if (!family) return 0;
#ifdef __APPLE__
  uint32_t value = 0;
  size_t size = sizeof(value);
  if (sysctlbyname("hw.cpufamily", &value, &size, NULL, 0) != 0 ||
      size != sizeof(value) || value == 0)
    return 0;
  *family = value;
  return 1;
#elif defined(__linux__)
  uint32_t value = 0;
  FILE *file = fopen(
      "/sys/devices/system/cpu/cpu0/regs/identification/midr_el1", "r");
  if (file) {
    char buffer[64];
    if (fgets(buffer, sizeof(buffer), file)) {
      errno = 0;
      char *end = NULL;
      const unsigned long long raw = strtoull(buffer, &end, 0);
      if (errno == 0 && end && end != buffer)
        value = (uint32_t)(raw ^ (raw >> 32));
    }
    fclose(file);
  }
  if (value == 0)
    value = (uint32_t)(getauxval(AT_HWCAP2) & 0xffffffffUL);
  if (value == 0) return 0;
  *family = value;
  return 1;
#else
  return 0;
#endif
}

static int mofft_recipe_id_is_valid(const char *id) {
  if (!id || strlen(id) != 64) return 0;
  for (size_t i = 0; i < 64; ++i)
    if (!((id[i] >= '0' && id[i] <= '9') ||
          (id[i] >= 'a' && id[i] <= 'f')))
      return 0;
  return 1;
}

static int mofft_parse_uint_token(const char *token, int base,
                                 uint64_t *value) {
  if (!token || !*token || !value) return 0;
  for (const char *p = token; *p; ++p) {
    const int digit = (*p >= '0' && *p <= '9');
    const int lower_hex = base == 16 && *p >= 'a' && *p <= 'f';
    const int upper_hex = base == 16 && *p >= 'A' && *p <= 'F';
    if (!digit && !lower_hex && !upper_hex) return 0;
  }
  errno = 0;
  char *end = NULL;
  const unsigned long long parsed = strtoull(token, &end, base);
  if (errno == ERANGE || !end || *end != '\0') return 0;
  *value = (uint64_t)parsed;
  return 1;
}

static size_t mofft_split_recipe_tokens(char *text, char **tokens,
                                        size_t token_capacity) {
  size_t count = 0;
  char *cursor = text;
  while (*cursor) {
    if (count == token_capacity) return SIZE_MAX;
    tokens[count++] = cursor;
    while (*cursor && *cursor != ' ') ++cursor;
    if (*cursor == ' ') {
      *cursor = '\0';
      ++cursor;
      if (*cursor == ' ') return SIZE_MAX;
    }
  }
  return count;
}

static mofft_status mofft_parse_plan_recipe(const char *recipe,
                                             size_t recipe_size,
                                             int precision_bits,
                                             mofft_recipe_fields *fields) {
  if (!recipe || !fields || recipe_size < 2 ||
      recipe_size > MOFFT_RECIPE_MAX_BYTES || recipe[recipe_size - 1] != '\0' ||
      recipe[recipe_size - 2] != '\n' ||
      memchr(recipe, '\0', recipe_size - 1) != NULL)
    return MOFFT_INVALID_ARGUMENT;

  char text[MOFFT_RECIPE_MAX_BYTES];
  for (size_t i = 0; i < recipe_size - 2; ++i) {
    const unsigned char ch = (unsigned char)recipe[i];
    if (ch < 32 || ch > 126) return MOFFT_INVALID_ARGUMENT;
    text[i] = (char)ch;
  }
  text[recipe_size - 2] = '\0';
  if (recipe_size > 3 && text[recipe_size - 3] == ' ')
    return MOFFT_INVALID_ARGUMENT;

  char *tokens[12 + MOFFT_MAX_DEPTH];
  const size_t token_count = mofft_split_recipe_tokens(text, tokens,
                                                       12 + MOFFT_MAX_DEPTH);
  if (token_count == SIZE_MAX || token_count < 13 ||
      strcmp(tokens[0], "MOFFT_PLAN_V1") != 0 ||
      !mofft_recipe_id_is_valid(MOFFT_BINARY_ID) ||
      strlen(tokens[1]) != 64 || strcmp(tokens[1], MOFFT_BINARY_ID) != 0)
    return MOFFT_INCOMPATIBLE_RECIPE;
  if (strlen(tokens[2]) != 8 || strlen(tokens[8]) != 16)
    return MOFFT_INVALID_ARGUMENT;
  uint64_t cpu_family = 0, length = 0, placement = 0, bank = 0, mask = 0;
  uint64_t direct_input = 0, layout = 0, depth = 0;
  if (!mofft_parse_uint_token(tokens[2], 16, &cpu_family) ||
      cpu_family > UINT32_MAX ||
      !mofft_parse_uint_token(tokens[4], 10, &length) ||
      !mofft_parse_uint_token(tokens[6], 10, &placement) ||
      !mofft_parse_uint_token(tokens[7], 10, &bank) ||
      !mofft_parse_uint_token(tokens[8], 16, &mask) ||
      !mofft_parse_uint_token(tokens[9], 10, &direct_input) ||
      !mofft_parse_uint_token(tokens[10], 10, &layout) ||
      !mofft_parse_uint_token(tokens[11], 10, &depth))
    return MOFFT_INVALID_ARGUMENT;
  if ((precision_bits == 32 && strcmp(tokens[3], "f32") != 0) ||
      (precision_bits == 64 && strcmp(tokens[3], "f64") != 0))
    return MOFFT_INCOMPATIBLE_RECIPE;
  if ((strcmp(tokens[5], "-1") != 0 && strcmp(tokens[5], "1") != 0) ||
      (uint64_t)(size_t)length != length || length < 2 ||
      placement > MOFFT_IN_PLACE || bank >= mofft_kernel_bank_count() ||
      direct_input > 1 || layout > MOFFT_STAGE_LAYOUT_SECTION ||
      depth == 0 || depth > MOFFT_MAX_DEPTH ||
      token_count != 12 + (size_t)depth)
    return MOFFT_INVALID_ARGUMENT;
  if ((size_t)depth - 1 < 64 && (mask >> ((size_t)depth - 1)) != 0)
    return MOFFT_INVALID_ARGUMENT;

  fields->cpu_family = (uint32_t)cpu_family;
  fields->length = (size_t)length;
  fields->direction = strcmp(tokens[5], "-1") == 0
                          ? MOFFT_FORWARD : MOFFT_BACKWARD;
  fields->placement = (mofft_placement)placement;
  fields->kernel_bank = (unsigned int)bank;
  fields->blocked_transpose_mask = mask;
  fields->direct_input = (int)direct_input;
  fields->stage_layout = (mofft_stage_layout)layout;
  fields->radix_count = (size_t)depth;
  size_t remaining = fields->length;
  for (size_t i = 0; i < fields->radix_count; ++i) {
    uint64_t radix = 0;
    if (!mofft_parse_uint_token(tokens[12 + i], 10, &radix) ||
        radix > INT32_MAX || radix < 2 ||
        remaining % (size_t)radix != 0)
      return MOFFT_INVALID_ARGUMENT;
    fields->radices[i] = (int)radix;
    remaining /= (size_t)radix;
  }
  if (remaining != 1) return MOFFT_INVALID_ARGUMENT;
  uint32_t current_family = 0;
  if (!mofft_get_cpu_family(&current_family) ||
      current_family != fields->cpu_family)
    return MOFFT_INCOMPATIBLE_RECIPE;
  if (!mofft_hardware_supports(precision_bits))
    return MOFFT_UNSUPPORTED_HARDWARE;
  return MOFFT_SUCCESS;
}

typedef struct {
  uint32_t cpu_family;
  size_t rank;
  size_t dimensions[MOFFT_MAX_RANK];
  int inner_axis_tiled;
  mofft_direction direction;
  mofft_placement placement;
  mofft_nd_axis_spec axes[MOFFT_MAX_RANK];
} mofft_nd_recipe_fields;

static mofft_status mofft_parse_nd_plan_recipe(const char *recipe,
                                               size_t recipe_size,
                                               int precision_bits,
                                               mofft_nd_recipe_fields *fields) {
  if (!recipe || !fields || recipe_size < 2 ||
      recipe_size > MOFFT_RECIPE_MAX_BYTES || recipe[recipe_size - 1] != '\0' ||
      recipe[recipe_size - 2] != '\n' ||
      memchr(recipe, '\0', recipe_size - 1) != NULL)
    return MOFFT_INVALID_ARGUMENT;

  char text[MOFFT_RECIPE_MAX_BYTES];
  for (size_t i = 0; i < recipe_size - 2; ++i) {
    const unsigned char ch = (unsigned char)recipe[i];
    if (ch < 32 || ch > 126) return MOFFT_INVALID_ARGUMENT;
    text[i] = (char)ch;
  }
  text[recipe_size - 2] = '\0';
  if (recipe_size > 3 && text[recipe_size - 3] == ' ')
    return MOFFT_INVALID_ARGUMENT;

  enum { k_max_tokens = 16 + MOFFT_MAX_RANK * (6 + MOFFT_MAX_DEPTH) };
  char *tokens[k_max_tokens];
  const size_t token_count =
      mofft_split_recipe_tokens(text, tokens, k_max_tokens);
  if (token_count == SIZE_MAX || token_count < 9 ||
      strcmp(tokens[0], "MOFFT_PLAN_ND_V1") != 0 ||
      !mofft_recipe_id_is_valid(MOFFT_BINARY_ID) ||
      strlen(tokens[1]) != 64 || strcmp(tokens[1], MOFFT_BINARY_ID) != 0)
    return MOFFT_INCOMPATIBLE_RECIPE;
  if (strlen(tokens[2]) != 8) return MOFFT_INVALID_ARGUMENT;
  uint64_t cpu_family = 0, placement = 0, rank = 0;
  if (!mofft_parse_uint_token(tokens[2], 16, &cpu_family) ||
      cpu_family > UINT32_MAX ||
      !mofft_parse_uint_token(tokens[5], 10, &placement) ||
      !mofft_parse_uint_token(tokens[6], 10, &rank))
    return MOFFT_INVALID_ARGUMENT;
  if ((precision_bits == 32 && strcmp(tokens[3], "f32") != 0) ||
      (precision_bits == 64 && strcmp(tokens[3], "f64") != 0))
    return MOFFT_INCOMPATIBLE_RECIPE;
  if ((strcmp(tokens[4], "-1") != 0 && strcmp(tokens[4], "1") != 0) ||
      placement > MOFFT_IN_PLACE || rank < 2 || rank > MOFFT_MAX_RANK)
    return MOFFT_INVALID_ARGUMENT;
  if (token_count < 7 + (size_t)rank + 1) return MOFFT_INVALID_ARGUMENT;

  memset(fields, 0, sizeof(*fields));
  fields->cpu_family = (uint32_t)cpu_family;
  fields->direction =
      strcmp(tokens[4], "-1") == 0 ? MOFFT_FORWARD : MOFFT_BACKWARD;
  fields->placement = (mofft_placement)placement;
  fields->rank = (size_t)rank;
  size_t cursor = 7;
  for (size_t a = 0; a < fields->rank; ++a) {
    uint64_t dim = 0;
    if (!mofft_parse_uint_token(tokens[cursor++], 10, &dim) ||
        (uint64_t)(size_t)dim != dim || dim == 0)
      return MOFFT_INVALID_ARGUMENT;
    fields->dimensions[a] = (size_t)dim;
  }
  uint64_t tiled = 0;
  if (!mofft_parse_uint_token(tokens[cursor++], 10, &tiled) || tiled > 1)
    return MOFFT_INVALID_ARGUMENT;
  fields->inner_axis_tiled = (int)tiled;

  const size_t complex_bytes = precision_bits == 32
      ? sizeof(mofft_complex_f32) : sizeof(mofft_complex_f64);
  size_t total = 0;
  mofft_status dim_status = validate_nd_dimensions(
      fields->rank, fields->dimensions, complex_bytes, &total);
  if (dim_status != MOFFT_SUCCESS) return dim_status;

  for (size_t a = 0; a < fields->rank; ++a) {
    if (fields->dimensions[a] < 2) continue;
    if (cursor + 5 > token_count) return MOFFT_INVALID_ARGUMENT;
    uint64_t bank = 0, mask = 0, direct_input = 0, layout = 0, depth = 0;
    if (strlen(tokens[cursor + 1]) != 16 ||
        !mofft_parse_uint_token(tokens[cursor], 10, &bank) ||
        !mofft_parse_uint_token(tokens[cursor + 1], 16, &mask) ||
        !mofft_parse_uint_token(tokens[cursor + 2], 10, &direct_input) ||
        !mofft_parse_uint_token(tokens[cursor + 3], 10, &layout) ||
        !mofft_parse_uint_token(tokens[cursor + 4], 10, &depth))
      return MOFFT_INVALID_ARGUMENT;
    cursor += 5;
    if (bank >= mofft_kernel_bank_count() || direct_input > 1 ||
        layout > MOFFT_STAGE_LAYOUT_SECTION || depth == 0 ||
        depth > MOFFT_MAX_DEPTH || cursor + (size_t)depth > token_count)
      return MOFFT_INVALID_ARGUMENT;
    if ((size_t)depth - 1 < 64 && (mask >> ((size_t)depth - 1)) != 0)
      return MOFFT_INVALID_ARGUMENT;
    mofft_nd_axis_spec *spec = &fields->axes[a];
    spec->kernel_bank = (unsigned int)bank;
    spec->blocked_transpose_mask = mask;
    spec->direct_input = (int)direct_input;
    spec->stage_layout = (mofft_stage_layout)layout;
    spec->depth = (int)depth;
    size_t remaining = fields->dimensions[a];
    for (size_t i = 0; i < (size_t)depth; ++i) {
      uint64_t radix = 0;
      if (!mofft_parse_uint_token(tokens[cursor++], 10, &radix) ||
          radix > INT32_MAX || radix < 2 ||
          remaining % (size_t)radix != 0)
        return MOFFT_INVALID_ARGUMENT;
      spec->factors[i] = (int)radix;
      remaining /= (size_t)radix;
    }
    if (remaining != 1) return MOFFT_INVALID_ARGUMENT;
  }
  if (cursor != token_count) return MOFFT_INVALID_ARGUMENT;
  uint32_t current_family = 0;
  if (!mofft_get_cpu_family(&current_family) ||
      current_family != fields->cpu_family)
    return MOFFT_INCOMPATIBLE_RECIPE;
  if (!mofft_hardware_supports(precision_bits))
    return MOFFT_UNSUPPORTED_HARDWARE;
  return MOFFT_SUCCESS;
}

#define MOFFT_DEFINE_RECIPE_API(SUFFIX, PLAN_TYPE, PRECISION, COMPLEX_TYPE)    \
  static mofft_status export_plan_##SUFFIX(                                  \
      const PLAN_TYPE *plan, char *buffer, size_t capacity, size_t *required) { \
    if (!plan || !required) return MOFFT_INVALID_ARGUMENT;                   \
    uint32_t cpu_family = 0;                                                  \
    if (!mofft_get_cpu_family(&cpu_family) ||                                \
        !mofft_recipe_id_is_valid(MOFFT_BINARY_ID))                           \
      return MOFFT_UNSUPPORTED_HARDWARE;                                      \
    char recipe[MOFFT_RECIPE_MAX_BYTES];                                      \
    size_t used = 0;                                                          \
    int written = 0;                                                          \
    if (plan->rank > 1) {                                                     \
      written = snprintf(                                                     \
          recipe, sizeof(recipe),                                             \
          "MOFFT_PLAN_ND_V1 %s %08x f" #PRECISION " %d %d %zu",               \
          MOFFT_BINARY_ID, cpu_family, plan->direction, plan->placement,      \
          plan->rank);                                                        \
      if (written < 0 || (size_t)written >= sizeof(recipe))                   \
        return MOFFT_INTERNAL_ERROR;                                          \
      used = (size_t)written;                                                 \
      for (size_t a = 0; a < plan->rank; ++a) {                               \
        written = snprintf(recipe + used, sizeof(recipe) - used, " %zu",      \
                           plan->dimensions[a]);                              \
        if (written < 0 || (size_t)written >= sizeof(recipe) - used)          \
          return MOFFT_INTERNAL_ERROR;                                        \
        used += (size_t)written;                                              \
      }                                                                       \
      written = snprintf(recipe + used, sizeof(recipe) - used, " %d",         \
                         plan->inner_axis_tiled ? 1 : 0);                     \
      if (written < 0 || (size_t)written >= sizeof(recipe) - used)            \
        return MOFFT_INTERNAL_ERROR;                                          \
      used += (size_t)written;                                                \
      for (size_t a = 0; a < plan->rank; ++a) {                               \
        const PLAN_TYPE *sub = plan->axis_plans[a];                           \
        if (!sub) continue;                                                   \
        written = snprintf(                                                   \
            recipe + used, sizeof(recipe) - used, " %u %016llx %d %d %d",     \
            sub->kernel_bank,                                                 \
            (unsigned long long)sub->blocked_transpose_mask,                  \
            sub->direct_input, sub->stage_layout, sub->depth);                \
        if (written < 0 || (size_t)written >= sizeof(recipe) - used)          \
          return MOFFT_INTERNAL_ERROR;                                        \
        used += (size_t)written;                                              \
        for (int i = 0; i < sub->depth; ++i) {                                \
          written = snprintf(recipe + used, sizeof(recipe) - used, " %d",     \
                             sub->factors[i]);                                \
          if (written < 0 || (size_t)written >= sizeof(recipe) - used)        \
            return MOFFT_INTERNAL_ERROR;                                      \
          used += (size_t)written;                                            \
        }                                                                     \
      }                                                                       \
    } else {                                                                  \
      written = snprintf(                                                     \
          recipe, sizeof(recipe),                                             \
          "MOFFT_PLAN_V1 %s %08x f" #PRECISION " %zu %d %d %u %016llx %d %d %d", \
          MOFFT_BINARY_ID, cpu_family, plan->length, plan->direction,         \
          plan->placement, plan->kernel_bank,                                 \
          (unsigned long long)plan->blocked_transpose_mask,                   \
          plan->direct_input, plan->stage_layout, plan->depth);               \
      if (written < 0 || (size_t)written >= sizeof(recipe))                   \
        return MOFFT_INTERNAL_ERROR;                                          \
      used = (size_t)written;                                                 \
      for (int i = 0; i < plan->depth; ++i) {                                 \
        written = snprintf(recipe + used, sizeof(recipe) - used, " %d",       \
                           plan->factors[i]);                                 \
        if (written < 0 || (size_t)written >= sizeof(recipe) - used)          \
          return MOFFT_INTERNAL_ERROR;                                        \
        used += (size_t)written;                                              \
      }                                                                       \
    }                                                                         \
    if (used + 2 > sizeof(recipe)) return MOFFT_INTERNAL_ERROR;               \
    recipe[used++] = '\n';                                                    \
    recipe[used] = '\0';                                                      \
    *required = used + 1;                                                     \
    if (!buffer) return capacity == 0 ? MOFFT_SUCCESS : MOFFT_INVALID_ARGUMENT; \
    if (capacity < *required) return MOFFT_BUFFER_TOO_SMALL;                  \
    memcpy(buffer, recipe, *required);                                        \
    return MOFFT_SUCCESS;                                                     \
  }                                                                           \
  mofft_status mofft_plan_export_##SUFFIX(                                   \
      const PLAN_TYPE *plan, char *buffer, size_t capacity, size_t *required) { \
    return export_plan_##SUFFIX(plan, buffer, capacity, required);            \
  }                                                                           \
  mofft_status mofft_plan_import_##SUFFIX(                                    \
      PLAN_TYPE **out, const char *recipe, size_t recipe_size,                \
      mofft_plan_diagnostics *diagnostics) {                                  \
    if (!out) return MOFFT_INVALID_ARGUMENT;                                  \
    *out = NULL;                                                              \
    if (diagnostics) memset(diagnostics, 0, sizeof(*diagnostics));            \
    if (recipe && recipe_size >= 17 &&                                        \
        memcmp(recipe, "MOFFT_PLAN_ND_V1 ", 17) == 0) {                       \
      mofft_nd_recipe_fields nd_fields;                                       \
      mofft_status status = mofft_parse_nd_plan_recipe(                       \
          recipe, recipe_size, PRECISION, &nd_fields);                        \
      if (status != MOFFT_SUCCESS) return status;                             \
      status = create_nd_plan_from_specs_##SUFFIX(                            \
          out, nd_fields.rank, nd_fields.dimensions, nd_fields.direction,     \
          nd_fields.placement, nd_fields.axes, nd_fields.inner_axis_tiled);   \
      if (status != MOFFT_SUCCESS) return status;                             \
      fill_nd_diagnostics_##SUFFIX(diagnostics, *out, 1, 0, 0, 0, 0.0, 0.0);  \
      return MOFFT_SUCCESS;                                                   \
    }                                                                         \
    mofft_recipe_fields fields;                                               \
    mofft_status status = mofft_parse_plan_recipe(recipe, recipe_size,        \
                                                   PRECISION, &fields);       \
    if (status != MOFFT_SUCCESS) return status;                               \
    status = mofft_plan_create_with_radices_##SUFFIX(                         \
        out, fields.length, fields.direction, fields.placement,               \
        fields.radices, fields.radix_count);                                  \
    if (status != MOFFT_SUCCESS) return status;                               \
    status = mofft_plan_set_blocked_transpose_mask_##SUFFIX(                  \
        *out, fields.blocked_transpose_mask);                                 \
    if (status == MOFFT_SUCCESS)                                              \
      status = mofft_plan_set_direct_input_##SUFFIX(*out, fields.direct_input); \
    if (status == MOFFT_SUCCESS)                                              \
      status = mofft_plan_set_stage_layout_##SUFFIX(*out, fields.stage_layout); \
    if (status == MOFFT_SUCCESS)                                              \
      status = mofft_plan_set_kernel_bank_##SUFFIX(*out, fields.kernel_bank); \
    if (status != MOFFT_SUCCESS) {                                            \
      mofft_plan_destroy_##SUFFIX(*out);                                      \
      *out = NULL;                                                            \
      return status;                                                          \
    }                                                                         \
    if (diagnostics) {                                                        \
      diagnostics->used_wisdom = 1;                                           \
      diagnostics->length = (*out)->length;                                   \
      diagnostics->precision_bits = PRECISION;                                \
      diagnostics->direction = (mofft_direction)(*out)->direction;            \
      diagnostics->placement = (*out)->placement;                             \
      diagnostics->rank = 1;                                                  \
      diagnostics->dimensions[0] = (*out)->length;                            \
      copy_plan_diagnostics(diagnostics, (*out)->factors, (*out)->depth,      \
                            (*out)->blocked_transpose_mask,                   \
                            (*out)->direct_input, (*out)->stage_layout,       \
                            (*out)->kernel_bank);                             \
    }                                                                         \
    return MOFFT_SUCCESS;                                                     \
  }

MOFFT_DEFINE_RECIPE_API(f32, mofft_plan_f32, 32, mofft_complex_f32)
MOFFT_DEFINE_RECIPE_API(f64, mofft_plan_f64, 64, mofft_complex_f64)
#undef MOFFT_DEFINE_RECIPE_API

/*
 * Transpose the two plan-level axes while retaining the innermost batch axis:
 *
 *   source[k][j][b] -> destination[j][k][b].
 *
 * A complete j column can be much larger than cache.  The straightforward
 * loop then revisits every source cache line once per j.  Finishing an 8x8
 * tile before advancing k keeps those lines resident, which matters much more
 * than instruction count once a plan has three or more stages.  Keep this in
 * this helper always-inline: an out-of-line streaming call makes AppleClang
 * materialize an additional lazy ZA-save frame at every stage boundary.
 */
#define MOFFT_TRANSPOSE_TILE 8

__attribute__((target("sme"), always_inline))
static void transpose_stage_f32(const mofft_complex_f32 *source,
                                mofft_complex_f32 *destination,
                                size_t rows, int columns, size_t batch)
    __arm_streaming __arm_inout("za") {
  const size_t source_row = (size_t)columns * batch;
  const size_t destination_row = rows * batch;
  /* The planner measures this strategy independently from the radix chain. */
  for (size_t k0 = 0; k0 < rows; k0 += MOFFT_TRANSPOSE_TILE) {
    const size_t kend = k0 + MOFFT_TRANSPOSE_TILE < rows
                            ? k0 + MOFFT_TRANSPOSE_TILE : rows;
    for (int j0 = 0; j0 < columns; j0 += MOFFT_TRANSPOSE_TILE) {
      const int jend = j0 + MOFFT_TRANSPOSE_TILE < columns
                           ? j0 + MOFFT_TRANSPOSE_TILE : columns;
      for (int j = j0; j < jend; ++j)
        for (size_t k = k0; k < kend; ++k)
          for (size_t b = 0; b < batch; ++b)
            destination[(size_t)j * destination_row + k * batch + b] =
                source[k * source_row + (size_t)j * batch + b];
    }
  }
}

__attribute__((target("sme"), always_inline))
static void transpose_stage_f64(const mofft_complex_f64 *source,
                                mofft_complex_f64 *destination,
                                size_t rows, int columns, size_t batch)
    __arm_streaming __arm_inout("za") {
  const size_t source_row = (size_t)columns * batch;
  const size_t destination_row = rows * batch;
  /* The planner measures this strategy independently from the radix chain. */
  for (size_t k0 = 0; k0 < rows; k0 += MOFFT_TRANSPOSE_TILE) {
    const size_t kend = k0 + MOFFT_TRANSPOSE_TILE < rows
                            ? k0 + MOFFT_TRANSPOSE_TILE : rows;
    for (int j0 = 0; j0 < columns; j0 += MOFFT_TRANSPOSE_TILE) {
      const int jend = j0 + MOFFT_TRANSPOSE_TILE < columns
                           ? j0 + MOFFT_TRANSPOSE_TILE : columns;
      for (int j = j0; j < jend; ++j)
        for (size_t k = k0; k < kend; ++k)
          for (size_t b = 0; b < batch; ++b)
            destination[(size_t)j * destination_row + k * batch + b] =
                source[k * source_row + (size_t)j * batch + b];
    }
  }
}

#ifdef MOFFT_HAVE_KERNEL_PORTFOLIO
#define MOFFT_DISPATCH_FIRST_FP32(plan, ...) \
  mofft_portfolio_dispatch_first_fp32((plan)->kernel_bank, __VA_ARGS__)
#define MOFFT_DISPATCH_FIRST_TRANSPOSED_FP32(plan, ...) \
  mofft_portfolio_dispatch_first_transposed_fp32((plan)->kernel_bank, __VA_ARGS__)
#define MOFFT_DISPATCH_OTHER_FP32(plan, ...) \
  mofft_portfolio_dispatch_other_fp32((plan)->kernel_bank, __VA_ARGS__)
#define MOFFT_DISPATCH_FIRST_FP64(plan, ...) \
  mofft_portfolio_dispatch_first_fp64((plan)->kernel_bank, __VA_ARGS__)
#define MOFFT_DISPATCH_FIRST_TRANSPOSED_FP64(plan, ...) \
  mofft_portfolio_dispatch_first_transposed_fp64((plan)->kernel_bank, __VA_ARGS__)
#define MOFFT_DISPATCH_OTHER_FP64(plan, ...) \
  mofft_portfolio_dispatch_other_fp64((plan)->kernel_bank, __VA_ARGS__)
#else
#define MOFFT_DISPATCH_FIRST_FP32(plan, ...) \
  mofft_dispatch_first_fp32(__VA_ARGS__)
#define MOFFT_DISPATCH_FIRST_TRANSPOSED_FP32(plan, ...) \
  mofft_dispatch_first_transposed_fp32(__VA_ARGS__)
#define MOFFT_DISPATCH_OTHER_FP32(plan, ...) \
  mofft_dispatch_other_fp32(__VA_ARGS__)
#define MOFFT_DISPATCH_FIRST_FP64(plan, ...) \
  mofft_dispatch_first_fp64(__VA_ARGS__)
#define MOFFT_DISPATCH_FIRST_TRANSPOSED_FP64(plan, ...) \
  mofft_dispatch_first_transposed_fp64(__VA_ARGS__)
#define MOFFT_DISPATCH_OTHER_FP64(plan, ...) \
  mofft_dispatch_other_fp64(__VA_ARGS__)
#endif

__attribute__((target("sme"), always_inline))
static inline void execute_1d_streaming_body_f32(
    const mofft_plan_f32 *plan, const mofft_complex_f32 *input,
    mofft_complex_f32 *output) __arm_streaming __arm_inout("za") {
  const int deepest = plan->depth - 1;
  const int first_radix = plan->factors[deepest];
  const size_t first_batch = plan->length / (size_t)first_radix;
  if (deepest == 0) {
    MOFFT_DISPATCH_FIRST_FP32(plan, first_radix, plan->direction, input,
                              first_batch, output, first_batch);
    return;
  }
  mofft_complex_f32 *current = plan->scratch;
  mofft_complex_f32 *spare = plan->scratch + plan->length;
  if (plan->stage_layout == MOFFT_STAGE_LAYOUT_SECTION) {
    MOFFT_DISPATCH_FIRST_TRANSPOSED_FP32(
        plan, first_radix, plan->direction, input, first_batch, current,
        first_batch);
    for (int level = deepest - 1; level >= 0; --level) {
      const size_t n = plan->level_lengths[level];
      const int radix = plan->factors[level];
      const size_t butterfly_batch = n / (size_t)radix;
      const size_t section_count = plan->length / n;
      mofft_complex_f32 *stage_output = level == 0 ? output : spare;
      const mofft_complex_f32 *tw = plan->twiddles + plan->offsets[level];
      const size_t input_stride = butterfly_batch * section_count;
      for (size_t section = 0; section < section_count; ++section)
        MOFFT_DISPATCH_OTHER_FP32(
            plan,
            radix, plan->direction, current + section * butterfly_batch,
            input_stride, 0, tw, butterfly_batch, 1,
            stage_output + section * (size_t)radix * butterfly_batch,
            butterfly_batch);
      if (level != 0) {
        mofft_complex_f32 *temporary = current;
        current = spare;
        spare = temporary;
      }
    }
    return;
  }
  const int fuse_first_transpose =
#ifdef MOFFT_FUSE_FIRST_TRANSPOSE
      plan->depth == 2;
#else
      0;
#endif
  if (fuse_first_transpose) {
    MOFFT_DISPATCH_FIRST_TRANSPOSED_FP32(
        plan, first_radix, plan->direction, input, first_batch, spare,
        first_batch);
  } else {
    MOFFT_DISPATCH_FIRST_FP32(plan, first_radix, plan->direction, input,
                              first_batch, current, first_batch);
  }
  for (int level = deepest - 1; level >= 0; --level) {
    const size_t n = plan->level_lengths[level];
    const int radix = plan->factors[level];
    const size_t m = n / (size_t)radix;
    const size_t parent_batch = plan->length / n;
    const size_t stage_batch = parent_batch * m;
    const int direct_input =
#ifdef MOFFT_BROADCAST_REPEATED_TWIDDLES
        plan->direct_input && !fuse_first_transpose && parent_batch >= 8;
#else
        0;
#endif
    const mofft_complex_f32 *stage_input;
    size_t input_stride;
    size_t input_repeat;
    if (fuse_first_transpose && level == deepest - 1) {
      stage_input = spare;
      input_stride = stage_batch;
      input_repeat = 0;
    } else if (direct_input) {
      stage_input = current;
      input_stride = parent_batch;
      input_repeat = parent_batch;
    } else {
      if ((plan->blocked_transpose_mask >> level) & UINT64_C(1)) {
        transpose_stage_f32(current, spare, m, radix, parent_batch);
      } else {
        const size_t child_batch = parent_batch * (size_t)radix;
        for (int j = 0; j < radix; ++j)
          for (size_t k = 0; k < m; ++k)
            for (size_t b = 0; b < parent_batch; ++b)
              spare[(size_t)j * stage_batch + k * parent_batch + b] =
                  current[k * child_batch + (size_t)j * parent_batch + b];
      }
      stage_input = spare;
      input_stride = stage_batch;
      input_repeat = 0;
    }
    mofft_complex_f32 *stage_output = level == 0 ? output
        : (direct_input ? spare : current);
    const mofft_complex_f32 *tw = plan->twiddles + plan->offsets[level];
    const int compact_twiddles =
#ifdef MOFFT_BROADCAST_REPEATED_TWIDDLES
        parent_batch > 1;
#else
        0;
#endif
    const size_t twiddle_repeat = compact_twiddles ? parent_batch : 1;
    const size_t twiddle_stride = compact_twiddles ? m : stage_batch;
    MOFFT_DISPATCH_OTHER_FP32(plan, radix, plan->direction, stage_input,
                              input_stride, input_repeat, tw, twiddle_stride,
                              twiddle_repeat, stage_output, stage_batch);
    if (level != 0 && direct_input) {
      mofft_complex_f32 *temporary = current;
      current = spare;
      spare = temporary;
    }
  }
}

__attribute__((target("sme"), always_inline))
static inline void execute_1d_streaming_body_f64(
    const mofft_plan_f64 *plan, const mofft_complex_f64 *input,
    mofft_complex_f64 *output) __arm_streaming __arm_inout("za") {
  const int deepest = plan->depth - 1;
  const int first_radix = plan->factors[deepest];
  const size_t first_batch = plan->length / (size_t)first_radix;
  if (deepest == 0) {
    MOFFT_DISPATCH_FIRST_FP64(plan, first_radix, plan->direction, input,
                              first_batch, output, first_batch);
    return;
  }
  mofft_complex_f64 *current = plan->scratch;
  mofft_complex_f64 *spare = plan->scratch + plan->length;
  if (plan->stage_layout == MOFFT_STAGE_LAYOUT_SECTION) {
    MOFFT_DISPATCH_FIRST_TRANSPOSED_FP64(
        plan, first_radix, plan->direction, input, first_batch, current,
        first_batch);
    for (int level = deepest - 1; level >= 0; --level) {
      const size_t n = plan->level_lengths[level];
      const int radix = plan->factors[level];
      const size_t butterfly_batch = n / (size_t)radix;
      const size_t section_count = plan->length / n;
      mofft_complex_f64 *stage_output = level == 0 ? output : spare;
      const mofft_complex_f64 *tw = plan->twiddles + plan->offsets[level];
      const size_t input_stride = butterfly_batch * section_count;
      for (size_t section = 0; section < section_count; ++section)
        MOFFT_DISPATCH_OTHER_FP64(
            plan,
            radix, plan->direction, current + section * butterfly_batch,
            input_stride, 0, tw, butterfly_batch, 1,
            stage_output + section * (size_t)radix * butterfly_batch,
            butterfly_batch);
      if (level != 0) {
        mofft_complex_f64 *temporary = current;
        current = spare;
        spare = temporary;
      }
    }
    return;
  }
  const int fuse_first_transpose =
#ifdef MOFFT_FUSE_FIRST_TRANSPOSE
      plan->depth == 2;
#else
      0;
#endif
  if (fuse_first_transpose) {
    MOFFT_DISPATCH_FIRST_TRANSPOSED_FP64(
        plan, first_radix, plan->direction, input, first_batch, spare,
        first_batch);
  } else {
    MOFFT_DISPATCH_FIRST_FP64(plan, first_radix, plan->direction, input,
                              first_batch, current, first_batch);
  }
  for (int level = deepest - 1; level >= 0; --level) {
    const size_t n = plan->level_lengths[level];
    const int radix = plan->factors[level];
    const size_t m = n / (size_t)radix;
    const size_t parent_batch = plan->length / n;
    const size_t stage_batch = parent_batch * m;
    const int direct_input =
#ifdef MOFFT_BROADCAST_REPEATED_TWIDDLES
        plan->direct_input && !fuse_first_transpose && parent_batch >= 4;
#else
        0;
#endif
    const mofft_complex_f64 *stage_input;
    size_t input_stride;
    size_t input_repeat;
    if (fuse_first_transpose && level == deepest - 1) {
      stage_input = spare;
      input_stride = stage_batch;
      input_repeat = 0;
    } else if (direct_input) {
      stage_input = current;
      input_stride = parent_batch;
      input_repeat = parent_batch;
    } else {
      if ((plan->blocked_transpose_mask >> level) & UINT64_C(1)) {
        transpose_stage_f64(current, spare, m, radix, parent_batch);
      } else {
        const size_t child_batch = parent_batch * (size_t)radix;
        for (int j = 0; j < radix; ++j)
          for (size_t k = 0; k < m; ++k)
            for (size_t b = 0; b < parent_batch; ++b)
              spare[(size_t)j * stage_batch + k * parent_batch + b] =
                  current[k * child_batch + (size_t)j * parent_batch + b];
      }
      stage_input = spare;
      input_stride = stage_batch;
      input_repeat = 0;
    }
    mofft_complex_f64 *stage_output = level == 0 ? output
        : (direct_input ? spare : current);
    const mofft_complex_f64 *tw = plan->twiddles + plan->offsets[level];
    const int compact_twiddles =
#ifdef MOFFT_BROADCAST_REPEATED_TWIDDLES
        parent_batch > 1;
#else
        0;
#endif
    const size_t twiddle_repeat = compact_twiddles ? parent_batch : 1;
    const size_t twiddle_stride = compact_twiddles ? m : stage_batch;
    MOFFT_DISPATCH_OTHER_FP64(plan, radix, plan->direction, stage_input,
                              input_stride, input_repeat, tw, twiddle_stride,
                              twiddle_repeat, stage_output, stage_batch);
    if (level != 0 && direct_input) {
      mofft_complex_f64 *temporary = current;
      current = spare;
      spare = temporary;
    }
  }
}

__attribute__((target("sme"), always_inline))
static inline void copy_complex_streaming_f32(
    const mofft_complex_f32 *source, mofft_complex_f32 *destination,
    size_t count) __arm_streaming __arm_inout("za") {
  const float *src_f = (const float *)source;
  float *dst_f = (float *)destination;
  const size_t total_f = count * 2;
  const size_t vl = svcntw();
  for (size_t i = 0; i < total_f; i += vl) {
    const svbool_t pg = svwhilelt_b32((uint64_t)i, (uint64_t)total_f);
    svst1_f32(pg, dst_f + i, svld1_f32(pg, src_f + i));
  }
}

__attribute__((target("sme"), always_inline))
static inline void copy_complex_streaming_f64(
    const mofft_complex_f64 *source, mofft_complex_f64 *destination,
    size_t count) __arm_streaming __arm_inout("za") {
  const double *src_d = (const double *)source;
  double *dst_d = (double *)destination;
  const size_t total_d = count * 2;
  const size_t vl = svcntd();
  for (size_t i = 0; i < total_d; i += vl) {
    const svbool_t pg = svwhilelt_b64((uint64_t)i, (uint64_t)total_d);
    svst1_f64(pg, dst_d + i, svld1_f64(pg, src_d + i));
  }
}

__attribute__((target("sme"), always_inline))
static inline void pack_panel_streaming_f32(
    const mofft_complex_f32 *source, size_t source_stride,
    mofft_complex_f32 *panel, size_t rows, size_t cols)
    __arm_streaming __arm_inout("za") {
  if (source_stride == cols) {
    copy_complex_streaming_f32(source, panel, rows * cols);
    return;
  }
  for (size_t r = 0; r < rows; ++r)
    copy_complex_streaming_f32(source + r * source_stride, panel + r * cols,
                               cols);
}

__attribute__((target("sme"), always_inline))
static inline void pack_panel_streaming_f64(
    const mofft_complex_f64 *source, size_t source_stride,
    mofft_complex_f64 *panel, size_t rows, size_t cols)
    __arm_streaming __arm_inout("za") {
  if (source_stride == cols) {
    copy_complex_streaming_f64(source, panel, rows * cols);
    return;
  }
  for (size_t r = 0; r < rows; ++r)
    copy_complex_streaming_f64(source + r * source_stride, panel + r * cols,
                               cols);
}

__attribute__((target("sme"), always_inline))
static inline void unpack_panel_streaming_f32(
    const mofft_complex_f32 *panel, mofft_complex_f32 *destination,
    size_t destination_stride, size_t rows, size_t cols)
    __arm_streaming __arm_inout("za") {
  if (destination_stride == cols) {
    copy_complex_streaming_f32(panel, destination, rows * cols);
    return;
  }
  for (size_t r = 0; r < rows; ++r)
    copy_complex_streaming_f32(panel + r * cols,
                               destination + r * destination_stride, cols);
}

__attribute__((target("sme"), always_inline))
static inline void unpack_panel_streaming_f64(
    const mofft_complex_f64 *panel, mofft_complex_f64 *destination,
    size_t destination_stride, size_t rows, size_t cols)
    __arm_streaming __arm_inout("za") {
  if (destination_stride == cols) {
    copy_complex_streaming_f64(panel, destination, rows * cols);
    return;
  }
  for (size_t r = 0; r < rows; ++r)
    copy_complex_streaming_f64(panel + r * cols,
                               destination + r * destination_stride, cols);
}

__attribute__((target("sme"), always_inline))
static inline void transpose_2d_streaming_f32(
    const mofft_complex_f32 *source, size_t src_stride,
    mofft_complex_f32 *destination, size_t dst_stride, size_t rows,
    size_t cols) __arm_streaming __arm_inout("za") {
  const size_t vl = svcntw();
  const svfloat32_t zero = svdup_n_f32(0.0f);
  const float *src_f = (const float *)source;
  float *dst_f = (float *)destination;
  for (size_t r0 = 0; r0 < rows; r0 += vl) {
    const size_t rcnt = rows - r0 < vl ? rows - r0 : vl;
    const svbool_t pg_r = svwhilelt_b32((uint64_t)0, (uint64_t)rcnt);
    for (size_t c0 = 0; c0 < cols; c0 += vl) {
      const size_t ccnt = cols - c0 < vl ? cols - c0 : vl;
      const svbool_t pg_c = svwhilelt_b32((uint64_t)0, (uint64_t)ccnt);
      for (size_t r = 0; r < rcnt; ++r) {
        svfloat32x2_t p =
            svld2_f32(pg_c, src_f + 2 * ((r0 + r) * src_stride + c0));
        svwrite_hor_za32_f32_m(0, (uint32_t)r, pg_c, svget2_f32(p, 0));
        svwrite_hor_za32_f32_m(1, (uint32_t)r, pg_c, svget2_f32(p, 1));
      }
      for (size_t c = 0; c < ccnt; ++c) {
        svfloat32_t re = svread_ver_za32_f32_m(zero, pg_r, 0, (uint32_t)c);
        svfloat32_t im = svread_ver_za32_f32_m(zero, pg_r, 1, (uint32_t)c);
        svst2_f32(pg_r, dst_f + 2 * ((c0 + c) * dst_stride + r0),
                  svcreate2_f32(re, im));
      }
    }
  }
}

__attribute__((target("sme"), always_inline))
static inline void transpose_2d_streaming_f64(
    const mofft_complex_f64 *source, size_t src_stride,
    mofft_complex_f64 *destination, size_t dst_stride, size_t rows,
    size_t cols) __arm_streaming __arm_inout("za") {
  const size_t vl = svcntd();
  const svfloat64_t zero = svdup_n_f64(0.0);
  const double *src_d = (const double *)source;
  double *dst_d = (double *)destination;
  for (size_t r0 = 0; r0 < rows; r0 += vl) {
    const size_t rcnt = rows - r0 < vl ? rows - r0 : vl;
    const svbool_t pg_r = svwhilelt_b64((uint64_t)0, (uint64_t)rcnt);
    for (size_t c0 = 0; c0 < cols; c0 += vl) {
      const size_t ccnt = cols - c0 < vl ? cols - c0 : vl;
      const svbool_t pg_c = svwhilelt_b64((uint64_t)0, (uint64_t)ccnt);
      for (size_t r = 0; r < rcnt; ++r) {
        svfloat64x2_t p =
            svld2_f64(pg_c, src_d + 2 * ((r0 + r) * src_stride + c0));
        svwrite_hor_za64_f64_m(0, (uint32_t)r, pg_c, svget2_f64(p, 0));
        svwrite_hor_za64_f64_m(1, (uint32_t)r, pg_c, svget2_f64(p, 1));
      }
      for (size_t c = 0; c < ccnt; ++c) {
        svfloat64_t re = svread_ver_za64_f64_m(zero, pg_r, 0, (uint32_t)c);
        svfloat64_t im = svread_ver_za64_f64_m(zero, pg_r, 1, (uint32_t)c);
        svst2_f64(pg_r, dst_d + 2 * ((c0 + c) * dst_stride + r0),
                  svcreate2_f64(re, im));
      }
    }
  }
}

#define MOFFT_DEFINE_ND_STREAMING(SUFFIX, PLAN_TYPE, COMPLEX_TYPE,             \
                                  DISPATCH_FIRST, DISPATCH_OTHER,              \
                                  TRANSPOSE_STAGE, EXEC_1D, DIRECT_MIN)        \
  __attribute__((target("sme"), always_inline))                                \
  static inline const COMPLEX_TYPE *execute_batched_contiguous_##SUFFIX(       \
      const PLAN_TYPE *sub, const COMPLEX_TYPE *in_ptr, size_t in_row_stride,  \
      size_t batch_b, COMPLEX_TYPE *buf0, COMPLEX_TYPE *buf1,                  \
      COMPLEX_TYPE *direct_out) __arm_streaming __arm_inout("za") {            \
    const int deepest = sub->depth - 1;                                        \
    const int first_radix = sub->factors[deepest];                             \
    if (deepest == 0) {                                                        \
      COMPLEX_TYPE *target = direct_out ? direct_out : buf1;                   \
      DISPATCH_FIRST(sub, first_radix, sub->direction, in_ptr, in_row_stride,  \
                     target, batch_b);                                         \
      return target;                                                           \
    }                                                                          \
    const size_t first_batch = (sub->length / (size_t)first_radix) * batch_b;  \
    DISPATCH_FIRST(sub, first_radix, sub->direction, in_ptr, first_batch,      \
                   buf1, first_batch);                                         \
    COMPLEX_TYPE *current = buf1;                                              \
    COMPLEX_TYPE *spare = buf0;                                                \
    for (int level = deepest - 1; level >= 0; --level) {                       \
      const size_t n = sub->level_lengths[level];                              \
      const int radix = sub->factors[level];                                   \
      const size_t m = n / (size_t)radix;                                      \
      const size_t eff_parent_batch = (sub->length / n) * batch_b;             \
      const size_t stage_batch = m * eff_parent_batch;                         \
      const int use_direct =                                                   \
          sub->direct_input && eff_parent_batch >= (DIRECT_MIN);               \
      const COMPLEX_TYPE *stage_input;                                         \
      size_t input_stride;                                                     \
      size_t input_repeat;                                                     \
      if (use_direct) {                                                        \
        stage_input = current;                                                 \
        input_stride = eff_parent_batch;                                       \
        input_repeat = eff_parent_batch;                                       \
      } else {                                                                 \
        if ((sub->blocked_transpose_mask >> level) & UINT64_C(1)) {            \
          TRANSPOSE_STAGE(current, spare, m, radix, eff_parent_batch);         \
        } else {                                                               \
          const size_t child_batch = eff_parent_batch * (size_t)radix;         \
          for (int j = 0; j < radix; ++j)                                      \
            for (size_t k = 0; k < m; ++k)                                     \
              for (size_t b = 0; b < eff_parent_batch; ++b)                    \
                spare[(size_t)j * stage_batch + k * eff_parent_batch + b] =    \
                    current[k * child_batch + (size_t)j * eff_parent_batch +   \
                            b];                                                \
        }                                                                      \
        stage_input = spare;                                                   \
        input_stride = stage_batch;                                            \
        input_repeat = 0;                                                      \
      }                                                                        \
      COMPLEX_TYPE *work_target = use_direct ? spare : current;                \
      COMPLEX_TYPE *stage_output =                                             \
          (level == 0 && direct_out != NULL) ? direct_out : work_target;       \
      const COMPLEX_TYPE *tw = sub->twiddles + sub->offsets[level];            \
      const size_t twiddle_repeat =                                            \
          eff_parent_batch > 1 ? eff_parent_batch : 1;                         \
      const size_t twiddle_stride =                                            \
          eff_parent_batch > 1 ? m : stage_batch;                              \
      DISPATCH_OTHER(sub, radix, sub->direction, stage_input, input_stride,    \
                     input_repeat, tw, twiddle_stride, twiddle_repeat,         \
                     stage_output, stage_batch);                               \
      if (level == 0) return stage_output;                                     \
      if (use_direct) {                                                        \
        COMPLEX_TYPE *tmp = current;                                           \
        current = spare;                                                       \
        spare = tmp;                                                           \
      }                                                                        \
    }                                                                          \
    return current;                                                            \
  }                                                                            \
  __attribute__((target("sme"), always_inline))                                \
  static inline void execute_nd_streaming_body_##SUFFIX(                       \
      const PLAN_TYPE *plan, const COMPLEX_TYPE *input, COMPLEX_TYPE *output)  \
      __arm_streaming __arm_inout("za") {                                      \
    int first_active = 1;                                                      \
    for (size_t a = 0; a < plan->rank; ++a) {                                  \
      const PLAN_TYPE *sub = plan->axis_plans[a];                              \
      if (!sub) continue;                                                      \
      const size_t n = sub->length;                                            \
      size_t outer_count = 1, inner_count = 1;                                 \
      for (size_t i = 0; i < a; ++i) outer_count *= plan->dimensions[i];       \
      for (size_t i = a + 1; i < plan->rank; ++i)                              \
        inner_count *= plan->dimensions[i];                                    \
      const COMPLEX_TYPE *axis_src = first_active ? input : output;            \
      COMPLEX_TYPE *axis_dst = output;                                         \
      first_active = 0;                                                        \
      COMPLEX_TYPE *buf0 = plan->scratch;                                      \
      if (inner_count == 1) {                                                  \
        if (plan->inner_axis_tiled && outer_count > 1) {                       \
          const size_t t_max = outer_count < MOFFT_ND_PANEL_COLS               \
                                   ? outer_count : MOFFT_ND_PANEL_COLS;        \
          COMPLEX_TYPE *buf1 = buf0 + n * t_max;                               \
          for (size_t o0 = 0; o0 < outer_count; o0 += MOFFT_ND_PANEL_COLS) {   \
            const size_t t_chunk = outer_count - o0 < MOFFT_ND_PANEL_COLS      \
                                       ? outer_count - o0                      \
                                       : MOFFT_ND_PANEL_COLS;                  \
            transpose_2d_streaming_##SUFFIX(axis_src + o0 * n, n, buf0,        \
                                            t_chunk, t_chunk, n);              \
            const COMPLEX_TYPE *res = execute_batched_contiguous_##SUFFIX(     \
                sub, buf0, t_chunk, t_chunk, buf0, buf1, NULL);                \
            transpose_2d_streaming_##SUFFIX(res, t_chunk, axis_dst + o0 * n,   \
                                            n, n, t_chunk);                    \
          }                                                                    \
        } else {                                                               \
          for (size_t o = 0; o < outer_count; ++o) {                           \
            const COMPLEX_TYPE *row_src = axis_src + o * n;                    \
            COMPLEX_TYPE *row_dst = axis_dst + o * n;                          \
            if (sub->depth == 1 && row_src == row_dst) {                       \
              copy_complex_streaming_##SUFFIX(row_src, buf0, n);               \
              EXEC_1D(sub, buf0, row_dst);                                     \
            } else {                                                           \
              EXEC_1D(sub, row_src, row_dst);                                  \
            }                                                                  \
          }                                                                    \
        }                                                                      \
        continue;                                                              \
      }                                                                        \
      for (size_t o = 0; o < outer_count; ++o) {                               \
        const COMPLEX_TYPE *slab_src = axis_src + o * n * inner_count;         \
        COMPLEX_TYPE *slab_dst = axis_dst + o * n * inner_count;               \
        if (sub->depth == 1) {                                                 \
          if (slab_src != slab_dst) {                                          \
            DISPATCH_FIRST(sub, sub->factors[0], sub->direction, slab_src,     \
                           inner_count, slab_dst, inner_count);                \
          } else {                                                             \
            for (size_t b0 = 0; b0 < inner_count; b0 += MOFFT_ND_PANEL_COLS) { \
              const size_t b_chunk = inner_count - b0 < MOFFT_ND_PANEL_COLS    \
                                         ? inner_count - b0                    \
                                         : MOFFT_ND_PANEL_COLS;                \
              DISPATCH_FIRST(sub, sub->factors[0], sub->direction,             \
                             slab_src + b0, inner_count, buf0, b_chunk);       \
              unpack_panel_streaming_##SUFFIX(buf0, slab_dst + b0,             \
                                              inner_count, n, b_chunk);        \
            }                                                                  \
          }                                                                    \
        } else {                                                               \
          if (n * inner_count <= MOFFT_ND_DIRECT_LIMIT) {                      \
            COMPLEX_TYPE *buf1 = buf0 + n * inner_count;                       \
            (void)execute_batched_contiguous_##SUFFIX(                         \
                sub, slab_src, inner_count, inner_count, buf0, buf1,           \
                slab_dst);                                                     \
          } else {                                                             \
            COMPLEX_TYPE *buf1 = buf0 + n * MOFFT_ND_PANEL_COLS;               \
            for (size_t b0 = 0; b0 < inner_count; b0 += MOFFT_ND_PANEL_COLS) { \
              const size_t b_chunk = inner_count - b0 < MOFFT_ND_PANEL_COLS    \
                                         ? inner_count - b0                    \
                                         : MOFFT_ND_PANEL_COLS;                \
              pack_panel_streaming_##SUFFIX(slab_src + b0, inner_count, buf0,  \
                                            n, b_chunk);                       \
              const COMPLEX_TYPE *res = execute_batched_contiguous_##SUFFIX(   \
                  sub, buf0, b_chunk, b_chunk, buf0, buf1, NULL);              \
              unpack_panel_streaming_##SUFFIX(res, slab_dst + b0, inner_count, \
                                              n, b_chunk);                     \
            }                                                                  \
          }                                                                    \
        }                                                                      \
      }                                                                        \
    }                                                                          \
  }

#ifdef MOFFT_BROADCAST_REPEATED_TWIDDLES
MOFFT_DEFINE_ND_STREAMING(f32, mofft_plan_f32, mofft_complex_f32,
                          MOFFT_DISPATCH_FIRST_FP32, MOFFT_DISPATCH_OTHER_FP32,
                          transpose_stage_f32, execute_1d_streaming_body_f32, 8)
MOFFT_DEFINE_ND_STREAMING(f64, mofft_plan_f64, mofft_complex_f64,
                          MOFFT_DISPATCH_FIRST_FP64, MOFFT_DISPATCH_OTHER_FP64,
                          transpose_stage_f64, execute_1d_streaming_body_f64, 4)
#else
#define MOFFT_DEFINE_ND_STREAMING_FALLBACK(SUFFIX, PLAN_TYPE, COMPLEX_TYPE,    \
                                           EXEC_1D)                            \
  __attribute__((target("sme"), always_inline))                                \
  static inline void execute_nd_streaming_body_##SUFFIX(                       \
      const PLAN_TYPE *plan, const COMPLEX_TYPE *input, COMPLEX_TYPE *output)  \
      __arm_streaming __arm_inout("za") {                                      \
    int first_active = 1;                                                      \
    for (size_t a = 0; a < plan->rank; ++a) {                                  \
      const PLAN_TYPE *sub = plan->axis_plans[a];                              \
      if (!sub) continue;                                                      \
      const size_t n = sub->length;                                            \
      size_t outer_count = 1, inner_count = 1;                                 \
      for (size_t i = 0; i < a; ++i) outer_count *= plan->dimensions[i];       \
      for (size_t i = a + 1; i < plan->rank; ++i)                              \
        inner_count *= plan->dimensions[i];                                    \
      const COMPLEX_TYPE *axis_src = first_active ? input : output;            \
      COMPLEX_TYPE *axis_dst = output;                                         \
      first_active = 0;                                                        \
      if (inner_count == 1) {                                                  \
        for (size_t o = 0; o < outer_count; ++o) {                             \
          const COMPLEX_TYPE *row_src = axis_src + o * n;                      \
          COMPLEX_TYPE *row_dst = axis_dst + o * n;                            \
          if (sub->depth == 1 && row_src == row_dst) {                         \
            copy_complex_streaming_##SUFFIX(row_src, plan->scratch, n);        \
            EXEC_1D(sub, plan->scratch, row_dst);                              \
          } else {                                                             \
            EXEC_1D(sub, row_src, row_dst);                                    \
          }                                                                    \
        }                                                                      \
        continue;                                                              \
      }                                                                        \
      COMPLEX_TYPE *panel = plan->scratch + 2 * n;                             \
      for (size_t o = 0; o < outer_count; ++o) {                               \
        const COMPLEX_TYPE *slab_src = axis_src + o * n * inner_count;         \
        COMPLEX_TYPE *slab_dst = axis_dst + o * n * inner_count;               \
        for (size_t b0 = 0; b0 < inner_count; b0 += MOFFT_ND_PANEL_COLS) {     \
          const size_t b_chunk = inner_count - b0 < MOFFT_ND_PANEL_COLS        \
                                     ? inner_count - b0 : MOFFT_ND_PANEL_COLS; \
          transpose_2d_streaming_##SUFFIX(slab_src + b0, inner_count, panel,   \
                                          n, n, b_chunk);                      \
          for (size_t c = 0; c < b_chunk; ++c) {                               \
            COMPLEX_TYPE *row = panel + c * n;                                 \
            if (sub->depth == 1) {                                             \
              copy_complex_streaming_##SUFFIX(row, plan->scratch, n);          \
              EXEC_1D(sub, plan->scratch, row);                                \
            } else {                                                           \
              EXEC_1D(sub, row, row);                                          \
            }                                                                  \
          }                                                                    \
          transpose_2d_streaming_##SUFFIX(panel, n, slab_dst + b0,             \
                                          inner_count, b_chunk, n);            \
        }                                                                      \
      }                                                                        \
    }                                                                          \
  }
MOFFT_DEFINE_ND_STREAMING_FALLBACK(f32, mofft_plan_f32, mofft_complex_f32,
                                   execute_1d_streaming_body_f32)
MOFFT_DEFINE_ND_STREAMING_FALLBACK(f64, mofft_plan_f64, mofft_complex_f64,
                                   execute_1d_streaming_body_f64)
#undef MOFFT_DEFINE_ND_STREAMING_FALLBACK
#endif
#undef MOFFT_DEFINE_ND_STREAMING

__attribute__((target("sme")))
void mofft_execute_streaming_body_f32(const mofft_plan_f32 *plan,
                                      const mofft_complex_f32 *input,
                                      mofft_complex_f32 *output)
    __arm_streaming __arm_inout("za") {
  if (plan->rank > 1) {
    execute_nd_streaming_body_f32(plan, input, output);
    return;
  }
  execute_1d_streaming_body_f32(plan, input, output);
}

__attribute__((target("sme")))
void mofft_execute_streaming_body_f64(const mofft_plan_f64 *plan,
                                      const mofft_complex_f64 *input,
                                      mofft_complex_f64 *output)
    __arm_streaming __arm_inout("za") {
  if (plan->rank > 1) {
    execute_nd_streaming_body_f64(plan, input, output);
    return;
  }
  execute_1d_streaming_body_f64(plan, input, output);
}

extern void mofft_streaming_entry_f32(const mofft_plan_f32 *,
                                      const mofft_complex_f32 *,
                                      mofft_complex_f32 *);
extern void mofft_streaming_entry_f64(const mofft_plan_f64 *,
                                      const mofft_complex_f64 *,
                                      mofft_complex_f64 *);

mofft_status mofft_execute_f32(const mofft_plan_f32 *plan,
                               const mofft_complex_f32 *input,
                               mofft_complex_f32 *output) {
  if (!plan || !input || !output) return MOFFT_INVALID_ARGUMENT;
  if ((plan->placement == MOFFT_IN_PLACE) != (input == output))
    return MOFFT_INVALID_ARGUMENT;
  if (!mofft_hardware_supports(32)) return MOFFT_UNSUPPORTED_HARDWARE;
  if (plan->rank > 1 && plan->length == 1) {
    if (input != output) output[0] = input[0];
    return MOFFT_SUCCESS;
  }
  if (plan->rank <= 1 && plan->depth == 1 && input == output) {
    if (!plan->scratch) return MOFFT_INTERNAL_ERROR;
    memcpy(plan->scratch, input, plan->length * sizeof(*plan->scratch));
    mofft_streaming_entry_f32(plan, plan->scratch, output);
  } else {
    mofft_streaming_entry_f32(plan, input, output);
  }
  return MOFFT_SUCCESS;
}

mofft_status mofft_execute_f64(const mofft_plan_f64 *plan,
                               const mofft_complex_f64 *input,
                               mofft_complex_f64 *output) {
  if (!plan || !input || !output) return MOFFT_INVALID_ARGUMENT;
  if ((plan->placement == MOFFT_IN_PLACE) != (input == output))
    return MOFFT_INVALID_ARGUMENT;
  if (!mofft_hardware_supports(64)) return MOFFT_UNSUPPORTED_HARDWARE;
  if (plan->rank > 1 && plan->length == 1) {
    if (input != output) output[0] = input[0];
    return MOFFT_SUCCESS;
  }
  if (plan->rank <= 1 && plan->depth == 1 && input == output) {
    if (!plan->scratch) return MOFFT_INTERNAL_ERROR;
    memcpy(plan->scratch, input, plan->length * sizeof(*plan->scratch));
    mofft_streaming_entry_f64(plan, plan->scratch, output);
  } else {
    mofft_streaming_entry_f64(plan, input, output);
  }
  return MOFFT_SUCCESS;
}

void mofft_plan_destroy_f32(mofft_plan_f32 *plan) {
  if (!plan) return;
  for (size_t a = 0; a < plan->rank && a < MOFFT_MAX_RANK; ++a) {
    if (plan->axis_plans[a]) mofft_plan_destroy_f32(plan->axis_plans[a]);
  }
  if (!plan->borrows_scratch) free(plan->scratch);
  free(plan->twiddles);
  free(plan);
}

void mofft_plan_destroy_f64(mofft_plan_f64 *plan) {
  if (!plan) return;
  for (size_t a = 0; a < plan->rank && a < MOFFT_MAX_RANK; ++a) {
    if (plan->axis_plans[a]) mofft_plan_destroy_f64(plan->axis_plans[a]);
  }
  if (!plan->borrows_scratch) free(plan->scratch);
  free(plan->twiddles);
  free(plan);
}

double mofft_estimated_radix_cost(int radix, int precision_bits,
                                  int first_stage) {
  return mofft_generated_radix_cost_stage(radix, precision_bits,
                                           first_stage != 0);
}

int mofft_wisdom_is_formal(void) {
  return mofft_generated_wisdom_is_formal();
}

const char *mofft_wisdom_source(void) {
  return mofft_generated_wisdom_source();
}

const char *mofft_status_string(mofft_status status) {
  switch (status) {
    case MOFFT_SUCCESS: return "success";
    case MOFFT_INVALID_ARGUMENT: return "invalid argument";
    case MOFFT_UNSUPPORTED_SIZE: return "unsupported size";
    case MOFFT_ALLOCATION_FAILURE: return "allocation failure";
    case MOFFT_UNSUPPORTED_HARDWARE: return "unsupported hardware";
    case MOFFT_INTERNAL_ERROR: return "internal error";
    case MOFFT_WISDOM_NOT_FOUND: return "compiled wisdom not found";
    case MOFFT_INCOMPATIBLE_RECIPE: return "incompatible plan recipe";
    case MOFFT_BUFFER_TOO_SMALL: return "output buffer too small";
    default: return "unknown status";
  }
}

const char *mofft_version(void) { return "0.4.0"; }

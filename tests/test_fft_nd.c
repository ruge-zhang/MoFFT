#include "mofft.h"

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define PI 3.141592653589793238462643383279502884

/* Exact naive 2D DFT reference (row-major: index = i0 * n1 + i1). */
static void naive_dft_2d_f64(const mofft_complex_f64 *in,
                             mofft_complex_f64 *out, size_t n0, size_t n1,
                             mofft_direction dir) {
  const double s = (double)dir * 2.0 * PI;
  for (size_t k0 = 0; k0 < n0; ++k0) {
    for (size_t k1 = 0; k1 < n1; ++k1) {
      double re = 0.0, im = 0.0;
      for (size_t j0 = 0; j0 < n0; ++j0) {
        const double a0 = s * (double)j0 * (double)k0 / (double)n0;
        for (size_t j1 = 0; j1 < n1; ++j1) {
          const double a = a0 + s * (double)j1 * (double)k1 / (double)n1;
          const double c = cos(a), sn = sin(a);
          const mofft_complex_f64 v = in[j0 * n1 + j1];
          re += v.real * c - v.imag * sn;
          im += v.real * sn + v.imag * c;
        }
      }
      out[k0 * n1 + k1].real = re;
      out[k0 * n1 + k1].imag = im;
    }
  }
}

/* Exact naive 3D DFT reference (row-major: (i0 * n1 + i1) * n2 + i2). */
static void naive_dft_3d_f64(const mofft_complex_f64 *in,
                             mofft_complex_f64 *out, size_t n0, size_t n1,
                             size_t n2, mofft_direction dir) {
  const double s = (double)dir * 2.0 * PI;
  for (size_t k0 = 0; k0 < n0; ++k0) {
    for (size_t k1 = 0; k1 < n1; ++k1) {
      for (size_t k2 = 0; k2 < n2; ++k2) {
        double re = 0.0, im = 0.0;
        for (size_t j0 = 0; j0 < n0; ++j0) {
          const double a0 = s * (double)j0 * (double)k0 / (double)n0;
          for (size_t j1 = 0; j1 < n1; ++j1) {
            const double a01 = a0 + s * (double)j1 * (double)k1 / (double)n1;
            for (size_t j2 = 0; j2 < n2; ++j2) {
              const double a = a01 + s * (double)j2 * (double)k2 / (double)n2;
              const double c = cos(a), sn = sin(a);
              const mofft_complex_f64 v = in[(j0 * n1 + j1) * n2 + j2];
              re += v.real * c - v.imag * sn;
              im += v.real * sn + v.imag * c;
            }
          }
        }
        out[(k0 * n1 + k1) * n2 + k2].real = re;
        out[(k0 * n1 + k1) * n2 + k2].imag = im;
      }
    }
  }
}

static void fill_signal(mofft_complex_f32 *x32, mofft_complex_f64 *x64,
                        size_t total) {
  for (size_t i = 0; i < total; ++i) {
    const double re = sin((double)i * 0.13 + 0.1) + (double)(i % 11) * 0.025;
    const double im = cos((double)i * 0.09 - 0.2) - (double)(i % 7) * 0.03;
    x64[i].real = re;
    x64[i].imag = im;
    x32[i].real = (float)re;
    x32[i].imag = (float)im;
  }
}

static double max_err_f32_vs_f64(const mofft_complex_f32 *actual,
                                 const mofft_complex_f64 *expected, size_t n) {
  double max_e = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const double e = hypot((double)actual[i].real - expected[i].real,
                           (double)actual[i].imag - expected[i].imag);
    if (!isfinite(e)) return INFINITY;
    if (e > max_e) max_e = e;
  }
  return max_e;
}

static double max_err_f64(const mofft_complex_f64 *actual,
                          const mofft_complex_f64 *expected, size_t n) {
  double max_e = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const double e = hypot(actual[i].real - expected[i].real,
                           actual[i].imag - expected[i].imag);
    if (!isfinite(e)) return INFINITY;
    if (e > max_e) max_e = e;
  }
  return max_e;
}

static int test_2d_exact_oracle(size_t n0, size_t n1) {
  const size_t total = n0 * n1;
  mofft_complex_f32 *in32 = calloc(total, sizeof(*in32));
  mofft_complex_f32 *out32 = calloc(total, sizeof(*out32));
  mofft_complex_f64 *in64 = calloc(total, sizeof(*in64));
  mofft_complex_f64 *out64 = calloc(total, sizeof(*out64));
  mofft_complex_f64 *ref = calloc(total, sizeof(*ref));
  if (!in32 || !out32 || !in64 || !out64 || !ref) return 1;
  fill_signal(in32, in64, total);

  int failed = 0;
  const mofft_direction dirs[2] = {MOFFT_FORWARD, MOFFT_BACKWARD};
  for (size_t d = 0; d < 2 && !failed; ++d) {
    naive_dft_2d_f64(in64, ref, n0, n1, dirs[d]);
    for (int in_place = 0; in_place <= 1 && !failed; ++in_place) {
      mofft_complex_f32 *s32 = in_place ? out32 : in32;
      mofft_complex_f64 *s64 = in_place ? out64 : in64;
      if (in_place) {
        memcpy(out32, in32, total * sizeof(*in32));
        memcpy(out64, in64, total * sizeof(*in64));
      }
      mofft_plan_f32 *p32 = mofft_plan_dft_2d_f32(
          n0, n1, s32, out32, dirs[d], MOFFT_FLAG_PRETUNED);
      mofft_plan_f64 *p64 = mofft_plan_dft_2d_f64(
          n0, n1, s64, out64, dirs[d], MOFFT_FLAG_PRETUNED);
      if (!p32 || !p64 ||
          mofft_execute_plan_f32(p32) != MOFFT_SUCCESS ||
          mofft_execute_plan_f64(p64) != MOFFT_SUCCESS) {
        fprintf(stderr, "2D %zux%zu dir=%d inplace=%d exec failed\n",
                n0, n1, dirs[d], in_place);
        failed = 1;
      } else {
        const double e32 = max_err_f32_vs_f64(out32, ref, total);
        const double e64 = max_err_f64(out64, ref, total);
        const double tol32 = 64.0 * FLT_EPSILON * (double)total;
        const double tol64 = 256.0 * DBL_EPSILON * (double)total;
        if (e32 > tol32 || e64 > tol64) {
          fprintf(stderr,
                  "2D %zux%zu dir=%d inplace=%d err=(%g/%g, %g/%g)\n",
                  n0, n1, dirs[d], in_place, e32, tol32, e64, tol64);
          failed = 1;
        }
      }
      mofft_plan_destroy_f32(p32);
      mofft_plan_destroy_f64(p64);
    }
  }
  free(in32); free(out32); free(in64); free(out64); free(ref);
  return failed;
}

static int test_3d_exact_oracle(size_t n0, size_t n1, size_t n2) {
  const size_t total = n0 * n1 * n2;
  mofft_complex_f32 *in32 = calloc(total, sizeof(*in32));
  mofft_complex_f32 *out32 = calloc(total, sizeof(*out32));
  mofft_complex_f64 *in64 = calloc(total, sizeof(*in64));
  mofft_complex_f64 *out64 = calloc(total, sizeof(*out64));
  mofft_complex_f64 *ref = calloc(total, sizeof(*ref));
  if (!in32 || !out32 || !in64 || !out64 || !ref) return 1;
  fill_signal(in32, in64, total);

  int failed = 0;
  const mofft_direction dirs[2] = {MOFFT_FORWARD, MOFFT_BACKWARD};
  for (size_t d = 0; d < 2 && !failed; ++d) {
    naive_dft_3d_f64(in64, ref, n0, n1, n2, dirs[d]);
    for (int in_place = 0; in_place <= 1 && !failed; ++in_place) {
      mofft_complex_f32 *s32 = in_place ? out32 : in32;
      mofft_complex_f64 *s64 = in_place ? out64 : in64;
      if (in_place) {
        memcpy(out32, in32, total * sizeof(*in32));
        memcpy(out64, in64, total * sizeof(*in64));
      }
      mofft_plan_f32 *p32 = mofft_plan_dft_3d_f32(
          n0, n1, n2, s32, out32, dirs[d], MOFFT_FLAG_PRETUNED);
      mofft_plan_f64 *p64 = mofft_plan_dft_3d_f64(
          n0, n1, n2, s64, out64, dirs[d], MOFFT_FLAG_PRETUNED);
      if (!p32 || !p64 ||
          mofft_execute_plan_f32(p32) != MOFFT_SUCCESS ||
          mofft_execute_plan_f64(p64) != MOFFT_SUCCESS) {
        fprintf(stderr, "3D %zux%zux%zu dir=%d inplace=%d exec failed\n",
                n0, n1, n2, dirs[d], in_place);
        failed = 1;
      } else {
        const double e32 = max_err_f32_vs_f64(out32, ref, total);
        const double e64 = max_err_f64(out64, ref, total);
        const double tol32 = 64.0 * FLT_EPSILON * (double)total;
        const double tol64 = 256.0 * DBL_EPSILON * (double)total;
        if (e32 > tol32 || e64 > tol64) {
          fprintf(stderr,
                  "3D %zux%zux%zu dir=%d inplace=%d err=(%g/%g, %g/%g)\n",
                  n0, n1, n2, dirs[d], in_place, e32, tol32, e64, tol64);
          failed = 1;
        }
      }
      mofft_plan_destroy_f32(p32);
      mofft_plan_destroy_f64(p64);
    }
  }
  free(in32); free(out32); free(in64); free(out64); free(ref);
  return failed;
}

/* Analytical multi-mode spectral oracle + forward/backward roundtrip for
 * larger 2D/3D shapes (including strip-mined panels with non-multiple tails). */
static int test_nd_spectral_and_roundtrip(size_t rank, const size_t *dims) {
  size_t total = 1;
  for (size_t a = 0; a < rank; ++a) total *= dims[a];
  mofft_complex_f32 *x32 = calloc(total, sizeof(*x32));
  mofft_complex_f32 *y32 = calloc(total, sizeof(*y32));
  mofft_complex_f32 *z32 = calloc(total, sizeof(*z32));
  mofft_complex_f64 *x64 = calloc(total, sizeof(*x64));
  mofft_complex_f64 *y64 = calloc(total, sizeof(*y64));
  mofft_complex_f64 *z64 = calloc(total, sizeof(*z64));
  if (!x32 || !y32 || !z32 || !x64 || !y64 || !z64) return 1;

  size_t m1[MOFFT_MAX_RANK], m2[MOFFT_MAX_RANK];
  for (size_t a = 0; a < rank; ++a) {
    m1[a] = dims[a] > 3 ? 3 : (dims[a] > 1 ? 1 : 0);
    m2[a] = dims[a] > 5 ? dims[a] - 5 : (dims[a] > 1 ? dims[a] - 1 : 0);
  }
  size_t idx1 = 0, idx2 = 0;
  for (size_t a = 0; a < rank; ++a) {
    idx1 = idx1 * dims[a] + m1[a];
    idx2 = idx2 * dims[a] + m2[a];
  }
  for (size_t lin = 0; lin < total; ++lin) {
    size_t rem = lin;
    double ph1 = 0.0, ph2 = 0.0;
    for (size_t a = rank; a > 0; --a) {
      const size_t coord = rem % dims[a - 1];
      rem /= dims[a - 1];
      ph1 += 2.0 * PI * (double)m1[a - 1] * (double)coord / (double)dims[a - 1];
      ph2 += 2.0 * PI * (double)m2[a - 1] * (double)coord / (double)dims[a - 1];
    }
    const double re = 0.5 + cos(ph1) + 0.3 * cos(ph2);
    const double im = sin(ph1) + 0.3 * sin(ph2);
    x64[lin].real = re;
    x64[lin].imag = im;
    x32[lin].real = (float)re;
    x32[lin].imag = (float)im;
  }

  int failed = 0;
  for (int in_place = 0; in_place <= 1 && !failed; ++in_place) {
    const mofft_placement pl = in_place ? MOFFT_IN_PLACE : MOFFT_OUT_OF_PLACE;
    mofft_plan_f32 *f32 = NULL, *b32 = NULL;
    mofft_plan_f64 *f64 = NULL, *b64 = NULL;
    if (mofft_plan_create_nd_f32(&f32, rank, dims, MOFFT_FORWARD, pl) !=
            MOFFT_SUCCESS ||
        mofft_plan_create_nd_f32(&b32, rank, dims, MOFFT_BACKWARD, pl) !=
            MOFFT_SUCCESS ||
        mofft_plan_create_nd_f64(&f64, rank, dims, MOFFT_FORWARD, pl) !=
            MOFFT_SUCCESS ||
        mofft_plan_create_nd_f64(&b64, rank, dims, MOFFT_BACKWARD, pl) !=
            MOFFT_SUCCESS) {
      fprintf(stderr, "ND spectral plan create failed (rank=%zu)\n", rank);
      failed = 1;
    } else {
      if (in_place) {
        memcpy(y32, x32, total * sizeof(*x32));
        memcpy(y64, x64, total * sizeof(*x64));
        failed |= mofft_execute_f32(f32, y32, y32) != MOFFT_SUCCESS;
        failed |= mofft_execute_f64(f64, y64, y64) != MOFFT_SUCCESS;
      } else {
        failed |= mofft_execute_f32(f32, x32, y32) != MOFFT_SUCCESS;
        failed |= mofft_execute_f64(f64, x64, y64) != MOFFT_SUCCESS;
      }
      double spec_e32 = 0.0, spec_e64 = 0.0;
      for (size_t i = 0; i < total && !failed; ++i) {
        double expected = 0.0;
        if (i == 0) expected += 0.5;
        if (i == idx1) expected += 1.0;
        if (i == idx2) expected += 0.3;
        const double e32 = hypot((double)y32[i].real / (double)total - expected,
                                 (double)y32[i].imag / (double)total);
        const double e64 = hypot(y64[i].real / (double)total - expected,
                                 y64[i].imag / (double)total);
        if (e32 > spec_e32) spec_e32 = e32;
        if (e64 > spec_e64) spec_e64 = e64;
      }
      if (in_place) {
        memcpy(z32, y32, total * sizeof(*y32));
        memcpy(z64, y64, total * sizeof(*y64));
        failed |= mofft_execute_f32(b32, z32, z32) != MOFFT_SUCCESS;
        failed |= mofft_execute_f64(b64, z64, z64) != MOFFT_SUCCESS;
      } else {
        failed |= mofft_execute_f32(b32, y32, z32) != MOFFT_SUCCESS;
        failed |= mofft_execute_f64(b64, y64, z64) != MOFFT_SUCCESS;
      }
      double rt_e32 = 0.0, rt_e64 = 0.0;
      for (size_t i = 0; i < total && !failed; ++i) {
        const double e32 = hypot((double)z32[i].real / (double)total - x32[i].real,
                                 (double)z32[i].imag / (double)total - x32[i].imag);
        const double e64 = hypot(z64[i].real / (double)total - x64[i].real,
                                 z64[i].imag / (double)total - x64[i].imag);
        if (e32 > rt_e32) rt_e32 = e32;
        if (e64 > rt_e64) rt_e64 = e64;
      }
      if (spec_e32 > 5e-5 || spec_e64 > 2e-11 || rt_e32 > 5e-5 ||
          rt_e64 > 2e-11) {
        fprintf(stderr,
                "ND spectral/roundtrip rank=%zu inplace=%d spec=(%g,%g) rt=(%g,%g)\n",
                rank, in_place, spec_e32, spec_e64, rt_e32, rt_e64);
        failed = 1;
      }
    }
    mofft_plan_destroy_f32(f32);
    mofft_plan_destroy_f32(b32);
    mofft_plan_destroy_f64(f64);
    mofft_plan_destroy_f64(b64);
  }
  free(x32); free(y32); free(z32);
  free(x64); free(y64); free(z64);
  return failed;
}

static int test_measure_banks_and_recipes(void) {
  const size_t n0 = 16, n1 = 12, n2 = 8;
  const size_t total = n0 * n1 * n2;
  mofft_complex_f32 *in32 = calloc(total, sizeof(*in32));
  mofft_complex_f32 *orig32 = calloc(total, sizeof(*orig32));
  mofft_complex_f32 *out32 = calloc(total, sizeof(*out32));
  mofft_complex_f32 *imp32 = calloc(total, sizeof(*imp32));
  mofft_complex_f64 *in64 = calloc(total, sizeof(*in64));
  mofft_complex_f64 *out64 = calloc(total, sizeof(*out64));
  mofft_complex_f64 *imp64 = calloc(total, sizeof(*imp64));
  mofft_complex_f64 *ref = calloc(total, sizeof(*ref));
  if (!in32 || !orig32 || !out32 || !imp32 || !in64 || !out64 || !imp64 || !ref)
    return 1;
  fill_signal(in32, in64, total);
  memcpy(orig32, in32, total * sizeof(*in32));
  naive_dft_3d_f64(in64, ref, n0, n1, n2, MOFFT_FORWARD);

  mofft_plan_options opts;
  mofft_plan_options_init(&opts);
  opts.mode = MOFFT_PLANNER_MEASURE;
  opts.candidate_limit = 6;
  opts.timing_samples = 3;

  mofft_plan_diagnostics d32 = {0}, d64 = {0};
  mofft_plan_f32 *p32 = NULL;
  mofft_plan_f64 *p64 = NULL;
  if (mofft_plan_create_3d_with_options_f32(
          &p32, n0, n1, n2, MOFFT_FORWARD, MOFFT_OUT_OF_PLACE, &opts, &d32) !=
          MOFFT_SUCCESS ||
      mofft_plan_create_3d_with_options_f64(
          &p64, n0, n1, n2, MOFFT_FORWARD, MOFFT_OUT_OF_PLACE, &opts, &d64) !=
          MOFFT_SUCCESS) {
    fprintf(stderr, "3D MEASURE plan creation failed\n");
    return 1;
  }
  if (!d32.measured || !d64.measured || d32.rank != 3 || d64.rank != 3 ||
      d32.dimensions[0] != n0 || d32.dimensions[1] != n1 ||
      d32.dimensions[2] != n2 || d32.length != total ||
      d64.length != total || d32.candidates_measured == 0 ||
      d32.candidates_measured > opts.candidate_limit ||
      memcmp(in32, orig32, total * sizeof(*in32)) != 0) {
    fprintf(stderr, "3D MEASURE diagnostics or input preservation failed\n");
    return 1;
  }

  /* Verify all compiled kernel banks on the 3D plan. */
  for (unsigned int bank = 0; bank < d32.kernel_bank_count; ++bank) {
    if (mofft_plan_set_kernel_bank_f32(p32, bank) != MOFFT_SUCCESS ||
        mofft_plan_set_kernel_bank_f64(p64, bank) != MOFFT_SUCCESS ||
        mofft_execute_f32(p32, in32, out32) != MOFFT_SUCCESS ||
        mofft_execute_f64(p64, in64, out64) != MOFFT_SUCCESS ||
        max_err_f32_vs_f64(out32, ref, total) > 64.0 * FLT_EPSILON * total ||
        max_err_f64(out64, ref, total) > 256.0 * DBL_EPSILON * total) {
      fprintf(stderr, "3D bank %u execution failed\n", bank);
      return 1;
    }
  }

  /* Recipe export/import roundtrip for 3D plans (both precisions). */
  size_t req32 = 0, req64 = 0;
  if (mofft_plan_export_f32(p32, NULL, 0, &req32) != MOFFT_SUCCESS ||
      mofft_plan_export_f64(p64, NULL, 0, &req64) != MOFFT_SUCCESS ||
      req32 < 20 || req64 < 20) {
    fprintf(stderr, "3D recipe size query failed\n");
    return 1;
  }
  char tiny[1] = {'z'};
  size_t check_req = 0;
  if (mofft_plan_export_f32(p32, tiny, 1, &check_req) !=
          MOFFT_BUFFER_TOO_SMALL ||
      check_req != req32 || tiny[0] != 'z') {
    fprintf(stderr, "3D recipe small-buffer contract failed\n");
    return 1;
  }
  char *rec32 = malloc(req32);
  char *rec64 = malloc(req64);
  if (!rec32 || !rec64) return 1;
  if (mofft_plan_export_f32(p32, rec32, req32, &check_req) != MOFFT_SUCCESS ||
      mofft_plan_export_f64(p64, rec64, req64, &check_req) != MOFFT_SUCCESS ||
      strncmp(rec32, "MOFFT_PLAN_ND_V1 ", 17) != 0) {
    fprintf(stderr, "3D recipe export failed\n");
    return 1;
  }

  mofft_plan_f32 *ip32 = NULL;
  mofft_plan_f64 *ip64 = NULL;
  mofft_plan_diagnostics id32 = {0}, id64 = {0};
  if (mofft_plan_import_f32(&ip32, rec32, req32, &id32) != MOFFT_SUCCESS ||
      mofft_plan_import_f64(&ip64, rec64, req64, &id64) != MOFFT_SUCCESS ||
      !id32.used_wisdom || id32.rank != 3 || id32.length != total ||
      id32.dimensions[0] != n0 || id32.dimensions[1] != n1 ||
      id32.dimensions[2] != n2 ||
      mofft_execute_f32(ip32, in32, imp32) != MOFFT_SUCCESS ||
      mofft_execute_f64(ip64, in64, imp64) != MOFFT_SUCCESS ||
      max_err_f32_vs_f64(imp32, ref, total) > 64.0 * FLT_EPSILON * total ||
      max_err_f64(imp64, ref, total) > 256.0 * DBL_EPSILON * total) {
    fprintf(stderr, "3D recipe import/replay failed\n");
    return 1;
  }

  /* Precision mismatch & corrupted build ID must fail cleanly. */
  mofft_plan_f64 *bad64 = NULL;
  if (mofft_plan_import_f64(&bad64, rec32, req32, NULL) !=
          MOFFT_INCOMPATIBLE_RECIPE ||
      bad64 != NULL) {
    fprintf(stderr, "3D recipe precision rejection failed\n");
    return 1;
  }
  rec32[17] = rec32[17] == '0' ? '1' : '0';
  mofft_plan_f32 *bad32 = NULL;
  if (mofft_plan_import_f32(&bad32, rec32, req32, NULL) !=
          MOFFT_INCOMPATIBLE_RECIPE ||
      bad32 != NULL) {
    fprintf(stderr, "3D recipe build-id rejection failed\n");
    return 1;
  }

  free(rec32); free(rec64);
  mofft_plan_destroy_f32(p32); mofft_plan_destroy_f32(ip32);
  mofft_plan_destroy_f64(p64); mofft_plan_destroy_f64(ip64);
  free(in32); free(orig32); free(out32); free(imp32);
  free(in64); free(out64); free(imp64); free(ref);
  return 0;
}

static int test_error_contracts_and_rank1(void) {
  mofft_complex_f32 buf32[16] = {{1.0f, 0.0f}};
  mofft_complex_f32 out32[16] = {{0.0f, 0.0f}};
  mofft_plan_f32 *p = NULL;
  const size_t n1d = 16;

  /* rank == 1 delegation via mofft_plan_dft_f32 matches 1D impulse. */
  p = mofft_plan_dft_f32(1, &n1d, buf32, out32, MOFFT_FORWARD, 0);
  if (!p || mofft_execute_plan_f32(p) != MOFFT_SUCCESS) return 1;
  for (size_t i = 0; i < n1d; ++i)
    if (fabsf(out32[i].real - 1.0f) > 1e-5f || fabsf(out32[i].imag) > 1e-5f)
      return 1;
  mofft_plan_destroy_f32(p);

  /* Invalid arguments & unsupported prime sizes. */
  if (mofft_plan_create_2d_f32(&p, 0, 8, MOFFT_FORWARD, MOFFT_OUT_OF_PLACE) !=
      MOFFT_INVALID_ARGUMENT)
    return 1;
  if (mofft_plan_create_3d_f32(&p, 4, 0, 8, MOFFT_FORWARD,
                               MOFFT_OUT_OF_PLACE) != MOFFT_INVALID_ARGUMENT)
    return 1;
  if (mofft_plan_create_nd_f32(&p, 0, &n1d, MOFFT_FORWARD,
                               MOFFT_OUT_OF_PLACE) != MOFFT_INVALID_ARGUMENT)
    return 1;
  if (mofft_plan_create_nd_f32(&p, MOFFT_MAX_RANK + 1, &n1d, MOFFT_FORWARD,
                               MOFFT_OUT_OF_PLACE) != MOFFT_INVALID_ARGUMENT)
    return 1;
  if (mofft_plan_create_2d_f32(&p, 17, 8, MOFFT_FORWARD, MOFFT_OUT_OF_PLACE) !=
      MOFFT_UNSUPPORTED_SIZE)
    return 1;
  if (mofft_plan_dft_2d_f32(17, 8, buf32, out32, MOFFT_FORWARD, 0) != NULL)
    return 1;
  if (mofft_plan_dft_2d_f32(4, 4, NULL, out32, MOFFT_FORWARD, 0) != NULL)
    return 1;
  if (mofft_plan_dft_2d_f32(4, 4, buf32, out32, MOFFT_FORWARD,
                            MOFFT_FLAG_WISDOM_ONLY) != NULL) {
    /* Only allowed if length 4 is present in compiled wisdom. */
    mofft_plan_options strict;
    mofft_plan_options_init(&strict);
    strict.flags = MOFFT_PLAN_STRICT_WISDOM;
    mofft_plan_f32 *probe = NULL;
    const mofft_status st = mofft_plan_create_with_options_f32(
        &probe, 4, MOFFT_FORWARD, MOFFT_OUT_OF_PLACE, &strict, NULL);
    mofft_plan_destroy_f32(probe);
    if (st != MOFFT_SUCCESS) return 1;
  }
  /* 17 is never in wisdom: STRICT_WISDOM must report MOFFT_WISDOM_NOT_FOUND. */
  mofft_plan_options strict;
  mofft_plan_options_init(&strict);
  strict.flags = MOFFT_PLAN_STRICT_WISDOM;
  if (mofft_plan_create_2d_with_options_f32(
          &p, 17, 8, MOFFT_FORWARD, MOFFT_OUT_OF_PLACE, &strict, NULL) !=
      MOFFT_WISDOM_NOT_FOUND)
    return 1;
  /* Placement mismatch at execute time. */
  if (mofft_plan_create_2d_f32(&p, 4, 4, MOFFT_FORWARD, MOFFT_OUT_OF_PLACE) !=
      MOFFT_SUCCESS)
    return 1;
  if (mofft_execute_f32(p, buf32, buf32) != MOFFT_INVALID_ARGUMENT) {
    mofft_plan_destroy_f32(p);
    return 1;
  }
  /* 1D-only expert setters reject N-D plans. */
  if (mofft_plan_set_blocked_transpose_mask_f32(p, 0) !=
          MOFFT_INVALID_ARGUMENT ||
      mofft_plan_set_stage_layout_f32(p, MOFFT_STAGE_LAYOUT_SECTION) !=
          MOFFT_INVALID_ARGUMENT) {
    mofft_plan_destroy_f32(p);
    return 1;
  }
  mofft_plan_destroy_f32(p);
  return 0;
}

int main(void) {
  int failures = 0;

  /* 1. Exact naive 2D DFT oracle (asymmetric, non-multiples of SVL,
   * single-stage, multi-stage, and degenerate length-1 axes). */
  const size_t shapes_2d[][2] = {
      {1, 1},   {1, 16},  {16, 1},  {2, 3},   {4, 5},   {7, 11},
      {8, 13},  {16, 16}, {16, 32}, {32, 16}, {18, 20}, {64, 15},
  };
  for (size_t i = 0; i < sizeof(shapes_2d) / sizeof(shapes_2d[0]); ++i)
    failures += test_2d_exact_oracle(shapes_2d[i][0], shapes_2d[i][1]);

  /* 2. Exact naive 3D DFT oracle (asymmetric & degenerate length-1 axes). */
  const size_t shapes_3d[][3] = {
      {1, 1, 1}, {1, 8, 12}, {8, 1, 12}, {8, 12, 1},
      {2, 3, 5}, {4, 6, 7},  {8, 5, 12}, {9, 16, 6},
  };
  for (size_t i = 0; i < sizeof(shapes_3d) / sizeof(shapes_3d[0]); ++i)
    failures += test_3d_exact_oracle(shapes_3d[i][0], shapes_3d[i][1],
                                     shapes_3d[i][2]);

  /* 3. Analytical spectral oracle & roundtrip on larger, tiled, and
   * strip-mined 2D/3D/4D shapes (including tail == 1). */
  const size_t d2_64x64[2] = {64, 64};
  const size_t d2_128x64[2] = {128, 64};
  const size_t d2_128x257[2] = {128, 256}; /* 32,768 exact direct boundary */
  const size_t d2_128x260[2] = {128, 260}; /* 33,280 > 32,768 strip-mined */
  const size_t d2_65x65[2] = {65, 65};     /* 65 % 64 == 1 tail */
  const size_t d3_16[3] = {16, 16, 16};
  const size_t d3_32[3] = {32, 32, 32};
  const size_t d3_strip[3] = {65, 64, 16}; /* 66,560 > 32,768 strip-mined 3D */
  const size_t d4[4] = {2, 3, 4, 5};

  failures += test_nd_spectral_and_roundtrip(2, d2_64x64);
  failures += test_nd_spectral_and_roundtrip(2, d2_128x64);
  failures += test_nd_spectral_and_roundtrip(2, d2_128x257);
  failures += test_nd_spectral_and_roundtrip(2, d2_128x260);
  failures += test_nd_spectral_and_roundtrip(2, d2_65x65);
  failures += test_nd_spectral_and_roundtrip(3, d3_16);
  failures += test_nd_spectral_and_roundtrip(3, d3_32);
  failures += test_nd_spectral_and_roundtrip(3, d3_strip);
  failures += test_nd_spectral_and_roundtrip(4, d4);

  /* 4. MEASURE planner, all compiled kernel banks, and N-D recipes. */
  failures += test_measure_banks_and_recipes();

  /* 5. Error contracts and rank == 1 delegation. */
  failures += test_error_contracts_and_rank1();

  if (failures) {
    fprintf(stderr, "%d multidimensional FFT checks failed\n", failures);
    return 1;
  }
  puts("2D, 3D, and N-D FFT correctness, planning, and recipe checks passed.");
  return 0;
}

#include "mofft.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef __APPLE__
#include <sys/sysctl.h>
#elif defined(__linux__)
#include <sys/utsname.h>
#endif
#ifdef MOFFT_HAVE_FFTW
#include <fftw3.h>
#endif

using clock_type = std::chrono::steady_clock;

struct Shape {
  std::vector<size_t> dims;
  size_t total() const {
    size_t n = 1;
    for (size_t d : dims) n *= d;
    return n;
  }
  bool non_power() const {
    for (size_t d : dims)
      if ((d & (d - 1)) != 0) return true;
    return false;
  }
  std::string label() const {
    std::ostringstream oss;
    for (size_t i = 0; i < dims.size(); ++i) {
      if (i) oss << "x";
      oss << dims[i];
    }
    return oss.str();
  }
};

struct BenchResult {
  size_t dim;
  std::string shape;
  std::vector<size_t> dims;
  size_t n;
  bool non_power;
  std::string precision;
  std::string implementation;
  size_t repetitions;
  std::vector<double> seconds;
  double rel_error;
};

static constexpr double kTargetBatchSeconds = 0.004;
static constexpr double kTargetWarmupSeconds = 0.100;
static constexpr size_t kMinWarmup = 16;
static constexpr size_t kMaxWarmup = 20000;

static std::string host_machine() {
#ifdef __APPLE__
  char buf[256] = {0};
  size_t sz = sizeof(buf) - 1;
  if (sysctlbyname("hw.model", buf, &sz, nullptr, 0) == 0 && buf[0])
    return std::string(buf);
  return "apple-arm64";
#elif defined(__linux__)
  struct utsname u;
  if (uname(&u) == 0) return std::string(u.machine) + "-" + u.sysname;
  return "linux-aarch64";
#else
  return "unknown";
#endif
}

static std::vector<Shape> default_2d_shapes() {
  return {
      {{64, 64}},     {{128, 64}},    {{128, 128}},   {{256, 128}},
      {{256, 256}},   {{512, 512}},   {{1024, 1024}},
      {{121, 121}},   {{144, 144}},   {{169, 169}},   {{196, 196}},
      {{225, 225}},   {{384, 384}},   {{480, 480}},   {{960, 960}},
  };
}

static std::vector<Shape> default_3d_shapes() {
  return {
      {{16, 16, 16}},   {{32, 32, 16}},   {{32, 32, 32}},
      {{64, 32, 32}},   {{64, 64, 64}},   {{128, 64, 64}},
      {{128, 128, 128}},
      {{13, 13, 13}},   {{14, 14, 14}},   {{15, 15, 15}},
      {{64, 15, 15}},   {{144, 15, 15}},  {{72, 72, 72}},
      {{96, 96, 96}},   {{120, 120, 120}},
  };
}

static std::vector<Shape> parse_shapes(const std::string &text) {
  std::vector<Shape> out;
  std::stringstream ss(text);
  std::string item;
  while (std::getline(ss, item, ',')) {
    if (item.empty()) continue;
    Shape s;
    std::stringstream ds(item);
    std::string tok;
    while (std::getline(ds, tok, 'x')) {
      size_t v = (size_t)std::stoull(tok);
      if (v < 1) throw std::runtime_error("dimension must be >= 1");
      s.dims.push_back(v);
    }
    if (s.dims.size() != 2 && s.dims.size() != 3)
      throw std::runtime_error("shape must be 2D (NxM) or 3D (NxMxK): " + item);
    out.push_back(std::move(s));
  }
  if (out.empty()) throw std::runtime_error("empty shape list");
  return out;
}

template <class Fn> static void warmup_for(Fn &&run) {
  const auto start = clock_type::now();
  size_t count = 0;
  double elapsed = 0.0;
  do {
    run();
    ++count;
    elapsed = std::chrono::duration<double>(clock_type::now() - start).count();
  } while (count < kMaxWarmup &&
           (count < kMinWarmup || elapsed < kTargetWarmupSeconds));
}

static size_t repetitions_for(double single_sec) {
  if (!(single_sec > 0.0)) return 1;
  return std::min<size_t>(
      200000, std::max<size_t>(1, (size_t)std::ceil(kTargetBatchSeconds / single_sec)));
}

static double median_of(std::vector<double> xs) {
  std::sort(xs.begin(), xs.end());
  const size_t n = xs.size();
  return (n & 1) ? xs[n / 2] : 0.5 * (xs[n / 2 - 1] + xs[n / 2]);
}

static double cv_percent(const std::vector<double> &xs) {
  if (xs.size() < 2) return 0.0;
  double mean = std::accumulate(xs.begin(), xs.end(), 0.0) / (double)xs.size();
  if (!(mean > 0.0)) return 0.0;
  double sq = 0.0;
  for (double v : xs) sq += (v - mean) * (v - mean);
  return 100.0 * std::sqrt(sq / (double)(xs.size() - 1)) / mean;
}

static double gflops_for(size_t n, double seconds) {
  if (!(seconds > 0.0) || n < 2) return 0.0;
  return (5.0 * (double)n * std::log2((double)n)) / (seconds * 1e9);
}

static void *aligned_alloc_bytes(size_t bytes) {
  void *ptr = nullptr;
  if (posix_memalign(&ptr, 64, bytes == 0 ? 64 : bytes) != 0)
    throw std::bad_alloc();
  return ptr;
}

#ifdef MOFFT_HAVE_FFTW
static std::string fftw_impl_label(bool is_fp32) {
  return is_fp32 ? "fftw-3.3.11-neon" : "fftw-3.3.11";
}
#endif

static std::vector<BenchResult> run_shape_f32(const Shape &s, uint32_t mofft_flags,
                                              int batches, bool correctness_only) {
  const size_t total = s.total();
  auto *mi = static_cast<mofft_complex_f32 *>(
      aligned_alloc_bytes(total * sizeof(mofft_complex_f32)));
  auto *mo = static_cast<mofft_complex_f32 *>(
      aligned_alloc_bytes(total * sizeof(mofft_complex_f32)));
  for (size_t i = 0; i < total; ++i) {
    mi[i].real = (float)(std::sin(0.013 * (double)i) + 0.02 * (double)(i % 7));
    mi[i].imag = (float)(std::cos(0.011 * (double)i) - 0.03 * (double)(i % 5));
  }
  mofft_plan_f32 *mp = mofft_plan_dft_f32(s.dims.size(), s.dims.data(), mi, mo,
                                          MOFFT_FORWARD, mofft_flags);
  if (!mp) {
    free(mi); free(mo);
    throw std::runtime_error("MoFFT FP32 plan failed for " + s.label());
  }

  std::vector<BenchResult> results;
#ifdef MOFFT_HAVE_FFTW
  auto *fi = (fftwf_complex *)fftwf_malloc(sizeof(fftwf_complex) * total);
  auto *fo = (fftwf_complex *)fftwf_malloc(sizeof(fftwf_complex) * total);
  std::vector<int> idims(s.dims.size());
  for (size_t i = 0; i < s.dims.size(); ++i) idims[i] = (int)s.dims[i];
  fftwf_plan fp = fftwf_plan_dft((int)idims.size(), idims.data(), fi, fo,
                                 FFTW_FORWARD, FFTW_MEASURE);
  for (size_t i = 0; i < total; ++i) {
    fi[i][0] = mi[i].real;
    fi[i][1] = mi[i].imag;
  }
  if (mofft_execute_plan_f32(mp) != MOFFT_SUCCESS)
    throw std::runtime_error("MoFFT FP32 execute failed");
  fftwf_execute(fp);
  double max_err = 0.0, max_norm = 0.0;
  for (size_t i = 0; i < total; ++i) {
    double e = std::hypot((double)mo[i].real - (double)fo[i][0],
                          (double)mo[i].imag - (double)fo[i][1]);
    double v = std::hypot((double)fo[i][0], (double)fo[i][1]);
    if (e > max_err) max_err = e;
    if (v > max_norm) max_norm = v;
  }
  const double rel_err = max_err / (max_norm > 1.0 ? max_norm : 1.0);
  if (!std::isfinite(rel_err) || rel_err > 1e-4) {
    std::ostringstream msg;
    msg << "FP32 mismatch vs FFTW on " << s.label() << ": rel_err=" << rel_err;
    throw std::runtime_error(msg.str());
  }
  if (!correctness_only) {
    warmup_for([&] { fftwf_execute(fp); });
    warmup_for([&] { mofft_execute_plan_f32(mp); });
    auto ma = clock_type::now();
    mofft_execute_plan_f32(mp);
    auto mb = clock_type::now();
    auto fa = clock_type::now();
    fftwf_execute(fp);
    auto fb = clock_type::now();
    const size_t reps = repetitions_for(std::min(
        std::chrono::duration<double>(mb - ma).count(),
        std::chrono::duration<double>(fb - fa).count()));
    BenchResult mr{s.dims.size(), s.label(), s.dims, total, s.non_power(),
                   "fp32", "mofft", reps, {}, rel_err};
    BenchResult fr{s.dims.size(), s.label(), s.dims, total, s.non_power(),
                   "fp32", fftw_impl_label(true), reps, {}, 0.0};
    auto mt = [&] {
      auto a = clock_type::now();
      for (size_t q = 0; q < reps; ++q) mofft_execute_plan_f32(mp);
      auto b = clock_type::now();
      mr.seconds.push_back(std::chrono::duration<double>(b - a).count() / (double)reps);
    };
    auto ft = [&] {
      auto a = clock_type::now();
      for (size_t q = 0; q < reps; ++q) fftwf_execute(fp);
      auto b = clock_type::now();
      fr.seconds.push_back(std::chrono::duration<double>(b - a).count() / (double)reps);
    };
    for (int b = 0; b < batches; ++b) {
      if (b & 1) { ft(); mt(); } else { mt(); ft(); }
    }
    results.push_back(std::move(mr));
    results.push_back(std::move(fr));
  }
  fftwf_destroy_plan(fp);
  fftwf_free(fi);
  fftwf_free(fo);
#else
  if (mofft_execute_plan_f32(mp) != MOFFT_SUCCESS)
    throw std::runtime_error("MoFFT FP32 execute failed");
  if (!correctness_only) {
    warmup_for([&] { mofft_execute_plan_f32(mp); });
    auto ma = clock_type::now();
    mofft_execute_plan_f32(mp);
    auto mb = clock_type::now();
    const size_t reps = repetitions_for(std::chrono::duration<double>(mb - ma).count());
    BenchResult mr{s.dims.size(), s.label(), s.dims, total, s.non_power(),
                   "fp32", "mofft", reps, {}, 0.0};
    for (int b = 0; b < batches; ++b) {
      auto a = clock_type::now();
      for (size_t q = 0; q < reps; ++q) mofft_execute_plan_f32(mp);
      auto b2 = clock_type::now();
      mr.seconds.push_back(std::chrono::duration<double>(b2 - a).count() / (double)reps);
    }
    results.push_back(std::move(mr));
  }
#endif
  mofft_plan_destroy_f32(mp);
  free(mi);
  free(mo);
  return results;
}

static std::vector<BenchResult> run_shape_f64(const Shape &s, uint32_t mofft_flags,
                                              int batches, bool correctness_only) {
  const size_t total = s.total();
  auto *mi = static_cast<mofft_complex_f64 *>(
      aligned_alloc_bytes(total * sizeof(mofft_complex_f64)));
  auto *mo = static_cast<mofft_complex_f64 *>(
      aligned_alloc_bytes(total * sizeof(mofft_complex_f64)));
  for (size_t i = 0; i < total; ++i) {
    mi[i].real = std::sin(0.013 * (double)i) + 0.02 * (double)(i % 7);
    mi[i].imag = std::cos(0.011 * (double)i) - 0.03 * (double)(i % 5);
  }
  mofft_plan_f64 *mp = mofft_plan_dft_f64(s.dims.size(), s.dims.data(), mi, mo,
                                          MOFFT_FORWARD, mofft_flags);
  if (!mp) {
    free(mi); free(mo);
    throw std::runtime_error("MoFFT FP64 plan failed for " + s.label());
  }

  std::vector<BenchResult> results;
#ifdef MOFFT_HAVE_FFTW
  auto *fi = (fftw_complex *)fftw_malloc(sizeof(fftw_complex) * total);
  auto *fo = (fftw_complex *)fftw_malloc(sizeof(fftw_complex) * total);
  std::vector<int> idims(s.dims.size());
  for (size_t i = 0; i < s.dims.size(); ++i) idims[i] = (int)s.dims[i];
  fftw_plan fp = fftw_plan_dft((int)idims.size(), idims.data(), fi, fo,
                               FFTW_FORWARD, FFTW_MEASURE);
  for (size_t i = 0; i < total; ++i) {
    fi[i][0] = mi[i].real;
    fi[i][1] = mi[i].imag;
  }
  if (mofft_execute_plan_f64(mp) != MOFFT_SUCCESS)
    throw std::runtime_error("MoFFT FP64 execute failed");
  fftw_execute(fp);
  double max_err = 0.0, max_norm = 0.0;
  for (size_t i = 0; i < total; ++i) {
    double e = std::hypot(mo[i].real - fo[i][0], mo[i].imag - fo[i][1]);
    double v = std::hypot(fo[i][0], fo[i][1]);
    if (e > max_err) max_err = e;
    if (v > max_norm) max_norm = v;
  }
  const double rel_err = max_err / (max_norm > 1.0 ? max_norm : 1.0);
  if (!std::isfinite(rel_err) || rel_err > 1e-11) {
    std::ostringstream msg;
    msg << "FP64 mismatch vs FFTW on " << s.label() << ": rel_err=" << rel_err;
    throw std::runtime_error(msg.str());
  }
  if (!correctness_only) {
    warmup_for([&] { fftw_execute(fp); });
    warmup_for([&] { mofft_execute_plan_f64(mp); });
    auto ma = clock_type::now();
    mofft_execute_plan_f64(mp);
    auto mb = clock_type::now();
    auto fa = clock_type::now();
    fftw_execute(fp);
    auto fb = clock_type::now();
    const size_t reps = repetitions_for(std::min(
        std::chrono::duration<double>(mb - ma).count(),
        std::chrono::duration<double>(fb - fa).count()));
    BenchResult mr{s.dims.size(), s.label(), s.dims, total, s.non_power(),
                   "fp64", "mofft", reps, {}, rel_err};
    BenchResult fr{s.dims.size(), s.label(), s.dims, total, s.non_power(),
                   "fp64", fftw_impl_label(false), reps, {}, 0.0};
    auto mt = [&] {
      auto a = clock_type::now();
      for (size_t q = 0; q < reps; ++q) mofft_execute_plan_f64(mp);
      auto b = clock_type::now();
      mr.seconds.push_back(std::chrono::duration<double>(b - a).count() / (double)reps);
    };
    auto ft = [&] {
      auto a = clock_type::now();
      for (size_t q = 0; q < reps; ++q) fftw_execute(fp);
      auto b = clock_type::now();
      fr.seconds.push_back(std::chrono::duration<double>(b - a).count() / (double)reps);
    };
    for (int b = 0; b < batches; ++b) {
      if (b & 1) { ft(); mt(); } else { mt(); ft(); }
    }
    results.push_back(std::move(mr));
    results.push_back(std::move(fr));
  }
  fftw_destroy_plan(fp);
  fftw_free(fi);
  fftw_free(fo);
#else
  if (mofft_execute_plan_f64(mp) != MOFFT_SUCCESS)
    throw std::runtime_error("MoFFT FP64 execute failed");
  if (!correctness_only) {
    warmup_for([&] { mofft_execute_plan_f64(mp); });
    auto ma = clock_type::now();
    mofft_execute_plan_f64(mp);
    auto mb = clock_type::now();
    const size_t reps = repetitions_for(std::chrono::duration<double>(mb - ma).count());
    BenchResult mr{s.dims.size(), s.label(), s.dims, total, s.non_power(),
                   "fp64", "mofft", reps, {}, 0.0};
    for (int b = 0; b < batches; ++b) {
      auto a = clock_type::now();
      for (size_t q = 0; q < reps; ++q) mofft_execute_plan_f64(mp);
      auto b2 = clock_type::now();
      mr.seconds.push_back(std::chrono::duration<double>(b2 - a).count() / (double)reps);
    }
    results.push_back(std::move(mr));
  }
#endif
  mofft_plan_destroy_f64(mp);
  free(mi);
  free(mo);
  return results;
}

static void write_json(const std::string &path, const std::string &planner_name,
                       const std::vector<BenchResult> &results) {
  std::ofstream out(path);
  if (!out) throw std::runtime_error("could not open JSON output: " + path);
  out << std::setprecision(12);
  out << "{\n";
  out << "  \"machine\": \"" << host_machine() << "\",\n";
  out << "  \"planner\": \"" << planner_name << "\",\n";
  out << "  \"results\": [\n";
  for (size_t i = 0; i < results.size(); ++i) {
    const auto &r = results[i];
    const double med = median_of(r.seconds);
    const double gf = gflops_for(r.n, med);
    const double cv = cv_percent(r.seconds);
    out << "    {\"dim\": " << r.dim << ", \"shape\": \"" << r.shape
        << "\", \"dimensions\": [";
    for (size_t d = 0; d < r.dims.size(); ++d)
      out << (d ? ", " : "") << r.dims[d];
    out << "], \"n\": " << r.n << ", \"non_power\": "
        << (r.non_power ? "true" : "false") << ", \"precision\": \""
        << r.precision << "\", \"implementation\": \"" << r.implementation
        << "\", \"repetitions\": " << r.repetitions
        << ", \"median_seconds\": " << med << ", \"gflops\": " << gf
        << ", \"cv_percent\": " << cv << ", \"rel_error\": " << r.rel_error
        << "}" << (i + 1 < results.size() ? "," : "") << "\n";
  }
  out << "  ]\n}\n";
}

int main(int argc, char **argv) {
  std::string dim_mode = "both";
  std::string precision = "both";
#ifdef MOFFT_HAVE_FFTW
  std::string planner = "measure";
#else
  std::string planner = "pretuned";
#endif
  std::string shapes_arg;
  std::string json_path;
  int batches = 15;
  bool correctness_only = false;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--dim" && i + 1 < argc) dim_mode = argv[++i];
    else if (arg == "--precision" && i + 1 < argc) precision = argv[++i];
    else if (arg == "--planner" && i + 1 < argc) planner = argv[++i];
    else if (arg == "--batches" && i + 1 < argc) batches = std::atoi(argv[++i]);
    else if (arg == "--shapes" && i + 1 < argc) shapes_arg = argv[++i];
    else if (arg == "--json" && i + 1 < argc) json_path = argv[++i];
    else if (arg == "--correctness") correctness_only = true;
    else {
      std::cerr << "Usage: " << argv[0]
                << " [--dim 2d|3d|both] [--precision fp32|fp64|both]"
                << " [--planner pretuned|measure] [--batches N]"
                << " [--shapes NxM,NxMxK] [--correctness] [--json FILE]\n";
      return 2;
    }
  }

  const uint32_t mofft_flags =
      (planner == "measure") ? MOFFT_FLAG_MEASURE : MOFFT_FLAG_PRETUNED;

  std::vector<Shape> shapes;
  if (!shapes_arg.empty()) {
    shapes = parse_shapes(shapes_arg);
  } else {
    if (dim_mode == "2d" || dim_mode == "both") {
      auto s2 = default_2d_shapes();
      shapes.insert(shapes.end(), s2.begin(), s2.end());
    }
    if (dim_mode == "3d" || dim_mode == "both") {
      auto s3 = default_3d_shapes();
      shapes.insert(shapes.end(), s3.begin(), s3.end());
    }
  }

  std::vector<BenchResult> all_results;
  std::printf("%-13s | %-4s | %-16s | %10s | %6s | %9s\n", "Shape", "Prec",
              "Implementation", "GFLOP/s", "CV(%)", "RelErr");
  for (const Shape &s : shapes) {
    if (precision == "fp32" || precision == "both") {
      auto r32 = run_shape_f32(s, mofft_flags, batches, correctness_only);
      for (const auto &r : r32) {
        const double med = median_of(r.seconds);
        std::printf("%-13s | %-4s | %-16s | %10.2f | %6.2f | %9.2e\n",
                    r.shape.c_str(), r.precision.c_str(),
                    r.implementation.c_str(), gflops_for(r.n, med),
                    cv_percent(r.seconds), r.rel_error);
        all_results.push_back(r);
      }
    }
    if (precision == "fp64" || precision == "both") {
      auto r64 = run_shape_f64(s, mofft_flags, batches, correctness_only);
      for (const auto &r : r64) {
        const double med = median_of(r.seconds);
        std::printf("%-13s | %-4s | %-16s | %10.2f | %6.2f | %9.2e\n",
                    r.shape.c_str(), r.precision.c_str(),
                    r.implementation.c_str(), gflops_for(r.n, med),
                    cv_percent(r.seconds), r.rel_error);
        all_results.push_back(r);
      }
    }
  }
  if (!json_path.empty() && !correctness_only) {
    write_json(json_path, planner, all_results);
    std::cout << "Wrote " << json_path << "\n";
  }
  return 0;
}

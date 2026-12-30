<h1 align="center">MoFFT</h1>

<p align="center">
<a href="https://ieeexplore.ieee.org/document/11706712"><img src="https://img.shields.io/badge/TPDS26-Paper-c2354f" alt="Paper in IEEE TPDS 2026"></a>
<a href="https://ieeexplore.ieee.org/document/10579263"><img src="https://img.shields.io/badge/IPDPS24-Paper-c2354f" alt="Paper at IEEE IPDPS 2024"></a>
<a href="https://ruge-zhang.github.io/MoFFT/"><img src="https://img.shields.io/badge/Website-Homepage-173c35" alt="MoFFT Website"></a>
<a href="#quick-start"><img src="https://img.shields.io/badge/Arm_SME-SME1_%7C_SME2-1f5fbf" alt="Arm SME1 and SME2"></a>
<a href="https://github.com/ruge-zhang/MoFFT/actions/workflows/ci.yml"><img src="https://github.com/ruge-zhang/MoFFT/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-0a2540" alt="Apache License 2.0"></a>
</p>

<p align="center">
<a href="https://ruge-zhang.github.io/MoFFT/"><b>Website</b></a> ·
<a href="https://ieeexplore.ieee.org/document/11706712">TPDS ’26 Paper</a> ·
<a href="https://ieeexplore.ieee.org/document/10579263">IPDPS ’24 Paper</a> ·
<a href="#news">News</a> ·
<a href="#performance">Performance</a> ·
<a href="#quick-start">Quick start</a> ·
<a href="docs/INSTALLATION.md">Documentation</a> ·
<a href="#citation">Citation</a>
</p>

<h3 align="center">Fast Fourier transforms, organized around the matrix engine.</h3>

Matrix-multiplication engines deliver far higher compute density and peak floating-point throughput than traditional 1D vector SIMD. On modern Arm CPUs, the **Scalable Matrix Extension (SME)** brings this matrix capability directly onto the core via 2D outer-product units, yet conventional CPU FFT libraries remain bound to scalar and vector SIMD pipelines and cannot exploit it. To unlock SME’s matrix throughput for FFTs, **MoFFT** reformulates 1D complex FFT butterflies into outer-product matrix computations and compiles target-tuned radix kernels for **Arm SME2** and **Arm SME1**.

- **Matrix-engine native.** Maps FFT butterflies directly onto SME outer-product units, reaching up to **125 GFLOP/s (FP32)** and **50 GFLOP/s (FP64)** single-core on Apple M5.
- **Compiler + runtime.** Automatically generates target-tuned radix kernels from a calibrated machine profile and composes cache-aware multi-stage plans.
- **Arm SME2 & SME1.** Supports **Arm SME2** on Apple Silicon (macOS / iOS arm64) and 512-bit **Arm SME1** on Linux AArch64.
- **Flexible planning.** Offers instant pre-tuned execution, bounded runtime measurement, and portable saved plan recipes.

Minimal C API lifecycle:

```c
#include <mofft.h>

mofft_plan_f64 *plan = mofft_plan_dft_1d_f64(
    1024, input, output, MOFFT_FORWARD, MOFFT_FLAG_PRETUNED);
mofft_execute_plan_f64(plan);
mofft_plan_destroy_f64(plan);
```

## News

- 🚀 **30 Dec 2026** Added opt-in **1D complex FFT support for Arm SME1** on Linux AArch64 (`-DMOFFT_SME1_PORT=ON`), covering FP32/FP64 kernel generation, 4-bank portfolios, plan recipes, and native calibration tools while keeping SME2 output identical.
- 📖 **Dec 2026** [MoFFT published in *IEEE Transactions on Parallel and Distributed Systems (TPDS)*](https://ieeexplore.ieee.org/document/11706712) (Vol. 37, No. 12, pp. 2659–2675).
- 📦 **20 Oct 2026** Released [MoFFT v0.4.0 Preview 1](https://github.com/ruge-zhang/MoFFT/releases/tag/v0.4.0-preview.1) for Apple M5 (`macOS arm64`) with a prepared source package, prebuilt static SDK, 4-bank `MEASURE` planning, and saved plan recipes, alongside the [project website](https://ruge-zhang.github.io/MoFFT/).

<details><summary>Earlier news</summary>

- 🔓 **16 Oct 2026** MoFFT kernel compiler and runtime open-sourced under the Apache License 2.0.
- 🎤 **May 2024** Foundational outer-product SME FFT design ([OpenFFT-SME](https://ieeexplore.ieee.org/document/10579263)) published at **IEEE IPDPS 2024**.

</details>

## Performance

<p align="center"><img src="assets/overall-m4-m5.png" width="100%" alt="MoFFT versus FFTW 3.3.11 single-core FP64 and FP32 C2C throughput on Apple M4 and Apple M5 across powers of two and non-powers of two."></p>

Single-thread, forward, out-of-place 1D complex FFT throughput on Apple M4 and Apple M5 versus FFTW 3.3.11 across 26 power-of-two and mixed-radix lengths (`169` to `759,375`).

[Calibration, tuning, and benchmark reproduction guide →](docs/REPRODUCING.md)

## Quick start

### macOS arm64 (Apple M4 / M5 · Arm SME2)

You need an Apple Silicon Mac with SME/SME2 (FP64 requires `FEAT_SME_F64F64`), Apple Clang 21+, CMake 3.24+, and Python 3.10+.

```bash
git clone https://github.com/ruge-zhang/MoFFT && cd MoFFT
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DMOFFT_BUILD_KERNEL_PORTFOLIO=ON
cmake --build build -j
ctest --test-dir build --output-on-failure
```

> Want to skip Python and kernel generation? Download the prepared [v0.4.0-preview.1 source package or prebuilt Apple M5 SDK](https://github.com/ruge-zhang/MoFFT/releases/tag/v0.4.0-preview.1).

### Linux AArch64 (512-bit Arm SME1 · opt-in)

You need Linux AArch64 with OS-enabled 512-bit SME (`FEAT_SME`, plus `FEAT_SME_F64F64` for FP64), Clang with `<arm_sme.h>` and `compiler-rt`, CMake 3.24+, and Python 3.10+.

```bash
git clone https://github.com/ruge-zhang/MoFFT && cd MoFFT
cmake -S . -B build-sme1 -DCMAKE_BUILD_TYPE=Release \
  -DMOFFT_SME1_PORT=ON -DMOFFT_BUILD_KERNEL_PORTFOLIO=ON \
  -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++
cmake --build build-sme1 -j
ctest --test-dir build-sme1 --output-on-failure
```

### Install and run the C example

```bash
cmake --install build --prefix "$PWD/install"
cmake -S examples/installed-consumer -B build-example -DCMAKE_PREFIX_PATH="$PWD/install"
cmake --build build-example && ./build-example/mofft_installed_consumer
```

| | Supported |
|---|---|
| **Transforms** | 1D complex-to-complex (C2C), forward (`MOFFT_FORWARD`) and inverse (`MOFFT_BACKWARD`), unnormalized |
| **Precisions & placement** | Single (`FP32`) and double (`FP64`, requires `FEAT_SME_F64F64`); in-place and out-of-place |
| **Lengths & radices** | Smooth lengths N ≥ 2 with prime factors in `{2, 3, 5, 7, 11, 13}`, lowered across 17 radix kernels (`2..16, 32, 64`) |
| **Targets** | **Arm SME2** on Apple Silicon (`macOS` / `iOS` arm64, default); **Arm SME1** (512-bit SVL) on Linux AArch64 (`-DMOFFT_SME1_PORT=ON`) |
| **Planning & recipes** | `MOFFT_FLAG_PRETUNED`, bounded `MOFFT_FLAG_MEASURE` over 4 kernel banks, `MOFFT_FLAG_WISDOM_ONLY`, and export/import plan recipes |

Not supported: real-to-complex (R2C/C2R) transforms, multidimensional (2D/3D) transforms, or drop-in FFTW ABI compatibility.

Next: [Install & C API guide](docs/INSTALLATION.md) · [Planning policies & saved recipes](docs/BINARY_DISTRIBUTION.md) · [Reproduction & calibration](docs/REPRODUCING.md) · [C consumer example](examples/consumer/main.c)

## Citation

If you use MoFFT in your research, please cite our papers:

```bibtex
@article{zhang2026mofft,
  author  = {Ruge Zhang and Haipeng Jia and Xiang Zhao and Yunquan Zhang and Zhihao Li and Yibo Wang},
  title   = {{MoFFT}: Matrix-Oriented {FFT} Optimization Leveraging Outer-Product Operations on {ARM SME CPUs}},
  journal = {IEEE Transactions on Parallel and Distributed Systems},
  year    = {2026},
  volume  = {37},
  number  = {12},
  pages   = {2659--2675},
  month   = dec,
  doi     = {10.1109/TPDS.2026.3737077},
  url     = {https://ieeexplore.ieee.org/document/11706712}
}

@inproceedings{zhang2024openfftsme,
  author    = {Ruge Zhang and Haipeng Jia and Yunquan Zhang and Baicheng Yan and Penghao Ma and Long Wang and Wenxuan Zhao},
  title     = {{OpenFFT-SME}: An Efficient Outer Product Pattern {FFT} Library on {ARM SME CPUs}},
  booktitle = {2024 IEEE International Parallel and Distributed Processing Symposium (IPDPS)},
  year      = {2024},
  pages     = {938--949},
  publisher = {IEEE},
  doi       = {10.1109/IPDPS57955.2024.00088},
  url       = {https://ieeexplore.ieee.org/document/10579263}
}
```

## Community and license

[Issues](https://github.com/ruge-zhang/MoFFT/issues) ·
[Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) ·
[Changelog](CHANGELOG.md).
Licensed under [Apache License 2.0](LICENSE).

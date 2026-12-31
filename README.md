<p align="center">
  <img src="assets/logo-row.svg" width="100%" alt="MoFFT — Matrix-Oriented Fast Fourier Transforms">
</p>

<p align="center">
<a href="https://ieeexplore.ieee.org/document/11706712"><img src="https://img.shields.io/badge/TPDS26-Paper-3B5BDB" alt="Paper in IEEE TPDS 2026"></a>
<a href="https://ieeexplore.ieee.org/document/10579263"><img src="https://img.shields.io/badge/IPDPS24-Paper-3B5BDB" alt="Paper at IEEE IPDPS 2024"></a>
<a href="https://ruge-zhang.github.io/MoFFT/"><img src="https://img.shields.io/badge/Website-Homepage-334155" alt="MoFFT Website"></a>
<a href="#quick-start"><img src="https://img.shields.io/badge/Arm_SME-SME1_%7C_SME2-4F46E5" alt="Arm SME1 and SME2"></a>
<a href="https://github.com/ruge-zhang/MoFFT/actions/workflows/ci.yml"><img src="https://github.com/ruge-zhang/MoFFT/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-334155" alt="Apache License 2.0"></a>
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

Matrix-multiplication engines deliver far higher compute density and peak floating-point throughput than traditional 1D vector SIMD. On modern Arm CPUs, the **Scalable Matrix Extension (SME)** brings this matrix capability directly onto the core via 2D outer-product units, yet conventional CPU FFT libraries remain bound to scalar and vector SIMD pipelines and cannot exploit it. **MoFFT** reformulates 1D, 2D, and 3D complex FFTs around outer-product matrix computations and compiles target-tuned radix kernels for **Arm SME2** (Apple M4 / M5, up to **125 GFLOP/s** single-core) and **Arm SME1** (Linux AArch64 / Kunpeng 920F, up to **11.7×** over FFTW).

## News

- ✨ **30 Dec 2026** Added FFTW-style **2D, 3D, and N-D complex FFTs** (`mofft_plan_dft_2d_*`, `mofft_plan_dft_3d_*`, `mofft_plan_dft_*`).
- 🚀 **30 Dec 2026** Added opt-in **Arm SME1 support** on Linux AArch64 (`-DMOFFT_SME1_PORT=ON`).
- 📖 **Dec 2026** [MoFFT published in *IEEE Transactions on Parallel and Distributed Systems (TPDS)*](https://ieeexplore.ieee.org/document/11706712) (Vol. 37, No. 12, pp. 2659–2675).
- 📦 **20 Oct 2026** Released [MoFFT v0.4.0 Preview 1](https://github.com/ruge-zhang/MoFFT/releases/tag/v0.4.0-preview.1) for Apple M5 (`macOS arm64`) with a prepared source package, prebuilt static SDK, 4-bank `MEASURE` planning, and saved plan recipes, alongside the [project website](https://ruge-zhang.github.io/MoFFT/).

<details><summary>Earlier news</summary>

- 🔓 **16 Oct 2026** MoFFT kernel compiler and runtime open-sourced under the Apache License 2.0.
- 🎤 **May 2024** Foundational outer-product SME FFT design ([OpenFFT-SME](https://ieeexplore.ieee.org/document/10579263)) published at **IEEE IPDPS 2024**.

</details>

## Performance

### 1D Complex FFT (Apple M4, Apple M5, and Kunpeng 920F)

<p align="center"><img src="assets/overall-1d.png" width="100%" alt="MoFFT versus FFTW 3.3.11 single-core 1D FP64 and FP32 C2C throughput on Apple M4, Apple M5, and Kunpeng 920F across powers of two and non-powers of two."></p>

### 2D & 3D Complex FFT (Kunpeng 920F)

<p align="center"><img src="assets/overall-2d-3d.png" width="100%" alt="MoFFT versus FFTW 3.3.11 single-core 2D and 3D FP64 and FP32 C2C throughput on Kunpeng 920F across powers of two and non-powers of two."></p>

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

### Minimal C API example

```c
#include <mofft.h>

mofft_plan_f64 *plan_1d = mofft_plan_dft_1d_f64(
    1024, input, output, MOFFT_FORWARD, MOFFT_FLAG_PRETUNED);
mofft_plan_f64 *plan_3d = mofft_plan_dft_3d_f64(
    32, 32, 32, input3d, output3d, MOFFT_FORWARD, MOFFT_FLAG_MEASURE);
mofft_execute_plan_f64(plan_3d);
mofft_plan_destroy_f64(plan_3d);
```

### Install and run the C example

```bash
cmake --install build --prefix "$PWD/install"
cmake -S examples/installed-consumer -B build-example -DCMAKE_PREFIX_PATH="$PWD/install"
cmake --build build-example && ./build-example/mofft_installed_consumer
```

| | Supported |
|---|---|
| **Transforms** | 1D, 2D, 3D, and N-D (up to rank 8, row-major) complex-to-complex (C2C), forward (`MOFFT_FORWARD`) and inverse (`MOFFT_BACKWARD`), unnormalized |
| **Precisions & placement** | Single (`FP32`) and double (`FP64`, requires `FEAT_SME_F64F64`); in-place and out-of-place |
| **Lengths & radices** | Smooth lengths N ≥ 2 per axis (or 1 in N-D) with prime factors in `{2, 3, 5, 7, 11, 13}`, lowered across 17 radix kernels (`2..16, 32, 64`) |
| **Targets** | **Arm SME2** on Apple Silicon (`macOS` / `iOS` arm64, default); **Arm SME1** (512-bit SVL) on Linux AArch64 (`-DMOFFT_SME1_PORT=ON`) |
| **Planning & recipes** | `MOFFT_FLAG_PRETUNED`, bounded `MOFFT_FLAG_MEASURE` over 4 kernel banks, `MOFFT_FLAG_WISDOM_ONLY`, and export/import plan recipes |

Not supported: real-to-complex (R2C/C2R) transforms or drop-in FFTW ABI compatibility.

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

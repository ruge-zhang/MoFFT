from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys


def disassemble(path: Path, objdump: str | None = None) -> str:
    if objdump:
        cmd = [objdump, "-d", str(path)]
    elif sys.platform == "darwin":
        cmd = ["xcrun", "llvm-objdump", "-d", str(path)]
    else:
        tool = shutil.which("llvm-objdump") or shutil.which("objdump")
        if not tool:
            raise SystemExit("no llvm-objdump or objdump binary found")
        cmd = [tool, "-d", str(path)]
    return subprocess.run(cmd, check=True, text=True, capture_output=True).stdout


def require(text: str, pattern: str, description: str) -> int:
    count = len(re.findall(pattern, text, re.MULTILINE))
    if count == 0:
        raise SystemExit(f"missing code-generation feature: {description}")
    return count


def forbid(text: str, pattern: str, description: str) -> None:
    if re.search(pattern, text, re.MULTILINE):
        raise SystemExit(f"unsupported code-generation feature: {description}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify that generated kernels match the target SME/SME2 ISA")
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--microbench", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--objdump", default="")
    args = parser.parse_args()
    objdump = args.objdump or None
    kernels = disassemble(args.archive, objdump)
    micro = disassemble(args.microbench, objdump)
    manifest = json.loads(args.manifest.read_text())
    if any(selection["schedule"]["spills"] for selection in manifest["selections"]):
        raise SystemExit("selected schedule contains modeled vector spills")
    selected_widths = {
        (selection["precision"], selection["matrix_vg_width"])
        for selection in manifest["selections"]
        if selection["stage"] == "other"
    }
    if any(not selection.get("broadcast_emission_sha256")
           for selection in manifest["selections"]
           if selection["stage"] == "other"):
        raise SystemExit("missing specialized repeated-twiddle broadcast kernel")
    if any(not selection.get("direct_broadcast_emission_sha256")
           for selection in manifest["selections"]
           if selection["stage"] == "other"):
        raise SystemExit("missing direct-input/broadcast other-stage kernel")
    # Keep layout conversion and generated kernels inside the supported
    # contiguous-load subset until calibration proves otherwise.
    forbid(kernels, r"\bld1[wd]\b[^\n]*\[[^\]]*,\s*z\d+",
           "streaming-SVE gather load")
    if manifest.get("sme1_port"):
        forbid(kernels, r"\bfmla\s+za\.[sd]\[[^\n]*vgx[24]",
               "SME2 multi-vector matrix FMA in SME1 build")
        forbid(kernels, r"\bld1[wd]\s+\{\s*z\d+\.[sd],\s*z\d+\.[sd]",
               "SME2 multi-vector grouped load in SME1 build")
        result = {
            "fmopa": require(kernels, r"\bfmopa\s+za", "FMOPA"),
            "fp32_vertical_za_read": require(
                kernels, r"\bmov\s+z\d+\.s[^\n]*za\d+v\.s",
                "FP32 vertical ZA read"),
            "fp64_vertical_za_read": require(
                kernels, r"\bmov\s+z\d+\.d[^\n]*za\d+v\.d",
                "FP64 vertical ZA read"),
            "fp32_horizontal_za_read": require(
                kernels, r"\bmov\s+z\d+\.s[^\n]*za\d+h\.s",
                "FP32 horizontal ZA read"),
            "fp64_horizontal_za_read": require(
                kernels, r"\bmov\s+z\d+\.d[^\n]*za\d+h\.d",
                "FP64 horizontal ZA read"),
        }
        print(json.dumps(result, indent=2, sort_keys=True))
        return
    result = {
        "fp32_fmla_m_vg4_probe": require(
            micro, r"\bfmla\s+za\.s\[[^\n]*vgx4", "FP32 FMLA-M VG4 probe"),
        "fp64_fmla_m_vg4_probe": require(
            micro, r"\bfmla\s+za\.d\[[^\n]*vgx4", "FP64 FMLA-M VG4 probe"),
        "fp32_fmla_m_vg2_probe": require(
            micro, r"\bfmla\s+za\.s\[[^\n]*vgx2", "FP32 FMLA-M VG2 probe"),
        "fp64_fmla_m_vg2_probe": require(
            micro, r"\bfmla\s+za\.d\[[^\n]*vgx2", "FP64 FMLA-M VG2 probe"),
        "grouped_fp64_load": require(
            kernels, r"\bld1d\s+\{\s*z\d+\.d,\s*z\d+\.d\s*\},\s*pn",
            "two-vector FP64 coefficient load"),
        "fmopa": require(kernels, r"\bfmopa\s+za", "FMOPA"),
        "fp32_vertical_za_read": require(
            kernels, r"\bmov\s+z\d+\.s[^\n]*za\d+v\.s",
            "FP32 vertical ZA read"),
        "fp64_vertical_za_read": require(
            kernels, r"\bmov\s+z\d+\.d[^\n]*za\d+v\.d",
            "FP64 vertical ZA read"),
    }
    for precision, suffix in (("fp32", "s"), ("fp64", "d")):
        for width in (2, 4):
            if (precision, width) in selected_widths:
                result[f"selected_{precision}_fmla_m_vg{width}"] = require(
                    kernels, rf"\bfmla\s+za\.{suffix}\[[^\n]*vgx{width}",
                    f"selected {precision.upper()} FMLA-M VG{width} kernel")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

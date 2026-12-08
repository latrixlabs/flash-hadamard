from __future__ import annotations

import base64
import hashlib
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
import warnings
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from packaging.version import parse as parse_version
from setuptools import Extension, find_packages, setup
try:
    from setuptools.command.bdist_wheel import bdist_wheel as _bdist_wheel
except ImportError:
    from wheel.bdist_wheel import bdist_wheel as _bdist_wheel

ROOT = Path(__file__).resolve().parent
PACKAGE_NAME = "flash-hadamard"
DIST_NAME = "flash_hadamard"
PACKAGE_VERSION = "0.5.0.post3"
# Post-releases (.postN) reuse prebuilt wheels from the underlying X.Y.Z GitHub Release.
WHEEL_BASE_VERSION = re.sub(r"\.post\d+$", "", PACKAGE_VERSION)

BASE_WHEEL_URL = os.environ.get(
    "FLASH_HADAMARD_WHEEL_URL_BASE",
    "https://github.com/latrixlabs/flash-hadamard/releases/download/{tag_name}/{wheel_name}",
)

FORCE_BUILD = os.environ.get("FLASH_HADAMARD_FORCE_BUILD", "0").strip().lower() in ("1", "true", "yes")
SKIP_CUDA_BUILD = os.environ.get("FLASH_HADAMARD_SKIP_CUDA_BUILD", "0").strip().lower() in ("1", "true", "yes")

# Commands that only inspect metadata / build an sdist and never need nvcc or torch.
_METADATA_ONLY_COMMANDS = {"sdist", "egg_info", "dist_info", "clean", "--version", "--name", "--help"}
_BUILD_COMMANDS = {
    "build",
    "build_ext",
    "build_py",
    "bdist",
    "bdist_wheel",
    "develop",
    "editable_wheel",
    "install",
}


def _is_metadata_only_argv(argv: list[str]) -> bool:
    if SKIP_CUDA_BUILD:
        return True
    args = argv[1:]
    if not args:
        return False
    if any(arg in _BUILD_COMMANDS for arg in args):
        return False
    return any(arg in _METADATA_ONLY_COMMANDS for arg in args)


_IS_SDIST_OR_META = _is_metadata_only_argv(sys.argv)


def _detect_nvcc_version() -> tuple[int, int] | None:
    """Return installed nvcc (major, minor) version, or None if nvcc is unavailable."""
    cuda_home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    candidates = []
    if cuda_home:
        candidates.append(str(Path(cuda_home) / "bin" / "nvcc"))
    nvcc_on_path = shutil.which("nvcc")
    if nvcc_on_path:
        candidates.append(nvcc_on_path)
    candidates.append("/usr/local/cuda/bin/nvcc")

    for nvcc_bin in candidates:
        if not nvcc_bin or not Path(nvcc_bin).is_file():
            continue
        try:
            out = subprocess.check_output([nvcc_bin, "--version"], text=True, stderr=subprocess.STDOUT)
        except Exception:
            continue
        m = re.search(r"release\s+(\d+)\.(\d+)", out)
        if m:
            return int(m.group(1)), int(m.group(2))
    return None


def filter_archs_for_cuda(requested: list[str], nvcc_ver: tuple[int, int] | None) -> list[str]:
    """Filter requested SM architectures to those supported by the installed CUDA toolkit.

    Toolkit minimums:
      - sm_80, sm_86, sm_89, sm_90a : CUDA >= 12.0
      - sm_100a, sm_120a            : CUDA >= 12.8
      - sm_121a (DGX Spark GB10)    : CUDA >= 12.9
      - sm_103a (B300 / GB300)      : CUDA >= 13.0
    """
    if nvcc_ver is None:
        return list(requested)

    kept: list[str] = []
    dropped: list[tuple[str, str]] = []
    for arch in requested:
        if arch == "103a" and nvcc_ver < (13, 0):
            dropped.append((arch, "CUDA >= 13.0"))
        elif arch == "121a" and nvcc_ver < (12, 9):
            dropped.append((arch, "CUDA >= 12.9"))
        elif arch in ("100a", "120a") and nvcc_ver < (12, 8):
            dropped.append((arch, "CUDA >= 12.8"))
        elif arch in ("89", "90a") and nvcc_ver < (12, 0):
            dropped.append((arch, "CUDA >= 12.0"))
        else:
            kept.append(arch)

    if dropped:
        summary = ", ".join(f"{a} (needs {req})" for a, req in dropped)
        warnings.warn(
            f"flash-hadamard: CUDA {nvcc_ver[0]}.{nvcc_ver[1]} does not support [{summary}]; "
            f"building for {kept}.",
            stacklevel=2,
        )
    if not kept:
        raise RuntimeError(
            f"None of the requested FLASH_HADAMARD_ARCHS={requested} are supported by "
            f"nvcc {nvcc_ver[0]}.{nvcc_ver[1]}."
        )
    return kept


def build_arch_dir_map(requested_archs: list[str], nvcc_ver: tuple[int, int] | None) -> dict[str, tuple[str, str, list[str]]]:
    """Build per-architecture directory, macro, and -gencode map honoring CUDA version."""
    # Family-specific PTX targets (compute_100f / 103f / 120f / 121f) require CUDA >= 13.0.
    has_family_ptx = nvcc_ver is None or nvcc_ver >= (13, 0)

    def _blackwell_flags(sm: str) -> list[str]:
        flags = ["-gencode", f"arch=compute_{sm},code=sm_{sm}"]
        if has_family_ptx:
            fam = sm[:-1] + "f"
            flags.extend(["-gencode", f"arch=compute_{fam},code=compute_{fam}"])
        return flags

    arch_map: dict[str, tuple[str, str, list[str]]] = {
        "80": ("sm80", "FHAD_ENABLE_SM80", ["-gencode", "arch=compute_80,code=sm_80"]),
        "86": ("sm86", "FHAD_ENABLE_SM86", ["-gencode", "arch=compute_86,code=sm_86"]),
        "89": ("sm89", "FHAD_ENABLE_SM89", ["-gencode", "arch=compute_89,code=sm_89"]),
        "90a": ("sm90a", "FHAD_ENABLE_SM90A", ["-gencode", "arch=compute_90a,code=sm_90a"]),
        "120a": ("sm120a", "FHAD_ENABLE_SM120A", _blackwell_flags("120a")),
        "121a": ("sm121a", "FHAD_ENABLE_SM121A", _blackwell_flags("121a")),
        "100a": ("sm100a", "FHAD_ENABLE_SM100A", _blackwell_flags("100a")),
        "103a": ("sm103a", "FHAD_ENABLE_SM103A", _blackwell_flags("103a")),
    }

    sm8x_targets = [a for a in ("80", "86", "89") if a in requested_archs]
    if sm8x_targets:
        arch_map["80"] = (
            "sm80",
            "FHAD_ENABLE_SM80",
            [flag for t in sm8x_targets for flag in ("-gencode", f"arch=compute_{t},code=sm_{t}")],
        )

    if "121a" in requested_archs and "120a" in requested_archs:
        flags = [
            "-gencode", "arch=compute_120a,code=sm_120a",
            "-gencode", "arch=compute_121a,code=sm_121a",
        ]
        if has_family_ptx:
            flags.extend(["-gencode", "arch=compute_120f,code=compute_120f"])
        arch_map["120a"] = ("sm120a", "FHAD_ENABLE_SM120A", flags)
    elif "121a" in requested_archs:
        arch_map["120a"] = ("sm120a", "FHAD_ENABLE_SM120A", _blackwell_flags("121a"))

    if "103a" in requested_archs and "100a" in requested_archs:
        flags = [
            "-gencode", "arch=compute_100a,code=sm_100a",
            "-gencode", "arch=compute_103a,code=sm_103a",
        ]
        if has_family_ptx:
            flags.extend(["-gencode", "arch=compute_100f,code=compute_100f"])
        arch_map["100a"] = ("sm100a", "FHAD_ENABLE_SM100A", flags)
    elif "103a" in requested_archs:
        arch_map["100a"] = ("sm100a", "FHAD_ENABLE_SM100A", _blackwell_flags("103a"))

    return arch_map


def _get_platform_tag() -> str:
    sys_name = platform.system().lower()
    machine = platform.machine().lower()
    if sys_name == "linux":
        if machine in ("x86_64", "amd64"):
            return "linux_x86_64"
        if machine in ("aarch64", "arm64"):
            return "linux_aarch64"
    return f"{sys_name}_{machine}"


def _compute_wheel_tag(torch_mod) -> tuple[str, str, str] | None:
    """Return (wheel_tag, py_tag, platform_tag) for the current Python/PyTorch/CUDA env."""
    if not torch_mod.version.cuda:
        return None
    cuda_ver = parse_version(torch_mod.version.cuda)
    if cuda_ver.major not in (12, 13):
        return None
    torch_ver = parse_version(torch_mod.__version__)
    torch_short = f"{torch_ver.major}.{torch_ver.minor}"
    cxx11_abi = str(bool(torch_mod._C._GLIBCXX_USE_CXX11_ABI)).lower()
    py_tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    plat_tag = _get_platform_tag()
    if plat_tag not in ("linux_x86_64", "linux_aarch64"):
        return None
    wheel_tag = f"cu{cuda_ver.major}torch{torch_short}cxx11abi{cxx11_abi}"
    return wheel_tag, py_tag, plat_tag


def _collect_python_overlay(overlay_root: Path | None) -> dict[str, bytes]:
    """Collect pure-Python package sources from overlay_root to layer over a base wheel."""
    if overlay_root is None:
        return {}
    pkg_dir = overlay_root / DIST_NAME
    if not pkg_dir.is_dir():
        return {}
    files: dict[str, bytes] = {}
    for path in sorted(pkg_dir.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        rel = path.relative_to(overlay_root).as_posix()
        files[rel] = path.read_bytes()
    return files


def repackage_wheel_version(
    src_whl: str,
    dst_whl: str,
    target_version: str,
    overlay_root: Path | None = None,
) -> None:
    """Rewrite a wheel's .dist-info version, optionally overlay pure-Python files, and rebuild RECORD."""
    target_dist_info = f"{DIST_NAME}-{target_version}.dist-info/"
    overlay_files = _collect_python_overlay(overlay_root)
    records: list[str] = []
    seen_names: set[str] = set()
    with zipfile.ZipFile(src_whl, "r") as zin, zipfile.ZipFile(dst_whl, "w") as zout:
        src_dist_info = next(
            (name.split("/", 1)[0] + "/" for name in zin.namelist() if ".dist-info/" in name),
            None,
        )
        if src_dist_info is None or (src_dist_info == target_dist_info and not overlay_files):
            shutil.copyfile(src_whl, dst_whl)
            return

        for info in zin.infolist():
            name = info.filename
            if name.endswith(".dist-info/RECORD"):
                continue
            if name in overlay_files:
                data = overlay_files[name]
            else:
                data = zin.read(name)
            if name.startswith(src_dist_info):
                rel = name[len(src_dist_info):]
                name = target_dist_info + rel
                if rel == "METADATA":
                    text = data.decode("utf-8")
                    text = re.sub(r"^Version: .+$", f"Version: {target_version}", text, count=1, flags=re.MULTILINE)
                    data = text.encode("utf-8")
            out_info = zipfile.ZipInfo(name, date_time=info.date_time)
            out_info.compress_type = info.compress_type
            out_info.external_attr = info.external_attr
            zout.writestr(out_info, data)
            seen_names.add(name)
            digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode("ascii")
            records.append(f"{name},sha256={digest},{len(data)}")

        for rel_name, data in overlay_files.items():
            if rel_name in seen_names:
                continue
            out_info = zipfile.ZipInfo(rel_name, date_time=(2026, 1, 1, 0, 0, 0))
            out_info.compress_type = zipfile.ZIP_DEFLATED
            out_info.external_attr = 0o644 << 16
            zout.writestr(out_info, data)
            digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode("ascii")
            records.append(f"{rel_name},sha256={digest},{len(data)}")

        record_name = target_dist_info + "RECORD"
        records.append(f"{record_name},,")
        zout.writestr(record_name, ("\n".join(records) + "\n").encode("utf-8"))


def retag_wheel_for_release(src_whl: str, out_dir: str, torch_mod) -> str:
    """Retag a built base wheel into the canonical +cuXtorchYcxx11abiZ release wheel filename."""
    info = _compute_wheel_tag(torch_mod)
    if info is None:
        raise RuntimeError("Cannot determine CUDA/PyTorch wheel tag for release retagging.")
    wheel_tag, py_tag, plat_tag = info
    target_version = f"{WHEEL_BASE_VERSION}+{wheel_tag}"
    out_name = f"{DIST_NAME}-{target_version}-{py_tag}-{py_tag}-{plat_tag}.whl"
    os.makedirs(out_dir, exist_ok=True)
    dst_whl = os.path.join(out_dir, out_name)
    repackage_wheel_version(src_whl, dst_whl, target_version)
    return dst_whl


def get_wheel_url(torch_mod) -> tuple[str, str] | None:
    """Return (download_url, remote_wheel_filename) matching the installed environment."""
    info = _compute_wheel_tag(torch_mod)
    if info is None:
        return None
    wheel_tag, py_tag, plat_tag = info
    wheel_filename = f"{DIST_NAME}-{WHEEL_BASE_VERSION}+{wheel_tag}-{py_tag}-{py_tag}-{plat_tag}.whl"
    wheel_url = BASE_WHEEL_URL.format(
        tag_name=f"v{WHEEL_BASE_VERSION}",
        wheel_name=urllib.parse.quote(wheel_filename),
    )
    return wheel_url, wheel_filename


def _resolve_requested_archs(torch_mod, nvcc_ver: tuple[int, int] | None) -> list[str]:
    raw = os.environ.get("FLASH_HADAMARD_ARCHS") or os.environ.get("FLASH_HADAMARD_ARCH") or "auto"
    raw = raw.strip()
    if raw.lower() == "auto":
        found: list[str] = []
        if torch_mod.cuda.is_available():
            cap_to_arch = {
                (8, 0): "80",
                (8, 6): "86",
                (8, 9): "89",
                (9, 0): "90a",
                (10, 0): "100a",
                (10, 3): "103a",
                (12, 0): "120a",
                (12, 1): "121a",
            }
            for dev in range(torch_mod.cuda.device_count()):
                cap = tuple(torch_mod.cuda.get_device_capability(dev))
                if cap in cap_to_arch:
                    found.append(cap_to_arch[cap])
        if not found:
            found = ["90a"]
        return filter_archs_for_cuda(list(dict.fromkeys(found)), nvcc_ver)

    archs = [tok.strip().lower() for tok in re.split(r"[;,\s]+", raw) if tok.strip()]
    alias_map = {
        "80": "80", "80a": "80",
        "86": "86", "86a": "86",
        "89": "89", "89a": "89",
        "90": "90a", "90a": "90a",
        "120": "120a", "120a": "120a", "120f": "120a",
        "121": "121a", "121a": "121a", "121f": "121a",
        "100": "100a", "100a": "100a", "100f": "100a",
        "103": "103a", "103a": "103a", "103f": "103a",
    }
    normalized: list[str] = []
    for a in archs:
        if a not in alias_map:
            raise ValueError(f"Unsupported architecture in FLASH_HADAMARD_ARCHS: {a!r}")
        normalized.append(alias_map[a])
    return filter_archs_for_cuda(list(dict.fromkeys(normalized)), nvcc_ver)


def _discover_include_dirs() -> list[str]:
    incs = [
        str(ROOT / "cpp" / "include"),
        str(ROOT / "cpp" / "flash_hadamard"),
        str(ROOT / "cpp" / "flash_hadamard" / "kernels"),
    ]
    cuda_home = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda"))
    cutlass_env = os.environ.get("CUTLASS_INCLUDE_DIR", "").strip()
    candidates = [
        Path(cutlass_env) if cutlass_env else None,
        ROOT / "third_party" / "cutlass" / "include",
        Path("/opt/pytorch/pytorch/third_party/cutlass/include"),
        Path("/usr/local/include/cutlass"),
        cuda_home / "targets" / "x86_64-linux" / "include" / "cccl",
        cuda_home / "targets" / "sbsa-linux" / "include" / "cccl",
        Path("/usr/local/cuda-13.5/targets/x86_64-linux/include/cccl"),
        Path("/usr/local/cuda-13.4/targets/sbsa-linux/include/cccl"),
    ]
    for candidate in candidates:
        if candidate is not None and candidate.is_dir() and str(candidate) not in incs:
            incs.append(str(candidate))
    return incs


def _strip_gencode_flags(flags: list[str]) -> list[str]:
    out: list[str] = []
    i = 0
    while i < len(flags):
        tok = flags[i]
        if tok in ("-gencode", "--generate-code", "-arch", "--gpu-architecture", "-code", "--gpu-code"):
            i += 2
            continue
        if tok.startswith(("-gencode=", "--generate-code=", "-arch=", "--gpu-architecture=")):
            i += 1
            continue
        out.append(tok)
        i += 1
    return out


def _build_ext_modules_and_cmdclass():
    if _IS_SDIST_OR_META:
        return [], {}

    try:
        import torch
        from torch.utils.cpp_extension import BuildExtension, CUDAExtension
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch is required to build or install flash-hadamard.\n"
            "Install a CUDA build of PyTorch first, then run:\n"
            "  pip install --no-build-isolation flash-hadamard"
        ) from exc

    def _prepare_source_build():
        nvcc_ver = _detect_nvcc_version()
        requested_archs = _resolve_requested_archs(torch, nvcc_ver)
        enabled_archs = list(dict.fromkeys(
            requested_archs
            + (["80"] if ("86" in requested_archs or "89" in requested_archs) else [])
            + (["100a"] if "103a" in requested_archs else [])
            + (["120a"] if "121a" in requested_archs else [])
        ))
        arch_dir_map = build_arch_dir_map(requested_archs, nvcc_ver)
        enable_defs = [f"-D{arch_dir_map[a][1]}" for a in enabled_archs]
        base_archs = list(dict.fromkeys(re.sub(r"[af]$", "", a) for a in requested_archs))
        common_gencodes = [
            flag for b in base_archs for flag in ("-gencode", f"arch=compute_{b},code=sm_{b}")
        ]

        def _discover_sources() -> list[str]:
            sources = [
                str((ROOT / "cpp" / "flash_hadamard" / "thop" / "hadamardOp.cpp").relative_to(ROOT)),
                str((ROOT / "cpp" / "flash_hadamard" / "kernels" / "dispatch.cu").relative_to(ROOT)),
            ]
            kernels_dir = ROOT / "cpp" / "flash_hadamard" / "kernels"
            active_subdirs = ["common"] + [arch_dir_map[a][0] for a in enabled_archs]
            for sub in active_subdirs:
                sub_dir = kernels_dir / sub
                if not sub_dir.is_dir():
                    continue
                for ext in ("*.cu", "*.cpp"):
                    for path in sorted(sub_dir.glob(ext)):
                        sources.append(str(path.relative_to(ROOT)))
            return sources

        def _gencodes_for_source(src: str) -> list[str]:
            norm = src.replace("\\", "/")
            for _, (subdir, _, gencodes) in arch_dir_map.items():
                if f"/kernels/{subdir}/" in norm or norm.startswith(f"cpp/flash_hadamard/kernels/{subdir}/"):
                    return gencodes
            return common_gencodes

        nvcc_threads = os.environ.get("FLASH_HADAMARD_NVCC_THREADS", "16")
        base_nvcc_flags = [
            "-O3",
            "-std=c++20",
            "-U__CUDA_NO_HALF_OPERATORS__",
            "-U__CUDA_NO_HALF_CONVERSIONS__",
            "-U__CUDA_NO_BFLOAT16_OPERATORS__",
            "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
            "-U__CUDA_NO_BFLOAT162_OPERATORS__",
            "-U__CUDA_NO_BFLOAT162_CONVERSIONS__",
            "--expt-relaxed-constexpr",
            "--expt-extended-lambda",
            "--ptxas-options=-v",
            "-lineinfo",
            "--threads",
            nvcc_threads,
            *enable_defs,
        ]

        include_dirs = _discover_include_dirs()

        try:
            cuda_ext = CUDAExtension(
                name="flash_hadamard._C",
                sources=_discover_sources(),
                include_dirs=include_dirs,
                extra_compile_args={
                    "cxx": ["-O3", "-std=c++20", *enable_defs],
                    "nvcc": base_nvcc_flags,
                },
                libraries=["cuda"],
            )
        except OSError as exc:
            if "CUDA_HOME" in str(exc):
                raise OSError(
                    f"{exc}\n"
                    "Building flash-hadamard from source requires the NVIDIA CUDA Toolkit (nvcc / CUDA_HOME).\n"
                    "If you do not have the CUDA Toolkit installed, install a prebuilt wheel matching your "
                    f"Python, PyTorch, and CUDA versions from:\n"
                    f"  https://github.com/latrixlabs/flash-hadamard/releases/tag/v{WHEEL_BASE_VERSION}"
                ) from exc
            raise

        return cuda_ext, enabled_archs, base_archs, include_dirs, _gencodes_for_source

    class MultiArchBuildExtension(BuildExtension):
        """Per-TU -gencode CUDA compiler wrapper with parallel TU compilation.

        Materializes CUDAExtension lazily so `bdist_wheel` can fetch a matching
        prebuilt wheel without requiring CUDA_HOME or nvcc to be installed.
        """

        def build_extensions(self) -> None:
            cuda_ext, enabled_archs, base_archs, include_dirs, _gencodes_for_source = (
                _prepare_source_build()
            )
            if self.extensions:
                target = self.extensions[0]
                for key, value in vars(cuda_ext).items():
                    setattr(target, key, value)
            else:
                self.extensions = [cuda_ext]
                self.distribution.ext_modules = self.extensions

            if "90a" in enabled_archs:
                has_cute = any(
                    (Path(inc) / "cute" / "arch" / "mma_sm90_gmma.hpp").is_file()
                    for inc in include_dirs
                )
                if not has_cute:
                    raise RuntimeError(
                        "Hopper (sm_90a) kernels require CUTLASS / CuTe headers "
                        "(cute/arch/mma_sm90_gmma.hpp).\n"
                        "Clone NVIDIA/cutlass and set CUTLASS_INCLUDE_DIR=/path/to/cutlass/include, "
                        "or build without sm_90a via FLASH_HADAMARD_ARCHS."
                    )

            orig_compile = self.compiler._compile
            orig_compile_driver = self.compiler.compile

            def _per_tu_compile(obj, src, ext, cc_args, extra_postargs, pp_opts):
                if str(src).endswith(".cu"):
                    if isinstance(extra_postargs, dict):
                        post = dict(extra_postargs)
                        nvcc_args = _strip_gencode_flags(list(post.get("nvcc", [])))
                        nvcc_args.extend(_gencodes_for_source(str(src)))
                        post["nvcc"] = nvcc_args
                        return orig_compile(obj, src, ext, cc_args, post, pp_opts)
                    nvcc_args = _strip_gencode_flags(list(extra_postargs or []))
                    nvcc_args.extend(_gencodes_for_source(str(src)))
                    return orig_compile(obj, src, ext, cc_args, nvcc_args, pp_opts)
                return orig_compile(obj, src, ext, cc_args, extra_postargs, pp_opts)

            max_jobs_env = os.environ.get("MAX_JOBS", "").strip()
            max_jobs = int(max_jobs_env) if max_jobs_env.isdigit() and int(max_jobs_env) > 0 else min(os.cpu_count() or 1, 8)

            def _parallel_compile(
                sources,
                output_dir=None,
                macros=None,
                include_dirs=None,
                debug=0,
                extra_preargs=None,
                extra_postargs=None,
                depends=None,
            ):
                if max_jobs <= 1 or len(sources) <= 1:
                    return orig_compile_driver(
                        sources, output_dir, macros, include_dirs, debug, extra_preargs, extra_postargs, depends
                    )
                macros, objects, extra_postargs, pp_opts, build = self.compiler._setup_compile(
                    output_dir, macros, include_dirs, sources, depends, extra_postargs
                )
                cc_args = self.compiler._get_cc_args(pp_opts, debug, extra_preargs)

                def _compile_one(obj):
                    src, ext = build[obj]
                    self.compiler._compile(obj, src, ext, cc_args, extra_postargs, pp_opts)

                with ThreadPoolExecutor(max_workers=max_jobs) as pool:
                    list(pool.map(_compile_one, objects))
                return objects

            self.compiler._compile = _per_tu_compile
            self.compiler.compile = _parallel_compile
            os.environ.setdefault("TORCH_CUDA_ARCH_LIST", ";".join(f"{int(b)//10}.{int(b)%10}" for b in base_archs))
            super().build_extensions()

    class CachedWheelsCommand(_bdist_wheel):
        """Download a matching prebuilt wheel from GitHub Releases if available; otherwise compile."""

        def run(self) -> None:
            if FORCE_BUILD:
                return super().run()

            wheel_info = get_wheel_url(torch)
            if wheel_info is None:
                return super().run()

            wheel_url, remote_filename = wheel_info
            print(f"Checking for prebuilt wheel: {wheel_url}")
            os.makedirs(self.dist_dir, exist_ok=True)
            py_tag, abi_tag, plat_tag = self.get_tag()
            local_filename = f"{DIST_NAME}-{PACKAGE_VERSION}-{py_tag}-{abi_tag}-{plat_tag}.whl"
            dest_path = os.path.join(self.dist_dir, local_filename)
            with tempfile.NamedTemporaryFile(suffix=".whl", delete=False) as tmp:
                tmp_path = tmp.name
            try:
                urllib.request.urlretrieve(wheel_url, tmp_path)
                overlay_root = ROOT if PACKAGE_VERSION != WHEEL_BASE_VERSION else None
                repackage_wheel_version(tmp_path, dest_path, PACKAGE_VERSION, overlay_root=overlay_root)
                print(f"Downloaded prebuilt wheel: {remote_filename} -> {dest_path}")
                return
            except (urllib.error.HTTPError, urllib.error.URLError) as exc:
                if os.path.exists(dest_path):
                    os.remove(dest_path)
                print(f"Prebuilt wheel unavailable ({exc}); building from source...")
                return super().run()
            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)

    # Lightweight placeholder so setuptools treats the distribution as non-pure
    # (emitting cpXY-cpXY-linux_<arch> wheel tags) without calling CUDAExtension
    # or requiring CUDA_HOME unless a source build actually runs.
    ext_modules = [Extension(name="flash_hadamard._C", sources=[])]
    cmdclass = {
        "build_ext": MultiArchBuildExtension.with_options(use_ninja=False),
        "bdist_wheel": CachedWheelsCommand,
    }
    return ext_modules, cmdclass


if __name__ == "__main__":
    ext_modules, cmdclass = _build_ext_modules_and_cmdclass()
    setup(
        name=PACKAGE_NAME,
        version=PACKAGE_VERSION,
        packages=find_packages(include=["flash_hadamard*"]),
        package_data={"flash_hadamard": ["catalog_data.json", "catalog_manifest.json"]},
        ext_modules=ext_modules,
        cmdclass=cmdclass,
    )

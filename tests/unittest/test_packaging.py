"""Packaging regression tests for lazy CUDAExtension materialization."""

from __future__ import annotations

import base64
import hashlib
import os
import subprocess
import sys
import textwrap
import zipfile
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
DUMMY_SO_BYTES = b"\x7fELF-dummy-prebuilt-cuda-extension"


def _make_dummy_wheel(path: Path, version: str, py_tag: str, plat_tag: str) -> None:
    dist_info = f"flash_hadamard-{version}.dist-info"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("flash_hadamard/__init__.py", '__version__ = "0.5.0"\n')
        zf.writestr("flash_hadamard/quantization/rotate.py", "# stale v0.5.0 rotate.py\n")
        zf.writestr("flash_hadamard/_C.abi3.so", DUMMY_SO_BYTES)
        zf.writestr(
            f"{dist_info}/METADATA",
            f"Metadata-Version: 2.1\nName: flash-hadamard\nVersion: {version}\n",
        )
        zf.writestr(
            f"{dist_info}/WHEEL",
            f"Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: false\nTag: {py_tag}-{py_tag}-{plat_tag}\n",
        )
        zf.writestr(f"{dist_info}/RECORD", "")


def _assert_wheel_record_valid(wheel_path: Path, dist_info: str) -> None:
    with zipfile.ZipFile(wheel_path, "r") as zf:
        record_name = f"{dist_info}/RECORD"
        lines = [ln for ln in zf.read(record_name).decode("utf-8").splitlines() if ln.strip()]
        recorded: dict[str, tuple[str, str]] = {}
        for ln in lines:
            name, digest, size = ln.split(",")
            recorded[name] = (digest, size)
        assert set(recorded.keys()) == set(zf.namelist())
        assert recorded[record_name] == ("", "")
        for name, (digest, size) in recorded.items():
            if name == record_name:
                continue
            data = zf.read(name)
            expected_digest = "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode("ascii")
            assert digest == expected_digest, f"digest mismatch for {name}"
            assert size == str(len(data)), f"size mismatch for {name}"


def test_is_metadata_only_argv():
    sys.path.insert(0, str(REPO_ROOT))
    import setup as setup_mod

    assert setup_mod._is_metadata_only_argv(["setup.py", "dist_info", "--egg-base", "/tmp/meta"]) is True
    assert setup_mod._is_metadata_only_argv(["setup.py", "egg_info", "--egg-base", "/tmp/meta"]) is True
    assert setup_mod._is_metadata_only_argv(["setup.py", "sdist", "--dist-dir", "dist"]) is True
    assert setup_mod._is_metadata_only_argv(["setup.py", "bdist_wheel", "-d", "/tmp/whl"]) is False
    assert setup_mod._is_metadata_only_argv(["setup.py", "egg_info", "bdist_wheel"]) is False
    assert setup_mod._is_metadata_only_argv(["setup.py", "editable_wheel", "--dist-dir", "/tmp/e"]) is False
    assert setup_mod._is_metadata_only_argv(["setup.py", "build_ext", "--inplace"]) is False


def test_prebuilt_wheel_install_without_cuda_toolkit(tmp_path: Path):
    """bdist_wheel must fetch a prebuilt wheel before ever touching CUDA_HOME / CUDAExtension."""
    import torch

    sys.path.insert(0, str(REPO_ROOT))
    import setup as setup_mod

    wheel_info = setup_mod.get_wheel_url(torch)
    if wheel_info is None:
        pytest.skip("Current PyTorch/CUDA environment has no canonical wheel tag")
    _, remote_filename = wheel_info
    info = setup_mod._compute_wheel_tag(torch)
    assert info is not None
    wheel_tag, py_tag, plat_tag = info

    wheel_repo = tmp_path / "wheel_repo"
    wheel_repo.mkdir()
    _make_dummy_wheel(
        wheel_repo / remote_filename,
        version=f"{setup_mod.WHEEL_BASE_VERSION}+{wheel_tag}",
        py_tag=py_tag,
        plat_tag=plat_tag,
    )
    out_dist = tmp_path / "dist"

    # Run setup.py bdist_wheel in a subprocess where CUDA_HOME is unset and /usr/local/cuda does not exist.
    driver = textwrap.dedent(f"""
        import os, runpy, sys
        orig_exists = os.path.exists
        os.path.exists = lambda p: False if "cuda" in str(p).lower() else orig_exists(p)
        import torch.utils.cpp_extension as ce
        assert ce.CUDA_HOME is None, f"expected CUDA_HOME=None, got {{ce.CUDA_HOME!r}}"
        sys.argv = ["setup.py", "bdist_wheel", "--dist-dir", {str(out_dist)!r}]
        runpy.run_path({str(REPO_ROOT / "setup.py")!r}, run_name="__main__")
    """)
    env = {k: v for k, v in os.environ.items() if k not in ("CUDA_HOME", "CUDA_PATH", "FLASH_HADAMARD_FORCE_BUILD", "FLASH_HADAMARD_SKIP_CUDA_BUILD")}
    env["PATH"] = "/usr/bin:/bin"
    env["FLASH_HADAMARD_WHEEL_URL_BASE"] = f"file://{wheel_repo}/{{wheel_name}}"

    res = subprocess.run(
        [sys.executable, "-c", driver],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"

    wheels = list(out_dist.glob("*.whl"))
    assert len(wheels) == 1
    expected_name = f"flash_hadamard-{setup_mod.PACKAGE_VERSION}-{py_tag}-{py_tag}-{plat_tag}.whl"
    assert wheels[0].name == expected_name
    dist_info = f"flash_hadamard-{setup_mod.PACKAGE_VERSION}.dist-info"
    _assert_wheel_record_valid(wheels[0], dist_info)
    with zipfile.ZipFile(wheels[0], "r") as zf:
        meta_path = f"{dist_info}/METADATA"
        assert meta_path in zf.namelist()
        assert f"Version: {setup_mod.PACKAGE_VERSION}" in zf.read(meta_path).decode("utf-8")
        # Compiled extension from the prebuilt wheel must be preserved untouched.
        assert zf.read("flash_hadamard/_C.abi3.so") == DUMMY_SO_BYTES
        # For .postN releases, pure-Python fixes from the sdist must overlay the base wheel.
        if setup_mod.PACKAGE_VERSION != setup_mod.WHEEL_BASE_VERSION:
            assert zf.read("flash_hadamard/quantization/rotate.py") == (REPO_ROOT / "flash_hadamard/quantization/rotate.py").read_bytes()
            assert zf.read("flash_hadamard/__init__.py") == (REPO_ROOT / "flash_hadamard/__init__.py").read_bytes()


def test_repackage_wheel_version_overlay_and_record_integrity(tmp_path: Path):
    """repackage_wheel_version overlays .py files onto a base wheel while keeping _C*.so intact."""
    sys.path.insert(0, str(REPO_ROOT))
    import setup as setup_mod

    src = tmp_path / "flash_hadamard-0.5.0+cu13torch2.12cxx11abitrue-cp312-cp312-linux_x86_64.whl"
    dst = tmp_path / "flash_hadamard-0.5.0.post3-cp312-cp312-linux_x86_64.whl"
    _make_dummy_wheel(src, version="0.5.0+cu13torch2.12cxx11abitrue", py_tag="cp312", plat_tag="linux_x86_64")

    setup_mod.repackage_wheel_version(str(src), str(dst), "0.5.0.post3", overlay_root=REPO_ROOT)
    _assert_wheel_record_valid(dst, "flash_hadamard-0.5.0.post3.dist-info")
    with zipfile.ZipFile(dst, "r") as zf:
        assert zf.read("flash_hadamard/_C.abi3.so") == DUMMY_SO_BYTES
        assert zf.read("flash_hadamard/quantization/rotate.py") == (REPO_ROOT / "flash_hadamard/quantization/rotate.py").read_bytes()
        assert "flash_hadamard/bench/fair_3way.py" in zf.namelist()


def test_source_build_fallback_without_cuda_toolkit_gives_helpful_error(tmp_path: Path):
    """When source compilation is forced without CUDA_HOME, CUDAExtension raises a clear error."""
    out_dist = tmp_path / "dist"
    driver = textwrap.dedent(f"""
        import os, runpy, sys
        orig_exists = os.path.exists
        os.path.exists = lambda p: False if "cuda" in str(p).lower() else orig_exists(p)
        import torch.utils.cpp_extension as ce
        assert ce.CUDA_HOME is None
        sys.argv = ["setup.py", "bdist_wheel", "--dist-dir", {str(out_dist)!r}]
        runpy.run_path({str(REPO_ROOT / "setup.py")!r}, run_name="__main__")
    """)
    env = {k: v for k, v in os.environ.items() if k not in ("CUDA_HOME", "CUDA_PATH", "FLASH_HADAMARD_SKIP_CUDA_BUILD")}
    env["PATH"] = "/usr/bin:/bin"
    env["FLASH_HADAMARD_FORCE_BUILD"] = "1"

    res = subprocess.run(
        [sys.executable, "-c", driver],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
    )
    assert res.returncode != 0
    combined = res.stdout + res.stderr
    assert "CUDA_HOME" in combined
    assert "https://github.com/latrixlabs/flash-hadamard/releases/tag/v" in combined

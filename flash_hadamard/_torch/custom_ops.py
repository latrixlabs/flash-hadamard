"""
PyTorch torch.library integration for flash-hadamard.

Loads the compiled CUDA extension, which registers torch.ops.flash_hadamard.*, and adds:
  - register_fake: shape inference for torch.compile(fullgraph=True)
  - register_autograd: backward rules that apply H_q^T for non-symmetric matrices
"""

from __future__ import annotations

import importlib
import importlib.util
import os
from pathlib import Path
from typing import Any

import torch

_EXTENSION = None
_REGISTERED_META_AND_AUTOGRAD = False


def load_extension(ext_dir: str | os.PathLike[str] | None = None) -> Any:
    """Ensure the compiled CUDA extension is loaded so torch.ops.flash_hadamard is live."""
    global _EXTENSION
    if _EXTENSION is not None:
        return torch.ops.flash_hadamard

    override = ext_dir or os.environ.get("FLASH_HADAMARD_EXT_DIR")
    if override:
        ext_path = Path(override)
        so_files = sorted(ext_path.glob("*.so"))
        if not so_files:
            raise FileNotFoundError(f"No compiled .so found in FLASH_HADAMARD_EXT_DIR={ext_path}")
        so_path = so_files[0]
        spec = importlib.util.spec_from_file_location(so_path.stem.split(".")[0], str(so_path))
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Could not create module spec for {so_path}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    else:
        mod = importlib.import_module("flash_hadamard._C")

    _register_fake_and_autograd()
    _EXTENSION = mod
    return torch.ops.flash_hadamard


def _eager_extension() -> Any:
    """The pybind module, for unboxed inference. load_extension() still returns ops."""
    if _EXTENSION is None:
        load_extension()
    return _EXTENSION


def _register_fake_and_autograd() -> None:
    global _REGISTERED_META_AND_AUTOGRAD
    if _REGISTERED_META_AND_AUTOGRAD:
        return

    # ---- Fake (Meta) kernels for torch.compile(fullgraph=True) & torch.export ----
    @torch.library.register_fake("flash_hadamard::hadamard_pow2")
    def _fake_pow2(x: torch.Tensor, scale: float, in_place: bool, allow_pad: bool) -> torch.Tensor:
        return x if in_place else torch.empty_like(x)

    @torch.library.register_fake("flash_hadamard::hadamard_kron")
    def _fake_kron(
        x: torch.Tensor,
        hq_f32: torch.Tensor,
        hq_native: torch.Tensor,
        builtin_id: int,
        scale: float,
        transpose: bool,
        in_place: bool,
        allow_pad: bool,
    ) -> torch.Tensor:
        return x if in_place else torch.empty_like(x)

    @torch.library.register_fake("flash_hadamard::block_hadamard")
    def _fake_block(
        x: torch.Tensor,
        block_size: int,
        mat_f32: torch.Tensor | None,
        mat_native: torch.Tensor | None,
        scale: float,
        transpose: bool,
        in_place: bool,
    ) -> torch.Tensor:
        return x if in_place else torch.empty_like(x)

    @torch.library.register_fake("flash_hadamard::fused_hadamard")
    def _fake_fused(
        x: torch.Tensor,
        gate: torch.Tensor | None,
        signs: torch.Tensor | None,
        perm: torch.Tensor | None,
        scale: float,
        quant_mode: int,
        group_size: int,
        scale_mode: int = 0,
        scale_layout: int = 0,
        global_scale: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        out_shape = list(x.shape)
        scale_shape = list(x.shape)
        dim = x.shape[-1]
        rows = x.numel() // dim if dim > 0 else 0
        pad_m = ((rows + 127) // 128) * 128
        swz = scale_layout == 3
        if quant_mode == 0:  # NONE
            return torch.empty_like(x), torch.empty((0,), device=x.device, dtype=torch.float32)
        if quant_mode == 1:  # FP8_E4M3
            gs = group_size if group_size > 0 else dim
            ng = dim // gs
            out = torch.empty(out_shape, device=x.device, dtype=torch.float8_e4m3fn)
            if swz:
                sc = torch.empty((pad_m, ((ng + 3) // 4) * 4), device=x.device, dtype=torch.uint8)
            else:
                scale_shape[-1] = ng
                sc = torch.empty(scale_shape, device=x.device, dtype=torch.float32)
            return out, sc
        if quant_mode == 2:  # MXFP4
            out_shape[-1] = dim // 2
            ng = dim // 32
            out = torch.empty(out_shape, device=x.device, dtype=torch.uint8)
            if swz:
                sc = torch.empty((pad_m, ((ng + 3) // 4) * 4), device=x.device, dtype=torch.uint8)
            else:
                scale_shape[-1] = ng
                sc = torch.empty(scale_shape, device=x.device, dtype=torch.uint8)
            return out, sc
        if quant_mode == 3:  # NVFP4
            out_shape[-1] = dim // 2
            ng = dim // 16
            out = torch.empty(out_shape, device=x.device, dtype=torch.uint8)
            if swz:
                sc = torch.empty((pad_m, ((ng + 3) // 4) * 4), device=x.device, dtype=torch.float8_e4m3fn)
            else:
                scale_shape[-1] = ng
                sc = torch.empty(scale_shape, device=x.device, dtype=torch.float8_e4m3fn)
            return out, sc
        raise ValueError(f"Unknown quant_mode {quant_mode}")

    @torch.library.register_fake("flash_hadamard::rmsnorm_hadamard_quant")
    def _fake_rmsnorm_hadamard_quant(
        x: torch.Tensor,
        residual: torch.Tensor | None,
        norm_weight: torch.Tensor | None,
        signs: torch.Tensor | None,
        hadamard_block_size: int,
        quant_mode: int,
        group_size: int,
        scale_mode: int,
        scale_layout: int,
        eps: float,
        global_scale: float,
        residual_in_place: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        out_shape = list(x.shape)
        scale_shape = list(x.shape)
        dim = x.shape[-1]
        rows = x.numel() // dim if dim > 0 else 0
        aligned_m = ((rows + 3) // 4) * 4
        pad_m_128 = ((rows + 127) // 128) * 128

        if quant_mode == 1:  # FP8_E4M3
            out = torch.empty(out_shape, device=x.device, dtype=torch.float8_e4m3fn)
            if scale_layout == 0:  # ROW_MAJOR
                scale_shape[-1] = dim // group_size
                scales = torch.empty(scale_shape, device=x.device, dtype=torch.float32)
            elif scale_layout == 1:  # DEEPGEMM_MN_MAJOR
                backing = torch.empty((dim // group_size, aligned_m), device=x.device, dtype=torch.float32)
                scales = backing.transpose(0, 1)[:rows]
            elif scale_layout == 2:  # DEEPGEMM_UE8M0_PACKED
                backing = torch.empty(((dim + 511) // 512, aligned_m), device=x.device, dtype=torch.int32)
                scales = backing.transpose(0, 1)[:rows]
            elif scale_layout == 3:  # BLACKWELL_SWIZZLED_128x4
                ng = dim // group_size
                scales = torch.empty((pad_m_128, ((ng + 3) // 4) * 4), device=x.device, dtype=torch.uint8)
            else:
                raise ValueError(f"Unknown scale_layout {scale_layout}")
        elif quant_mode == 2:  # MXFP4
            out_shape[-1] = dim // 2
            ng = dim // 32
            out = torch.empty(out_shape, device=x.device, dtype=torch.uint8)
            if scale_layout == 3:
                scales = torch.empty((pad_m_128, ((ng + 3) // 4) * 4), device=x.device, dtype=torch.uint8)
            else:
                scale_shape[-1] = ng
                scales = torch.empty(scale_shape, device=x.device, dtype=torch.uint8)
        elif quant_mode == 3:  # NVFP4
            out_shape[-1] = dim // 2
            ng = dim // 16
            out = torch.empty(out_shape, device=x.device, dtype=torch.uint8)
            if scale_layout == 3:
                scales = torch.empty((pad_m_128, ((ng + 3) // 4) * 4), device=x.device, dtype=torch.float8_e4m3fn)
            else:
                scale_shape[-1] = ng
                scales = torch.empty(scale_shape, device=x.device, dtype=torch.float8_e4m3fn)
        else:
            raise ValueError(f"Unknown quant_mode {quant_mode}")

        if residual is not None:
            res_out = residual if residual_in_place else torch.empty_like(x)
        else:
            res_out = torch.empty((0,), device=x.device, dtype=x.dtype)
        return out, scales, res_out

    @torch.library.register_fake("flash_hadamard::rope_hadamard")
    def _fake_rope_hadamard(
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        scale: float,
        quant_mode: int,
        group_size: int,
        scale_mode: int,
        scale_layout: int,
        global_scale: float,
        interleaved: bool,
        inverse_rope: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        out_shape = list(x.shape)
        scale_shape = list(x.shape)
        head_dim = x.shape[-1]
        num_heads = 1 if x.ndim == 2 else x.shape[-2]
        rows = x.numel() // (num_heads * head_dim) if (num_heads * head_dim) > 0 else 0
        total_heads = rows * num_heads
        pad_m = ((total_heads + 127) // 128) * 128
        swz = scale_layout == 3
        if quant_mode == 0:
            return torch.empty_like(x), torch.empty((0,), device=x.device, dtype=torch.float32)
        if quant_mode == 1:
            gs = group_size if group_size > 0 else head_dim
            ng = head_dim // gs
            out = torch.empty(out_shape, device=x.device, dtype=torch.float8_e4m3fn)
            if swz:
                sc = torch.empty((pad_m, ((ng + 3) // 4) * 4), device=x.device, dtype=torch.uint8)
            else:
                scale_shape[-1] = ng
                sc = torch.empty(scale_shape, device=x.device, dtype=torch.float32)
            return out, sc
        if quant_mode == 2:
            out_shape[-1] = head_dim // 2
            ng = head_dim // 32
            out = torch.empty(out_shape, device=x.device, dtype=torch.uint8)
            if swz:
                sc = torch.empty((pad_m, ((ng + 3) // 4) * 4), device=x.device, dtype=torch.uint8)
            else:
                scale_shape[-1] = ng
                sc = torch.empty(scale_shape, device=x.device, dtype=torch.uint8)
            return out, sc
        if quant_mode == 3:
            out_shape[-1] = head_dim // 2
            ng = head_dim // 16
            out = torch.empty(out_shape, device=x.device, dtype=torch.uint8)
            if swz:
                sc = torch.empty((pad_m, ((ng + 3) // 4) * 4), device=x.device, dtype=torch.float8_e4m3fn)
            else:
                scale_shape[-1] = ng
                sc = torch.empty(scale_shape, device=x.device, dtype=torch.float8_e4m3fn)
            return out, sc
        raise ValueError(f"Unknown quant_mode {quant_mode}")

    @torch.library.register_fake("flash_hadamard::moe_fused_hadamard")
    def _fake_moe_fused_hadamard(
        gate: torch.Tensor,
        up: torch.Tensor | None,
        token_indices: torch.Tensor | None,
        router_weights: torch.Tensor | None,
        signs: torch.Tensor | None,
        hadamard_block_size: int,
        scale: float,
        quant_mode: int,
        group_size: int,
        scale_mode: int,
        scale_layout: int,
        global_scale: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dim = gate.shape[-1]
        if token_indices is not None:
            num_routed = token_indices.shape[0]
            lead = [num_routed]
        else:
            lead = list(gate.shape[:-1])
            num_routed = gate.numel() // dim if dim > 0 else 0
        aligned_m = ((num_routed + 3) // 4) * 4
        pad_m = ((num_routed + 127) // 128) * 128

        if quant_mode == 0:
            return torch.empty(lead + [dim], device=gate.device, dtype=gate.dtype), torch.empty(
                (0,), device=gate.device, dtype=torch.float32
            )
        if quant_mode == 1:
            gs = group_size if group_size > 0 else (hadamard_block_size if hadamard_block_size > 0 else dim)
            ng = dim // gs
            out = torch.empty(lead + [dim], device=gate.device, dtype=torch.float8_e4m3fn)
            if scale_layout == 0:
                sc = torch.empty(lead + [ng], device=gate.device, dtype=torch.float32)
            elif scale_layout == 1:
                sc = torch.empty((ng, aligned_m), device=gate.device, dtype=torch.float32).transpose(0, 1)[:num_routed]
            elif scale_layout == 2:
                sc = torch.empty(((ng + 3) // 4, aligned_m), device=gate.device, dtype=torch.int32).transpose(0, 1)[:num_routed]
            elif scale_layout == 3:
                sc = torch.empty((pad_m, ((ng + 3) // 4) * 4), device=gate.device, dtype=torch.uint8)
            else:
                raise ValueError(f"Unknown scale_layout {scale_layout}")
            return out, sc
        if quant_mode == 2:
            ng = dim // 32
            out = torch.empty(lead + [dim // 2], device=gate.device, dtype=torch.uint8)
            if scale_layout == 3:
                sc = torch.empty((pad_m, ((ng + 3) // 4) * 4), device=gate.device, dtype=torch.uint8)
            else:
                sc = torch.empty(lead + [ng], device=gate.device, dtype=torch.uint8)
            return out, sc
        if quant_mode == 3:
            ng = dim // 16
            out = torch.empty(lead + [dim // 2], device=gate.device, dtype=torch.uint8)
            if scale_layout == 3:
                sc = torch.empty((pad_m, ((ng + 3) // 4) * 4), device=gate.device, dtype=torch.float8_e4m3fn)
            else:
                sc = torch.empty(lead + [ng], device=gate.device, dtype=torch.float8_e4m3fn)
            return out, sc
        raise ValueError(f"Unknown quant_mode {quant_mode}")

    # ---- Autograd registration (H_q is never assumed to be symmetric) ----
    def _pow2_setup(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
        _, scale, _, allow_pad = inputs
        ctx.scale = scale
        ctx.allow_pad = allow_pad

    def _pow2_bwd(ctx: Any, grad_out: torch.Tensor) -> tuple[Any, ...]:
        # Sylvester H_{2^k} is strictly symmetric: H^T = H.
        grad_x = torch.ops.flash_hadamard.hadamard_pow2(grad_out, ctx.scale, False, ctx.allow_pad)
        return grad_x, None, None, None

    torch.library.register_autograd(
        "flash_hadamard::hadamard_pow2", _pow2_bwd, setup_context=_pow2_setup
    )

    def _kron_setup(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
        _, hq_f32, hq_native, builtin_id, scale, transpose, _, allow_pad = inputs
        ctx.save_for_backward(hq_f32, hq_native)
        ctx.builtin_id = builtin_id
        ctx.scale = scale
        ctx.transpose = transpose
        ctx.allow_pad = allow_pad

    def _kron_bwd(ctx: Any, grad_out: torch.Tensor) -> tuple[Any, ...]:
        # (H_q ⊗ H_{2^r})^T = H_q^T ⊗ H_{2^r}, so the backward pass flips `transpose`.
        # This is exact for non-symmetric matrices such as dao 20/28/40.
        hq_f32, hq_native = ctx.saved_tensors
        grad_x = torch.ops.flash_hadamard.hadamard_kron(
            grad_out,
            hq_f32,
            hq_native,
            ctx.builtin_id,
            ctx.scale,
            not ctx.transpose,
            False,
            ctx.allow_pad,
        )
        return grad_x, None, None, None, None, None, None, None

    torch.library.register_autograd(
        "flash_hadamard::hadamard_kron", _kron_bwd, setup_context=_kron_setup
    )

    def _block_setup(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
        _, block_size, mat_f32, mat_native, scale, transpose, _ = inputs
        ctx.save_for_backward(mat_f32, mat_native)
        ctx.block_size = block_size
        ctx.scale = scale
        ctx.transpose = transpose

    def _block_bwd(ctx: Any, grad_out: torch.Tensor) -> tuple[Any, ...]:
        mat_f32, mat_native = ctx.saved_tensors
        grad_x = torch.ops.flash_hadamard.block_hadamard(
            grad_out,
            ctx.block_size,
            mat_f32,
            mat_native,
            ctx.scale,
            not ctx.transpose,
            False,
        )
        return grad_x, None, None, None, None, None, None

    torch.library.register_autograd(
        "flash_hadamard::block_hadamard", _block_bwd, setup_context=_block_setup
    )

    def _rope_setup(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
        _, cos, sin, scale, quant_mode, _, _, _, _, interleaved, inverse_rope = inputs
        ctx.save_for_backward(cos, sin)
        ctx.scale = scale
        ctx.quant_mode = quant_mode
        ctx.interleaved = interleaved
        ctx.inverse_rope = inverse_rope

    def _rope_bwd(ctx: Any, grad_out: torch.Tensor, grad_scales: torch.Tensor | None) -> tuple[Any, ...]:
        if ctx.quant_mode != 0:
            raise RuntimeError("Autograd for rope_hadamard_transform is only supported when quant=None")
        cos, sin = ctx.saved_tensors
        # Exact mathematical adjoint:
        #   Forward  (inverse_rope=False): y = s * H_D @ RoPE(+sin) @ x  =>  dx = RoPE(-sin) @ (s * H_D @ dy)
        #   Inverse  (inverse_rope=True):  y = RoPE(-sin) @ (s * H_D @ x) => dx = s * H_D @ RoPE(+sin) @ dy
        grad_x, _ = torch.ops.flash_hadamard.rope_hadamard(
            grad_out.contiguous(),
            cos,
            sin,
            ctx.scale,
            0,
            0,
            0,
            0,
            1.0,
            ctx.interleaved,
            not ctx.inverse_rope,
        )
        return grad_x, None, None, None, None, None, None, None, None, None, None

    torch.library.register_autograd(
        "flash_hadamard::rope_hadamard", _rope_bwd, setup_context=_rope_setup
    )

    _REGISTERED_META_AND_AUTOGRAD = True

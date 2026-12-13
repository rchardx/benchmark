"""Air-gapped synthetic Qwen3 model builder, variance-calibrated init, and Zipfian tokens."""

from __future__ import annotations

import inspect
import math
from typing import Any

import torch
from torch import nn

from bench.config.schemas import BenchmarkConfig, ModelSpec

_ORIG_QWEN3_ATTRS: dict[str, Any] = {}


def _snapshot_or_restore_qwen3_modeling(*, restore: bool) -> None:
    """Isolate global monkeypatching performed by `apply_liger_kernel_to_qwen3`."""
    try:
        from transformers.models.qwen3 import modeling_qwen3
    except ImportError:
        return

    if not _ORIG_QWEN3_ATTRS:
        _ORIG_QWEN3_ATTRS["apply_rotary_pos_emb"] = modeling_qwen3.apply_rotary_pos_emb
        _ORIG_QWEN3_ATTRS["Qwen3RMSNorm"] = modeling_qwen3.Qwen3RMSNorm
        _ORIG_QWEN3_ATTRS["Qwen3MLP"] = modeling_qwen3.Qwen3MLP
        _ORIG_QWEN3_ATTRS["forward"] = modeling_qwen3.Qwen3ForCausalLM.forward
        _ORIG_QWEN3_ATTRS["cross_entropy"] = nn.functional.cross_entropy

    if restore and _ORIG_QWEN3_ATTRS:
        for attr_name in ("apply_rotary_pos_emb", "Qwen3RMSNorm", "Qwen3MLP"):
            setattr(modeling_qwen3, attr_name, _ORIG_QWEN3_ATTRS[attr_name])
        cls_attr = "forward"
        setattr(modeling_qwen3.Qwen3ForCausalLM, cls_attr, _ORIG_QWEN3_ATTRS["forward"])
        fn_attr = "cross_entropy"
        setattr(nn.functional, fn_attr, _ORIG_QWEN3_ATTRS["cross_entropy"])


def init_variance_calibrated_weights(
    model: nn.Module,
    model_spec: ModelSpec,
    *,
    seed: int = 20260101,
) -> None:
    """Initialize parameters in-place with variance-calibrated normal scaling and unit norms.

    Projection weights follow `N(0, d^-0.5)`, residual output projections (`o_proj`, `down_proj`)
    apply `(2 * L)^-0.5` depth scaling, and RMSNorm weights are initialized to `1.0` so FP8/FP4
    dynamic-range block scaling and FlashAttention softmax exercise realistic numerical paths.
    """
    a = model_spec.arch
    base_std = 1.0 / math.sqrt(max(float(a.hidden_size), 1.0))
    resid_std = base_std / math.sqrt(max(2.0 * float(a.num_hidden_layers), 1.0))

    with torch.no_grad():
        for idx, (name, param) in enumerate(model.named_parameters()):
            gen = torch.Generator(device=param.device)
            gen.manual_seed(int(seed) + idx * 7919)
            lower = name.lower()
            if param.ndim == 1:
                if "bias" in lower:
                    param.zero_()
                else:
                    param.fill_(1.0)
            elif any(tag in lower for tag in ("o_proj.weight", "down_proj.weight")):
                param.normal_(mean=0.0, std=resid_std, generator=gen)
            else:
                param.normal_(mean=0.0, std=base_std, generator=gen)

        if a.tie_word_embeddings:
            tie_fn = getattr(model, "tie_weights", None)
            if callable(tie_fn):
                tie_fn()


def generate_zipfian_tokens(
    batch_size: int,
    seq_len: int,
    vocab_size: int,
    *,
    seed: int = 20260101,
    device: str | torch.device = "cpu",
    alpha: float = 1.15,
) -> torch.Tensor:
    """Sample deterministic Zipfian token IDs over `[0, vocab_size)` without external datasets."""
    dev = torch.device(device)
    ranks = torch.arange(1, vocab_size + 1, device=dev, dtype=torch.float32)
    weights = torch.pow(ranks + 16.0, -alpha)
    gen = torch.Generator(device=dev)
    gen.manual_seed(int(seed))
    flat = torch.multinomial(
        weights, num_samples=batch_size * seq_len, replacement=True, generator=gen
    )
    return flat.view(batch_size, seq_len).to(dtype=torch.long)


class _FP8InferLinear(nn.Module):
    """Hardware `torch._scaled_mm` FP8 inference linear layer keeping packed 1-byte weights."""

    weight_row: torch.Tensor
    scale_a: torch.Tensor
    scale_b: torch.Tensor
    bias: torch.Tensor | None

    def __init__(self, linear: nn.Linear, fp8_dtype: torch.dtype) -> None:
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.fp8_dtype = fp8_dtype
        w_fp8 = linear.weight.detach().to(fp8_dtype).contiguous()
        self.register_buffer("weight_row", w_fp8)
        self.register_buffer(
            "scale_a", torch.ones((1, 1), device=w_fp8.device, dtype=torch.float32)
        )
        self.register_buffer(
            "scale_b", torch.ones((1, 1), device=w_fp8.device, dtype=torch.float32)
        )
        if linear.bias is not None:
            self.register_buffer("bias", linear.bias.detach().to(torch.bfloat16))
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, self.in_features)
        m_orig = x_2d.shape[0]
        # cuBLASLt FP8 _scaled_mm requires M divisible by 16 on some architectures
        m_pad = ModelSpec.inference_gemm_rows("fp8", m_orig)
        if m_pad != m_orig:
            pad_buf = torch.zeros((m_pad, self.in_features), device=x.device, dtype=x_2d.dtype)
            pad_buf[:m_orig].copy_(x_2d)
            x_in = pad_buf.to(self.fp8_dtype)
        else:
            x_in = x_2d.to(self.fp8_dtype)
        out_2d = torch._scaled_mm(
            x_in,
            self.weight_row.t(),
            scale_a=self.scale_a,
            scale_b=self.scale_b,
            out_dtype=torch.bfloat16,
        )
        if m_pad != m_orig:
            out_2d = out_2d[:m_orig]
        if self.bias is not None:
            out_2d = out_2d + self.bias
        return out_2d.reshape(*orig_shape[:-1], self.out_features)


if torch.version.cuda is not None:
    import triton
    import triton.language as tl

    @triton.jit
    def _pack_nvfp4_kernel(X, Packed, Scales, count, GROUPS: tl.constexpr, BLOCKS: tl.constexpr):
        # One group spans 16 consecutive K elements. Fuse quantization and scale
        # swizzling so decode never materializes a full FP32 activation matrix.
        group = tl.program_id(0) * BLOCKS + tl.arange(0, BLOCKS)
        offsets = group[:, None] * 16 + tl.arange(0, 16)[None, :]
        x = tl.load(X + offsets, group[:, None] < count, other=0.0).to(tl.float32)
        amax = tl.max(tl.abs(x), axis=1)
        scale = tl.clamp(tl.div_rn(amax, 6.0), 2.0**-9, 448.0).to(tl.float8e4nv)
        normalized = tl.div_rn(x, scale.to(tl.float32)[:, None])
        even, odd = tl.split(tl.reshape(normalized, (BLOCKS, 8, 2)))
        # PTX puts its second operand in the low nibble.
        packed = tl.inline_asm_elementwise(
            "{ .reg .b8 p; cvt.rn.satfinite.e2m1x2.f32 p, $2, $1; mov.b16 $0, {p, 0}; }",
            constraints="=h,f,f",
            args=[even, odd],
            dtype=tl.uint16,
            is_pure=True,
            pack=1,
        )
        dst = group[:, None] * 8 + tl.arange(0, 8)[None, :]
        tl.store(Packed + dst, packed.to(tl.uint8), group[:, None] < count)

        # cuBLASLt: each 128x4 scale tile is stored as [32, 4, 4].
        row, col = group // GROUPS, group % GROUPS
        tile = (row // 128) * ((GROUPS + 3) // 4) + col // 4
        offset = tile * 512 + (row % 32) * 16 + (row // 32 % 4) * 4 + col % 4
        tl.store(Scales + offset, scale, group < count)


def _pack_nvfp4(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack a row-major matrix into E2M1 pairs and swizzled E4M3 block scales.

    Block-only scaling (no tensor-wide calibration) limits the scale range to
    [2**-9, 448]. Normalize by the stored, rounded scale, including for zero blocks.
    Only the scale buffer needs complete 128-row by 4-group tiles.
    """
    rows, k = x.shape
    groups = k // 16
    pad_rows, pad_groups = -rows % 128, -groups % 4
    padded_shape = (rows + pad_rows, groups + pad_groups)
    if x.is_cuda:
        packed = torch.empty((rows, k // 2), device=x.device, dtype=torch.uint8)
        allocate = torch.zeros if pad_rows or pad_groups else torch.empty
        scales = allocate(padded_shape, device=x.device, dtype=torch.float8_e4m3fn)
        count = rows * groups
        blocks = 16
        _pack_nvfp4_kernel[(triton.cdiv(count, blocks),)](
            x.contiguous(), packed, scales, count, groups, blocks, num_warps=1
        )
        return packed, scales.flatten()

    # CPU reference: E2M1 spacing is 1/2 up to 2, 1 up to 4, then 2 up to 6.
    blocks_fp32 = x.float().reshape(rows, groups, 16)
    scale = (blocks_fp32.abs().amax(dim=-1) / 6).clamp(2**-9, 448).to(torch.float8_e4m3fn)
    values = (blocks_fp32 / scale.float().unsqueeze(-1)).flatten(1)
    mag = values.abs().clamp_max(6)
    codes = torch.where(
        mag <= 2, (mag * 2).round(), torch.where(mag <= 4, mag.round() + 2, (mag / 2).round() + 4)
    )
    signed = codes.to(torch.uint8) | (values.signbit().to(torch.uint8) << 3)
    packed = signed[:, ::2] | (signed[:, 1::2] << 4)
    if pad_rows or pad_groups:
        scale = nn.functional.pad(scale, (0, pad_groups, 0, pad_rows))
    tiles = scale.view(padded_shape[0] // 128, 4, 32, padded_shape[1] // 4, 4)
    return packed, tiles.permute(0, 3, 2, 1, 4).flatten()


class _NVFP4InferLinear(nn.Module):
    """Hardware `torch._scaled_mm` Blackwell NVFP4 (`float4_e2m1fn_x2` + E4M3 scales) linear layer."""

    weight_u8: torch.Tensor
    scale_b: torch.Tensor
    bias: torch.Tensor | None

    def __init__(self, linear: nn.Linear) -> None:
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        packed_w, scale_b = _pack_nvfp4(linear.weight.detach())
        self.register_buffer("weight_u8", packed_w)
        self.register_buffer("scale_b", scale_b)
        if linear.bias is not None:
            self.register_buffer("bias", linear.bias.detach().to(torch.bfloat16))
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        act_u8, scale_a = _pack_nvfp4(x.reshape(-1, self.in_features))
        out_2d = torch._scaled_mm(
            act_u8.view(torch.float4_e2m1fn_x2),
            self.weight_u8.view(torch.float4_e2m1fn_x2).t(),
            scale_a=scale_a,
            scale_b=self.scale_b,
            out_dtype=torch.bfloat16,
        )
        if self.bias is not None:
            out_2d = out_2d + self.bias
        return out_2d.reshape(*orig_shape[:-1], self.out_features)


def quantize_model_for_inference(model: nn.Module, dtype: str) -> nn.Module:
    """Convert eligible decoder `nn.Linear` projections to hardware FP8 or NVFP4 in-place."""
    if dtype not in {"fp8_e4m3", "fp8_e5m2", "nvfp4"}:
        return model

    fp8_dt = torch.float8_e4m3fn if dtype == "fp8_e4m3" else torch.float8_e5m2

    def _replace(parent: nn.Module, prefix: str = "") -> None:
        for child_name, child in list(parent.named_children()):
            fqn = f"{prefix}.{child_name}" if prefix else child_name
            if fqn == "lm_head":
                continue
            if isinstance(child, nn.Linear):
                if (
                    dtype in {"fp8_e4m3", "fp8_e5m2"}
                    and child.in_features % 16 == 0
                    and child.out_features % 16 == 0
                ):
                    setattr(parent, child_name, _FP8InferLinear(child, fp8_dt))
                elif (
                    dtype == "nvfp4"
                    # _scaled_mm requires 16-byte alignment of packed K.
                    and child.in_features % 32 == 0
                    and child.out_features % 16 == 0
                ):
                    setattr(parent, child_name, _NVFP4InferLinear(child))
            else:
                _replace(child, fqn)

    _replace(model)
    return model


def build_synthetic_causal_lm(
    cfg: BenchmarkConfig,
    model_spec: ModelSpec,
    *,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.bfloat16,
    for_training: bool = True,
) -> tuple[Any, bool]:
    """Construct an air-gapped synthetic `AutoModelForCausalLM` with optional Liger-Kernel fusion.

    Returns `(model, liger_enabled)`. Restores global `modeling_qwen3` symbols cleanly whenever
    Liger-Kernel is disabled or targeting CPU so tests never leak Triton patches across runs.
    """
    cfg.enforce_offline_env()
    dev = torch.device(device)
    _snapshot_or_restore_qwen3_modeling(restore=True)

    from transformers import AutoModelForCausalLM

    hf_cfg = model_spec.to_hf_config()
    sig = inspect.signature(AutoModelForCausalLM.from_config)
    dtype_kw: dict[str, Any] = (
        {"dtype": dtype} if "dtype" in sig.parameters else {"torch_dtype": dtype}
    )

    try:
        with torch.device(dev):
            model = AutoModelForCausalLM.from_config(hf_cfg, attn_implementation="sdpa", **dtype_kw)
    except (RuntimeError, TypeError, ValueError, NotImplementedError):
        model = AutoModelForCausalLM.from_config(hf_cfg, attn_implementation="sdpa", **dtype_kw).to(
            dev
        )

    liger_enabled = False
    if cfg.workload.use_liger_kernel and dev.type == "cuda" and model_spec.hf_model_type == "qwen3":
        try:
            from liger_kernel.transformers import apply_liger_kernel_to_qwen3

            # Gate LigerFusedLinearCrossEntropyLoss to M >= 8192 (avoiding fixed ~195 ms 1.24 GB
            # FP32 [V, D] grad_weight zero+accum floor at small token counts M < 8192).
            max_train_tokens = max(
                (p.micro_batch_size * p.seq_len for p in cfg.stages.l4_llm.train_points),
                default=0,
            )
            use_flce = bool(for_training and max_train_tokens >= 8192)
            use_ce = bool(for_training and max_train_tokens < 8192)
            apply_liger_kernel_to_qwen3(
                rope=True,
                cross_entropy=use_ce,
                fused_linear_cross_entropy=use_flce,
                rms_norm=True,
                swiglu=True,
                model=model,
            )
            liger_enabled = True
        except ImportError:
            liger_enabled = False

    init_variance_calibrated_weights(model, model_spec, seed=cfg.workload.seed)
    return model, liger_enabled

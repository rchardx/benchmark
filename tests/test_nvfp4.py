"""Signed NVFP4 projection payloads, block scales, epilogue limits and Blackwell execution."""

import pytest
import torch
from torch import nn

from bench.config.schemas import BenchmarkConfig, ModelArchSpec, ModelSpec
from bench.core.models import CpuMicroResult, GpuMicroResult, L1MicroResult, TimingSummary
from bench.llmbench.synthetic_qwen import (
    _NVFP4InferLinear,
    _pack_nvfp4,
    quantize_model_for_inference,
)
from bench.opbench import suite as opbench


def test_signed_e2m1_pairs_and_round_to_even() -> None:
    levels = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
    midpoints = [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0]
    x = torch.tensor([levels + [-v for v in levels] + midpoints + [-v for v in midpoints]])
    packed, scales = _pack_nvfp4(x)
    assert packed.dtype == torch.uint8
    assert packed[0, :8].tolist() == [0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE]
    assert packed[0, 8:].tolist() == [0x20, 0x42, 0x64, 0x76, 0xA8, 0xCA, 0xEC, 0xFE]
    assert scales[:2].float().tolist() == [1.0, 1.0]


def test_rounded_e4m3_scale_zero_and_saturation() -> None:
    x = torch.zeros(1, 64)
    # 6.25 / 6 rounds to 1.0 in E4M3. Normalizing by the unrounded scale
    # would push 2.5625 below the 2.5 midpoint, selecting 2 instead of 3.
    x[0, :2] = torch.tensor([6.25, -2.5625])
    x[0, 32:34] = torch.tensor([-(2**-9), 2**-10])
    x[0, 48:50] = torch.tensor([1e5, -1e5])
    packed, scales = _pack_nvfp4(x)
    assert scales[:4].float().tolist() == [1.0, 2**-9, 2**-9, 448.0]
    assert packed[0, ::8].tolist() == [0xD7, 0x00, 0x1A, 0xF7]
    assert packed.count_nonzero().item() == 3


@pytest.mark.parametrize(("rows", "groups"), [(1, 2), (128, 8), (133, 6)])
def test_swizzled_scale_tiles_only_pad_scales(rows: int, groups: int) -> None:
    # Independent address calculation across K tiles, row interleaves and M tiles.
    r = torch.arange(rows)[:, None]
    c = torch.arange(groups)[None, :]
    expected = ((r + 3 * c) % 15 + 1).float()
    x = (6 * expected).repeat_interleave(16, dim=1)
    packed, scales = _pack_nvfp4(x)
    assert packed.shape == (rows, groups * 8)
    assert packed.is_contiguous() and torch.all(packed == 0x77)
    assert scales.dtype == torch.float8_e4m3fn and scales.is_contiguous()
    tiles_k = (groups + 3) // 4
    assert scales.numel() == ((rows + 127) // 128) * tiles_k * 512
    assert scales.float().count_nonzero() == expected.numel()
    tile = (r // 128) * tiles_k + c // 4
    offset = tile * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4 + c % 4
    torch.testing.assert_close(scales.float()[offset], expected)


def test_linear_packs_both_operands_without_padding_decode(monkeypatch: pytest.MonkeyPatch) -> None:
    linear = nn.Linear(32, 16)
    model = nn.Sequential(linear, nn.Linear(16, 16))
    with torch.no_grad():
        linear.weight.zero_()
        linear.weight[:, -2:] = torch.tensor([1.0, -3.0])
        linear.bias.fill_(0.5)
    quantize_model_for_inference(model, "nvfp4")
    assert isinstance(model[0], _NVFP4InferLinear)
    assert isinstance(model[1], nn.Linear)  # Packed K would not be 16-byte aligned.

    def scaled_mm(
        a: torch.Tensor,
        b: torch.Tensor,
        *,
        scale_a: torch.Tensor,
        scale_b: torch.Tensor,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        assert a.dtype == b.dtype == torch.float4_e2m1fn_x2
        assert a.shape == (1, 16) and b.shape == (16, 16)
        assert a.is_contiguous() and b.t().is_contiguous()
        assert a.view(torch.uint8)[0, -1] == 0x7A
        assert torch.all(b.view(torch.uint8)[-1] == 0xF4)
        assert scale_a.float()[1] == 2 and scale_b.float()[1] == 0.5
        return torch.full((1, 16), -38.0, dtype=out_dtype)

    monkeypatch.setattr(torch, "_scaled_mm", scaled_mm)
    x = torch.zeros(1, 1, 32)
    x[..., -2:] = torch.tensor([-2.0, 12.0])
    output = model[0](x)
    torch.testing.assert_close(output, torch.full((1, 1, 16), -37.5, dtype=torch.bfloat16))


@pytest.mark.parametrize(
    ("n", "tflops", "bandwidth", "bound"),
    [
        # 2048 packed inputs with scales and 576 BF16 outputs each cost 1152 bytes.
        (576, 6144, 6000, False),  # exactly 1024 FLOP/B
        (576, 6145, 6000, True),
        (2048, 5340, 6000, False),  # Qwen attention output: 1598.4 FLOP/B
        (2048, 10260, 6000, True),
        (2048, None, 6000, False),
        (2048, 10260, None, False),
    ],
)
def test_bf16_epilogue_caps_nvfp4_above_attention_intensity(
    n: int,
    tflops: float | None,
    bandwidth: float | None,
    bound: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Exercise all projections and token counts; only the kernel timing needs hardware.
    timing = TimingSummary.from_samples_ms([10.0] * 40)
    monkeypatch.setattr(opbench, "_time_single_gemm", lambda **kwargs: (timing, "synthetic"))
    l1 = L1MicroResult(
        cpu=CpuMicroResult(),
        gpu=GpuMicroResult(
            mamf_tflops={"nvfp4": tflops} if tflops is not None else {},
            hbm_triad_gbps=bandwidth or 0,
        ),
    )
    rows, anomalies = opbench._benchmark_gemms(
        cfg=BenchmarkConfig(),
        model_spec=ModelSpec(arch=ModelArchSpec(hidden_size=n)),
        device=torch.device("cuda"),
        detected_llc_bytes=0,
        free_bytes=80 * 1024**3,
        supported_dtypes=["nvfp4"],
        l1=l1,
        flusher=None,
    )
    assert any(r.op_name == "attn_out" and r.epilogue_dtype == "bf16" for r in rows)
    targets = [a.target for a in anomalies if a.code == "NVFP4_EPILOGUE_BOUND"]
    assert targets == (["l2_opbench.attn_out.nvfp4"] if bound else [])


@pytest.mark.skipif(
    torch.version.cuda is None
    or not torch.cuda.is_available()
    or torch.cuda.get_device_capability()[0] < 10,
    reason="NVFP4 GEMM requires Blackwell CUDA",
)
@pytest.mark.parametrize(("m", "k"), [(1, 96), (128, 128), (133, 96)])
@pytest.mark.usefixtures("gpu_toolchain")
def test_blackwell_packing_and_graph_replay(m: int, k: int) -> None:
    gen = torch.Generator().manual_seed(1234)
    data = torch.randn(m, k, dtype=torch.bfloat16, generator=gen)
    packed, scales = _pack_nvfp4(data)
    gpu_packed, gpu_scales = _pack_nvfp4(data.cuda())
    assert torch.equal(gpu_packed.cpu(), packed)
    assert torch.equal(gpu_scales.view(torch.uint8).cpu(), scales.view(torch.uint8))

    # Exactly representable signed inputs with nonuniform scales in both operands.
    def matrix(rows: int) -> torch.Tensor:
        signs = torch.randint(0, 2, (rows, k), generator=gen) * 2 - 1
        magnitude = torch.randint(1, 9, (rows, k // 16), generator=gen) * 6
        return (signs * magnitude.repeat_interleave(16, 1)).bfloat16()

    x, weight = matrix(m), matrix(32)
    linear = nn.Linear(k, 32, bias=False, device="cuda", dtype=torch.bfloat16)
    linear.weight.detach().copy_(weight)
    projection = _NVFP4InferLinear(linear)
    static = x.cuda()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        projection(static)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = projection(static)
    static.neg_()
    graph.replay()
    torch.testing.assert_close(output.cpu(), (-x.float() @ weight.float().t()).bfloat16())

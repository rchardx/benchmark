"""CPU-only checks for multi-GPU stability burn scheduling and accounting."""

from __future__ import annotations

from itertools import count
from unittest.mock import MagicMock

import pytest

from bench.config import load_benchmark_config
from bench.microbench.stability import suite


def test_stability_dispatches_all_gpus_before_waiting(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = load_benchmark_config(suite="quick")
    l0 = MagicMock(gpus=[MagicMock(), MagicMock()])
    torch = MagicMock()
    torch.cuda.device_count.return_value = 2
    torch.cuda.mem_get_info.return_value = (2**30, 2**30)
    torch.randn.return_value.__mul__.return_value.shape = (2048, 2048)
    sensor = MagicMock()
    sensor.read_ecc_counts.return_value = (0, 0)
    sensor.sample.return_value = (1500.0, None, None, None)
    clock = MagicMock()
    clock.perf_counter.side_effect = count(step=cfg.stages.l1_micro.stability.burn_duration_seconds)
    monkeypatch.setattr(suite, "time", clock)
    monkeypatch.setattr(suite, "torch", torch)
    monkeypatch.setattr(suite, "_DeviceStabilitySensor", lambda i: sensor)

    trace: list[tuple[str, int]] = []

    class Event:
        def __init__(self, *, enable_timing: bool) -> None:
            assert enable_timing

        def record(self) -> None:
            self.device = torch.cuda.device.call_args.args[0]

        def synchronize(self) -> None:
            trace.append(("wait", self.device))

        def elapsed_time(self, end: Event) -> float:
            assert self.device == end.device
            return (10.0, 30.0)[self.device]

    def launch(*args: object, **kwargs: object) -> float:
        trace.append(("launch", torch.cuda.device.call_args.args[0]))
        return 1e12

    torch.cuda.Event = Event
    torch.device.side_effect = lambda name: int(name.split(":")[1])
    torch.cuda.synchronize.side_effect = lambda i: trace.append(("wait", i))
    monkeypatch.setattr(suite, "run_triton_power_virus_step", launch)

    result, anomalies = suite.run_stability_microbench(cfg, l0)

    # One warmup and two measured steps, with no device wait between launches.
    assert trace == [("launch", 0), ("launch", 1), ("wait", 0), ("wait", 1)] * 3
    assert result is not None
    step_flops = 4 * 2 * 2048**3 + 1e12
    assert result.sustained_tflops == round(2 * step_flops / 1e12 / result.duration_seconds, 2)
    assert result.straggler_max_over_median == 1.5
    assert [a.code for a in anomalies] == ["GPU_MULTI_RANK_STRAGGLER"]

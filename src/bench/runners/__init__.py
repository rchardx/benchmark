"""External binary wrappers and output parsers (`fio`, `nccl-tests`/`rccl-tests`, `perftest`)."""

from bench.runners.fio_runner import (
    find_fio_binary,
    parse_fio_json,
    probe_fio_ioengines,
    run_fio_mount_suite,
)
from bench.runners.nccl_rccl_runner import (
    SPOTLIGHT_COLLECTIVE_LABELS,
    find_collective_binary,
    label_for_collective_size,
    parse_nccl_tests_stdout,
    run_nccl_rccl_test,
)
from bench.runners.perftest_runner import (
    find_perftest_binary,
    parse_perftest_stdout,
    run_perftest_loopback,
)
from bench.runners.plugins import (
    detect_optional_python_plugins,
    discover_external_tools,
    find_external_binary,
)

__all__ = [
    "SPOTLIGHT_COLLECTIVE_LABELS",
    "detect_optional_python_plugins",
    "discover_external_tools",
    "find_collective_binary",
    "find_external_binary",
    "find_fio_binary",
    "find_perftest_binary",
    "label_for_collective_size",
    "parse_fio_json",
    "parse_nccl_tests_stdout",
    "parse_perftest_stdout",
    "probe_fio_ioengines",
    "run_fio_mount_suite",
    "run_nccl_rccl_test",
    "run_perftest_loopback",
]

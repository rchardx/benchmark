"""Cold (`O_DIRECT`) vs. Warm (Page-Cache) filesystem speed and metadata microbenchmarks."""

from bench.microbench.storage.filesystem import run_filesystem_benchmarks

__all__ = ["run_filesystem_benchmarks"]

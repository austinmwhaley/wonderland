"""The compute policy — where the GPU, the cores, and the single thread each belong.

`AGENTS.md` binds the project to *maximise GPU utilisation, parallelism and multi-threading*.
This module is that directive made mechanical, and it records the measurements that decide
each question rather than asserting a preference.

    GPU (PyTorch)        MANDATORY. Training and every model forward run on CUDA under the
                         project memory slice. Measured 2026-11-25 (DEC-659): the optimizer
                         step is GPU-bound after the collate rewrite.
    CPU cores (joblib)   DEFAULT for independent fits. `jobs()` sizes the worker pool; the
                         S4 stage's per-(view,target) fits went 546 s -> 124 s (4.4x,
                         byte-identical output) on this 20-core box (DEC-660).
    GPU (Polars)         AVAILABLE, OPT-IN, NOT DEFAULT. `pl.GPUEngine` works on this
                         aarch64 GB10 (cudf-polars 26.10.2 + pylibcudf-cu12), but on the real
                         demo stream the representative aggregation measured CPU 0.060 s vs
                         GPU 0.066 s (0.9x) — the queries are too small to repay the transfer
                         and planning cost (DEC-661). Enable with LG_POLARS_GPU=1 for heavy
                         joins/aggregations; measure before adopting for a new shape.
    DuckDB               CPU ONLY. DuckDB has no GPU execution backend; its shipped
                         extensions are CPU (verified: core_functions/icu/json). Using it is
                         not a directive violation — there is no GPU option to choose.

Rule: a new producer states which tier it uses and why. "It was easier" is not a reason when
the directive names the tiers explicitly.
"""

from __future__ import annotations

import os


#: Hard ceiling on default worker count. Measured 2026-11-25: the box also hosts an LLM server
#: (sglang) and a desktop; running 8-16 workers starved the whole machine to the point of
#: freezing. Four workers leaves the co-tenant and the desktop responsive and still gives the
#: 4x speedups the parallel producers were built for; an operator who wants more sets LG_JOBS.
MAX_DEFAULT_JOBS = 4


def _mem_available_gb() -> float:
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable:"):
                return float(line.split()[1]) / (1024 * 1024)
    except OSError:
        pass
    return 0.0


def jobs() -> int:
    """Worker count for independent CPU fits.

    LG_JOBS overrides. Otherwise the default is capped by BOTH cores and FREE MEMORY: each
    worker can hold a multi-GB frame, and this box shares one unified pool with the LLM server
    and the operator's desktop. Measured 2026-11-25: four workers at ~2.5 GB each drove
    MemAvailable to 2 GB and the desktop froze (DEC-682) — so a worker needs ~6 GB of headroom,
    and when memory is tight the pool shrinks instead of starving the machine.
    """
    env = os.environ.get("LG_JOBS")
    if env:
        return max(1, int(env))
    cores = os.cpu_count() or 2
    by_mem = max(1, int(_mem_available_gb() // 6))
    return max(1, min(MAX_DEFAULT_JOBS, cores, by_mem))


def polars_engine():
    """The Polars engine to pass to `.collect(engine=...)`, or None for the CPU engine.

    Opt-in only: set LG_POLARS_GPU=1. Returns None when the GPU engine is unavailable so a
    caller never has to guard the import; `raise_on_fail=False` keeps a fallback to CPU.
    """
    if os.environ.get("LG_POLARS_GPU") != "1":
        return None
    try:
        import polars as pl

        return pl.GPUEngine(raise_on_fail=False)
    except Exception:  # noqa: BLE001 - no GPU dataframe stack installed
        return None

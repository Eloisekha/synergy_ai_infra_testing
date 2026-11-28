"""
Single place for everything that used to be hard-coded in the scripts.

An ExperimentSpec fixes:
  - which model / engine limits are used,
  - how requests are sampled,
  - which workload (prompts) is sent,
  - which single flags take part (their order defines the pair order),
  - where reports live and which frozen ranking is used for scoring.

Read-only analysis can be pointed at another reports folder with
REPORTS_DIR=<folder> (e.g. REPORTS_DIR=reports_old).

Select a spec with the environment variable EXPERIMENT_SPEC
(default: frozen_6flag_v1). Child processes inherit it, so
run_all_pairs.py -> pair_signals.py stay consistent.

To try another model / workload / flag set: add a new entry to SPECS
(do NOT edit frozen_6flag_v1 -- it is the pre-registered experiment).
"""

import os
from dataclasses import dataclass, field, replace
from typing import Any

HERE = os.path.dirname(os.path.abspath(__file__))

DEFAULT_SPEC = "frozen_6flag_v1"


@dataclass(frozen=True)
class ExperimentSpec:
    name: str

    # engine
    model: str = "Qwen/Qwen2.5-0.5B-Instruct"
    max_model_len: int = 4096
    gpu_memory_utilization: float = 0.3

    # sampling
    temperature: float = 0.0
    max_tokens: int = 8

    # workload (see workloads.py)
    workload: str = "shared_prefix_two_requests"
    workload_params: dict[str, Any] = field(default_factory=dict)

    # single flags (keys of flags.FLAGS); order = pair order
    flags: tuple[str, ...] = ()

    # outputs / frozen score; relative paths are relative to this folder
    reports_dir: str = "reports"
    frozen_ranking: str | None = None

    # ---- resolved paths -------------------------------------------------

    def _abs(self, path: str) -> str:
        return path if os.path.isabs(path) else os.path.join(HERE, path)

    @property
    def signals_dir(self) -> str:
        return os.path.join(self._abs(self.reports_dir), "signals")

    @property
    def pair_root(self) -> str:
        return os.path.join(self._abs(self.reports_dir), "pair_signals")

    @property
    def frozen_ranking_path(self) -> str | None:
        return self._abs(self.frozen_ranking) if self.frozen_ranking else None


SPECS: dict[str, ExperimentSpec] = {
    # Exactly the values that were hard-coded before the refactor.
    "frozen_6flag_v1": ExperimentSpec(
        name="frozen_6flag_v1",
        workload="shared_prefix_two_requests",
        workload_params={"prompt_repeat": 150},
        flags=(
            "async_scheduling_off",
            "block_size_32",
            "chunked_prefill",
            "enforce_eager",
            "prefix_caching",
            "scheduler_reserve_full_isl_off",
        ),
        reports_dir="reports",
        frozen_ranking="frozen/frozen_6flag_v1_ranking.json",
    ),
}


# Reports written before ExperimentSpec existed have no "spec" field.
# They were all produced with the values that are now frozen_6flag_v1.
LEGACY_SPEC = "frozen_6flag_v1"


def report_matches_spec(report: dict, spec: ExperimentSpec) -> bool:
    """True if the report was produced under this spec."""
    return report.get("spec", LEGACY_SPEC) == spec.name


def get_spec(name: str | None = None) -> ExperimentSpec:
    name = name or os.environ.get("EXPERIMENT_SPEC", DEFAULT_SPEC)

    if name not in SPECS:
        raise SystemExit(
            f"Unknown EXPERIMENT_SPEC: {name}\n"
            f"Choose one of: {', '.join(SPECS)}"
        )

    spec = SPECS[name]

    from flags import FLAGS

    unknown = [f for f in spec.flags if f not in FLAGS]
    if unknown:
        raise SystemExit(
            f"Spec {spec.name} uses flags missing from flags.FLAGS: {unknown}"
        )

    override = os.environ.get("REPORTS_DIR")
    if override:
        spec = replace(spec, reports_dir=override)

    return spec
"""
Collect runtime signals for ONE vLLM configuration.
"""

import os
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
os.environ.setdefault("VLLM_LOGGING_LEVEL", "WARNING")

import json
import subprocess
import sys
import time
import traceback
from collections import Counter
from typing import Any

from config import VLLMRunConfig
from flags import FLAGS
from experiment_spec import get_spec
from workloads import build_workload

SPEC = get_spec()
OUT_DIR = SPEC.signals_dir

# "base_repeat" = a second baseline run; used only to measure noise.
BASELINE_NAMES = ("base", "base_repeat")

class FunctionCounter:
    """
    Count Python function entries inside the vLLM package.
    """
    def __init__(self, root:str):
        self.root = os.path.realpath(root) + os.sep
        self.counts = Counter()

        self._mon = sys.monitoring
        self._tool = self._mon.PROFILER_ID
        self._started = False

    def _on_start(self, code, offset):
        path = os.path.realpath(code.co_filename)

        if not path.startswith(self.root):
            return self._mon.DISABLE

        relative_path = path[len(self.root):]
        key = f"{relative_path}::{code.co_qualname}"

        self.counts[key] += 1

    def start(self):
        if self._started:
            return
        
        self._mon.use_tool_id(self._tool, "vllm-signals")
        self._mon.register_callback(
            self._tool,
            self._mon.events.PY_START,
            self._on_start,
        )
        self._mon.set_events(
            self._tool,
            self._mon.events.PY_START,
        )

        self._started = True

    def stop(self):
        if not self._started:
            return

        self._mon.set_events(self._tool, 0)
        self._mon.register_callback(
            self._tool,
            self._mon.events.PY_START,
            None,
        )
        self._mon.free_tool_id(self._tool)

        self._started = False

def count_scheduler_calls(counts: dict[str, int]) -> int:
    """
    Sanity check: confirm that scheduler-related Python code was visible.
    """

    return sum(
        count
        for name, count in counts.items()
        if "v1/core/sched" in name
    )

def measure_request(
    llm,
    sampling,
    prompt:str,
    vllm_root:str,
) -> tuple[Any, dict]:
    counter = FunctionCounter(vllm_root)

    start_time = None
    output = None

    try:
        counter.start()

        start_time = time.perf_counter()

        output = llm.generate(
            [prompt],
            sampling,
            use_tqdm=False,
        )[0]

        latency_s = time.perf_counter() - start_time

    finally:
        counter.stop()

    counts = dict(counter.counts)

    output_token_ids = getattr(
        output.outputs[0],
        "token_ids",
        [],
    )

    result = {
        "prompt_tokens": len(output.prompt_token_ids),
        "generated_tokens": len(output_token_ids),
        "cached_tokens": getattr(
            output,
            "num_cached_tokens",
            None,
        ),
        "latency_s": latency_s,
        "scheduler_calls": count_scheduler_calls(counts),
        "func_count": len(counts),
        "funcs": counts,
    }

    return output, result


def run_one(name: str) -> bool:
    if sys.version_info < (3, 12):
        raise SystemExit(
            "signals.py requires Python 3.12+ "
            "because it uses sys.monitoring"
        )

    # ---------------------------------------------------------
    # Configuration
    # ---------------------------------------------------------

    if name in BASELINE_NAMES:
        extra = {}
    else:
        flag = FLAGS[name]

        extra = {
            flag.name: flag.active,
        }

    config = VLLMRunConfig.from_spec(
        SPEC,
        extra_engine_args=extra,
    )

    report = {
        "name": name,
        "spec": SPEC.name,
        "changed_flag": extra,
        "config": config.engine_args(),
        "status": "error",
    }

    print()
    print("=" * 70)
    print(f"Signals: {name}")
    print(f"Changed: {extra or '(baseline)'}")
    print("=" * 70)

    try:
        import vllm
        from vllm import LLM, SamplingParams

        report["vllm_version"] = vllm.__version__

        # ---------------------------------------------------------
        # Engine creation
        # ---------------------------------------------------------

        llm = LLM(
            **config.engine_args()
        )

        sampling = SamplingParams(
            temperature=SPEC.temperature,
            max_tokens=SPEC.max_tokens,
        )

        # ---------------------------------------------------------
        # Warm-up
        #
        # Not monitored.
        # Startup/warm-up behavior should not pollute the runtime profile.
        # ---------------------------------------------------------

        workload = build_workload(SPEC)

        llm.generate(
            workload["warmup"],
            sampling,
            use_tqdm=False,
        )

        # ---------------------------------------------------------
        # Measured workload
        # ---------------------------------------------------------

        prompt_1, prompt_2 = workload["requests"]

        vllm_root = os.path.dirname(vllm.__file__)

        # ---------------------------------------------------------
        # Request 1
        # ---------------------------------------------------------

        _, request_1 = measure_request(
            llm=llm,
            sampling=sampling,
            prompt=prompt_1,
            vllm_root=vllm_root,
        )

        # ---------------------------------------------------------
        # Request 2
        #
        # Fresh counter, same engine.
        # This lets us distinguish first-request behavior from
        # prefix-reuse behavior.
        # ---------------------------------------------------------

        _, request_2 = measure_request(
            llm=llm,
            sampling=sampling,
            prompt=prompt_2,
            vllm_root=vllm_root,
        )

        report["requests"] = {
            "request_1": request_1,
            "request_2": request_2,
        }

        # ---------------------------------------------------------
        # Probe validity check
        # ---------------------------------------------------------

        total_scheduler_calls = (
            request_1["scheduler_calls"]
            + request_2["scheduler_calls"]
        )

        report["scheduler_calls_total"] = total_scheduler_calls

        if total_scheduler_calls == 0:
            report["status"] = "probe_blind"
            report["note"] = (
                "No scheduler calls were observed in this process. "
                "The Python runtime profile may therefore be incomplete "
                "or invalid for this configuration."
            )
        else:
            report["status"] = "ok"

    except Exception as exc:
        traceback.print_exc()

        report.update(
            {
                "status": "error",
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
        )

    # ---------------------------------------------------------
    # Save report
    # ---------------------------------------------------------

    os.makedirs(
        OUT_DIR,
        exist_ok=True,
    )

    output_path = os.path.join(
        OUT_DIR,
        f"{name}.json",
    )

    with open(
        output_path,
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            report,
            f,
            indent=2,
            ensure_ascii=False,
        )

    # ---------------------------------------------------------
    # Console summary
    # ---------------------------------------------------------

    if report["status"] == "ok":

        r1 = report["requests"]["request_1"]
        r2 = report["requests"]["request_2"]

        print("OK")
        print()
        print(
            "Request 1:"
            f" {r1['func_count']} functions,"
            f" {r1['scheduler_calls']} scheduler calls,"
            f" {r1['latency_s']:.4f}s,"
            f" cached={r1['cached_tokens']}"
        )

        print(
            "Request 2:"
            f" {r2['func_count']} functions,"
            f" {r2['scheduler_calls']} scheduler calls,"
            f" {r2['latency_s']:.4f}s,"
            f" cached={r2['cached_tokens']}"
        )

        print()
        print(f"Saved: {output_path}")

    else:
        print()
        print(
            f"{report['status']}: "
            f"{report.get('error') or report.get('note')}"
        )
        print(f"Saved: {output_path}")

    return report["status"] == "ok"


def main():
    if len(sys.argv) > 2:
        raise SystemExit(
            "Usage: "
            "python engines/vllm/signals.py "
            "[base|base_repeat|<flag name>]"
        )

    # ---------------------------------------------------------
    # Single configuration
    # ---------------------------------------------------------

    if len(sys.argv) == 2:
        name = sys.argv[1]

        if name not in BASELINE_NAMES and name not in SPEC.flags:
            choices = ", ".join(
                [*BASELINE_NAMES, *SPEC.flags]
            )

            raise SystemExit(
                f"Unknown configuration: {name}\n"
                f"Choose one of: {choices}"
            )

        success = run_one(name)

        raise SystemExit(
            0 if success else 1
        )

    # ---------------------------------------------------------
    # All configurations
    #
    # Fresh process for each one so GPU memory / engine state
    # does not leak from one configuration into another.
    # ---------------------------------------------------------

    names = [
        "base",
        "base_repeat",
        *SPEC.flags,
    ]

    for name in names:
        result = subprocess.run(
            [
                sys.executable,
                __file__,
                name,
            ],
            check=False,
        )

        if result.returncode != 0:
            print(
                f"\nWARNING: {name} exited with "
                f"code {result.returncode}"
            )


if __name__ == "__main__":
    main()
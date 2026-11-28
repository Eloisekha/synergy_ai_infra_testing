"""
Collect runtime signals for ONE state of ONE configuration pair.

States:
    00 = both flags at default
    10 = F active, G default
    01 = F default, G active
    11 = both active

Uses the same workload and runtime probe as signals.py.

Usage:
    python3 pair_signals.py 00 block_size_32 prefix_caching
    python3 pair_signals.py 11 block_size_32 prefix_caching
"""

import os

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
os.environ.setdefault("VLLM_LOGGING_LEVEL", "WARNING")

import json
import sys
import time
import traceback
from collections import Counter
from typing import Any

from config import VLLMRunConfig
from flags import FLAGS
from experiment_spec import get_spec
from workloads import build_workload


HERE = os.path.dirname(os.path.abspath(__file__))

SPEC = get_spec()
OUT_ROOT = SPEC.pair_root

VALID_STATES = {
    "00",
    "10",
    "01",
    "11",
}


# ---------------------------------------------------------------------
# Runtime probe
# ---------------------------------------------------------------------

class FunctionCounter:
    """
    Count Python function entries inside the vLLM package.
    """

    def __init__(self, root: str):
        self.root = os.path.realpath(root) + os.sep
        self.counts = Counter()

        self._mon = sys.monitoring
        self._tool = self._mon.PROFILER_ID
        self._started = False

    def _on_start(self, code, offset):
        path = os.path.realpath(
            code.co_filename
        )

        if not path.startswith(self.root):
            return self._mon.DISABLE

        relative_path = path[len(self.root):]

        key = (
            f"{relative_path}::"
            f"{code.co_qualname}"
        )

        self.counts[key] += 1

    def start(self):
        if self._started:
            return

        self._mon.use_tool_id(
            self._tool,
            "vllm-pair-signals",
        )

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

        self._mon.set_events(
            self._tool,
            0,
        )

        self._mon.register_callback(
            self._tool,
            self._mon.events.PY_START,
            None,
        )

        self._mon.free_tool_id(
            self._tool
        )

        self._started = False


def count_scheduler_calls(
    counts: dict[str, int],
) -> int:
    """
    Sanity check that scheduler code was visible.
    """

    return sum(
        count
        for name, count in counts.items()
        if "v1/core/sched" in name
    )


def measure_request(
    llm,
    sampling,
    prompt: str,
    vllm_root: str,
) -> tuple[Any, dict]:
    """
    Measure one request.

    Runtime observables:
        - Python function counts
        - scheduler calls
        - latency
        - cached tokens
        - output text/token IDs
    """

    counter = FunctionCounter(
        vllm_root
    )

    output = None

    try:
        counter.start()

        start_time = time.perf_counter()

        output = llm.generate(
            [prompt],
            sampling,
            use_tqdm=False,
        )[0]

        latency_s = (
            time.perf_counter()
            - start_time
        )

    finally:
        counter.stop()

    counts = dict(
        counter.counts
    )

    completion = output.outputs[0]

    output_token_ids = list(
        getattr(
            completion,
            "token_ids",
            [],
        )
    )

    result = {
        "prompt_tokens": len(
            output.prompt_token_ids
        ),

        "generated_tokens": len(
            output_token_ids
        ),

        "cached_tokens": getattr(
            output,
            "num_cached_tokens",
            None,
        ),

        "latency_s": latency_s,

        "scheduler_calls": (
            count_scheduler_calls(
                counts
            )
        ),

        "func_count": len(
            counts
        ),

        "funcs": counts,

        # Keep output too, so the 4-state experiment
        # can later check both runtime and semantic behavior.
        "output_text": getattr(
            completion,
            "text",
            "",
        ),

        "output_token_ids": (
            output_token_ids
        ),
    }

    return output, result


# ---------------------------------------------------------------------
# Pair configuration
# ---------------------------------------------------------------------

def build_state_args(
    state: str,
    flag_f_name: str,
    flag_g_name: str,
) -> dict:
    """
    Convert 00/10/01/11 into explicit vLLM engine arguments.
    """

    if state not in VALID_STATES:
        raise ValueError(
            f"invalid state: {state}"
        )

    if flag_f_name not in SPEC.flags:
        raise ValueError(
            f"flag not in spec {SPEC.name}: {flag_f_name}"
        )

    if flag_g_name not in SPEC.flags:
        raise ValueError(
            f"flag not in spec {SPEC.name}: {flag_g_name}"
        )

    if flag_f_name == flag_g_name:
        raise ValueError(
            "F and G must be different flags"
        )

    flag_f = FLAGS[
        flag_f_name
    ]

    flag_g = FLAGS[
        flag_g_name
    ]

    if flag_f.name == flag_g.name:
        raise ValueError(
            "F and G map to the same underlying "
            f"vLLM argument: {flag_f.name}"
        )

    f_active = (
        state[0] == "1"
    )

    g_active = (
        state[1] == "1"
    )

    return {
        flag_f.name: (
            flag_f.active
            if f_active
            else flag_f.default
        ),

        flag_g.name: (
            flag_g.active
            if g_active
            else flag_g.default
        ),
    }


def pair_dir(
    flag_f_name: str,
    flag_g_name: str,
) -> str:
    return os.path.join(
        OUT_ROOT,
        f"{flag_f_name}__{flag_g_name}",
    )


# ---------------------------------------------------------------------
# Run one state
# ---------------------------------------------------------------------

def run_one(
    state: str,
    flag_f_name: str,
    flag_g_name: str,
) -> bool:

    if sys.version_info < (3, 12):
        raise SystemExit(
            "pair_signals.py requires Python 3.12+ "
            "because it uses sys.monitoring"
        )

    extra = build_state_args(
        state,
        flag_f_name,
        flag_g_name,
    )

    config = VLLMRunConfig.from_spec(
        SPEC,
        extra_engine_args=extra,
    )

    report = {
        "spec": SPEC.name,

        "pair": {
            "flag_f": flag_f_name,
            "flag_g": flag_g_name,
        },

        "state": state,

        "state_meaning": {
            "f_active": state[0] == "1",
            "g_active": state[1] == "1",
        },

        "state_engine_args": extra,

        "config": (
            config.engine_args()
        ),

        "status": "error",
    }

    print()
    print("=" * 78)
    print(
        f"Pair signals: "
        f"{flag_f_name} × {flag_g_name}"
    )
    print(
        f"State: {state}"
    )
    print(
        f"Engine args: {extra}"
    )
    print("=" * 78)

    try:
        import vllm

        from vllm import (
            LLM,
            SamplingParams,
        )

        report["vllm_version"] = (
            vllm.__version__
        )

        # ---------------------------------------------------------
        # Engine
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
        # Same as signals.py and intentionally unmeasured.
        # ---------------------------------------------------------

        workload = build_workload(SPEC)

        llm.generate(
            workload["warmup"],
            sampling,
            use_tqdm=False,
        )

        # ---------------------------------------------------------
        # Same workload as single-flag profiling
        # ---------------------------------------------------------

        prompt_1, prompt_2 = workload["requests"]

        vllm_root = os.path.dirname(
            vllm.__file__
        )

        _, request_1 = measure_request(
            llm=llm,
            sampling=sampling,
            prompt=prompt_1,
            vllm_root=vllm_root,
        )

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

        total_scheduler_calls = (
            request_1[
                "scheduler_calls"
            ]
            + request_2[
                "scheduler_calls"
            ]
        )

        report[
            "scheduler_calls_total"
        ] = total_scheduler_calls

        if total_scheduler_calls == 0:
            report["status"] = (
                "probe_blind"
            )

            report["note"] = (
                "No scheduler calls were observed. "
                "Runtime profile may be incomplete."
            )

        else:
            report["status"] = "ok"

    except Exception as exc:
        traceback.print_exc()

        report.update(
            {
                "status": "error",
                "error_type": (
                    type(exc).__name__
                ),
                "error": str(exc),
            }
        )

    # -------------------------------------------------------------
    # Save
    # -------------------------------------------------------------

    out_dir = pair_dir(
        flag_f_name,
        flag_g_name,
    )

    os.makedirs(
        out_dir,
        exist_ok=True,
    )

    output_path = os.path.join(
        out_dir,
        f"{state}.json",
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

    # -------------------------------------------------------------
    # Summary
    # -------------------------------------------------------------

    if report["status"] == "ok":
        r1 = report[
            "requests"
        ]["request_1"]

        r2 = report[
            "requests"
        ]["request_2"]

        print()
        print("OK")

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

    else:
        print()
        print(
            f"{report['status']}: "
            f"{report.get('error') or report.get('note')}"
        )

    print(
        f"Saved: {output_path}"
    )

    return (
        report["status"] == "ok"
    )


# ---------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------

def main():
    if len(sys.argv) != 4:
        raise SystemExit(
            "Usage:\n"
            "  python3 pair_signals.py "
            "<00|10|01|11> <flag_f> <flag_g>"
        )

    state = sys.argv[1]
    flag_f_name = sys.argv[2]
    flag_g_name = sys.argv[3]

    success = run_one(
        state,
        flag_f_name,
        flag_g_name,
    )

    raise SystemExit(
        0 if success else 1
    )


if __name__ == "__main__":
    main()
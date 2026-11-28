"""
Workloads: what is sent to the engine.

A workload returns
    {"warmup": [str, ...], "requests": [prompt_1, prompt_2]}

Exactly two measured requests: reports use request_1 / request_2 keys
(first-request behaviour vs prefix-reuse behaviour).
"""

from typing import Callable

_PREFIX_UNIT = (
    "The cache and the prompt of token in the cache "
    "is the prompt. "
)


def shared_prefix_two_requests(prompt_repeat: int = 150) -> dict:
    prompt_1 = _PREFIX_UNIT * prompt_repeat

    # Almost identical prefix, intentionally: request 2 may reuse
    # cached prefix state.
    prompt_2 = prompt_1 + " Now answer."

    return {
        "warmup": ["Hello, my name is"],
        "requests": [prompt_1, prompt_2],
    }


WORKLOADS: dict[str, Callable[..., dict]] = {
    "shared_prefix_two_requests": shared_prefix_two_requests,
}


def build_workload(spec) -> dict:
    if spec.workload not in WORKLOADS:
        raise SystemExit(
            f"Unknown workload: {spec.workload}\n"
            f"Choose one of: {', '.join(WORKLOADS)}"
        )

    w = WORKLOADS[spec.workload](**spec.workload_params)

    if len(w["requests"]) != 2:
        raise SystemExit("A workload must contain exactly 2 requests")

    return w
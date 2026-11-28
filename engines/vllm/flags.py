from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Flag:
    name: str
    default: Any
    active: Any


FLAGS = {
    "chunked_prefill": Flag(
        name="enable_chunked_prefill",
        default=True,
        active=False,
    ),
    "prefix_caching": Flag(
        name="enable_prefix_caching",
        default=True,
        active=False,
    ),

    "enforce_eager": Flag(
        name="enforce_eager",
        default=False,
        active=True
    ),

    "block_size_32": Flag(
    name="block_size",
    default=16,
    active=32,
    ),

    "async_scheduling_off": Flag(
        name="async_scheduling",
        default=True,
        active=False,
    ),

    "scheduler_reserve_full_isl_off": Flag(
        name="scheduler_reserve_full_isl",
        default=True,
        active=False,
    ),

    "disable_hybrid_kv_cache_manager": Flag(
        name="disable_hybrid_kv_cache_manager",
        default=None,
        active=True,
    ),

    "disable_custom_all_reduce": Flag(
        name="disable_custom_all_reduce",
        default=False,
        active=True,
    ),
}
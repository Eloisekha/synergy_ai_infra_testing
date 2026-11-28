from dataclasses import dataclass
from typing import Any

@dataclass
class VLLMRunConfig:
    model: str = "Qwen/Qwen2.5-0.5B-Instruct"
    max_model_len: int = 4096
    max_tokens: int = 32
    gpu_memory_utilization: float = 0.3

    extra_engine_args: dict[str, Any] | None = None

    def engine_args(self) -> dict[str, Any]:
        args = {
            "model": self.model,
            "max_model_len": self.max_model_len,
            "gpu_memory_utilization": self.gpu_memory_utilization,
        }

        if self.extra_engine_args:
            args.update(self.extra_engine_args)

        return args

    @classmethod
    def from_spec(cls, spec, extra_engine_args=None):
        """Build the run config from an ExperimentSpec."""
        return cls(
            model=spec.model,
            max_model_len=spec.max_model_len,
            max_tokens=spec.max_tokens,
            gpu_memory_utilization=spec.gpu_memory_utilization,
            extra_engine_args=extra_engine_args,
        )

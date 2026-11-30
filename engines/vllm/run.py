import sys
import json
import os
import traceback
import torch
import vllm
from vllm import LLM, SamplingParams

from config import VLLMRunConfig
from flags import FLAGS
from pairs import STATES, pair_configs, report_dir, resolve_pair

def print_environment():
    print("=== Environment ===")
    print(f"Python: {sys.version.split()[0]}")
    print(f"vLLM: {vllm.__version__}")
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")

    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")


TOP_K_LOGPROBS = 5


def logprob_steps(completion):
    """
    [stage: model]
    completion.logprobs is a list with one entry per generated token.
    Each entry is a dict {token_id: Logprob(logprob, rank, decoded_token)}.
    JSON cannot use int keys, so turn each step into a list sorted by rank
    (rank 1 = the model's top choice).
    """
    steps = []

    for step in completion.logprobs or []:
        candidates = [
            {
                "token_id": int(token_id),
                "logprob": float(lp.logprob),
                "rank": lp.rank,
                "decoded": lp.decoded_token,
            }
            for token_id, lp in step.items()
        ]
        candidates.sort(key=lambda c: c["rank"] if c["rank"] is not None else 10**9)
        steps.append(candidates)

    return steps


def stage_record(test, output):
    """Everything stage_oracle.py needs for ONE prompt."""
    completion = output.outputs[0]

    return {
        "id": test["id"],
        "group": test.get("group"),
        "correct_answer": test["answer"],

        # [stage: preprocessing] text -> token IDs
        "prompt_token_ids": list(output.prompt_token_ids),

        # [stage: model] which token was picked at each step + top-5 candidates
        "token_ids": list(completion.token_ids),
        "logprobs": logprob_steps(completion),

        # [stage: post-processing] token IDs -> text, NOT stripped
        "raw_text": completion.text,
        "finish_reason": completion.finish_reason,
    }


def run(config: VLLMRunConfig, state: str, flag_f:str, flag_g:str):
    print_environment()

    out_dir = report_dir(flag_f, flag_g)
    report_path = os.path.join(out_dir, f"{state}.json")

    # Remove a stale report before starting a new run.
    if os.path.exists(report_path):
        os.remove(report_path)

    print("\n=== Configuration ===")
    print(config)

    report = {
        "state": state,
        "flag_f": flag_f,
        "flag_g": flag_g,
        "config": config.engine_args(),
    }

    try:
        llm = LLM(**config.engine_args())

        sampling_params = SamplingParams(
            temperature=0.0,
            max_tokens=config.max_tokens,
            # [stage: model] ask vLLM for the top-5 candidates at every generated position, so we can see how confident the model was.
            logprobs=TOP_K_LOGPROBS,
        )

        #### to read the 20 test prompts from prompts.json ####
        prompts_path = os.path.join(os.path.dirname(__file__), "prompts.json")
        with open(prompts_path) as f:
            tests = json.load(f)

        # Debug helper: N_PROMPTS=1 runs only the first prompt.
        n_prompts = os.environ.get("N_PROMPTS")
        if n_prompts:
            tests = tests[: int(n_prompts)]

        prompts = [t["prompt"] for t in tests]

        # (preprocessing): llm.generate() sends the raw text.
        outputs = llm.generate(
            prompts,
            sampling_params,
        )

        #### to collect all answers ####
        answers = [o.outputs[0].text.strip() for o in outputs]
        text = "\n".join(answers)

        print("\n=== Output ===")
        print(text)

        report.update({
            "status": "ok",
            "output": text,
            "error_type": None,
            "error": None,
        })

        #### to save each prompt's correct answer next to vLLM's answer ####
        report["results"] = [
            {"id": t["id"], "correct_answer": t["answer"], "vllm_answer": a}
            for t, a in zip(tests, answers)
        ]

        #### stage-by-stage data for stage_oracle.py ####
        report["prompt_mode"] = "raw_generate_no_chat_template"
        report["environment"] = {
            "vllm": vllm.__version__,
            "torch": torch.__version__,
            "gpu": (
                torch.cuda.get_device_name(0)
                if torch.cuda.is_available() else None
            ),
        }
        report["stages"] = [
            stage_record(t, o) for t, o in zip(tests, outputs)
        ]

        success = True

    except Exception as exc:
        print("\n=== Error ===")
        print(f"{type(exc).__name__}: {exc}")

        report.update({
            "status": "error",
            "output": None,
            "error_type": type(exc).__name__,
            "error": str(exc),
        })

        traceback.print_exc()

        success = False

    os.makedirs(out_dir, exist_ok=True)

    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    return success


def main():
    if len(sys.argv) < 2:
        raise SystemExit(
            "Usage: python engines/vllm/run.py "
            "<00|10|01|11> [flag_f flag_g]"
        )

    state = sys.argv[1]

    if state not in STATES:
        raise SystemExit(
            f"Invalid state: {state}. "
            f"Choose one of: {', '.join(STATES)}"
        )

    try:
        flag_f, flag_g = resolve_pair(sys.argv[2:])
    except ValueError as exc:
        raise SystemExit(
            "Usage: python engines/vllm/run.py "
            "<00|10|01|11> [flag_f flag_g]\n"
            f"{exc}"
        )

    configs = pair_configs(
        FLAGS[flag_f],
        FLAGS[flag_g],
    )

    config = VLLMRunConfig(
        extra_engine_args=configs[state]
    )

    print(f"=== State: {state} ===")
    print(f"=== Pair: {flag_f} x {flag_g} ===")

    success = run(
        config,
        state,
        flag_f,
        flag_g,
    )

    if not success:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
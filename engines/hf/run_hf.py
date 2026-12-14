"""
CPU / MacBook prototype of the stage experiment (NO GPU, NO vLLM).

Same 20 prompts, same model (Qwen2.5-0.5B-Instruct), greedy decoding
(= temperature 0), but run with Hugging Face transformers instead of vLLM.
The reports use the same "stages" format as engines/vllm/run.py, so the
same stage_oracle.py can compare them.

Two "flags" that exist on a Mac, in place of vLLM flags:
    F = device   : 0 -> cpu,             1 -> mps (Apple GPU)
    G = batching : 0 -> one prompt alone, 1 -> all prompts in one batch
                                            (left padding)
    states 00, 10, 01, 11 like the vLLM experiment.

dtype is fixed to float32 in every state, and the prompt is raw text
(no chat template), like run.py.

Usage (repo root):
    python engines/hf/run_hf.py                 # all 4 states, 20 prompts
    N_PROMPTS=1 python engines/hf/run_hf.py     # quick check
    STAGE_DIR=reports/hf_mac python engines/vllm/stage_oracle.py
"""

import json
import os
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = os.environ.get("HF_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
MAX_NEW_TOKENS = 32
TOP_K = 5
DTYPE = torch.float32

OUT_DIR = os.environ.get("STAGE_DIR", "reports/hf_mac")
DEVICE_ON = os.environ.get("HF_DEVICE_ON", "mps")   # device used when F = 1

HERE = os.path.dirname(os.path.abspath(__file__))
PROMPTS_PATH = os.path.join(HERE, "..", "vllm", "prompts.json")

STATES = {
    #        device      batched
    "00": ("cpu",        False),
    "10": (DEVICE_ON,    False),
    "01": ("cpu",        True),
    "11": (DEVICE_ON,    True),
}


# ---------------------------------------------------------------- helpers

def load_tests():
    with open(PROMPTS_PATH) as f:
        tests = json.load(f)

    n = os.environ.get("N_PROMPTS")
    return tests[: int(n)] if n else tests


def top_candidates(logits_row, tokenizer):
    """
    [stage: model] raw logits of ONE position -> top-5 list sorted by rank.
    log_softmax turns logits into log-probabilities (same scale as vLLM's
    logprobs).
    """
    logprobs = torch.log_softmax(logits_row.float(), dim=-1)
    values, ids = torch.topk(logprobs, TOP_K)

    return [
        {
            "token_id": int(i),
            "logprob": float(v),
            "rank": r + 1,
            "decoded": tokenizer.decode([int(i)]),
        }
        for r, (v, i) in enumerate(zip(values.tolist(), ids.tolist()))
    ]


def cut_at_eos(gen_ids, eos_ids):
    """Keep tokens up to and including the first EOS (later ones are padding)."""
    for i, t in enumerate(gen_ids):
        if t in eos_ids:
            return gen_ids[: i + 1]
    return gen_ids


def generate(model, tokenizer, prompts, device):
    """
    Greedy decoding for a list of prompts (one batch).
    Returns, per prompt: prompt_token_ids, token_ids, logprobs, raw_text.
    """
    enc = tokenizer(prompts, return_tensors="pt", padding=True).to(device)

    with torch.no_grad():
        out = model.generate(
            **enc,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,            # greedy = temperature 0
            temperature=None,
            top_p=None,
            top_k=None,
            repetition_penalty=1.0,     # the model's default config uses 1.05; turn it off
            output_logits=True,         # raw logits before any processing
            return_dict_in_generate=True,
            pad_token_id=tokenizer.pad_token_id,
        )

    eos = model.generation_config.eos_token_id
    eos_ids = set(eos if isinstance(eos, list) else [eos])

    input_len = enc["input_ids"].shape[1]
    results = []

    for b in range(len(prompts)):
        # [stage: preprocessing] the token IDs actually fed in (padding removed)
        mask = enc["attention_mask"][b].bool()
        prompt_ids = enc["input_ids"][b][mask].tolist()

        # [stage: model] generated tokens + top-5 at each position
        gen = cut_at_eos(out.sequences[b, input_len:].tolist(), eos_ids)
        steps = [
            top_candidates(out.logits[t][b], tokenizer)
            for t in range(len(gen))
        ]

        # [stage: post-processing] token IDs -> text (not stripped)
        text = tokenizer.decode(gen, skip_special_tokens=True)

        results.append({
            "prompt_token_ids": prompt_ids,
            "token_ids": gen,
            "logprobs": steps,
            "raw_text": text,
        })

    return results


# ---------------------------------------------------------------- main

def run_state(state, tests, tokenizer):
    device, batched = STATES[state]

    if device == "mps" and not torch.backends.mps.is_available():
        raise SystemExit("MPS is not available on this machine.")

    print(f"\n=== State {state}: device={device}, batched={batched} ===")
    start = time.perf_counter()

    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=DTYPE).to(device)
    model.eval()

    prompts = [t["prompt"] for t in tests]

    if batched:
        outputs = generate(model, tokenizer, prompts, device)
    else:
        outputs = []
        for p in prompts:
            outputs += generate(model, tokenizer, [p], device)

    stages = []
    for t, o in zip(tests, outputs):
        stages.append({
            "id": t["id"],
            "group": t.get("group"),
            "correct_answer": t["answer"],
            **o,
        })
        print(f"{t['id']:3s} {o['raw_text'].strip()[:60]!r}")

    report = {
        "state": state,
        "status": "ok",
        "engine": "hf-transformers",
        "model": MODEL,
        "device": device,
        "batched": batched,
        "dtype": str(DTYPE),
        "prompt_mode": "raw_generate_no_chat_template",
        "torch": torch.__version__,
        "seconds": round(time.perf_counter() - start, 1),
        "stages": stages,
    }

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, f"{state}.json"), "w") as f:
        json.dump(report, f, indent=2)

    print(f"saved {OUT_DIR}/{state}.json ({report['seconds']} s)")


def main():
    tests = load_tests()

    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    tokenizer.padding_side = "left"          # needed for batched generation
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    for state in STATES:
        run_state(state, tests, tokenizer)


if __name__ == "__main__":
    main()
"""
stage_oracle_experiment.py - week-8 stage oracle on ONE new config pair, CPU only.

Run from the repo root (Colab CPU is enough, nothing to install):
    python engines/vllm/stage_oracle_experiment.py

Pair under test (the ONLY thing that changes):
    F = attention backend   sdpa (default)    -> eager
    G = KV-cache layout     dynamic (default) -> static (pre-allocated)

    state 00 = F default, G default   (baseline, run twice)
    state 10 = F changed
    state 01 = G changed
    state 11 = both changed

Everything on the "What Must Stay Fixed" slide is fixed:
    weights + version   Qwen2.5-0.5B-Instruct, revision pinned to one commit (saved)
    tokenizer/template  same files, raw text, no chat template
    dtype               float32 for model and KV cache
    picking settings    greedy (temp 0), repetition_penalty 1.0, max_new_tokens 32
    hardware + libs     same machine (CPU), 2 threads; torch/transformers versions saved
    prompts + order     the same 20 prompts (prompts.json), same order, one at a time
    starting state      fresh process per state, empty cache
    repeat run          baseline 00 run twice, must match

Positive control (NOT part of the pair): the same baseline, but the prefix-cache
key ignores token content, so a request reuses another request's KV cache.
This is the real vLLM bug class "cache hit for an input that is not the same".
It only checks that the oracle can say ENGINE_BUG at all.

Output: reports/stage_oracle_attention_x_kvcache/  summary.csv, per_prompt.csv
"""

import copy
import csv
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PROMPTS = os.path.join(HERE, "prompts.json")
OUT = os.path.join("reports", "stage_oracle_attention_x_kvcache")
MODEL = os.environ.get("MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
TIE_GAP = float(os.environ.get("TIE_GAP", "1.0"))
MAX_NEW_TOKENS = 32
THREADS = 2
TOP_K = 5
BLOCK = 16

F = ("attention", "sdpa", "eager")
G = ("kv_cache", "dynamic", "static")

RUNS = {
    #  name                 (attention, kv_cache, inject_bug)
    "00":                   ("sdpa",  "dynamic", False),
    "00_repeat":            ("sdpa",  "dynamic", False),
    "10":                   ("eager", "dynamic", False),
    "01":                   ("sdpa",  "static",  False),
    "11":                   ("eager", "static",  False),
    "control_cache_bug":    ("sdpa",  "dynamic", True),
}
EXPECTED = {"00_repeat": {"SAME"}, "10": {"SAME", "ROUNDING"}, "01": {"SAME", "ROUNDING"},
            "11": {"SAME", "ROUNDING"}, "control_cache_bug": {"ENGINE_BUG"}}


# ====================================================================== one run (fresh process)

def crop_to(cache, k):
    n = cache.get_seq_length()
    if n <= k:
        return
    try:
        cache.crop(k)
    except ValueError:
        cache.crop(-(n - k))


def run_state(name):
    import torch
    import transformers
    from transformers import (AutoModelForCausalLM, AutoTokenizer, DynamicCache,
                              GenerationConfig)

    attention, kv_cache, inject_bug = RUNS[name]
    torch.set_num_threads(THREADS)
    torch.manual_seed(0)
    rev = os.environ.get("REVISION") or None
    kw = {"revision": rev} if rev else {}

    tok = AutoTokenizer.from_pretrained(MODEL, **kw)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.float32, attn_implementation=attention, **kw).eval()

    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    # built from zero, so the model's own defaults (repetition_penalty 1.05 etc.) are NOT used
    gc = GenerationConfig(do_sample=False, max_new_tokens=MAX_NEW_TOKENS, repetition_penalty=1.0,
                          eos_token_id=sorted(eos),
                          pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else min(eos),
                          output_scores=True, return_dict_in_generate=True)
    if kv_cache == "static":
        gc.cache_implementation = "static"

    with open(PROMPTS) as f:
        tests = json.load(f)

    records, stored, t0 = [], [], time.time()
    with torch.no_grad():
        for t in tests:
            ids = tok(t["prompt"], return_tensors="pt")["input_ids"]          # raw text, no template
            pids, L = ids[0].tolist(), ids.shape[1]
            extra, cached = {}, 0

            if inject_bug and stored:
                # BUG: the cache key ignores token CONTENT -> reuse the previous request's KV
                k = min(stored[-1].get_seq_length(), L - 1) // BLOCK * BLOCK
                if k > 0:
                    cache = copy.deepcopy(stored[-1])
                    crop_to(cache, k)
                    extra, cached = {"past_key_values": cache}, k

            out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                                 generation_config=gc, **extra)

            gen = []
            for i in out.sequences[0, L:].tolist():
                gen.append(int(i))
                if int(i) in eos:
                    break
            steps = []
            for s, chosen in enumerate(gen):
                lp = torch.log_softmax(out.scores[s][0].float(), dim=-1)
                vals, top = torch.topk(lp, TOP_K)
                cand = [{"token_id": int(a), "logprob": float(v)} for v, a in zip(vals, top)]
                if chosen not in [c["token_id"] for c in cand]:
                    cand.append({"token_id": chosen, "logprob": float(lp[chosen])})
                steps.append(cand)

            records.append({"id": t["id"], "group": t.get("group"), "correct_answer": t["answer"],
                            "prompt_token_ids": pids,                       # checkpoint A
                            "token_ids": gen, "logprobs": steps,            # checkpoint B
                            "raw_text": tok.decode(gen, skip_special_tokens=True),  # checkpoint C
                            "cached_tokens": cached})
            print(f"  {t['id']:4s} {records[-1]['raw_text'].strip()[:50]!r}", flush=True)

            if inject_bug:
                c = DynamicCache()
                model(input_ids=ids, past_key_values=c, use_cache=True)
                stored.append(c)

    report = {"state": name, "attention": attention, "kv_cache": kv_cache, "inject_bug": inject_bug,
              "fixed": {"model": MODEL, "revision": rev, "dtype": "float32", "chat_template": False,
                        "greedy": True, "repetition_penalty": 1.0, "max_new_tokens": MAX_NEW_TOKENS,
                        "threads": THREADS, "device": "cpu", "torch": torch.__version__,
                        "transformers": transformers.__version__},
              "seconds": round(time.time() - t0, 1), "records": records}
    with open(os.path.join(OUT, f"{name}.json"), "w") as f:
        json.dump(report, f, indent=1)
    print(f"  done in {report['seconds']} s")


# ====================================================================== stage oracle (week-8 rule)

def first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def lp_of(step, tid):
    for c in step or []:
        if c["token_id"] == tid:
            return c["logprob"]
    return None


def judge_prompt(base, other):
    """A: prompt IDs -> B: generated IDs (+ gap at first difference) -> C: text."""
    if base["prompt_token_ids"] != other["prompt_token_ids"]:
        return "PREPROCESSING", None, None
    i = first_diff(base["token_ids"], other["token_ids"])
    if i is None:
        return ("SAME" if base["raw_text"] == other["raw_text"] else "POSTPROCESSING"), None, None
    if i >= len(base["token_ids"]) or i >= len(other["token_ids"]):
        return "ROUNDING", i, None
    step = base["logprobs"][i]
    top = lp_of(step, base["token_ids"][i])
    alt = lp_of(step, other["token_ids"][i])
    gap = top - (alt if alt is not None else min(c["logprob"] for c in step))
    return ("ROUNDING" if gap < TIE_GAP else "ENGINE_BUG"), i, gap


def correct(r):
    return r["correct_answer"].strip().lower() in r["raw_text"].strip().lower()


def load(name):
    p = os.path.join(OUT, f"{name}.json")
    return json.load(open(p)) if os.path.exists(p) else None


def judge():
    base = load("00")
    if not base:
        raise SystemExit("state 00 missing (it crashed; see the error above)")
    B = {r["id"]: r for r in base["records"]}
    order = ["SAME", "POSTPROCESSING", "ROUNDING", "PREPROCESSING", "ENGINE_BUG"]
    rows, summary = [], []

    for name in RUNS:
        if name == "00":
            continue
        rep = load(name)
        if not rep:
            summary.append([name, "CRASH", "-", "-", "-", "-", "NO"])
            continue
        verdicts, gaps = [], []
        for r in rep["records"]:
            v, i, gap = judge_prompt(B[r["id"]], r)
            verdicts.append(v)
            if gap is not None:
                gaps.append(gap)
            rows.append({"state": name, "prompt": r["id"], "group": r["group"], "verdict": v,
                         "first_diff": i, "gap": None if gap is None else round(gap, 4),
                         "base_correct": correct(B[r["id"]]), "state_correct": correct(r),
                         "base_text": B[r["id"]]["raw_text"].strip()[:40],
                         "state_text": r["raw_text"].strip()[:40]})
        worst = max(verdicts, key=order.index)
        summary.append([name, worst, verdicts.count("ENGINE_BUG"), verdicts.count("ROUNDING"),
                        f"{sum(correct(r) for r in rep['records'])}/{len(rep['records'])}",
                        "-" if not gaps else f"{min(gaps):.3f}..{max(gaps):.3f}",
                        "yes" if worst in EXPECTED[name] else "NO"])

    # interaction: only 11 differs from 00 while 10 and 01 do not
    R = {k: load(k) for k in ("10", "01", "11")}
    inter = []
    if all(R.values()):
        R = {k: {r["id"]: r for r in v["records"]} for k, v in R.items()}
        inter = [p for p, b in B.items()
                 if R["11"][p]["token_ids"] != b["token_ids"]
                 and R["10"][p]["token_ids"] == b["token_ids"]
                 and R["01"][p]["token_ids"] == b["token_ids"]]

    # model mistakes: wrong at 00 and identical in 10, 01, 11
    mistakes = [p for p, b in B.items() if not correct(b)
                and all(r["verdict"] == "SAME" for r in rows
                        if r["prompt"] == p and r["state"] in ("10", "01", "11"))]

    with open(os.path.join(OUT, "per_prompt.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    head = ["state", "verdict", "#engine_bug", "#rounding", "correct", "gap range", "as expected?"]
    with open(os.path.join(OUT, "summary.csv"), "w", newline="") as f:
        csv.writer(f).writerows([head] + summary)

    fx = base["fixed"]
    print(f"\nPair: F = {F[0]} ({F[1]} -> {F[2]})  x  G = {G[0]} ({G[1]} -> {G[2]})")
    print(f"Fixed: {fx['model']} @ {fx['revision']}, float32, greedy, penalty 1.0, "
          f"{fx['max_new_tokens']} tokens, CPU {fx['threads']} threads, torch {fx['torch']}, "
          f"transformers {fx['transformers']}, TIE_GAP {TIE_GAP}")
    print(f"State 00 correct: {sum(correct(r) for r in base['records'])}/{len(base['records'])}")
    print("Model mistakes (wrong, same in 00/10/01/11):", ", ".join(mistakes) or "-")
    widths = [19, 14, 13, 11, 9, 16, 13]
    print("\n" + "".join(h.ljust(w) for h, w in zip(head, widths)))
    for s in summary:
        print("".join(str(x).ljust(w) for x, w in zip(s, widths)))
    print(f"\nInteraction (only 11 differs): {len(inter)} prompts {', '.join(inter) or ''}")
    print(f"Details: {OUT}/per_prompt.csv")


# ====================================================================== main

def main():
    if len(sys.argv) > 2 and sys.argv[1] == "--state":
        run_state(sys.argv[2])
        return
    os.makedirs(OUT, exist_ok=True)
    if "--judge" not in sys.argv:
        if not os.environ.get("REVISION") and not os.path.isdir(MODEL):
            try:
                from huggingface_hub import HfApi
                os.environ["REVISION"] = HfApi().model_info(MODEL).sha
            except Exception as exc:
                print("could not pin revision:", exc)
        print("Pinned revision:", os.environ.get("REVISION"))
        for name in RUNS:
            print(f"\n=== state {name} ===", flush=True)
            subprocess.run([sys.executable, os.path.abspath(__file__), "--state", name], check=False)
    judge()


if __name__ == "__main__":
    main()

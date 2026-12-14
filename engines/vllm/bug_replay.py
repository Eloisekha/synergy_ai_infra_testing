"""
bug_replay.py  -  does the week-8 stage oracle give the RIGHT verdict on cases
                  where we already know the answer?

One command (Colab GPU, run from the repo root):

    python engines/vllm/bug_replay.py

It runs every CASE below in its own process, then judges each case with the
week-8 rule and checks the verdict against what we already know:

    checkpoint A  prompt IDs differ          -> PREPROCESSING
    checkpoint B  generated IDs differ:
                    gap at first diff < TIE  -> ROUNDING   (near-tie, normal)
                    gap at first diff >= TIE -> ENGINE_BUG (model was sure)
    checkpoint C  same IDs, different text   -> POSTPROCESSING
    nothing differs                          -> SAME
    (same wrong answer in every config       -> model mistake, counted apart)

Cases
  * noise      : baseline run twice                -> expect SAME / ROUNDING
  * controls   : config changes that should be safe -> expect SAME / ROUNDING
  * precision  : float32 vs float16                -> expect SAME / ROUNDING
  * real bug   : replay of the real vLLM bug class "prefix-cache key does not
                 cover the whole input" (cache hit on a request that is NOT the
                 same), injected into vLLM's own hash_block_tokens
                                                   -> expect ENGINE_BUG
  * #43559     : the real issue config (prefix caching x MTP). Needs a big GPU
                 and a hybrid model, so it is OFF unless you pass --big.

Output: reports/bug_replay/summary.csv  +  a table printed at the end.
Options:
    --only noise,bug      run only some cases
    --big                 also run the #43559 case (needs ~80 GB GPU)
    --judge               skip running, only judge existing reports
    TIE_GAP=0.5 python ...  change the near-tie threshold (default 1.0)
"""

import csv
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join("reports", "bug_replay")
TIE_GAP = float(os.environ.get("TIE_GAP", "1.0"))
MODEL = os.environ.get("MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
MAX_TOKENS = 32
TOP_K = 5

# Baseline engine args. enforce_eager=True only to make every run fast on T4.
BASE = {
    "model": MODEL,
    "max_model_len": 4096,
    "gpu_memory_utilization": 0.35,
    "enforce_eager": True,
    "seed": 0,
}

# name: (changed engine args, inject_bug, expected verdicts, note)
CASES = {
    "noise_repeat":       ({}, False, {"SAME", "ROUNDING"}, "baseline run again"),
    "chunked_prefill_off": ({"enable_chunked_prefill": False}, False, {"SAME", "ROUNDING"}, "safe control"),
    "prefix_caching_off": ({"enable_prefix_caching": False}, False, {"SAME", "ROUNDING"}, "safe control"),
    "block_size_32":      ({"block_size": 32}, False, {"SAME", "ROUNDING"}, "safe control"),
    "cuda_graphs_on":     ({"enforce_eager": False}, False, {"SAME", "ROUNDING"}, "safe control"),
    "float32":            ({"dtype": "float32"}, False, {"SAME", "ROUNDING"}, "precision change"),
    "bug_cache_key":      ({}, True, {"ENGINE_BUG"},
                           "real bug class: prefix-cache key misses part of input"),
}

BIG_CASE = {
    "issue_43559": ({"model": "Qwen/Qwen3.6-35B-A3B", "enable_prefix_caching": True,
                     "speculative_config": {"method": "mtp", "num_speculative_tokens": 2}},
                    False, {"ENGINE_BUG"}, "vLLM #43559, needs big GPU"),
}


# ------------------------------------------------------------------ workload

def order_records(n, seed):
    """Week-8 style records: 'Order 1050 has pickup code PK-7350.'"""
    lines = []
    for i in range(n):
        order = 1001 + i
        code = 1000 + (order * 37 + seed * 7919) % 9000
        lines.append(f"Order {order} has pickup code PK-{code}.")
    return lines, {1001 + i: lines[i].split("code ")[1].rstrip(".") for i in range(n)}


def build_workload():
    """
    Prompts are sent ONE BY ONE in this order, so the prefix cache is used.
      SP_A, SP_B : same first 20 records, different rest, same length
      SP_B2      : SP_B again (cache hit on a truly identical request)
      plus the team's 20 prompts from prompts.json
    """
    shared, _ = order_records(20, seed=0)
    rest_a, codes_a = order_records(100, seed=1)
    rest_b, codes_b = order_records(100, seed=2)
    head = "Pickup records:\n"
    body_a = head + "\n".join(shared + rest_a[20:])
    body_b = head + "\n".join(shared + rest_b[20:])
    q = "\n\nQuestion: What is the pickup code for order {}? Answer with only the code."

    tests = [
        {"id": "SP_A", "group": "shared_prefix", "prompt": body_a + q.format(1050), "answer": codes_a[1050]},
        {"id": "SP_B", "group": "shared_prefix", "prompt": body_b + q.format(1075), "answer": codes_b[1075]},
        {"id": "SP_B2", "group": "shared_prefix", "prompt": body_b + q.format(1075), "answer": codes_b[1075]},
    ]
    with open(os.path.join(HERE, "prompts.json")) as f:
        tests += json.load(f)
    return tests


# ------------------------------------------------------------------ one run (child process)

def inject_cache_key_bug():
    """
    Make vLLM's prefix-cache key ignore the token CONTENT of each block.
    Two different prompts with the same number of blocks now share cache
    entries -> the second request silently reuses the first one's KV cache.
    Same root-cause class as real reports where the cache key did not include
    all of the input (e.g. image hash missing). No crash, no warning.
    """
    import vllm.v1.core.kv_cache_utils as k
    orig = k.hash_block_tokens

    def buggy(hash_function, parent_block_hash, curr_block_token_ids, extra_keys=None):
        return orig(hash_function, parent_block_hash, [0] * len(curr_block_token_ids), extra_keys)

    k.hash_block_tokens = buggy
    print("[bug_replay] injected cache-key bug into", k.__name__)


def run_one(name, changed, inject):
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"  # engine in THIS process, so the patch applies
    if inject:
        inject_cache_key_bug()

    import vllm
    from vllm import LLM, SamplingParams

    args = dict(BASE)
    args.update(changed)
    report = {"case": name, "engine_args": args, "vllm": vllm.__version__}
    path = os.path.join(OUT, f"{name}.json")

    try:
        llm = LLM(**args)
        sp = SamplingParams(temperature=0.0, max_tokens=MAX_TOKENS, logprobs=TOP_K)
        records = []
        for t in build_workload():
            o = llm.generate([t["prompt"]], sp, use_tqdm=False)[0]   # one by one
            c = o.outputs[0]
            steps = []
            for step in c.logprobs or []:
                cand = [{"token_id": int(tid), "logprob": float(lp.logprob), "rank": lp.rank}
                        for tid, lp in step.items()]
                cand.sort(key=lambda x: x["rank"] if x["rank"] is not None else 10**9)
                steps.append(cand)
            records.append({
                "id": t["id"], "group": t.get("group"), "correct_answer": t["answer"],
                "prompt_token_ids": list(o.prompt_token_ids),
                "token_ids": list(c.token_ids), "logprobs": steps, "raw_text": c.text,
                "num_cached_tokens": getattr(o, "num_cached_tokens", None),
            })
            print(f"  {t['id']:6s} cached={records[-1]['num_cached_tokens']}  -> {c.text.strip()[:50]!r}")
        report.update(status="ok", records=records)
    except Exception as exc:
        import traceback
        traceback.print_exc()
        report.update(status="error", error=f"{type(exc).__name__}: {exc}")

    with open(path, "w") as f:
        json.dump(report, f, indent=1)


# ------------------------------------------------------------------ judging (week-8 rule)

def first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def lp_of(step, token_id):
    for c in step or []:
        if c["token_id"] == token_id:
            return c["logprob"]
    return None


def judge_prompt(base, other):
    """Returns (verdict, first_diff_index, gap, movement)."""
    if base["prompt_token_ids"] != other["prompt_token_ids"]:
        return "PREPROCESSING", None, None, None
    i = first_diff(base["token_ids"], other["token_ids"])
    if i is None:
        return ("SAME" if base["raw_text"] == other["raw_text"] else "POSTPROCESSING"), None, None, None
    if i >= len(base["token_ids"]) or i >= len(base["logprobs"]):
        return "ROUNDING", i, None, None          # only length differs (stop token near-tie)
    b_step = base["logprobs"][i]
    tok_b = base["token_ids"][i]
    tok_o = other["token_ids"][i] if i < len(other["token_ids"]) else None
    lp_b_top = lp_of(b_step, tok_b)
    lp_b_alt = lp_of(b_step, tok_o)
    # gap = how sure the BASELINE was of its own pick over the other config's pick
    if lp_b_alt is None:                          # other pick not even in baseline top-5
        gap = lp_b_top - b_step[-1]["logprob"]    # lower bound of the gap
    else:
        gap = lp_b_top - lp_b_alt
    o_step = other["logprobs"][i] if i < len(other["logprobs"]) else None
    movement = None
    if o_step:
        o_alt, o_top = lp_of(o_step, tok_b), lp_of(o_step, tok_o)
        if o_alt is not None and o_top is not None:
            movement = gap + (o_top - o_alt)      # how far the score difference moved
    return ("ROUNDING" if gap < TIE_GAP else "ENGINE_BUG"), i, gap, movement


def correct(r):
    return r["correct_answer"].strip().lower() in r["raw_text"].strip().lower()


def load(name):
    p = os.path.join(OUT, f"{name}.json")
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


def judge(case_names, cases):
    base = load("baseline")
    if not base or base["status"] != "ok":
        raise SystemExit("baseline report missing or failed")
    B = {r["id"]: r for r in base["records"]}
    rows, summary = [], []
    for name in case_names:
        rep = load(name)
        expected = cases[name][2]
        if not rep or rep["status"] != "ok":
            summary.append([name, "CRASH", "-", "-", "-", "-", "no" if "CRASH" not in expected else "yes"])
            continue
        verdicts = []
        for r in rep["records"]:
            v, i, gap, mv = judge_prompt(B[r["id"]], r)
            both_wrong = (not correct(B[r["id"]])) and (not correct(r)) and v == "SAME"
            rows.append({"case": name, "prompt": r["id"], "verdict": v, "first_diff": i,
                         "gap": None if gap is None else round(gap, 3),
                         "movement": None if mv is None else round(mv, 3),
                         "base_correct": correct(B[r["id"]]), "case_correct": correct(r),
                         "model_mistake": both_wrong,
                         "base_cached": B[r["id"]].get("num_cached_tokens"),
                         "case_cached": r.get("num_cached_tokens"),
                         "base_text": B[r["id"]]["raw_text"].strip()[:40],
                         "case_text": r["raw_text"].strip()[:40]})
            verdicts.append(v)
        # case verdict = worst prompt verdict
        order = ["SAME", "POSTPROCESSING", "ROUNDING", "PREPROCESSING", "ENGINE_BUG"]
        worst = max(verdicts, key=order.index)
        n_bug = verdicts.count("ENGINE_BUG")
        n_round = verdicts.count("ROUNDING")
        acc = sum(correct(r) for r in rep["records"])
        bug_prompts = ",".join(r["prompt"] for r in rows if r["case"] == name and r["verdict"] == "ENGINE_BUG") or "-"
        summary.append([name, worst, n_bug, n_round, f"{acc}/{len(rep['records'])}", bug_prompts,
                        "yes" if worst in expected else "NO"])

    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "per_prompt.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    head = ["case", "verdict", "#engine_bug", "#rounding", "correct", "bug_prompts", "matches_known?"]
    with open(os.path.join(OUT, "summary.csv"), "w", newline="") as f:
        csv.writer(f).writerows([head] + summary)

    base_acc = sum(correct(r) for r in base["records"])
    mistakes = [r["prompt"] for r in rows if r["case"] == "noise_repeat" and r["model_mistake"]]
    print(f"\nTIE_GAP = {TIE_GAP}   baseline correct = {base_acc}/{len(base['records'])}   vLLM {base['vllm']}")
    print("model mistakes (same wrong answer, no engine diff):", ", ".join(mistakes) or "-")
    widths = [21, 14, 13, 11, 9, 22, 14]
    print("".join(h.ljust(w) for h, w in zip(head, widths)))
    for s in summary:
        print("".join(str(x).ljust(w) for x, w in zip(s, widths)))
    ok = sum(s[-1] == "yes" for s in summary)
    print(f"\nOracle verdict matches the known answer in {ok}/{len(summary)} cases.")
    print(f"Details: {OUT}/per_prompt.csv  (gap, movement, cached tokens, texts)")


# ------------------------------------------------------------------ main

def main():
    argv = sys.argv[1:]
    cases = dict(CASES)
    if "--big" in argv:
        cases.update(BIG_CASE)

    if argv and argv[0] == "--child":
        name = argv[1]
        if name == "baseline":
            run_one("baseline", {}, False)
        else:
            changed, inject, _, _ = cases[name]
            run_one(name, changed, inject)
        return

    names = list(cases)
    if "--only" in argv:
        wanted = argv[argv.index("--only") + 1].split(",")
        names = [n for n in names if any(w in n for w in wanted)]

    os.makedirs(OUT, exist_ok=True)
    if "--judge" not in argv:
        for name in ["baseline"] + names:
            print(f"\n=== running {name} ===", flush=True)
            subprocess.run([sys.executable, os.path.abspath(__file__), "--child", name]
                           + (["--big"] if "--big" in argv else []), check=False)
    judge(names, cases)


if __name__ == "__main__":
    main()
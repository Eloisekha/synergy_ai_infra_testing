"""
Stage oracle: for every prompt, find WHERE two configs start to differ.

    input -> preprocessing -> model -> post-processing -> output
             (token IDs)     (picked   (token IDs -> text)
                              tokens +
                              logprobs)

For each state (10, 01, 11) compared with the baseline 00:

  1. preprocessing : are the prompt token IDs identical?
  2. model         : first generated position where token IDs differ,
                     and how confident the baseline was there
                     (gap = top-1 logprob - top-2 logprob)
  3. post-processing: if token IDs are identical, is the raw text identical?

Then, using the known correct answers, each prompt gets a pattern:
  - all_correct          : correct in all 4 states
  - consistent_wrong     : wrong in all 4 states with the same output
                           -> model mistake, engine is consistent
  - config_dependent     : output differs between states
                           -> look at the divergence + gap

Usage (from the repo root, after test_pair.py has made the 4 reports):
    python engines/vllm/stage_oracle.py
    python engines/vllm/stage_oracle.py chunked_prefill prefix_caching
    TIE_GAP=0.5 python engines/vllm/stage_oracle.py
"""

import csv
import json
import os
import re
import sys

from pairs import STATES, report_dir, resolve_pair

BASE = "00"

# A divergence where the baseline's top-1 and top-2 logprobs are closer than
# this is called a "near tie". 0.1 is a starting value, not a known truth:
# this threshold is something to discuss with the professor.
TIE_GAP = float(os.environ.get("TIE_GAP", "0.1"))


# ---------------------------------------------------------------- loading

def pair_dir(flag_f, flag_g):
    # STAGE_DIR=reports/hf_mac lets this oracle read reports that were not
    # made by run.py (e.g. the CPU/Mac prototype in engines/hf/run_hf.py).
    return os.environ.get("STAGE_DIR") or report_dir(flag_f, flag_g)


def load_reports(flag_f, flag_g):
    reports = {}

    for state in STATES:
        path = os.path.join(pair_dir(flag_f, flag_g), f"{state}.json")

        if not os.path.exists(path):
            raise SystemExit(f"Missing report: {path} (run test_pair.py first)")

        with open(path) as f:
            report = json.load(f)

        if report.get("status") != "ok":
            raise SystemExit(
                f"State {state} failed ({report.get('error_type')}): "
                "a crash, not a silent error. Use oracle.py for this case."
            )

        if "stages" not in report:
            raise SystemExit(
                f"{path} has no 'stages' field. "
                "It was made with the old run.py; run test_pair.py again."
            )

        reports[state] = {s["id"]: s for s in report["stages"]}

    return reports


# ---------------------------------------------------------------- stage checks

def first_divergence(a, b):
    """
    First index where two token-ID lists differ.
    If one list is a prefix of the other, they differ at the shorter length.
    None means identical.
    """
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i

    if len(a) != len(b):
        return min(len(a), len(b))

    return None


def top_gap(step):
    """top-1 logprob minus top-2 logprob at one generated position."""
    if step is None or len(step) < 2:
        return None

    return step[0]["logprob"] - step[1]["logprob"]


def step_at(record, i):
    steps = record["logprobs"]
    return steps[i] if i is not None and i < len(steps) else None


def token_at(record, i):
    ids = record["token_ids"]
    return ids[i] if i is not None and i < len(ids) else None


def compare(base, other):
    """Compare one prompt between the baseline state and one other state."""
    result = {
        "prompt_ids_equal": base["prompt_token_ids"] == other["prompt_token_ids"],
        "first_divergence": None,
        "base_gap": None,
        "other_gap": None,
        "base_token": None,
        "other_token": None,
        "near_tie": None,
        "raw_text_equal": base["raw_text"] == other["raw_text"],
        "stage": "none",
    }

    # 1. preprocessing
    if not result["prompt_ids_equal"]:
        result["stage"] = "preprocessing"
        return result

    # 2. model
    i = first_divergence(base["token_ids"], other["token_ids"])
    result["first_divergence"] = i

    if i is not None:
        base_step = step_at(base, i)
        other_step = step_at(other, i)

        result["base_gap"] = top_gap(base_step)
        result["other_gap"] = top_gap(other_step)
        result["base_token"] = token_at(base, i)
        result["other_token"] = token_at(other, i)

        if result["base_gap"] is not None:
            result["near_tie"] = result["base_gap"] < TIE_GAP

        result["stage"] = "model"
        return result

    # 3. post-processing (same tokens, different text)
    if not result["raw_text_equal"]:
        result["stage"] = "post-processing"

    return result


# ---------------------------------------------------------------- correctness

def normalize(text):
    text = text.strip().lower()
    text = re.sub(r"\s+", " ", text)
    return text.rstrip(".")


def is_correct(record):
    """
    Simple check: the normalized correct answer appears in the output.
    Without a chat template the model may add extra words, so exact match
    would be too strict. Weakness: '29' also matches '129'.
    """
    return normalize(record["correct_answer"]) in normalize(record["raw_text"])


def correctness_pattern(records):
    """records: {state: record} for one prompt."""
    correct = {s: is_correct(r) for s, r in records.items()}
    tokens = {tuple(r["token_ids"]) for r in records.values()}

    if len(tokens) > 1:
        pattern = "config_dependent"
    elif all(correct.values()):
        pattern = "all_correct"
    else:
        pattern = "consistent_wrong"

    return correct, pattern


# ---------------------------------------------------------------- main

def fmt(x):
    if x is None:
        return "-"
    if isinstance(x, float):
        return f"{x:.3f}"
    return str(x)


def main():
    try:
        flag_f, flag_g = resolve_pair(sys.argv[1:])
    except ValueError as exc:
        raise SystemExit(f"Usage: python engines/vllm/stage_oracle.py [flag_f flag_g]\n{exc}")

    reports = load_reports(flag_f, flag_g)
    prompt_ids = list(reports[BASE].keys())

    rows = []
    summary = {}

    for pid in prompt_ids:
        records = {s: reports[s][pid] for s in STATES}
        correct, pattern = correctness_pattern(records)
        summary[pid] = pattern

        for state in STATES:
            if state == BASE:
                continue

            c = compare(records[BASE], records[state])

            rows.append({
                "prompt": pid,
                "group": records[BASE]["group"],
                "state": state,
                "prompt_ids_equal": c["prompt_ids_equal"],
                "first_divergence": c["first_divergence"],
                "base_gap": c["base_gap"],
                "other_gap": c["other_gap"],
                "near_tie": c["near_tie"],
                "raw_text_equal": c["raw_text_equal"],
                "stage": c["stage"],
                "base_correct": correct[BASE],
                "state_correct": correct[state],
                "pattern": pattern,
            })

    # ---- print table
    print(f"Pair: {flag_f} x {flag_g}   (baseline = {BASE}, TIE_GAP = {TIE_GAP})\n")

    header = ["prompt", "state", "prompt_ids_equal", "first_divergence",
              "base_gap", "near_tie", "raw_text_equal", "stage",
              "base_correct", "state_correct", "pattern"]
    print(" | ".join(header))

    for r in rows:
        print(" | ".join(fmt(r[h]) for h in header))

    # ---- print summary
    print("\n=== Pattern per prompt ===")
    for name in ("all_correct", "consistent_wrong", "config_dependent"):
        ids = [p for p, pat in summary.items() if pat == name]
        print(f"{name:17s} ({len(ids):2d}): {', '.join(ids) or '-'}")

    stages = {}
    for r in rows:
        stages[r["stage"]] = stages.get(r["stage"], 0) + 1
    print("\n=== Where differences start (state-vs-00 comparisons) ===")
    for name in ("none", "preprocessing", "model", "post-processing"):
        print(f"{name:15s}: {stages.get(name, 0)}")

    # ---- save
    out_dir = report_dir(flag_f, flag_g)
    with open(os.path.join(out_dir, "stage_oracle.json"), "w") as f:
        json.dump({"tie_gap": TIE_GAP, "rows": rows, "patterns": summary}, f, indent=2)

    with open(os.path.join(out_dir, "stage_oracle.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved: {out_dir}/stage_oracle.json and stage_oracle.csv")


if __name__ == "__main__":
    main()
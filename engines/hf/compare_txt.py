"""
Write ONE plain text file that puts the 4 states side by side, per prompt:

  [1] PREPROCESSING   prompt token ids (+ text piece), same in all 4?
  [2] MODEL           one line per generated step: the token each state
                      picked, the top-1/top-2 gap, marks for differences
  [3] POST-PROCESS    final text of each state (spaces/newlines visible)

Usage (repo root, venv active):
    python engines/hf/compare_txt.py
    -> reports/hf_mac/compare.txt   (open it in VS Code)

    STAGE_DIR=reports/chunked_prefill__prefix_caching python engines/hf/compare_txt.py
"""

import json
import os

STAGE_DIR = os.environ.get("STAGE_DIR", "reports/hf_mac")
STATES = ["00", "10", "01", "11"]
TIE_GAP = float(os.environ.get("TIE_GAP", "0.1"))
COL = 18   # width of one state column


def load():
    reports = {}
    for s in STATES:
        with open(os.path.join(STAGE_DIR, f"{s}.json")) as f:
            reports[s] = json.load(f)
    return reports


def get_tokenizer(report):
    """Only used to show the text piece of prompt tokens. Optional."""
    try:
        from transformers import AutoTokenizer
        name = report.get("model") or report.get("config", {}).get("model")
        return AutoTokenizer.from_pretrained(name)
    except Exception:
        return None


def vis(text):
    """Show spaces and newlines: ' ' -> '·', newline -> '⏎'."""
    return (text or "").replace(" ", "·").replace("\n", "⏎")


def normalize(t):
    return " ".join(t.strip().lower().split()).rstrip(".")


def is_correct(rec):
    return normalize(rec["correct_answer"]) in normalize(rec["raw_text"])


def piece(rec, i):
    """Text piece of the token picked at step i (from that step's top-5)."""
    tid = rec["token_ids"][i]
    steps = rec["logprobs"]
    if i < len(steps):
        for c in steps[i]:
            if c["token_id"] == tid:
                return c["decoded"] or ""
    return "?"


def describe(report):
    if "device" in report:
        return f"device={report['device']}, batched={report['batched']}"
    cfg = report.get("config", {})
    keep = {k: v for k, v in cfg.items()
            if k not in ("model", "max_model_len", "gpu_memory_utilization", "dtype")}
    return ", ".join(f"{k}={v}" for k, v in keep.items()) or "default"


def main():
    reports = load()
    tok = get_tokenizer(reports["00"])
    by_id = {s: {r["id"]: r for r in reports[s]["stages"]} for s in STATES}
    ids = list(by_id["00"].keys())

    out = []
    w = out.append

    # ------------------------------------------------ header + summary
    w(f"STAGE COMPARISON  ({STAGE_DIR})")
    for s in STATES:
        w(f"  state {s}: {describe(reports[s])}")
    w("")
    w("SUMMARY  (O = yes, X = no)")
    w(f"  {'prompt':7}{'same prompt tokens':20}{'same output tokens':20}"
      f"{'first diff step':17}{'correct 00/10/01/11'}")

    for pid in ids:
        r = {s: by_id[s][pid] for s in STATES}
        same_pre = all(r[s]["prompt_token_ids"] == r["00"]["prompt_token_ids"] for s in STATES)
        same_out = len({tuple(r[s]["token_ids"]) for s in STATES}) == 1
        first = first_diff(r)
        corr = " ".join("O" if is_correct(r[s]) else "X" for s in STATES)
        w(f"  {pid:7}{'O' if same_pre else 'X':20}{'O' if same_out else 'X':20}"
          f"{'-' if first is None else str(first):17}{corr}")

    # ------------------------------------------------ per prompt
    for pid in ids:
        r = {s: by_id[s][pid] for s in STATES}
        w("")
        w("=" * 100)
        w(f"{pid} ({r['00'].get('group')})   correct answer: {r['00']['correct_answer']}")
        w("=" * 100)

        # [1] preprocessing
        pre = r["00"]["prompt_token_ids"]
        same_pre = all(r[s]["prompt_token_ids"] == pre for s in STATES)
        w(f"[1] PREPROCESSING  {len(pre)} prompt tokens   same in all 4: {'YES' if same_pre else 'NO'}")
        if tok:
            line = "  ".join(f"{i}:{vis(tok.decode([i]))}" for i in pre)
        else:
            line = " ".join(str(i) for i in pre)
        w("    " + line)
        if not same_pre:
            for s in STATES:
                w(f"    {s}: {r[s]['prompt_token_ids']}")

        # [2] model
        w("")
        w(f"[2] MODEL  token picked at each step as  id 'piece'"
          f"   (<<< = states differ, ~tie = gap < {TIE_GAP})")
        w("    step  " + "".join(f"{s:<{COL}}" for s in STATES) + "gap(00)")
        n = max(len(r[s]["token_ids"]) for s in STATES)
        for i in range(n):
            cells, picked = [], set()
            for s in STATES:
                if i < len(r[s]["token_ids"]):
                    tid = r[s]["token_ids"][i]
                    picked.add(tid)
                    cells.append(f"{tid} '{vis(piece(r[s], i))}'"[: COL - 1])
                else:
                    picked.add(None)
                    cells.append("(ended)")
            steps = r["00"]["logprobs"]
            gap = None
            if i < len(steps) and len(steps[i]) >= 2:
                gap = steps[i][0]["logprob"] - steps[i][1]["logprob"]
            gap_txt = "-" if gap is None else f"{gap:.3f}"
            flags = ("  ~tie" if gap is not None and gap < TIE_GAP else "") + \
                    ("  <<<" if len(picked) > 1 else "")
            w(f"    {i:<6}" + "".join(f"{c:<{COL}}" for c in cells) + gap_txt + flags)

        # [3] post-processing
        w("")
        w("[3] POST-PROCESSING  final text   (· = space, ⏎ = newline)")
        for s in STATES:
            mark = "O" if is_correct(r[s]) else "X"
            w(f"    {s} [{mark}] {vis(r[s]['raw_text'])}")

    path = os.path.join(STAGE_DIR, "compare.txt")
    with open(path, "w") as f:
        f.write("\n".join(out) + "\n")
    print(f"Saved {path}  -> open it in VS Code")


def first_diff(r):
    """First generated step where the 4 states do not all agree."""
    n = max(len(r[s]["token_ids"]) for s in STATES)
    for i in range(n):
        picked = {r[s]["token_ids"][i] if i < len(r[s]["token_ids"]) else None for s in STATES}
        if len(picked) > 1:
            return i
    return None


if __name__ == "__main__":
    main()
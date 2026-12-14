"""
Make ONE html page from the 4 state reports, to look at tokens by eye.

For every prompt it shows the 3 stages:
  1. preprocessing  : prompt text -> token IDs (+ the text piece of each token)
  2. model          : the token picked at each step in each state,
                      the top-1/top-2 gap, the top-5 candidates
  3. post-processing: generated token IDs -> final text (whitespace visible)

Usage (repo root, venv active):
    python engines/hf/view_report.py                       # reports/hf_mac
    STAGE_DIR=reports/chunked_prefill__prefix_caching python engines/hf/view_report.py
Then open the printed .html file in your browser.
"""

import html
import json
import os

from transformers import AutoTokenizer

STAGE_DIR = os.environ.get("STAGE_DIR", "reports/hf_mac")
STATES = ["00", "10", "01", "11"]
TIE_GAP = float(os.environ.get("TIE_GAP", "0.1"))


def load():
    reports = {}
    for s in STATES:
        with open(os.path.join(STAGE_DIR, f"{s}.json")) as f:
            reports[s] = json.load(f)
    return reports


def esc(text):
    return html.escape(text)


def show_ws(text):
    """Make spaces and newlines visible: ' ' -> ·, '\\n' -> ⏎"""
    return esc(text).replace(" ", "·").replace("\n", "⏎<br>")


def normalize(t):
    return " ".join(t.strip().lower().split()).rstrip(".")


def is_correct(rec):
    return normalize(rec["correct_answer"]) in normalize(rec["raw_text"])


def label(report):
    """Short description of one state, e.g. 'mps, batched'."""
    if "device" in report:
        return f"{report['device']}, {'batched' if report['batched'] else 'one-by-one'}"
    cfg = report.get("config", {})
    extra = {k: v for k, v in cfg.items()
             if k not in ("model", "max_model_len", "gpu_memory_utilization", "dtype")}
    return ", ".join(f"{k}={v}" for k, v in extra.items()) or "default"


def ok(flag):
    return '<span class="ok">✓</span>' if flag else '<span class="bad">✗</span>'


# ---------------------------------------------------------------- sections

def section_pre(recs, tok):
    base = recs["00"]["prompt_token_ids"]
    same = all(recs[s]["prompt_token_ids"] == base for s in STATES)

    chips = "".join(
        f'<span class="chip"><b>{i}</b>{show_ws(tok.decode([i]))}</span>'
        for i in base
    )

    return f"""
    <h4>1. Preprocessing — prompt → {len(base)} token IDs
        &nbsp; same in all 4 states: {ok(same)}</h4>
    <div class="chips">{chips}</div>"""


def piece_of(steps, i, token_id):
    """Text piece of the picked token, taken from that step's candidates."""
    if i < len(steps):
        for c in steps[i]:
            if c["token_id"] == token_id:
                return c["decoded"] or ""
    return "?"


def section_model(recs):
    n = max(len(recs[s]["token_ids"]) for s in STATES)
    rows = []

    for i in range(n):
        picks = []
        for s in STATES:
            ids = recs[s]["token_ids"]
            steps = recs[s]["logprobs"]
            if i < len(ids):
                picks.append((ids[i], piece_of(steps, i, ids[i])))
            else:
                picks.append((None, "(ended)"))

        differs = len({p[0] for p in picks}) > 1

        base_steps = recs["00"]["logprobs"]
        gap = None
        cands = ""
        if i < len(base_steps) and len(base_steps[i]) >= 2:
            gap = base_steps[i][0]["logprob"] - base_steps[i][1]["logprob"]
            cands = " ".join(
                f'<span class="cand">{show_ws(c["decoded"] or "")} '
                f'<small>{c["logprob"]:.2f}</small></span>'
                for c in base_steps[i]
            )

        gap_cls = "tie" if gap is not None and gap < TIE_GAP else ""
        gap_txt = f"{gap:.3f}" if gap is not None else "-"

        cells = "".join(
            f'<td class="{"diff" if differs else ""}">'
            f'{show_ws(p[1] or "")}<br><small>{p[0] if p[0] is not None else ""}</small></td>'
            for p in picks
        )

        rows.append(
            f'<tr class="{"diffrow" if differs else ""}"><td>{i}</td>{cells}'
            f'<td class="{gap_cls}">{gap_txt}</td><td class="cands">{cands}</td></tr>'
        )

    head = "".join(f"<th>{s}</th>" for s in STATES)
    return f"""
    <h4>2. Model — token picked at each step (greedy = always rank 1)</h4>
    <p class="note">Red row = states picked different tokens. Yellow gap = near tie
       (top-1 minus top-2 logprob &lt; {TIE_GAP}) in state 00.</p>
    <table class="steps"><tr><th>step</th>{head}<th>gap (00)</th><th>top-5 in 00 (logprob)</th></tr>
    {''.join(rows)}</table>"""


def section_post(recs):
    rows = "".join(
        f"<tr><td>{s}</td><td class='text'>{show_ws(recs[s]['raw_text'])}</td>"
        f"<td>{ok(is_correct(recs[s]))}</td></tr>"
        for s in STATES
    )
    same = len({recs[s]["raw_text"] for s in STATES}) == 1
    return f"""
    <h4>3. Post-processing — token IDs → text (· = space, ⏎ = newline)
        &nbsp; same text in all 4: {ok(same)}</h4>
    <table><tr><th>state</th><th>raw text</th><th>contains answer</th></tr>{rows}</table>"""


# ---------------------------------------------------------------- page

CSS = """
body{font-family:-apple-system,Helvetica,sans-serif;margin:24px;color:#222}
table{border-collapse:collapse;margin:6px 0 14px}
td,th{border:1px solid #ccc;padding:4px 8px;vertical-align:top;font-size:13px}
th{background:#f2f2f2}
.ok{color:#1a7f37;font-weight:bold}.bad{color:#cf222e;font-weight:bold}
.chips{max-height:180px;overflow:auto;border:1px solid #ddd;padding:6px;font-family:monospace;font-size:12px}
.chip{display:inline-block;border:1px solid #bbb;border-radius:4px;margin:2px;padding:1px 4px;background:#fafafa}
.chip b{color:#888;font-weight:normal;margin-right:4px;font-size:10px}
.steps td{font-family:monospace}
.diffrow td{background:#ffecec}.diff{font-weight:bold}
.tie{background:#fff3b0;font-weight:bold}
.cand{display:inline-block;margin-right:8px}
.text{font-family:monospace;max-width:700px}
.note{color:#666;font-size:12px;margin:0}
details{border:1px solid #ddd;border-radius:6px;margin:8px 0;padding:6px 10px}
summary{cursor:pointer;font-weight:bold}
"""


def main():
    reports = load()
    tok_name = reports["00"].get("model") or reports["00"].get("config", {}).get("model")
    tok = AutoTokenizer.from_pretrained(os.environ.get("HF_MODEL", tok_name))

    by_id = {s: {r["id"]: r for r in reports[s]["stages"]} for s in STATES}
    ids = list(by_id["00"].keys())

    # summary table
    head = "".join(f"<th>{s}<br><small>{esc(label(reports[s]))}</small></th>" for s in STATES)
    summary_rows = []
    details = []

    for pid in ids:
        recs = {s: by_id[s][pid] for s in STATES}
        same_tokens = len({tuple(recs[s]["token_ids"]) for s in STATES}) == 1
        cells = "".join(
            f"<td>{ok(is_correct(recs[s]))} <small>{esc(recs[s]['raw_text'].strip()[:30])}</small></td>"
            for s in STATES
        )
        summary_rows.append(
            f"<tr><td><a href='#{pid}'>{pid}</a></td><td>{esc(recs['00']['correct_answer'])}</td>"
            f"<td>{ok(same_tokens)}</td>{cells}</tr>"
        )

        details.append(f"""
        <details id="{pid}"><summary>{pid} ({recs['00'].get('group')}) — answer: {esc(recs['00']['correct_answer'])}
           — same tokens in all 4: {ok(same_tokens)}</summary>
        {section_pre(recs, tok)}
        {section_model(recs)}
        {section_post(recs)}
        </details>""")

    page = f"""<!doctype html><html><head><meta charset="utf-8"><title>Stage view</title>
    <style>{CSS}</style></head><body>
    <h2>Stage view — {esc(STAGE_DIR)}</h2>
    <p>Each prompt: preprocessing (prompt tokens) → model (picked tokens, confidence) → post-processing (text).
       Click a prompt to open it.</p>
    <table><tr><th>prompt</th><th>correct answer</th><th>same tokens<br>in all 4</th>{head}</tr>
    {''.join(summary_rows)}</table>
    {''.join(details)}
    </body></html>"""

    out = os.path.join(STAGE_DIR, "view.html")
    with open(out, "w") as f:
        f.write(page)

    print(f"Saved {out}")
    print(f"Open it:  open {out}")


if __name__ == "__main__":
    main()
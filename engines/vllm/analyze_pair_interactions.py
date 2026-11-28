import json
import os
import sys

from experiment_spec import get_spec, report_matches_spec

SPEC = get_spec()

ROOT = SPEC.pair_root

STATES = ("00", "10", "01", "11")
REQUESTS = ("request_1", "request_2")


def load_frozen_ranking(spec=SPEC):
    """
    Predicted pair scores, frozen BEFORE pair validation.
    Stored in a JSON file (see experiment_spec.py), not in code.
    """
    path = spec.frozen_ranking_path

    if not path or not os.path.exists(path):
        raise SystemExit(
            f"Frozen ranking not found for spec {spec.name}: {path}\n"
            f"Create it with: python compare_signals.py --save-ranking"
        )

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)["pairs"]


FROZEN_RELATIVE_WJ = load_frozen_ranking()


def load(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_pair(pair):
    folder = os.path.join(ROOT, pair)

    return {
        state: load(
            os.path.join(
                folder,
                f"{state}.json",
            )
        )
        for state in STATES
    }


def function_interaction(states, request):
    """
    Difference of differences:

        interaction =
            (11 - 01) - (10 - 00)

        equivalent to:

            11 - 10 - 01 + 00
    """

    funcs = {
        s: states[s]["requests"][request]["funcs"]
        for s in STATES
    }

    keys = set().union(
        *(
            set(funcs[s])
            for s in STATES
        )
    )

    interaction = {}

    for func in keys:
        c00 = funcs["00"].get(func, 0)
        c10 = funcs["10"].get(func, 0)
        c01 = funcs["01"].get(func, 0)
        c11 = funcs["11"].get(func, 0)

        did = (
            c11
            - c10
            - c01
            + c00
        )

        if did != 0:
            denom = max(
                c00,
                c10,
                c01,
                c11,
                1,
            )

            interaction[func] = {
                "00": c00,
                "10": c10,
                "01": c01,
                "11": c11,
                "did": did,
                "relative_did": (
                    abs(did) / denom
                ),
            }

    return interaction


def scalar_did(states, request, field):
    values = {
        s: states[s]["requests"][request].get(field)
        for s in STATES
    }

    if any(v is None for v in values.values()):
        return None

    return (
        values["11"]
        - values["10"]
        - values["01"]
        + values["00"]
    )


def output_signature(report, request):
    r = report["requests"][request]

    return (
        r.get("output_text", ""),
        tuple(
            r.get(
                "output_token_ids",
                [],
            )
        ),
    )


def output_pattern(states, request):
    """
    Give identical outputs the same letter.

    Example:
        00=A, 10=B, 01=B, 11=C
    """

    labels = {}
    next_letter = ord("A")
    result = {}

    for state in STATES:
        sig = output_signature(
            states[state],
            request,
        )

        if sig not in labels:
            labels[sig] = chr(
                next_letter
            )
            next_letter += 1

        result[state] = labels[sig]

    return result


def analyze_pair(pair):
    states = load_pair(pair)

    for state in STATES:
        if states[state].get("status") != "ok":
            raise RuntimeError(
                f"{pair} {state}: "
                f"{states[state].get('status')}"
            )

        if not report_matches_spec(states[state], SPEC):
            raise RuntimeError(
                f"{pair} {state}: report is from spec "
                f"{states[state].get('spec')!r}, not {SPEC.name!r}"
            )

    interactions = {}

    total_features = 0
    total_abs_did = 0
    total_relative_did = 0.0

    for request in REQUESTS:
        d = function_interaction(
            states,
            request,
        )

        interactions[request] = d

        total_features += len(d)

        total_abs_did += sum(
            abs(x["did"])
            for x in d.values()
        )

        total_relative_did += sum(
            x["relative_did"]
            for x in d.values()
        )

    cache_did = {
        request: scalar_did(
            states,
            request,
            "cached_tokens",
        )
        for request in REQUESTS
    }

    scheduler_did = {
        request: scalar_did(
            states,
            request,
            "scheduler_calls",
        )
        for request in REQUESTS
    }

    latency_did = {
        request: scalar_did(
            states,
            request,
            "latency_s",
        )
        for request in REQUESTS
    }

    patterns = {
        request: output_pattern(
            states,
            request,
        )
        for request in REQUESTS
    }

    novel_11 = {}

    for request in REQUESTS:
        sigs = {
            state: output_signature(
                states[state],
                request,
            )
            for state in STATES
        }

        novel_11[request] = (
            sigs["11"]
            not in {
                sigs["00"],
                sigs["10"],
                sigs["01"],
            }
        )

    return {
        "pair": pair,

        "predicted_score": FROZEN_RELATIVE_WJ[pair],

        "interaction_features": (
            total_features
        ),

        "absolute_did_mass": (
            total_abs_did
        ),

        "relative_did_mass": (
            total_relative_did
        ),

        "cache_did": cache_did,
        "scheduler_did": scheduler_did,
        "latency_did": latency_did,

        "output_patterns": patterns,
        "novel_11": novel_11,

        "function_interactions": (
            interactions
        ),
    }


def main():
    # The pair set is defined by the frozen ranking, not by whatever
    # directories happen to exist in reports/pair_signals.
    pairs = sorted(FROZEN_RELATIVE_WJ)

    existing = {
        name
        for name in os.listdir(ROOT)
        if os.path.isdir(os.path.join(ROOT, name))
    }

    missing = [p for p in pairs if p not in existing]

    if missing:
        raise SystemExit(
            "Frozen pairs without reports in "
            f"{ROOT}:\n  " + "\n  ".join(missing)
        )

    extra = sorted(existing - set(pairs))

    if extra:
        print(
            "Ignoring pair directories not in the frozen ranking: "
            + ", ".join(extra),
            file=sys.stderr,
        )

    results = [
        analyze_pair(pair)
        for pair in pairs
    ]

    # Sort by frozen prediction, NOT by observed result.
    results.sort(
        key=lambda x: (
            x["predicted_score"]
        ),
        reverse=True,
    )

    print()
    print(
        "## Frozen prediction vs observed "
        "4-state interaction"
    )
    print()

    print(
        "| pair | predicted WJ | "
        "interaction features | abs DID | "
        "relative DID | cache DID r2 | "
        "output pattern r2 | novel 11 |"
    )

    print(
        "|---|---:|---:|---:|---:|---:|---|---|"
    )

    for r in results:
        p = r["output_patterns"][
            "request_2"
        ]

        pattern = (
            f"{p['00']}"
            f"{p['10']}"
            f"{p['01']}"
            f"{p['11']}"
        )

        print(
            f"| {r['pair']} "
            f"| {r['predicted_score']:.3f} "
            f"| {r['interaction_features']} "
            f"| {r['absolute_did_mass']} "
            f"| {r['relative_did_mass']:.3f} "
            f"| {r['cache_did']['request_2']} "
            f"| {pattern} "
            f"| {r['novel_11']['request_2']} |"
        )

    print()
    print(
        "## Non-zero function interactions"
    )

    for r in results:
        if r["interaction_features"] == 0:
            continue

        print()
        print(
            f"### {r['pair']}"
        )

        print(
            f"predicted WJ: "
            f"{r['predicted_score']:.3f}"
        )

        print(
            f"interaction features: "
            f"{r['interaction_features']}"
        )

        print(
            f"absolute DID mass: "
            f"{r['absolute_did_mass']}"
        )

        for request in REQUESTS:
            d = r[
                "function_interactions"
            ][request]

            if not d:
                continue

            print(
                f"\n  {request}:"
            )

            ordered = sorted(
                d.items(),
                key=lambda item: (
                    abs(
                        item[1]["did"]
                    )
                ),
                reverse=True,
            )

            for func, values in ordered[:10]:
                print(
                    "    "
                    f"{values['00']:>5} "
                    f"{values['10']:>5} "
                    f"{values['01']:>5} "
                    f"{values['11']:>5} "
                    f"DID={values['did']:+5}  "
                    f"{func}"
                )

    print()
    print(
        "## Novel combined outputs"
    )

    for r in results:
        for request in REQUESTS:
            if not r["novel_11"][request]:
                continue

            states = load_pair(
                r["pair"]
            )

            print()
            print(
                f"{r['pair']} "
                f"{request}"
            )

            for state in STATES:
                text = states[state][
                    "requests"
                ][request]["output_text"]

                print(
                    f"  {state}: "
                    f"{text!r}"
                )


if __name__ == "__main__":
    main()
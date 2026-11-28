"""
Compare runtime signals of single-flag runs against the baseline.
"""

import argparse
import glob
import itertools
import json
import os
from collections import Counter



from experiment_spec import get_spec, report_matches_spec

SPEC = get_spec()
SIGNALS_DIR = SPEC.signals_dir

REQUESTS = (
    "request_1",
    "request_2",
)


def load(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def module_of(func):
    path = func.split("::", 1)[0]
    parts = path.split("/")

    if len(parts) >= 2:
        return "/".join(parts[:2])

    return parts[0]


def changed_set(base, other):
    """
    Return all functions whose call count differs.
    """
    keys = set(base) | set(other)

    return {
        k
        for k in keys
        if base.get(k, 0) != other.get(k, 0)
    }


def diff(base, other, noise=None):
    """
    Compare two function-count dictionaries.
    """

    if noise is None:
        noise = set()

    added = set()
    removed = set()
    increased = set()
    decreased = set()

    keys = (set(base) | set(other)) - noise

    for k in keys:
        b = base.get(k, 0)
        o = other.get(k, 0)

        if b == 0 and o > 0:
            added.add(k)

        elif b > 0 and o == 0:
            removed.add(k)

        elif o > b:
            increased.add(k)

        elif o < b:
            decreased.add(k)

    all_changed = (
        added
        | removed
        | increased
        | decreased
    )

    return {
        "added": added,
        "removed": removed,
        "increased": increased,
        "decreased": decreased,
        "all": all_changed,
    }


# ---------------------------------------------------------------------
# Similarity metrics
# ---------------------------------------------------------------------

def jaccard(a, b):
    """
    |A ∩ B| / |A ∪ B|
    """
    union = a | b

    if not union:
        return 0.0

    return len(a & b) / len(union)


def overlap_coefficient(a, b):
    """
    |A ∩ B| / min(|A|, |B|)
    """

    denominator = min(
        len(a),
        len(b),
    )

    if denominator == 0:
        return 0.0

    return len(a & b) / denominator

def signed_change(base_count, other_count):
    """
    Bounded signed relative change in call count.

    Range: [-1, 1]

    Examples:
        132 -> 66   = -0.500
        132 -> 0    = -1.000
        54  -> 53   = -0.019
        2   -> 9    = +0.778
        2   -> 1    = -0.500
    """

    denominator = max(
        base_count,
        other_count,
        1,
    )

    return (
        other_count - base_count
    ) / denominator


def weighted_signature(flag_data, base):
    """
    Request-aware weighted signature.

    Key:
        (request, function)

    Value:
        bounded signed relative call-count change.
    """

    result = {}

    for r in REQUESTS:
        base_funcs = base["requests"][r]["funcs"]
        other_funcs = flag_data["_funcs"][r]

        # Only functions already accepted into the
        # noise-filtered runtime signature.
        for func in flag_data[r]["all"]:
            b = base_funcs.get(func, 0)
            o = other_funcs.get(func, 0)

            result[(r, func)] = signed_change(
                b,
                o,
            )

    return result


def weighted_similarity(weights_a, weights_b):
    """
    Compare two weighted runtime signatures.

    Weighted Jaccard:
        sum min(|dA|, |dB|)
        --------------------
        sum max(|dA|, |dB|)

    Direction agreement:
        fraction of shared weighted effect where
        both flags change the function in the same direction.

    Returns values in [0, 1].
    """

    keys = set(weights_a) | set(weights_b)

    if not keys:
        return {
            "weighted_jaccard": 0.0,
            "direction_agreement": 0.0,
            "common_weight": 0.0,
            "same_direction_weight": 0.0,
            "opposite_direction_weight": 0.0,
        }

    common_weight = 0.0
    union_weight = 0.0

    same_direction_weight = 0.0
    opposite_direction_weight = 0.0

    for key in keys:
        a = weights_a.get(key, 0.0)
        b = weights_b.get(key, 0.0)

        aa = abs(a)
        bb = abs(b)

        shared_weight = min(
            aa,
            bb,
        )

        union_weight += max(
            aa,
            bb,
        )

        common_weight += shared_weight

        if shared_weight > 0:
            if a * b > 0:
                same_direction_weight += shared_weight
            elif a * b < 0:
                opposite_direction_weight += shared_weight

    if union_weight:
        weighted_jaccard = (
            common_weight
            / union_weight
        )
    else:
        weighted_jaccard = 0.0

    if common_weight:
        direction_agreement = (
            same_direction_weight
            / common_weight
        )
    else:
        direction_agreement = 0.0

    return {
        "weighted_jaccard": weighted_jaccard,
        "direction_agreement": direction_agreement,
        "common_weight": common_weight,
        "same_direction_weight": same_direction_weight,
        "opposite_direction_weight": opposite_direction_weight,
    }

def absolute_delta_signature(flag_data, base):
    """
    Request-aware signature weighted by absolute call-count change.

    Key:
        (request, function)

    Value:
        other_count - base_count

    Examples:
        131 -> 65   = -66
        131 -> 0    = -131
        54  -> 53   = -1
        2   -> 9    = +7
        2   -> 1    = -1

    We keep the sign for direction analysis,
    while magnitude represents the absolute number of changed calls.
    """

    result = {}

    for r in REQUESTS:
        base_funcs = base["requests"][r]["funcs"]
        other_funcs = flag_data["_funcs"][r]

        for func in flag_data[r]["all"]:
            b = base_funcs.get(func, 0)
            o = other_funcs.get(func, 0)

            result[(r, func)] = o - b

    return result


def absolute_delta_similarity(weights_a, weights_b):
    """
    Absolute-delta weighted Jaccard.

        sum min(|deltaA|, |deltaB|)
        ---------------------------
        sum max(|deltaA|, |deltaB|)

    Also reports direction agreement over the shared absolute effect.
    """

    keys = set(weights_a) | set(weights_b)

    if not keys:
        return {
            "weighted_jaccard": 0.0,
            "direction_agreement": 0.0,
        }

    common_weight = 0.0
    union_weight = 0.0
    same_direction_weight = 0.0

    for key in keys:
        a = weights_a.get(key, 0)
        b = weights_b.get(key, 0)

        aa = abs(a)
        bb = abs(b)

        shared_weight = min(aa, bb)

        common_weight += shared_weight
        union_weight += max(aa, bb)

        if shared_weight > 0 and a * b > 0:
            same_direction_weight += shared_weight

    if union_weight:
        weighted_jaccard = common_weight / union_weight
    else:
        weighted_jaccard = 0.0

    if common_weight:
        direction_agreement = (
            same_direction_weight
            / common_weight
        )
    else:
        direction_agreement = 0.0

    return {
        "weighted_jaccard": weighted_jaccard,
        "direction_agreement": direction_agreement,
    }



def combined_signature(flag_data):
    """
    Combine request_1 and request_2 signatures into one set.
    """
    return (
        flag_data["request_1"]["all"]
        | flag_data["request_2"]["all"]
    )

def tagged_signature(flag_data):
    """
    Return request-aware runtime signature.

    A function changed in request_1 is treated as a different feature
    from the same function changed in request_2.

    Example:
        ("request_1", "Scheduler.schedule")
        ("request_2", "Scheduler.schedule")

    This prevents false overlap when two flags affect the same function
    but under different requests.
    """
    tagged = set()

    for r in REQUESTS:
        for func in flag_data[r]["all"]:
            tagged.add((r, func))

    return tagged

def tagged_modules(flag_data):
    """
    Request-aware affected modules.
    """
    return {
        (r, module_of(func))
        for r in REQUESTS
        for func in flag_data[r]["all"]
    }


def combined_modules(flag_data):
    """
    Return coarse modules affected by a flag across both requests.
    """
    funcs = combined_signature(flag_data)

    return {
        module_of(f)
        for f in funcs
    }


def top_modules(functions, n=5):
    """
    Return the most frequently affected modules.
    """

    counts = Counter(
        module_of(f)
        for f in functions
    )

    return counts.most_common(n)


# ---------------------------------------------------------------------
# Noise
# ---------------------------------------------------------------------

def load_noise(base):

    noise = {
        r: set()
        for r in REQUESTS
    }

    repeat_path = os.path.join(
        SIGNALS_DIR,
        "base_repeat.json",
    )

    if not os.path.exists(repeat_path):
        print(
            "No base_repeat.json found: "
            "baseline noise has not been measured.\n"
        )
        return noise

    repeat = load(repeat_path)

    if not report_matches_spec(repeat, SPEC):
        raise SystemExit(
            f"base_repeat.json is from spec {repeat.get('spec')!r}, "
            f"not {SPEC.name!r}"
        )

    if repeat.get("status") != "ok":
        raise SystemExit(
            "base_repeat run is not ok: "
            f"{repeat.get('status')}"
        )

    print("## Observed baseline noise\n")

    for r in REQUESTS:
        noise[r] = changed_set(
            base["requests"][r]["funcs"],
            repeat["requests"][r]["funcs"],
        )

        print(
            f"{r}: "
            f"{len(noise[r])} unstable functions"
        )

    print()

    return noise


def load_flag_signatures(base, noise):
    flags = {}

    paths = sorted(
        glob.glob(
            os.path.join(
                SIGNALS_DIR,
                "*.json",
            )
        )
    )

    for path in paths:
        name = os.path.basename(path)[:-5]

        if name in (
            "base",
            "base_repeat",
        ):
            continue

        if name not in SPEC.flags:
            print(
                f"Ignoring {name}: not in spec {SPEC.name}"
            )
            continue

        report = load(path)

        if not report_matches_spec(report, SPEC):
            print(
                f"Ignoring {name}: report is from spec "
                f"{report.get('spec')!r}, not {SPEC.name!r}"
            )
            continue

        if report.get("status") != "ok":
            print(
                f"Skipping {name}: "
                f"status={report.get('status')} "
                f"{report.get('error', '')[:100]}"
            )
            continue

        data = {
            "_report": report,
            "_funcs": {},
        }

        valid = True

        for r in REQUESTS:
            if r not in report.get("requests", {}):
                print(
                    f"Skipping {name}: "
                    f"missing {r}"
                )
                valid = False
                break

            base_funcs = (
                base["requests"][r]["funcs"]
            )

            flag_funcs = (
                report["requests"][r]["funcs"]
            )

            data[r] = diff(
                base_funcs,
                flag_funcs,
                noise=noise[r],
            )

            data["_funcs"][r] = flag_funcs

        if valid:
            flags[name] = data

    return flags


# ---------------------------------------------------------------------
# Printing flag summaries
# ---------------------------------------------------------------------

def print_flag_summary(flags):
    print(
        "## Runtime signature of each flag "
        "(relative to baseline)\n"
    )

    print(
        "| flag | req | added | removed | "
        "increased | decreased | total |"
    )
    print(
        "|---|---:|---:|---:|---:|---:|---:|"
    )

    for name, data in flags.items():
        for r in REQUESTS:
            d = data[r]

            print(
                f"| {name} "
                f"| {r[-1]} "
                f"| {len(d['added'])} "
                f"| {len(d['removed'])} "
                f"| {len(d['increased'])} "
                f"| {len(d['decreased'])} "
                f"| {len(d['all'])} |"
            )

    print()


def print_flag_modules(flags):
    print("## Main affected modules\n")

    print(
        "| flag | total changed functions "
        "| main modules |"
    )
    print(
        "|---|---:|---|"
    )

    for name, data in flags.items():
        funcs = combined_signature(data)

        mods = top_modules(
            funcs,
            n=5,
        )

        mods_text = ", ".join(
            f"{module} ({count})"
            for module, count in mods
        )

        print(
            f"| {name} "
            f"| {len(funcs)} "
            f"| {mods_text or '-'} |"
        )

    print()


# ---------------------------------------------------------------------
# Pair comparison
# ---------------------------------------------------------------------

def build_pair_results(flags, base):
    pairs = []

    for a, b in itertools.combinations(
        flags.keys(),
        2,
    ):
        # Binary request-aware signatures.
        sig_a = tagged_signature(
            flags[a]
        )

        sig_b = tagged_signature(
            flags[b]
        )

        shared = sig_a & sig_b
        union = sig_a | sig_b

        # Weighted request-aware signatures.
        weights_a = weighted_signature(
            flags[a],
            base,
        )

        weights_b = weighted_signature(
            flags[b],
            base,
        )

        weighted = weighted_similarity(
            weights_a,
            weights_b,
        )

        abs_weights_a = absolute_delta_signature(
            flags[a],
            base,
        )

        abs_weights_b = absolute_delta_signature(
            flags[b],
            base,
        )

        absolute_weighted = absolute_delta_similarity(
            abs_weights_a,
            abs_weights_b,
        )

        modules_a = tagged_modules(
            flags[a]
        )

        modules_b = tagged_modules(
            flags[b]
        )

        overlapping_tagged_modules = (
            modules_a & modules_b
        )

        overlapping_modules = {
            module
            for _, module
            in overlapping_tagged_modules
        }

        pair = {
            "a": a,
            "b": b,

            "size_a": len(sig_a),
            "size_b": len(sig_b),

            "shared_count": len(shared),
            "union_count": len(union),

            # Old binary metrics.
            "jaccard": jaccard(
                sig_a,
                sig_b,
            ),

            "overlap": overlap_coefficient(
                sig_a,
                sig_b,
            ),

            # New magnitude-aware metrics.
            "weighted_jaccard": (
                weighted["weighted_jaccard"]
            ),

            "direction_agreement": (
                weighted["direction_agreement"]
            ),

            "common_weight": (
                weighted["common_weight"]
            ),

            "same_direction_weight": (
                weighted[
                    "same_direction_weight"
                ]
            ),

            "opposite_direction_weight": (
                weighted[
                    "opposite_direction_weight"
                ]
            ),

            "shared": shared,

            "overlapping_modules": (
                overlapping_modules
            ),

            "weights_a": weights_a,
            "weights_b": weights_b,

            "absolute_weighted_jaccard": (
                absolute_weighted["weighted_jaccard"]
            ),

            "absolute_direction_agreement": (
                absolute_weighted["direction_agreement"]
            ),
        }

        pairs.append(pair)

    # Primary ranking:
    # weighted Jaccard first.
    #
    # Raw overlap/Jaccard stay only as diagnostics.
    pairs.sort(
        key=lambda p: (
            p["weighted_jaccard"],
            p["overlap"],
            p["shared_count"],
        ),
        reverse=True,
    )

    return pairs


def print_pair_ranking(pairs):
    print(
        "## Configuration pairs ranked by "
        "weighted runtime-signature similarity\n"
    )

    print(
        "| pair | features A | features B | shared | "
        "binary overlap | relative WJ | absolute WJ | "
        "relative dir | absolute dir |"
    )

    print(
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|"
    )

    for p in pairs:
        print(
            f"| {p['a']} × {p['b']} "
            f"| {p['size_a']} "
            f"| {p['size_b']} "
            f"| {p['shared_count']} "
            f"| {p['overlap']:.3f} "
            f"| {p['weighted_jaccard']:.3f} "
            f"| {p['absolute_weighted_jaccard']:.3f} "
            f"| {p['direction_agreement']:.3f} "
            f"| {p['absolute_direction_agreement']:.3f} |"
        )

    print()


# ---------------------------------------------------------------------
# Detailed shared functions
# ---------------------------------------------------------------------

def print_pair_details(
    pairs,
    flags,
    base,
    show,
):
    for p in pairs:
        if p["shared_count"] == 0:
            continue

        a = p["a"]
        b = p["b"]

        print(
            f"\n### {a} × {b}"
        )

        print(
            f"shared same-request functions: "
            f"{p['shared_count']}"
        )

        print(
            f"binary Jaccard: "
            f"{p['jaccard']:.3f}"
        )

        print(
            f"binary overlap coefficient: "
            f"{p['overlap']:.3f}"
        )

        print(
            f"weighted Jaccard: "
            f"{p['weighted_jaccard']:.3f}"
        )

        print(
            f"absolute-delta weighted Jaccard: "
            f"{p['absolute_weighted_jaccard']:.3f}"
        )

        print(
            f"same-direction weighted fraction: "
            f"{p['direction_agreement']:.3f}"
        )

        print(
            f"absolute-delta same-direction fraction: "
            f"{p['absolute_direction_agreement']:.3f}"
        )

        if p["overlapping_modules"]:
            print(
                "overlapping affected modules: "
                + ", ".join(
                    sorted(
                        p["overlapping_modules"]
                    )
                )
            )

        for r in REQUESTS:
            shared_r = (
                flags[a][r]["all"]
                & flags[b][r]["all"]
            )

            if not shared_r:
                continue

            print(
                f"\n  {r}: "
                f"{len(shared_r)} "
                f"shared changed functions"
            )

            def shared_weight(func):
                key = (
                    r,
                    func,
                )

                da = p["weights_a"].get(
                    key,
                    0.0,
                )

                db = p["weights_b"].get(
                    key,
                    0.0,
                )

                return min(
                    abs(da),
                    abs(db),
                )

            ordered = sorted(
                shared_r,
                key=shared_weight,
                reverse=True,
            )

            for func in ordered[:show]:
                base_count = (
                    base["requests"][r]["funcs"]
                    .get(func, 0)
                )

                a_count = (
                    flags[a]["_funcs"][r]
                    .get(func, 0)
                )

                b_count = (
                    flags[b]["_funcs"][r]
                    .get(func, 0)
                )

                key = (
                    r,
                    func,
                )

                da = p["weights_a"].get(
                    key,
                    0.0,
                )

                db = p["weights_b"].get(
                    key,
                    0.0,
                )

                if da * db > 0:
                    direction = "same"
                elif da * db < 0:
                    direction = "opposite"
                else:
                    direction = "-"

                print(
                    f"    "
                    f"{base_count:>6} "
                    f"-> {a_count:>6} "
                    f"-> {b_count:>6}    "
                    f"dA={da:+.3f} "
                    f"dB={db:+.3f} "
                    f"[{direction}]    "
                    f"{func}"
                )

            remaining = (
                len(ordered) - show
            )

            if remaining > 0:
                print(
                    f"    ... and "
                    f"{remaining} more"
                )


# ---------------------------------------------------------------------
# Extra scalar signals
# ---------------------------------------------------------------------

def print_scalar_signals(flags, base):
    """
    Print simple non-function runtime signals:
        latency
        cached tokens

    These are useful context but are not used directly in pair ranking yet.
    """

    print(
        "\n## Scalar runtime signals\n"
    )

    print(
        "| flag | request | latency base | "
        "latency flag | delta % | cached base | cached flag |"
    )

    print(
        "|---|---|---:|---:|---:|---:|---:|"
    )

    for name, data in flags.items():
        report = data["_report"]

        for r in REQUESTS:
            base_req = (
                base["requests"][r]
            )

            flag_req = (
                report["requests"][r]
            )

            base_latency = (
                base_req["latency_s"]
            )

            flag_latency = (
                flag_req["latency_s"]
            )

            if base_latency:
                delta_pct = (
                    (
                        flag_latency
                        - base_latency
                    )
                    / base_latency
                    * 100.0
                )
            else:
                delta_pct = 0.0

            print(
                f"| {name} "
                f"| {r} "
                f"| {base_latency:.4f} "
                f"| {flag_latency:.4f} "
                f"| {delta_pct:+.1f}% "
                f"| {base_req.get('cached_tokens')} "
                f"| {flag_req.get('cached_tokens')} |"
            )

    print()


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def save_frozen_ranking(pairs):
    path = SPEC.frozen_ranking_path

    if not path:
        raise SystemExit(f"Spec {SPEC.name} has no frozen_ranking path")

    if os.path.exists(path):
        raise SystemExit(
            f"Refusing to overwrite frozen ranking: {path}\n"
            f"(it is frozen on purpose; delete it by hand if you really "
            f"mean to re-freeze)"
        )

    os.makedirs(os.path.dirname(path), exist_ok=True)

    data = {
        "spec": SPEC.name,
        "metric": "relative weighted Jaccard",
        "pairs": {
            f"{p['a']}__{p['b']}": p["weighted_jaccard"]
            for p in pairs
        },
    }

    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

    print(f"Frozen ranking saved: {path}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--show",
        type=int,
        default=8,
        help=(
            "maximum number of shared functions "
            "to print per request for each pair"
        ),
    )

    parser.add_argument(
        "--save-ranking",
        action="store_true",
        help=(
            "write the relative-WJ pair scores to the spec's frozen "
            "ranking file (refuses to overwrite an existing one)"
        ),
    )

    args = parser.parse_args()

    # -------------------------------------------------------------
    # Baseline
    # -------------------------------------------------------------

    base_path = os.path.join(
        SIGNALS_DIR,
        "base.json",
    )

    if not os.path.exists(base_path):
        raise SystemExit(
            f"No baseline report found:\n"
            f"  {base_path}\n\n"
            f"Run signals.py base first."
        )

    base = load(base_path)

    if not report_matches_spec(base, SPEC):
        raise SystemExit(
            f"base.json is from spec {base.get('spec')!r}, "
            f"not {SPEC.name!r}"
        )

    if base.get("status") != "ok":
        raise SystemExit(
            "Baseline run is not ok: "
            f"{base.get('status')}"
        )

    # -------------------------------------------------------------
    # Noise
    # -------------------------------------------------------------

    noise = load_noise(base)

    # -------------------------------------------------------------
    # Flags
    # -------------------------------------------------------------

    flags = load_flag_signatures(
        base,
        noise,
    )

    if not flags:
        raise SystemExit(
            "No valid single-flag reports found."
        )

    print(
        f"Loaded {len(flags)} "
        f"single-flag reports:\n"
        f"  {', '.join(flags.keys())}\n"
    )

    # -------------------------------------------------------------
    # Results
    # -------------------------------------------------------------

    print_flag_summary(flags)

    print_flag_modules(flags)

    print_scalar_signals(
        flags,
        base,
    )

    pairs = build_pair_results(
        flags,
        base,
    )

    print_pair_ranking(
        pairs
    )

    print_pair_details(
        pairs=pairs,
        flags=flags,
        base=base,
        show=args.show,
    )

    if args.save_ranking:
        save_frozen_ranking(pairs)


if __name__ == "__main__":
    main()
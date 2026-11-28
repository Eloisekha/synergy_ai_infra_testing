"""
Run all pairs of the selected experiment spec (default: frozen_6flag_v1,
choose with EXPERIMENT_SPEC=<name>):

    N flags -> N*(N-1)/2 pairs x 4 states, one isolated vLLM run each
    (frozen_6flag_v1: 6 flags, 15 pairs, 60 runs)

Each state is executed in a fresh Python process.

Usage:
    python3 run_all_pairs.py

Resume is automatic:
    already-successful state reports are skipped.

Force rerun everything:
    python3 run_all_pairs.py --force
"""

import argparse
import itertools
import json
import os
import subprocess
import sys


from experiment_spec import get_spec, report_matches_spec

HERE = os.path.dirname(
    os.path.abspath(__file__)
)

SPEC = get_spec()

REPORT_ROOT = SPEC.pair_root

# The flag set comes from the frozen spec (experiment_spec.py),
# not from "whatever is currently in FLAGS".
FLAGS_TO_VALIDATE = list(SPEC.flags)

STATES = [
    "00",
    "10",
    "01",
    "11",
]


def report_path(
    flag_f: str,
    flag_g: str,
    state: str,
) -> str:
    return os.path.join(
        REPORT_ROOT,
        f"{flag_f}__{flag_g}",
        f"{state}.json",
    )


def report_is_ok(path: str) -> bool:
    if not os.path.exists(path):
        return False

    try:
        with open(
            path,
            "r",
            encoding="utf-8",
        ) as f:
            report = json.load(f)

        return (
            report.get("status") == "ok"
            and report_matches_spec(report, SPEC)
        )

    except Exception:
        return False


def save_manifest(pairs):
    os.makedirs(
        REPORT_ROOT,
        exist_ok=True,
    )

    manifest = {
        "spec": SPEC.name,
        "flags": FLAGS_TO_VALIDATE,
        "states": STATES,
        "num_flags": len(
            FLAGS_TO_VALIDATE
        ),
        "num_pairs": len(pairs),
        "num_state_runs": (
            len(pairs)
            * len(STATES)
        ),
        "pairs": [
            {
                "flag_f": a,
                "flag_g": b,
            }
            for a, b in pairs
        ],
    }

    path = os.path.join(
        REPORT_ROOT,
        "manifest.json",
    )

    with open(
        path,
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            manifest,
            f,
            indent=2,
            ensure_ascii=False,
        )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--force",
        action="store_true",
        help=(
            "rerun states even if an OK "
            "report already exists"
        ),
    )

    args = parser.parse_args()

    pairs = list(
        itertools.combinations(
            FLAGS_TO_VALIDATE,
            2,
        )
    )

    save_manifest(
        pairs
    )

    total = (
        len(pairs)
        * len(STATES)
    )

    completed = 0
    skipped = 0
    failed = []

    print(
        f"Flags: {len(FLAGS_TO_VALIDATE)}"
    )
    print(
        f"Pairs: {len(pairs)}"
    )
    print(
        f"State runs: {total}"
    )
    print()

    run_index = 0

    for flag_f, flag_g in pairs:
        for state in STATES:
            run_index += 1

            path = report_path(
                flag_f,
                flag_g,
                state,
            )

            if (
                not args.force
                and report_is_ok(path)
            ):
                skipped += 1

                print(
                    f"[{run_index}/{total}] "
                    f"SKIP "
                    f"{flag_f} × {flag_g} "
                    f"{state}"
                )

                continue

            print()
            print(
                "#" * 78
            )

            print(
                f"[{run_index}/{total}] "
                f"{flag_f} × {flag_g} "
                f"state={state}"
            )

            print(
                "#" * 78
            )

            result = subprocess.run(
                [
                    sys.executable,
                    os.path.join(
                        HERE,
                        "pair_signals.py",
                    ),
                    state,
                    flag_f,
                    flag_g,
                ],
                cwd=HERE,
                check=False,
            )

            if result.returncode == 0:
                completed += 1
            else:
                failed.append(
                    (
                        flag_f,
                        flag_g,
                        state,
                        result.returncode,
                    )
                )

    print()
    print("=" * 78)
    print("BATCH COMPLETE")
    print("=" * 78)

    print(
        f"successful new runs: "
        f"{completed}"
    )

    print(
        f"skipped existing OK runs: "
        f"{skipped}"
    )

    print(
        f"failed runs: "
        f"{len(failed)}"
    )

    if failed:
        print()

        for (
            flag_f,
            flag_g,
            state,
            code,
        ) in failed:

            print(
                f"  {flag_f} × {flag_g} "
                f"{state}: exit {code}"
            )

        raise SystemExit(1)


if __name__ == "__main__":
    main()
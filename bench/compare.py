"""Compare two macro artifacts (baseline vs candidate): speedup, output delta, metric deltas.

Reports the wall-clock speedup, how many adversarial outputs changed (the delta the relaxed
"small delta + speedup" bar cares about), and the attack-success / avg-queries deltas. With
``--ledger`` it appends one row to ``bench/results/ledger.csv`` (the tracked perf ledger).
Usage::

    python -m bench.compare results/macro_textfooler_base_cpu.json \\
                             results/macro_textfooler_a1_cpu.json --ledger
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from bench._harness import results_dir

_COLS = [
    "recipe", "device", "git_sha", "n", "speedup", "wall_base", "wall_cand",
    "changed_outputs", "changed_frac", "asr_base", "asr_cand", "asr_delta",
    "q_base", "q_cand", "q_delta",
]


def _load(path: str) -> dict[str, Any]:
    """Read a macro artifact JSON."""
    return json.loads(Path(path).read_text())


def compare(baseline: str, candidate: str) -> dict[str, Any]:
    """Return the speedup + delta summary for a baseline/candidate artifact pair."""
    base, cand = _load(baseline), _load(candidate)
    assert base["recipe"] == cand["recipe"], "comparing different recipes"
    assert base["n"] == cand["n"], "comparing different example counts"
    changed = sum(
        1 for rb, rc in zip(base["rows"], cand["rows"]) if rb["perturbed"] != rc["perturbed"]
    )
    speedup = base["wall_s"] / cand["wall_s"] if cand["wall_s"] else float("nan")
    return {
        "recipe": base["recipe"],
        "device": cand["env"]["device"],
        "git_sha": cand["env"]["git_sha"],
        "n": base["n"],
        "speedup": round(speedup, 3),
        "wall_base": base["wall_s"],
        "wall_cand": cand["wall_s"],
        "changed_outputs": changed,
        "changed_frac": round(changed / base["n"], 3),
        "asr_base": base["asr"],
        "asr_cand": cand["asr"],
        "asr_delta": round(cand["asr"] - base["asr"], 4),
        "q_base": base["avg_queries"],
        "q_cand": cand["avg_queries"],
        "q_delta": round(cand["avg_queries"] - base["avg_queries"], 2),
    }


def append_ledger(row: dict[str, Any]) -> Path:
    """Append ``row`` to the tracked ``bench/results/ledger.csv`` (writing a header if new)."""
    ledger = results_dir() / "ledger.csv"
    exists = ledger.exists()
    with ledger.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=_COLS)
        if not exists:
            writer.writeheader()
        writer.writerow(row)
    return ledger


def main() -> None:
    """CLI entry point: print the comparison and optionally append to the ledger."""
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline")
    parser.add_argument("candidate")
    parser.add_argument("--ledger", action="store_true")
    args = parser.parse_args()
    row = compare(args.baseline, args.candidate)
    print(json.dumps(row, indent=2))
    if args.ledger:
        path = append_ledger(row)
        print(f"appended to {path}")


if __name__ == "__main__":
    main()

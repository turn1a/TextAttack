"""End-to-end per-recipe benchmark + delta measurement on the fixed hermetic dataset.

Runs a recipe over the fixed inputs (re-seeding before each example so comparisons are
order-independent), recording wall-clock, per-example query counts, success, and the
perturbed text. Run once on the baseline and once on a candidate, then ``bench/compare.py``
reports the speedup and exactly how many adversarial outputs changed (the delta). Usage::

    python -m bench.macro textfooler --buckets S,M --tag base --device cpu
"""

from __future__ import annotations

import argparse
import time
from typing import Any

import textattack
from textattack.attack_results import SkippedAttackResult, SuccessfulAttackResult

from bench._harness import build_victim, length_buckets, set_seed, write_artifact

RECIPES = {
    "deepwordbug": "DeepWordBugGao2018",
    "pwws": "PWWSRen2019",
    "textfooler": "TextFoolerJin2019",
    "bae": "BAEGarg2019",
    "bert-attack": "BERTAttackLi2020",
}


def _examples(buckets: tuple[str, ...]) -> list[tuple[str, int]]:
    """Flatten the requested length buckets into a single ``(text, label)`` list."""
    lb = length_buckets()
    return [(t, lab) for b in buckets for (t, lab) in lb[b]]


def run_recipe(
    recipe_name: str,
    victim: Any = None,
    buckets: tuple[str, ...] = ("S", "M"),
    seed: int = 765,
    device: str | None = None,
) -> dict[str, Any]:
    """Run one recipe over the fixed inputs and return timing + metrics + per-example rows."""
    victim = victim if victim is not None else build_victim(device=device)
    recipe_cls = getattr(textattack.attack_recipes, RECIPES[recipe_name])
    attack = recipe_cls.build(victim)
    rows = []
    start = time.perf_counter()
    for text, label in _examples(buckets):
        set_seed(seed)
        result = attack.attack(text, label)
        rows.append(
            {
                "perturbed": result.perturbed_result.attacked_text.text,
                "queries": int(result.perturbed_result.num_queries),
                "success": isinstance(result, SuccessfulAttackResult),
                "skipped": isinstance(result, SkippedAttackResult),
            }
        )
    wall = time.perf_counter() - start
    n = len(rows)
    skipped = sum(r["skipped"] for r in rows)
    successes = sum(r["success"] for r in rows)
    attacked = max(1, n - skipped)
    return {
        "recipe": recipe_name,
        "buckets": list(buckets),
        "seed": seed,
        "n": n,
        "skipped": skipped,
        "wall_s": round(wall, 4),
        "asr": round(successes / attacked, 4),
        "avg_queries": round(sum(r["queries"] for r in rows) / n, 2),
        "rows": rows,
    }


def main() -> None:
    """CLI entry point: run a recipe and write a ``bench/results`` artifact."""
    parser = argparse.ArgumentParser()
    parser.add_argument("recipe", choices=list(RECIPES))
    parser.add_argument("--buckets", default="S,M")
    parser.add_argument("--tag", default="run")
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=765)
    args = parser.parse_args()
    device = args.device or str(textattack.shared.utils.device)
    result = run_recipe(
        args.recipe, buckets=tuple(args.buckets.split(",")), seed=args.seed, device=device
    )
    path = write_artifact(f"macro_{args.recipe}_{args.tag}", device, result)
    print(
        f"{args.recipe} [{device}] n={result['n']} wall={result['wall_s']}s "
        f"asr={result['asr']} avg_q={result['avg_queries']} -> {path}"
    )


if __name__ == "__main__":
    main()

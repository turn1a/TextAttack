"""Shared utilities for the perf benchmarks and parity tests.

Provides: deterministic seeding, an environment fingerprint, fixed length-bucketed inputs,
directly-loaded victim / masked-LM / sentence-encoder builders, a timing helper that reports
median + IQR (latency is right-skewed, so never the mean), and JSON artifact IO.

The inputs are constructed in-process (no dataset download) and bucketed by token length to
mirror the bimodal eval set the optimization targets: most prompts are short, a minority hit
the 512-token cap. The L bucket is built by concatenating same-label base reviews so sequence
length is a controlled variable.
"""

from __future__ import annotations

import json
import platform
import statistics
import subprocess
import time
from pathlib import Path
from typing import Any, Callable

import torch

import textattack

# Small, fixed sentiment reviews (label 1 = positive, 0 = negative), used to build all buckets.
_BASE: list[tuple[str, int]] = [
    ("a tender, heartfelt film that earns every tear it asks for.", 1),
    ("the performances are electric and the script crackles with wit.", 1),
    ("visually stunning and emotionally honest from start to finish.", 1),
    ("sharp, funny, and surprisingly moving in its quieter scenes.", 1),
    ("a generous, big-hearted crowd-pleaser with real craft behind it.", 1),
    ("a dull, lifeless slog with not one redeeming moment.", 0),
    ("clumsy pacing and wooden acting sink this would-be thriller.", 0),
    ("a tedious, self-important mess that wastes a talented cast.", 0),
    ("predictable beats and flat dialogue make for a forgettable hour.", 0),
    ("an incoherent, charmless bore that overstays its welcome badly.", 0),
]

# Sentences with rare/long words that tokenize into multiple sub-words, to exercise BERT-Attack's
# K^m sub-word combinatorial path (the issue-#586 slowness) that simple short reviews never hit.
_RARE: list[tuple[str, int]] = [
    ("a phantasmagorical, unequivocally mesmerizing triumph of cinematography.", 1),
    ("an insufferably grandiloquent, discombobulating cinematic catastrophe.", 0),
    ("breathtakingly resplendent performances elevate this unremarkable melodrama.", 1),
    ("a sanctimonious, interminable bildungsroman of pseudointellectual pretension.", 0),
    ("the protagonist's quixotic perseverance is genuinely transcendent here.", 1),
    ("incomprehensible plotting and risible characterization render it insufferable.", 0),
]


def _concat(label: int, k: int) -> str:
    """Join ``k`` same-label base reviews into one longer passage (controls sequence length)."""
    same = [t for t, lab in _BASE if lab == label]
    return " ".join(same[i % len(same)] for i in range(k))


def length_buckets() -> dict[str, list[tuple[str, int]]]:
    """Return fixed ``(text, label)`` inputs per length bucket.

    ``S`` are the base reviews (~12-20 tokens); ``M`` concatenates 4 (~60-90 tokens); ``L``
    concatenates 32 (~400-512 tokens, hitting the cap); ``R`` are short reviews with rare,
    multi-sub-word words that trigger BERT-Attack's K^m path. Each bucket is class-balanced.
    """
    s = list(_BASE)
    m = [(_concat(lab, 4), lab) for lab in (1, 0) for _ in range(3)]
    long = [(_concat(lab, 32), lab) for lab in (1, 0) for _ in range(2)]
    return {"S": s, "M": m, "L": long, "R": list(_RARE)}


def fixed_texts(bucket: str = "S") -> list[str]:
    """Return just the text strings for one bucket (parity/micro inputs)."""
    return [t for t, _ in length_buckets()[bucket]]


def real_examples(
    n: int = 20,
    dataset: str = "cornell-movie-review-data/rotten_tomatoes",
    split: str = "test",
    seed: int = 765,
) -> list[tuple[str, int]]:
    """Load a deterministic shuffled sample of ``n`` real ``(text, label)`` examples.

    Used to validate the result-changing optimizations against realistic inputs (the hermetic
    buckets are easy enough that attack-success is saturated). Uses canonical Hub names
    (``cornell-movie-review-data/rotten_tomatoes``, ``stanfordnlp/imdb``) since bare names no
    longer resolve under datasets>=5.
    """
    import datasets

    sample = datasets.load_dataset(dataset, split=split).shuffle(seed=seed).select(range(n))
    return [(row["text"], int(row["label"])) for row in sample]


def set_seed(seed: int = 765) -> None:
    """Seed every RNG TextAttack touches (delegates to the patched ``set_seed``, which seeds MPS)."""
    textattack.shared.utils.set_seed(seed)


def _git_sha() -> str:
    """Return the short git SHA of the working tree, or ``"unknown"`` if git is unavailable."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=Path(__file__).resolve().parent.parent,
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.strip()
    except (subprocess.SubprocessError, OSError):
        return "unknown"


def fingerprint(device: torch.device | str) -> dict[str, Any]:
    """Return an environment fingerprint so CPU and MPS artifacts are never confused."""
    import datasets
    import transformers

    return {
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "datasets": datasets.__version__,
        "device": str(device),
        "threads": torch.get_num_threads(),
        "platform": platform.platform(),
        "git_sha": _git_sha(),
    }


def build_victim(
    model_id: str = "distilbert-base-uncased-finetuned-sst-2-english",
    device: torch.device | str | None = None,
) -> Any:
    """Load a HuggingFace sequence classifier directly and wrap it (no dataset path)."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from textattack.models.wrappers import HuggingFaceModelWrapper

    dev = device if device is not None else textattack.shared.utils.device
    model = AutoModelForSequenceClassification.from_pretrained(model_id).to(dev).eval()
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    return HuggingFaceModelWrapper(model, tokenizer)


def _synchronizer(device: torch.device | str) -> Callable[[], None] | None:
    """Return a device-synchronize callable for accurate timing on MPS/CUDA, else ``None``."""
    dev = str(device)
    if dev.startswith("mps"):
        return torch.mps.synchronize
    if dev.startswith("cuda"):
        return torch.cuda.synchronize
    return None


def time_stats(
    fn: Callable[[], Any], device: torch.device | str, warmup: int = 3, repeats: int = 20
) -> dict[str, float]:
    """Time ``fn`` and return median + IQR seconds (right-skewed latency: never the mean).

    Discards ``warmup`` iterations (lazy kernel compile, model/tokenizer load), then measures
    ``repeats``, synchronizing the device inside each timed region where applicable.
    """
    sync = _synchronizer(device)
    for _ in range(warmup):
        fn()
    if sync:
        sync()
    samples: list[float] = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        if sync:
            sync()
        samples.append(time.perf_counter() - start)
    samples.sort()
    n = len(samples)
    return {
        "median": statistics.median(samples),
        "p25": samples[n // 4],
        "p75": samples[(3 * n) // 4],
        "min": samples[0],
        "repeats": n,
    }


def results_dir() -> Path:
    """Return the (created) directory artifacts are written to."""
    d = Path(__file__).resolve().parent / "results"
    d.mkdir(parents=True, exist_ok=True)
    return d


def write_artifact(name: str, device: torch.device | str, payload: dict[str, Any]) -> Path:
    """Write ``payload`` (plus the env fingerprint) to ``bench/results/<name>_<device>.json``."""
    dev_tag = str(device).replace(":", "")
    path = results_dir() / f"{name}_{dev_tag}.json"
    path.write_text(json.dumps({"env": fingerprint(device), **payload}, indent=2))
    return path

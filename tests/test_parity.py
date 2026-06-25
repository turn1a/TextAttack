"""Parity (result-preserving) tests for the perf-optimization branches.

These assert the invariants the Track-A optimizations rely on. The padding-equivalence test
encodes a fixed batch both ways inline, so it proves the property independently of the model
wrapper's current padding setting (i.e. it backs the A1/A2 dynamic-padding change before and
after it is applied). Experiment-grounded note: under ``transformers>=5`` the default SDPA
fused attention is NOT bit-identical across padding widths even on CPU (the fused kernel's
fp reduction order depends on sequence length). So the padding invariant is decision-level
(identical argmax) plus a tight fp tolerance, and the strong result-preservation gate is the
end-to-end identical-adversarial-output check under a fixed seed, not bit equality.
"""

import pytest
import torch

from bench._harness import build_victim, fixed_texts, set_seed

DEVICES = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])


def _logits(wrapper, texts, padding, max_length=512):
    """Return CPU logits for ``texts`` tokenised with the given ``padding`` strategy."""
    tokenizer = wrapper.tokenizer
    model = wrapper.model
    device = next(model.parameters()).device
    encoded = tokenizer(
        texts,
        padding=padding,
        max_length=max_length,
        truncation=True,
        return_tensors="pt",
    ).to(device)
    with torch.inference_mode():
        return model(**encoded).logits.detach().to("cpu")


@pytest.mark.parity
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("bucket", ["S", "M", "L"])
def test_dynamic_padding_matches_fixed_512_victim(device, bucket):
    """Victim logits are invariant to padding width (the A1 result-preserving property)."""
    set_seed(765)
    wrapper = build_victim(device=device)
    texts = fixed_texts(bucket)
    fixed = _logits(wrapper, texts, "max_length")
    dynamic = _logits(wrapper, texts, "longest")
    assert fixed.shape == dynamic.shape
    maxdiff = (fixed - dynamic).abs().max().item()
    # Decisions (argmax) must match on every device -- the goal function consumes argmax/score.
    assert torch.equal(fixed.argmax(-1), dynamic.argmax(-1)), f"decision flip (maxdiff={maxdiff})"
    # SDPA fused attention is not bit-identical across padding widths (see module docstring),
    # so assert a tight fp tolerance rather than torch.equal.
    assert torch.allclose(fixed, dynamic, atol=1e-4, rtol=1e-3), f"maxdiff={maxdiff}"

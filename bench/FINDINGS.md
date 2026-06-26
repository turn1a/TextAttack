# Optimization findings (`perf/optimizations`)

Measured on the hermetic harness (`bench/`): distilbert-sst2 victim, bert-base masked-LM,
MiniLM sentence encoder, CPU and MPS, per-example seeded (765). "changed outputs" = adversarial
texts that differ before/after on the same inputs.

## Kept

### A1 — victim dynamic padding (`a6c597fe`)
Pad each victim batch to its longest sequence, not a fixed 512.

| recipe | CPU | MPS | changed outputs | ASR Δ |
|---|---|---|---|---|
| deepwordbug | 6.66× | 3.07× | 0/16 | 0 |
| textfooler | 3.66× | 2.55× | 0/10 | 0 |

The victim is queried in batches of 32, so dynamic padding amortizes; the ~1e-6 SDPA padding
noise never flips a decision. Helps the short-input bulk; no effect at the 512-token cap.

### B1+B3 — bound BERT-Attack K^m + fix the dropped sort (`b4d98239`)
Cap the sub-word Cartesian product to `<= max_combinations` (5000) by keeping the
most-probable per-position candidates; fix the discarded `sorted()`.

- 3-sub-word word candidate-gen: **23.4s → 1.1s (20.7×)**, same 47 candidates.
- One rare example: **1609s (26.8 min) → ~3s**.
- 4-sub-word words: intractable (48^4 = 5.3M) → bounded.

The dominant cost of BERT-Attack on rare/long words (issue #586). Result-changing but small:
the dropped combos are built from low-probability sub-words unlikely to rank top by perplexity.

### B6 — window BERT-Attack's full-text USE check
Window the semantic-similarity check to 15 words around the swapped word instead of re-encoding
the full text per candidate. The USE runs over *batches* of candidates (like the victim in A1),
so windowing amortizes; the loose 0.2 threshold accepts/rejects the same candidates. Medium
bucket: **65.6s → 32.1s (2.04× CPU, 1.10× MPS)**, 0/6 changed outputs, ASR delta 0. Helps long
inputs; short inputs (text shorter than the window) are unaffected. Result-changing in principle
but no observed delta; threshold left at 0.2 (the loose value makes windowing equivalent here).

## Measured and rejected

- **A2 — MLM dynamic padding:** BAE 0.96× CPU, 0.80× MPS (slower). Padding only pays off on
  *batched* forwards; the MLM runs one sequence per greedy step and varying shapes defeat kernel
  caching (MPS recompiles Metal shaders). Can't help the 512-token tail either.
- **A6 — USE encode-once:** result-preserving (0 delta) but the ~5-10% gain is below the
  single-run timing noise floor — can't be claimed honestly.
- **B2 — lower max_candidates (with B1 active):** K=48→24 gives 1.03× for ASR −12.5pp; K=48→8
  gives 1.45× for ASR −37.5pp (n=16). With the K^m bounded the bottleneck is off victim queries,
  so fewer candidates barely speeds up while costing ASR. Kept the 48 default.

## Findings

- transformers-5 SDPA attention is **not bit-identical** across padding widths even on CPU
  (~1e-6, zero argmax flips); result-preservation is decision-level, verified end-to-end.
- The padding win is **batched-forwards-only**.
- BERT-Attack's catastrophe is the **K^m sub-word product**, not the MLM forward width.
- Single-run macro timing only resolves large (>~1.5×) effects; small opts need repeats/micro.
- `datasets>=5` broke TextAttack's bare dataset names (`dataset_args.py`); CI + the CLI golden
  tests are red until canonical `namespace/name` ids land. The hermetic harness sidesteps it.

## Not pursued

- B4 (MLM windowing): the per-candidate USE+victim forwards dominate, so windowing the single
  MLM forward is marginal (and single-sequence forwards don't benefit — see A2).
- Real-data validation at scale: confirming the small deltas on >=200 real examples per recipe
  (slow for BERT-Attack); the hermetic measurements here are directional.

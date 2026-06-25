"""Performance benchmark + parity harness for the TextAttack perf-optimization branches.

Hermetic by design: fixed in-process inputs and directly-loaded victim / masked-LM /
sentence-encoder models, so nothing here depends on TextAttack's HuggingFace *dataset*
loader (bare names like ``rotten_tomatoes`` no longer resolve under ``datasets>=5`` /
``huggingface_hub>=1``; only dataset-by-bare-name is affected, model loading is fine).
"""

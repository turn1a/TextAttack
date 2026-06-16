"""
Sentence Encoder Constraint
----------------------------
"""

from .sentence_encoder import SentenceEncoder

from .sentence_bert import SBERT
from .infer_sent import InferSent
from .thought_vector import ThoughtVector
from .universal_sentence_encoder import (
    UniversalSentenceEncoder,
    MultilingualUniversalSentenceEncoder,
)
from .sentence_transformer_encoder import SentenceTransformerEncoder


def get_default_sentence_encoder(**kwargs):
    """Return the semantic-similarity constraint that attack recipes should use.

    Defaults to the torch-native :class:`SentenceTransformerEncoder` so recipes run on
    ``transformers>=5`` / Python 3.13 with no TensorFlow. Set ``TA_SENTENCE_ENCODER=use``
    to fall back to the original :class:`UniversalSentenceEncoder` (requires
    ``tensorflow`` and ``tensorflow_hub``). ``kwargs`` (threshold, metric, window_size,
    ...) are forwarded unchanged so recipe-tuned thresholds are preserved.
    """
    import os

    backend = os.environ.get("TA_SENTENCE_ENCODER", "sentence-transformers").lower()
    if backend in ("use", "universal", "tensorflow", "tf"):
        return UniversalSentenceEncoder(**kwargs)
    return SentenceTransformerEncoder(**kwargs)

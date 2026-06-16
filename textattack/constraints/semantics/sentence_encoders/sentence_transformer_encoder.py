"""
Sentence-Transformers Encoder
------------------------------

A torch-native sentence-encoder constraint, usable as a drop-in replacement for
``UniversalSentenceEncoder`` (which depends on TensorFlow / ``tensorflow_hub``).
"""

from textattack.constraints.semantics.sentence_encoders import SentenceEncoder
from textattack.shared.utils import LazyLoader

sentence_transformers = LazyLoader(
    "sentence_transformers", globals(), "sentence_transformers"
)


class SentenceTransformerEncoder(SentenceEncoder):
    """Constraint using cosine/angular similarity from a ``sentence-transformers`` model.

    A dependency-light alternative to :class:`UniversalSentenceEncoder`: it encodes with
    a ``SentenceTransformer`` model (default ``all-MiniLM-L6-v2``) so the semantic
    similarity constraint runs in the same PyTorch stack as the rest of TextAttack, on
    ``transformers>=5`` and Python 3.13, with no TensorFlow.

    Args:
        threshold (float): Minimum similarity for a perturbation to be kept.
        metric (str): Similarity metric (``"cosine"`` or ``"angular"``).
        model_name (str): Any ``sentence-transformers`` model id.
        **kwargs: Forwarded to :class:`SentenceEncoder` (``window_size``,
            ``compare_against_original``, ``skip_text_shorter_than_window``).
    """

    def __init__(
        self,
        threshold=0.8,
        metric="angular",
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        **kwargs,
    ):
        super().__init__(threshold=threshold, metric=metric, **kwargs)
        self.model_name = model_name
        self.model = None

    def encode(self, sentences):
        """Encode ``sentences`` into an ``(n, dim)`` numpy array of embeddings."""
        if self.model is None:
            self.model = sentence_transformers.SentenceTransformer(self.model_name)
        return self.model.encode(
            list(sentences), convert_to_numpy=True, show_progress_bar=False
        )

    def __getstate__(self):
        """Drop the loaded model so the constraint can be pickled."""
        state = self.__dict__.copy()
        state["model"] = None
        return state

    def __setstate__(self, state):
        """Restore pickled state; the model reloads lazily on the next encode."""
        self.__dict__ = state
        self.model = None
